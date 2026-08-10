"""Stage-1 training: frozen DINOv2 -> decoder -> RGB + depth.

Follows RAE's stage-1 recipe (`RAE/src/train_stage1.py`): phased loss schedule,
adaptive GAN weight at the output layer, EMA of the decoder, cosine LR with
warmup, a separate optimiser and schedule for the critic, and a discriminator
step that re-forwards under `no_grad` and quantises the fake to uint8 levels.

Two decoders share the recipe so the comparison is clean:

    --decoder conv   trained from scratch
    --decoder vit    RAE's pretrained ViT-XL, widened 3 -> 4 channels

Running both matters. Swapping architecture *and* fine-tuning at once would
confound "convolutional beats ViT" with "trained on pineapples beats ImageNet";
the vit arm is the control that separates them.

Usage
-----
    python scripts/train_stage1.py --decoder conv --steps 20000 --batch 8
    python scripts/train_stage1.py --decoder vit  --steps 20000 --batch 4 \
        --rae-root ../RAE \
        --pretrained ../RAE/models/decoders/dinov2/wReg_base/ViTXL_n08_i512/model.pt
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.pineapple import PineappleH5, collate  # noqa: E402
from src.losses.stage1 import Stage1Loss  # noqa: E402
from src.models.disc import build_discriminator  # noqa: E402
from src.models.rgbd_rae import RGBDRae  # noqa: E402


def cosine_with_warmup(step: int, total: int, warmup: int, base: float, final: float) -> float:
    if step < warmup:
        return base * step / max(warmup, 1)
    t = (step - warmup) / max(total - warmup, 1)
    return final + 0.5 * (base - final) * (1 + math.cos(math.pi * min(t, 1.0)))


@torch.no_grad()
def update_ema(ema, model, decay: float) -> None:
    ep = dict(ema.named_parameters())
    for name, p in model.named_parameters():
        if p.requires_grad:
            ep[name].mul_(decay).add_(p.detach(), alpha=1 - decay)


@torch.no_grad()
def validate(model, loader, device, max_batches: int = 20) -> dict:
    model.eval()
    psnr_rgb, psnr_d, l1_d = [], [], []
    for i, b in enumerate(loader):
        if i >= max_batches:
            break
        rgb = (b["rgb"].to(device) + 1) / 2
        depth = (b["depth"].to(device) + 1) / 2
        out = model(rgb)
        r = out[:, :3]
        mse = ((r - rgb) ** 2).mean(dim=(1, 2, 3))
        psnr_rgb += (10 * torch.log10(1.0 / mse.clamp_min(1e-10))).tolist()
        if out.shape[1] > 3:
            d = out[:, 3:4]
            mse_d = ((d - depth) ** 2).mean(dim=(1, 2, 3))
            psnr_d += (10 * torch.log10(1.0 / mse_d.clamp_min(1e-10))).tolist()
            l1_d += (d - depth).abs().mean(dim=(1, 2, 3)).tolist()
    model.train()
    out = {"val_psnr_rgb": sum(psnr_rgb) / max(len(psnr_rgb), 1)}
    if psnr_d:
        out["val_psnr_depth"] = sum(psnr_d) / len(psnr_d)
        out["val_l1_depth"] = sum(l1_d) / len(l1_d)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5", type=Path, default=Path("data/pineapple_960x544.h5"))
    ap.add_argument("--decoder", choices=("conv", "vit"), default="conv")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--encoder-input", type=int, default=448)
    ap.add_argument("--out-channels", type=int, default=4)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--final-lr", type=float, default=2e-5)
    ap.add_argument("--warmup-frac", type=float, default=1 / 16, help="RAE: 1 of 16 epochs")
    ap.add_argument("--ema-decay", type=float, default=0.9978)
    ap.add_argument("--noise-tau", type=float, default=0.8)
    ap.add_argument("--clip-grad", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=8)
    # loss schedule (fractions of total steps; defaults are RAE's 0, 6/16, 8/16)
    ap.add_argument("--lpips-frac", type=float, default=0.0)
    ap.add_argument("--disc-upd-frac", type=float, default=6 / 16)
    ap.add_argument("--disc-start-frac", type=float, default=8 / 16)
    ap.add_argument("--disc", choices=("patchgan", "dino", "none"), default="patchgan")
    ap.add_argument("--disc-weight", type=float, default=0.75)
    ap.add_argument("--perceptual-weight", type=float, default=1.0)
    ap.add_argument("--depth-weight", type=float, default=1.0)
    ap.add_argument("--depth-grad-weight", type=float, default=0.5)
    # vit decoder
    ap.add_argument("--rae-root", type=Path, default=Path("../RAE"))
    ap.add_argument("--pretrained", type=Path, default=None)
    ap.add_argument("--log-interval", type=int, default=50)
    ap.add_argument("--val-interval", type=int, default=1000)
    ap.add_argument("--ckpt-interval", type=int, default=2000)
    args = ap.parse_args()

    out_dir = args.out or Path(f"runs/stage1_{args.decoder}")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    train = PineappleH5(args.h5, "train", size=args.size, render_box_targets=False)
    val = PineappleH5(args.h5, "val", size=args.size, augment=False, render_box_targets=False)
    tl = DataLoader(train, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                    collate_fn=collate, drop_last=True, pin_memory=True, persistent_workers=True)
    vl = DataLoader(val, batch_size=args.batch, shuffle=False, num_workers=2,
                    collate_fn=collate, pin_memory=True)

    model = RGBDRae(
        decoder_kind=args.decoder,
        encoder_input_size=args.encoder_input,
        out_channels=args.out_channels,
        noise_tau=args.noise_tau,
        rae_root=args.rae_root,
        pretrained_path=args.pretrained,
    ).to(device)
    n_train = sum(p.numel() for p in model.decoder.parameters() if p.requires_grad)
    print(f"decoder: {args.decoder}, {n_train/1e6:.1f}M trainable params, "
          f"latent {model.latent_dim}x{model.grid}x{model.grid}")

    disc, disc_aug = (None, None)
    if args.disc != "none":
        disc, disc_aug = build_discriminator(args.disc, rae_root=args.rae_root)
        disc = disc.to(device)

    crit = Stage1Loss(
        total_steps=args.steps,
        discriminator=disc,
        lpips_frac=args.lpips_frac,
        disc_upd_frac=args.disc_upd_frac,
        disc_start_frac=args.disc_start_frac,
        perceptual_weight=args.perceptual_weight,
        disc_weight=args.disc_weight,
        depth_weight=args.depth_weight,
        depth_grad_weight=args.depth_grad_weight,
    ).to(device)
    print("loss schedule (RAE ratios, scaled to this dataset):")
    print(crit.schedule_table())

    ema = deepcopy(model.decoder).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=args.lr,
                            betas=(0.9, 0.95), weight_decay=0.0)
    d_opt = (torch.optim.AdamW(disc.parameters(), lr=args.lr, betas=(0.9, 0.95),
                               weight_decay=0.0) if disc is not None else None)
    warmup = int(args.warmup_frac * args.steps)

    (out_dir / "args.json").write_text(json.dumps(
        {k: str(v) for k, v in vars(args).items()}, indent=2))

    step, t0, hist = 0, time.time(), []
    model.train()
    while step < args.steps:
        for b in tl:
            if step >= args.steps:
                break
            lr = cosine_with_warmup(step, args.steps, warmup, args.lr, args.final_lr)
            for g in opt.param_groups:
                g["lr"] = lr
            if d_opt is not None:
                for g in d_opt.param_groups:
                    g["lr"] = lr

            rgb = (b["rgb"].to(device, non_blocking=True) + 1) / 2
            depth = (b["depth"].to(device, non_blocking=True) + 1) / 2

            opt.zero_grad(set_to_none=True)
            if disc is not None:
                disc.eval()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                out = model(rgb)
            out = out.float()
            loss, m = crit.generator(out, rgb, depth, step, model.last_layer, disc_aug)
            loss.backward()
            if args.clip_grad > 0:
                torch.nn.utils.clip_grad_norm_(model.decoder.parameters(), args.clip_grad)
            opt.step()
            update_ema(ema, model.decoder, args.ema_decay)

            if crit.phase(step).train_disc:
                disc.train()
                d_opt.zero_grad(set_to_none=True)
                with torch.no_grad(), torch.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=device == "cuda"
                ):
                    fake = model(rgb)[:, :3].float()
                d_loss, dm = crit.discriminator_step(fake, rgb, disc_aug)
                d_loss.backward()
                d_opt.step()
                m.update(dm)
                disc.eval()

            if step % args.log_interval == 0:
                sps = (step + 1) / (time.time() - t0)
                msg = " ".join(
                    f"{k} {v:.4f}" if torch.is_tensor(v) or isinstance(v, float) else f"{k} {v}"
                    for k, v in m.items())
                print(f"[{step:6d}/{args.steps}] lr {lr:.2e} {msg} | {sps:.2f} it/s",
                      flush=True)

            if step > 0 and step % args.val_interval == 0:
                v = validate(model, vl, device)
                hist.append({"step": step, **v})
                print(f"  VAL step {step}: " +
                      "  ".join(f"{k} {x:.4f}" for k, x in v.items()), flush=True)
                (out_dir / "history.json").write_text(json.dumps(hist, indent=2))

            if step > 0 and step % args.ckpt_interval == 0:
                torch.save({"step": step, "decoder": model.decoder.state_dict(),
                            "ema": ema.state_dict(), "args": vars(args)},
                           out_dir / f"ckpt_{step:07d}.pt")
            step += 1

    v = validate(model, vl, device)
    hist.append({"step": step, **v})
    torch.save({"step": step, "decoder": model.decoder.state_dict(),
                "ema": ema.state_dict(), "args": vars(args)}, out_dir / "final.pt")
    (out_dir / "history.json").write_text(json.dumps(hist, indent=2))
    print(f"\ndone. final: " + "  ".join(f"{k} {x:.4f}" for k, x in v.items()))
    print(f"checkpoints in {out_dir}")


if __name__ == "__main__":
    main()
