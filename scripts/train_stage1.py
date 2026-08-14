"""Stage-1 training: frozen ViT encoder -> decoder -> RGB + depth.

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

The frozen encoder is a separate axis from the decoder, toggled with
`--encoder {dinov2,radio}` (see `src/models/rgbd_rae.py`). `dinov2` is the
default and everything above was tuned against it; `radio` swaps in NVIDIA
AM-RADIO (loaded from a local checkout via `--radio-root`) as the trunk the
decoder inverts instead, same decoder recipe unchanged.

Usage
-----
    python scripts/train_stage1.py --config configs/stage1_conv.yaml
    python scripts/train_stage1.py --config configs/stage1_vit.yaml

    # or the equivalent flags directly, config-free:
    python scripts/train_stage1.py --decoder conv --steps 20000 --batch 8
    python scripts/train_stage1.py --decoder vit  --steps 20000 --batch 4 \
        --rae-root ../RAE \
        --pretrained ../RAE/models/decoders/dinov2/wReg_base/ViTXL_n08_i512/model.pt

--config loads a YAML file as argument *defaults* -- any flag also given on
the command line still wins, so `--config configs/stage1_conv.yaml --steps 100`
works for a quick smoke test. Nested keys flatten with `_` (a `wandb:` block
with `project:` becomes `wandb_project`), matching the flag dests below.

Logs to Weights & Biases by default (project "FUNDATIONAL-RAE", entity
"imagine-laboratory-conare"; auth via the WANDB_API_KEY env var -- never
hardcode the key). Pass --no-wandb to disable. Every log_interval step logs
the scalar metrics plus an RGB and a depth grid (real on top, reconstruction
below) for a couple of random val samples -- this is a step-based run, not
epoch-based, so images ride the same clock as everything else rather than a
separate, much coarser val_interval. Full val-set PSNR/L1 still only runs
every val_interval step, since that's a real pass over the val loader.

Every fid_kid_interval steps (default 5) also re-scores FID/KID -- same
torchmetrics setup as scripts/eval_recon.py -- from scratch against just the
current train batch, as a cheap in-loop trend line. It is not a substitute
for eval_recon.py's proper test-set numbers: batch-sized N makes FID's bias
term dominate and KID noisy: watch the trend, not the absolute value.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.utils as vutils
import yaml
from torch.utils.data import DataLoader

try:
    import wandb
except ImportError:
    wandb = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.pineapple import PineappleH5, collate  # noqa: E402
from src.losses.stage1 import Stage1Loss  # noqa: E402
from src.models.disc import build_discriminator  # noqa: E402
from src.models.rgbd_rae import RGBDRae  # noqa: E402


def flatten_dict(d: dict, parent_key: str = "", sep: str = "_") -> dict:
    """Nested YAML config -> flat dict of argparse dest names, types preserved."""
    items: dict = {}
    for k, v in d.items():
        key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.update(flatten_dict(v, key, sep))
        else:
            items[key] = v
    return items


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


@torch.no_grad()
def reconstruct_grid(model, dataset, device, n_samples: int = 2) -> dict:
    """Sample `n_samples` val items and pair each with its reconstruction.

    Single-process script, no DistributedSampler to worry about, so this can
    just index the dataset directly. Depth is repeated to 3 channels so it can
    share a grid with RGB; both stay in the model's native [0, 1] range
    (matching `validate` above) rather than being renormalised per-image,
    since that would hide real quality differences between real and recon.
    """
    model.eval()
    idxs = np.random.choice(len(dataset), n_samples, replace=False)
    items = [dataset[int(i)] for i in idxs]
    rgb = torch.stack([it["rgb"] for it in items]).to(device)
    depth = torch.stack([it["depth"] for it in items]).to(device)
    rgb = (rgb + 1) / 2
    depth = (depth + 1) / 2

    out = model(rgb).clamp(0, 1)
    grids = {"rgb": vutils.make_grid(torch.cat([rgb, out[:, :3]], dim=0), nrow=n_samples)}
    if out.shape[1] > 3:
        real_d = depth.repeat(1, 3, 1, 1)
        recon_d = out[:, 3:4].repeat(1, 3, 1, 1)
        grids["depth"] = vutils.make_grid(torch.cat([real_d, recon_d], dim=0), nrow=n_samples)
    model.train()
    return grids


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=None,
                     help="YAML file of flag defaults; explicit CLI flags still override it")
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
    # frozen encoder
    ap.add_argument("--encoder", choices=("dinov2", "radio"), default="dinov2",
                     help="frozen backbone providing the latent the decoder inverts; "
                          "'radio' is NVIDIA AM-RADIO instead of DINOv2")
    ap.add_argument("--encoder-id", default="facebook/dinov2-with-registers-base",
                     help="HF model id, --encoder dinov2 only")
    ap.add_argument("--radio-root", type=Path, default=Path("../RADIO"),
                     help="local NVlabs/RADIO checkout, --encoder radio only "
                          "(imported as source, same convention as --rae-root)")
    ap.add_argument("--radio-version", default="radio_v2.5-b",
                     help="RADIO checkpoint name from radio.common.RESOURCE_MAP, "
                          "--encoder radio only")
    # loss schedule (fractions of total steps; defaults are RAE's 0, 6/16, 8/16)
    ap.add_argument("--lpips-frac", type=float, default=0.0)
    ap.add_argument("--disc-upd-frac", type=float, default=6 / 16)
    ap.add_argument("--disc-start-frac", type=float, default=8 / 16)
    ap.add_argument("--disc-ramp-frac", type=float, default=0.0,
                     help="fraction of total steps over which the G-adversarial "
                          "weight ramps 0->1 after disc-start-frac; 0.0 reproduces "
                          "RAE's original instant switch")
    ap.add_argument("--disc", choices=("patchgan", "dino", "none"), default="patchgan")
    ap.add_argument("--disc-depth", action="store_true", default=False,
                     help="joint RGB+depth critic (4-channel input) instead of RGB only; "
                          "makes cross-modal consistency an explicit training signal, "
                          "and puts the depth terms back into the adaptive GAN weight")
    ap.add_argument("--disc-weight", type=float, default=0.75)
    ap.add_argument("--perceptual-weight", type=float, default=1.0)
    ap.add_argument("--depth-weight", type=float, default=1.0)
    ap.add_argument("--depth-grad-weight", type=float, default=0.5)
    # vit decoder
    ap.add_argument("--rae-root", type=Path, default=Path("../RAE"))
    ap.add_argument("--pretrained", type=Path, default=None)
    ap.add_argument("--vit-unfreeze-last-n-blocks", type=int, default=None,
                     help="freeze all pretrained ViT decoder transformer blocks except "
                          "the last N (decoder_pred and decoder_norm always stay "
                          "trainable); default None fully fine-tunes every block")
    # conv decoder
    ap.add_argument("--mid-blocks", type=int, default=None,
                     help="ResBlocks at the bottleneck (full latent res, before any "
                          "upsampling); default None falls back to ConvDecoder's "
                          "blocks_per_stage (2)")
    ap.add_argument("--log-interval", type=int, default=50)
    ap.add_argument("--val-interval", type=int, default=1000)
    ap.add_argument("--ckpt-interval", type=int, default=2000)
    # weights & biases
    ap.add_argument("--wandb", dest="wandb_enabled", action="store_true", default=True)
    ap.add_argument("--no-wandb", dest="wandb_enabled", action="store_false",
                     help="disable W&B logging (e.g. offline runs)")
    ap.add_argument("--wandb-project", default="FUNDATIONAL-RAE")
    ap.add_argument("--wandb-entity", default="imagine-laboratory-conare")
    ap.add_argument("--wandb-run-name", default=None)
    ap.add_argument("--wandb-recon-samples", type=int, default=2,
                     help="RGB+depth reconstructions logged per validation")
    ap.add_argument("--fid-kid-interval", type=int, default=5,
                     help="steps between FID/KID snapshots against the current train batch")

    args = ap.parse_args()
    if args.config is not None:
        flat_cfg = flatten_dict(yaml.safe_load(args.config.read_text()) or {})
        valid = {a.dest for a in ap._actions}
        unknown = set(flat_cfg) - valid
        if unknown:
            raise ValueError(f"{args.config}: unknown config key(s) {sorted(unknown)}")
        ap.set_defaults(**flat_cfg)
        args = ap.parse_args()  # re-parse: CLI flags still override config values

    out_dir = args.out or Path(f"runs/stage1_{args.decoder}")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.wandb_enabled and wandb is None:
        raise RuntimeError("--wandb requires the wandb package (pip install wandb) "
                            "or pass --no-wandb")
    if args.wandb_enabled:
        # Picks up WANDB_API_KEY from the environment; never pass a key in code.
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_run_name or out_dir.name,
            config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            dir=str(out_dir),
        )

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
        encoder_kind=args.encoder,
        encoder_id=args.encoder_id,
        radio_root=args.radio_root,
        radio_version=args.radio_version,
        encoder_input_size=args.encoder_input,
        out_channels=args.out_channels,
        noise_tau=args.noise_tau,
        rae_root=args.rae_root,
        pretrained_path=args.pretrained,
        unfreeze_last_n_blocks=args.vit_unfreeze_last_n_blocks,
        mid_blocks=args.mid_blocks,
    ).to(device)
    n_train = sum(p.numel() for p in model.decoder.parameters() if p.requires_grad)
    print(f"encoder: {args.encoder}, decoder: {args.decoder}, "
          f"{n_train/1e6:.1f}M trainable params, "
          f"latent {model.latent_dim}x{model.grid}x{model.grid}")

    disc, disc_aug = (None, None)
    if args.disc != "none":
        if args.disc_depth:
            if args.disc != "patchgan":
                raise SystemExit(
                    f"--disc-depth needs a critic whose input width is "
                    f"configurable; {args.disc!r} has a fixed 3-channel stem"
                )
            if args.out_channels < 4:
                raise SystemExit("--disc-depth needs --out-channels >= 4")
        disc, disc_aug = build_discriminator(
            args.disc, rae_root=args.rae_root,
            in_ch=4 if args.disc_depth else 3)
        disc = disc.to(device)
        print(f"discriminator: {args.disc}, "
              f"{'RGB+depth (4ch, joint)' if args.disc_depth else 'RGB only (3ch)'}")

    crit = Stage1Loss(
        total_steps=args.steps,
        discriminator=disc,
        lpips_frac=args.lpips_frac,
        disc_upd_frac=args.disc_upd_frac,
        disc_start_frac=args.disc_start_frac,
        disc_ramp_frac=args.disc_ramp_frac,
        perceptual_weight=args.perceptual_weight,
        disc_weight=args.disc_weight,
        depth_weight=args.depth_weight,
        depth_grad_weight=args.depth_grad_weight,
        disc_depth=args.disc_depth,
    ).to(device)
    print("loss schedule (RAE ratios, scaled to this dataset):")
    print(crit.schedule_table())

    fid = kid = None
    if args.wandb_enabled:
        # Same FID/KID setup as scripts/eval_recon.py, but re-scored from scratch
        # (reset + update + compute) against just the current train batch every
        # fid_kid_interval steps -- a cheap in-loop snapshot, not a substitute for
        # eval_recon.py's proper test-set run.
        from torchmetrics.image import FrechetInceptionDistance, KernelInceptionDistance
        fid = FrechetInceptionDistance(feature=2048, normalize=False).to(device)
        kid_subset = min(100, max(2, args.batch // 4))
        kid = KernelInceptionDistance(
            feature=2048, subset_size=kid_subset, subsets=100, normalize=False
        ).to(device)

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
                    fake = model(rgb).float()
                d_loss, dm = crit.discriminator_step(fake, rgb, depth, disc_aug)
                d_loss.backward()
                d_opt.step()
                m.update(dm)
                disc.eval()

            if args.wandb_enabled and step % args.fid_kid_interval == 0:
                o8 = (rgb.clamp(0, 1) * 255).round().to(torch.uint8)
                r8 = (out[:, :3].detach().clamp(0, 1) * 255).round().to(torch.uint8)
                fid.reset()
                kid.reset()
                fid.update(o8, real=True)
                fid.update(r8, real=False)
                kid.update(o8, real=True)
                kid.update(r8, real=False)
                kid_mean, kid_std = kid.compute()
                wandb.log({"recon/fid": fid.compute().item(),
                           "recon/kid_mean": kid_mean.item(),
                           "recon/kid_std": kid_std.item()}, step=step)

            if step % args.log_interval == 0:
                sps = (step + 1) / (time.time() - t0)
                msg = " ".join(
                    f"{k} {v:.4f}" if torch.is_tensor(v) or isinstance(v, float) else f"{k} {v}"
                    for k, v in m.items())
                print(f"[{step:6d}/{args.steps}] lr {lr:.2e} {msg} | {sps:.2f} it/s",
                      flush=True)
                if args.wandb_enabled:
                    log = {k: v.item() if torch.is_tensor(v) else v
                           for k, v in m.items() if isinstance(v, (float, int)) or torch.is_tensor(v)}
                    # Same cadence as the scalar metrics above -- this is a step-based
                    # run, not epoch-based, so there is no natural "end of epoch" to
                    # hang image logging off; log_interval is the one clock everything
                    # already ticks to. reconstruct_grid is cheap (2 samples, no_grad).
                    grids = reconstruct_grid(model, val, device, args.wandb_recon_samples)
                    caption = f"step {step} (top: real, bottom: recon)"
                    images = {f"recon/{k}": wandb.Image(g, caption=caption)
                              for k, g in grids.items()}
                    wandb.log({"train/lr": lr, "train/it_per_s": sps,
                               **{f"train/{k}": x for k, x in log.items()}, **images}, step=step)

            if step > 0 and step % args.val_interval == 0:
                v = validate(model, vl, device)
                hist.append({"step": step, **v})
                print(f"  VAL step {step}: " +
                      "  ".join(f"{k} {x:.4f}" for k, x in v.items()), flush=True)
                (out_dir / "history.json").write_text(json.dumps(hist, indent=2))
                if args.wandb_enabled:
                    wandb.log({f"val/{k}": x for k, x in v.items()}, step=step)

            if step > 0 and step % args.ckpt_interval == 0:
                # One rolling file, not one per interval -- ckpt_interval controls
                # how often it's refreshed, not how many checkpoints pile up on disk.
                torch.save({"step": step, "decoder": model.decoder.state_dict(),
                            "ema": ema.state_dict(), "args": vars(args)},
                           out_dir / "last.pt")
            step += 1

    v = validate(model, vl, device)
    hist.append({"step": step, **v})
    torch.save({"step": step, "decoder": model.decoder.state_dict(),
                "ema": ema.state_dict(), "args": vars(args)}, out_dir / "final.pt")
    (out_dir / "history.json").write_text(json.dumps(hist, indent=2))
    print(f"\ndone. final: " + "  ".join(f"{k} {x:.4f}" for k, x in v.items()))
    print(f"checkpoints in {out_dir}")
    if args.wandb_enabled:
        grids = reconstruct_grid(model, val, device, args.wandb_recon_samples)
        caption = f"step {step} (top: real, bottom: recon)"
        images = {f"recon/{k}": wandb.Image(g, caption=caption) for k, g in grids.items()}
        wandb.log({**{f"val/{k}": x for k, x in v.items()}, **images}, step=step)
        wandb.finish()


if __name__ == "__main__":
    main()
