"""Run a trained stage-1 checkpoint over a split and export its reconstructions.

Both stage-1 arms take **RGB only** as input and emit RGB + depth, so this
writes two folders per run:

    exports/recon_rgb/<tag>/{i:06d}.png     channels 0:3
    exports/recon_depth/<tag>/{i:06d}.png   channel 3, replicated to 3ch

`i` is the rank of the frame's image_id in *alphabetical* order, which is the
index `torchvision.datasets.ImageFolder` assigns and therefore the index RAE's
`stage1_sample_ddp.py` writes. Keeping that convention means `eval_recon.py`
pairs these against `exports/test_{rgb,depth}/all` with no changes, and the
numbers land on exactly the same protocol as the pretrained-RAE baseline in
`reports/baseline_pretrained_rae.json` -- same split, same uint8 PNG round
trip, same metric code.

Note what the depth column means for these runs. The baseline's depth row is
*autoencoding*: depth went in, depth came out. Here depth is **predicted from
the colour image alone** -- the encoder never sees it. The two are on the same
scale but are not the same task.

Usage
-----
    python scripts/eval_stage1.py --run runs/stage1_vit  --tag vit-ft
    python scripts/eval_stage1.py --run runs/stage1_conv --tag conv-scratch
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.pineapple import PineappleH5  # noqa: E402
from src.models.rgbd_rae import RGBDRae  # noqa: E402


def build_from_run(run: Path, rae_root: Path, radio_root: Path, device: str) -> tuple[RGBDRae, dict]:
    """Rebuild the model described by `run/args.json`, weights left uninitialised.

    `pretrained_path` is deliberately not passed: the checkpoint we are about to
    load supersedes it, and for the vit arm it would otherwise pull 1.7 GB off
    disk only to overwrite every tensor.
    """
    a = json.loads((run / "args.json").read_text())

    def opt(key):
        """args.json stringifies everything, including None."""
        v = a.get(key, "None")
        return None if v in (None, "None") else int(v)

    model = RGBDRae(
        decoder_kind=a["decoder"],
        # older runs predate --encoder and only ever used dinov2
        encoder_kind=a.get("encoder", "dinov2"),
        encoder_id=a.get("encoder_id", "facebook/dinov2-with-registers-base"),
        radio_root=radio_root,
        radio_version=a.get("radio_version", "radio_v2.5-b"),
        encoder_input_size=int(a["encoder_input"]),
        out_channels=int(a["out_channels"]),
        noise_tau=float(a["noise_tau"]),
        rae_root=rae_root,
        pretrained_path=None,
        # Architecture knob; `vit_unfreeze_last_n_blocks` is training-only and
        # leaves no trace in the shapes, so it is deliberately not passed here.
        mid_blocks=opt("mid_blocks"),
    ).to(device)
    return model.eval(), a


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True, help="runs/stage1_{conv,vit}")
    ap.add_argument("--tag", required=True, help="output subfolder name")
    ap.add_argument("--h5", type=Path, default=Path("data/pineapple_960x544.h5"))
    ap.add_argument("--split", default="test", choices=("train", "val", "test"))
    ap.add_argument("--ckpt", default="final.pt")
    ap.add_argument("--weights", default="ema", choices=("ema", "decoder"),
                    help="EMA is the reported model, matching RAE's own protocol")
    ap.add_argument("--rae-root", type=Path, default=Path("../RAE"))
    ap.add_argument("--radio-root", type=Path, default=Path("../RADIO"))
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    model, cfg = build_from_run(args.run, args.rae_root, args.radio_root, args.device)
    ck = torch.load(args.run / args.ckpt, map_location="cpu", weights_only=False)
    missing, unexpected = model.decoder.load_state_dict(ck[args.weights], strict=False)
    if missing or unexpected:
        raise SystemExit(f"state_dict mismatch: {len(missing)} missing, "
                         f"{len(unexpected)} unexpected -- refusing to score a "
                         "partially loaded decoder")
    print(f"{args.run.name}: encoder={cfg.get('encoder', 'dinov2')} "
          f"decoder={cfg['decoder']} weights={args.weights} step={ck['step']}")

    ds = PineappleH5(args.h5, args.split, size=int(cfg["size"]), augment=False,
                     render_box_targets=False)
    ids = [s.decode() if isinstance(s, bytes) else s for s in ds.h5["image_id"][:]]
    # ImageFolder's index == rank in alphabetical filename order
    order = {name: k for k, name in enumerate(sorted(ids[int(ds.indices[i])]
                                                     for i in range(len(ds))))}

    rgb_dir = Path("exports/recon_rgb") / args.tag
    d_dir = Path("exports/recon_depth") / args.tag
    for p in (rgb_dir, d_dir):
        p.mkdir(parents=True, exist_ok=True)

    n = len(ds)
    with torch.no_grad():
        for start in range(0, n, args.batch):
            items = [ds[i] for i in range(start, min(start + args.batch, n))]
            x = torch.stack([it["rgb"] for it in items]).to(args.device)
            x = (x + 1) / 2
            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=args.device == "cuda"):
                out = model(x)
            out = out.float().clamp(0, 1)  # the vit head is unbounded on RGB
            u8 = (out * 255).round().to(torch.uint8).cpu().numpy()
            for it, a in zip(items, u8):
                k = order[ids[int(it["index"])]]
                Image.fromarray(a[:3].transpose(1, 2, 0)).save(rgb_dir / f"{k:06d}.png")
                Image.fromarray(np.repeat(a[3:4].transpose(1, 2, 0), 3, 2)).save(
                    d_dir / f"{k:06d}.png")
            print(f"  {min(start + args.batch, n)}/{n}", flush=True)

    print(f"\nwrote {n} pairs to\n  {rgb_dir}\n  {d_dir}")
    print("score them with:")
    print(f"  python scripts/eval_recon.py --orig exports/test_rgb/all   --recon {rgb_dir}")
    print(f"  python scripts/eval_recon.py --orig exports/test_depth/all --recon {d_dir}")


if __name__ == "__main__":
    main()
