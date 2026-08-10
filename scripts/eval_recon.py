"""Reconstruction metrics between an original folder and a RAE recon folder.

Pairing
-------
`stage1_sample_ddp.py` writes `{dataset_index:06d}.png`, and the index is
`ImageFolder`'s position in *alphabetically sorted* filename order. So the i-th
original by sorted name pairs with `{i:06d}.png`. The script asserts the counts
match rather than silently comparing misaligned pairs.

Metrics
-------
PSNR / SSIM / LPIPS are per-image, so they are unbiased at any N and are
reported with a standard error. **These are the primary numbers on a 491-image
test set.**

FID and KID are distributional. KID is unbiased at small N; FID's bias term
dominates at a few hundred images and would be large even for a perfect
reconstruction, so the printed rFID is only meaningful *relative* to another run
measured the same way at the same N -- never against RAE's published rFID-50k.
The script prints that warning next to the number so it cannot be quoted loose.

Usage
-----
    python scripts/eval_recon.py --orig exports/test_rgb/all --recon <recon_dir>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def load_folder(path: Path, names: list[str] | None = None) -> torch.Tensor:
    files = ([path / n for n in names] if names
             else sorted(path.glob("*.png"), key=lambda p: p.name))
    if not files:
        raise SystemExit(f"no PNGs in {path}")
    arrs = [np.asarray(Image.open(f).convert("RGB"), dtype=np.uint8) for f in files]
    return torch.from_numpy(np.stack(arrs)).permute(0, 3, 1, 2)  # (N, 3, H, W) uint8


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--orig", type=Path, required=True, help="folder of original PNGs")
    ap.add_argument("--recon", type=Path, required=True, help="RAE sample folder")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lpips-net", default="alex", choices=("alex", "vgg", "squeeze"))
    ap.add_argument("--kid-subset", type=int, default=0, help="0 = auto (N//4, max 100)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    from torchmetrics.image import (
        FrechetInceptionDistance,
        KernelInceptionDistance,
        LearnedPerceptualImagePatchSimilarity,
        PeakSignalNoiseRatio,
        StructuralSimilarityIndexMeasure,
    )

    orig = load_folder(args.orig)
    recon = load_folder(args.recon)
    if len(orig) != len(recon):
        raise SystemExit(
            f"count mismatch: {len(orig)} originals vs {len(recon)} reconstructions. "
            "Pairing is positional, so this would compare the wrong images."
        )
    n = len(orig)
    print(f"{n} pairs at {tuple(orig.shape[2:])}\n")

    dev = args.device
    psnr = PeakSignalNoiseRatio(data_range=1.0, reduction="none", dim=(1, 2, 3)).to(dev)
    ssim = StructuralSimilarityIndexMeasure(data_range=1.0, reduction="none").to(dev)
    lpips = LearnedPerceptualImagePatchSimilarity(
        net_type=args.lpips_net, normalize=True
    ).to(dev)
    fid = FrechetInceptionDistance(feature=2048, normalize=False).to(dev)
    subset = args.kid_subset or min(100, max(2, n // 4))
    kid = KernelInceptionDistance(
        feature=2048, subset_size=subset, subsets=100, normalize=False
    ).to(dev)

    per_psnr, per_ssim, per_lpips = [], [], []
    for i in range(0, n, args.batch):
        o8 = orig[i:i + args.batch].to(dev)
        r8 = recon[i:i + args.batch].to(dev)
        o = o8.float() / 255.0
        r = r8.float() / 255.0

        per_psnr.append(psnr(r, o).flatten().cpu())
        per_ssim.append(ssim(r, o).flatten().cpu())
        # LPIPS with normalize=True takes [0,1] and rescales internally
        per_lpips.append(
            torch.stack([lpips(r[j:j + 1], o[j:j + 1]).cpu() for j in range(len(r))])
        )
        fid.update(o8, real=True)
        fid.update(r8, real=False)
        kid.update(o8, real=True)
        kid.update(r8, real=False)

    def stat(v: torch.Tensor) -> str:
        v = v.flatten().float()
        return f"{v.mean():8.4f}  +/- {v.std() / np.sqrt(len(v)):.4f}  (sd {v.std():.4f})"

    print("per-image (unbiased at any N; these are the primary numbers)")
    print(f"  PSNR   {stat(torch.cat(per_psnr))}  dB")
    print(f"  SSIM   {stat(torch.cat(per_ssim))}")
    print(f"  LPIPS  {stat(torch.cat(per_lpips))}   ({args.lpips_net})")

    kid_mean, kid_std = kid.compute()
    print("\ndistributional")
    print(f"  KID    {kid_mean.item():8.5f}  +/- {kid_std.item():.5f}   "
          f"(subset {subset}, 100 subsets; unbiased at small N)")
    print(f"  rFID   {fid.compute().item():8.4f}   "
          f"<-- BIASED at N={n}. Compare only against another run at the same N "
          f"and protocol; NOT against RAE's published rFID-50k.")


if __name__ == "__main__":
    main()
