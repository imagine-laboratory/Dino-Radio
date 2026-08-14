"""Score a set of stage-1 runs against the test split and emit a JSON patch
for reports/stage1_decoders.json.

Drives eval_stage1.py (export reconstructions) then eval_recon.py (score them
against exports/test_{rgb,depth}/all) for each run, and collects the parsed
numbers into one JSON: {"n": <test split size>, "runs": {<tag>: {"rgb": {...},
"depth": {...}}}}. Only the metric dicts are written -- params_m/trainable_m/
batch/init are architecture facts that make_report.py's existing entries
already carry and this script has no reason to recompute.

Usage
-----
    python scripts/eval_arms_for_report.py \
        --h5 data/pineapple_960x544.h5 --rae-root ../RAE \
        --arm conv-scratch=runs/stage1_conv \
        --arm conv-bottleneck=runs/stage1_conv_bottleneck \
        --arm vit-finetuned=runs/stage1_vit_fix_2 \
        --arm vit-jointdisc=runs/stage1_vit_jointdisc_2 \
        --out reports/stage1_decoders_patch.json
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

NUM_STAT = re.compile(r"([-\d.]+)\s*\+/-\s*([-\d.]+)")
KID_LINE = re.compile(r"KID\s+([-\d.]+)")
FID_LINE = re.compile(r"rFID\s+([-\d.]+)")


def run(cmd: list[str]) -> str:
    print("+", " ".join(str(c) for c in cmd), flush=True)
    p = subprocess.run(cmd, capture_output=True, text=True)
    print(p.stdout)
    if p.returncode != 0:
        print(p.stderr, file=sys.stderr)
        raise SystemExit(f"failed: {' '.join(str(c) for c in cmd)}")
    return p.stdout


def parse_eval_recon(stdout: str) -> dict:
    lines = {l.split()[0]: l for l in stdout.splitlines()
             if l.strip().split(" ")[0] in ("PSNR", "SSIM", "LPIPS", "KID", "rFID")}
    psnr_mean, psnr_sem = NUM_STAT.search(lines["PSNR"]).groups()
    ssim_mean, _ = NUM_STAT.search(lines["SSIM"]).groups()
    lpips_mean, _ = NUM_STAT.search(lines["LPIPS"]).groups()
    kid = KID_LINE.search(lines["KID"]).group(1)
    fid = FID_LINE.search(lines["rFID"]).group(1)
    return {
        "psnr": round(float(psnr_mean), 2),
        "psnr_sem": round(float(psnr_sem), 2),
        "ssim": round(float(ssim_mean), 3),
        "lpips_alex": round(float(lpips_mean), 3),
        "kid": round(float(kid), 4),
        "rfid": round(float(fid), 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5", type=Path, required=True)
    ap.add_argument("--rae-root", type=Path, default=Path("../RAE"))
    ap.add_argument("--arm", action="append", required=True,
                     help="tag=run_dir, repeatable")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    orig_rgb = ROOT / "exports/test_rgb/all"
    orig_depth = ROOT / "exports/test_depth/all"
    if not orig_rgb.exists():
        run([sys.executable, "scripts/export_for_rae.py", "--h5", str(args.h5),
             "--split", "test", "--mode", "rgb", "--out", "exports/test_rgb"])
    if not orig_depth.exists():
        run([sys.executable, "scripts/export_for_rae.py", "--h5", str(args.h5),
             "--split", "test", "--mode", "depth", "--out", "exports/test_depth"])

    patch = {"n": None, "runs": {}}
    for spec in args.arm:
        tag, run_dir = spec.split("=", 1)
        run([sys.executable, "scripts/eval_stage1.py", "--run", run_dir,
             "--tag", tag, "--h5", str(args.h5), "--split", "test",
             "--rae-root", str(args.rae_root)])

        rgb_out = run([sys.executable, "scripts/eval_recon.py",
                        "--orig", str(orig_rgb), "--recon", f"exports/recon_rgb/{tag}"])
        depth_out = run([sys.executable, "scripts/eval_recon.py",
                          "--orig", str(orig_depth), "--recon", f"exports/recon_depth/{tag}"])

        n = int(re.search(r"(\d+) pairs", rgb_out).group(1))
        patch["n"] = n
        patch["runs"][tag] = {
            "rgb": parse_eval_recon(rgb_out),
            "depth": parse_eval_recon(depth_out),
        }
        print(f"\n{tag}: {json.dumps(patch['runs'][tag], indent=2)}\n")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(patch, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
