"""Discriminators for stage 1.

Both expose RAE's `DinoDisc` calling convention -- `disc(fake, real)` returning
`(logits_fake, logits_real)`, with `real=None` allowed on the generator pass --
so `Stage1Loss` does not care which one is in use.

`patchgan` is the default because it needs no extra download. `dino` is RAE's
own critic and requires `models/discs/dino_vit_small_patch8_224.pth`; use it
when reproducing RAE exactly matters more than setup cost.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm


class PatchGAN(nn.Module):
    """Spectral-normalised PatchGAN (Isola et al.), 70x70 receptive field."""

    def __init__(self, in_ch: int = 3, width: int = 64, n_layers: int = 3) -> None:
        super().__init__()
        layers = [spectral_norm(nn.Conv2d(in_ch, width, 4, 2, 1)),
                  nn.LeakyReLU(0.2, inplace=True)]
        mult = 1
        for i in range(1, n_layers + 1):
            prev, mult = mult, min(2**i, 8)
            stride = 2 if i < n_layers else 1
            layers += [
                spectral_norm(nn.Conv2d(width * prev, width * mult, 4, stride, 1)),
                nn.GroupNorm(8, width * mult),
                nn.LeakyReLU(0.2, inplace=True),
            ]
        layers.append(spectral_norm(nn.Conv2d(width * mult, 1, 4, 1, 1)))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, y: torch.Tensor | None = None):
        lx = self.net(x)
        return (lx, self.net(y)) if y is not None else (lx, None)


class NoAug:
    """Placeholder matching RAE's `disc_aug.aug` interface."""

    @staticmethod
    def aug(x: torch.Tensor) -> torch.Tensor:
        return x


def build_discriminator(kind: str, rae_root: str | Path | None = None, **kw):
    if kind == "patchgan":
        return PatchGAN(**{k: v for k, v in kw.items() if k in ("in_ch", "width", "n_layers")}), NoAug()
    if kind == "dino":
        import sys

        rae_root = Path(rae_root)
        for p in (str(rae_root / "src"), str(rae_root)):
            if p not in sys.path:
                sys.path.insert(0, p)
        from disc.dinodisc import DinoDisc  # noqa: E402

        ckpt = rae_root / "models/discs/dino_vit_small_patch8_224.pth"
        if not ckpt.exists():
            raise SystemExit(
                f"DinoDisc needs {ckpt}. Fetch it, or use --disc patchgan."
            )
        disc = DinoDisc(dino_ckpt_path=str(ckpt), ks=9, norm_type="bn",
                        using_spec_norm=True, recipe="S_8")
        return disc, NoAug()
    raise ValueError(f"unknown discriminator {kind!r}")
