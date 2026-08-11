"""Decoders that turn a frozen DINOv2 token grid into RGB + depth (+ box maps).

Two interchangeable heads, both exposing the same contract so the training loop
does not care which is in use:

    forward(z) : (B, C_lat, G, G) -> (B, out_channels, S, S) in [0, 1]
    last_layer : the final weight tensor, needed by RAE's adaptive GAN weight

`ConvDecoder`   trained from scratch. A ViT decoder reconstructs each patch
                semi-independently, which leaves a signature at the token
                stride; a convolutional upsampler does not have that failure
                mode and is small enough to train on ~4k images.
`ViTDecoder`    RAE's pretrained `GeneralDecoder`, widened from 3 to
                `out_channels`. See `_remap_pred_weight` for why the widening
                is a strided scatter rather than a concatenation.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# from-scratch convolutional decoder
# --------------------------------------------------------------------------- #


class ResBlock(nn.Module):
    def __init__(self, ch: int, groups: int = 32) -> None:
        super().__init__()
        g = math.gcd(groups, ch)
        self.norm1 = nn.GroupNorm(g, ch)
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(g, ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)
        nn.init.zeros_(self.conv2.weight)  # start as identity
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return x + h


class Upsample(nn.Module):
    """2x via pixel shuffle -- no transposed-conv checkerboard."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch * 4, 3, padding=1)
        self.shuffle = nn.PixelShuffle(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.shuffle(self.conv(x))


class ConvDecoder(nn.Module):
    """(B, latent_dim, G, G) -> (B, out_channels, G * 2**n_stages, ...)."""

    def __init__(
        self,
        latent_dim: int = 768,
        out_channels: int = 4,
        widths: tuple[int, ...] = (512, 256, 128, 64),
        blocks_per_stage: int = 2,
        mid_blocks: int | None = None,
    ) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.upsample_factor = 2 ** len(widths)

        # mid_blocks defaults to blocks_per_stage (old behaviour). Broken out
        # separately because the bottleneck (full latent resolution, 32x32) is
        # the cheapest place to add capacity -- adding blocks_per_stage depth
        # to every upsampled stage instead costs far more compute for the same
        # parameter count.
        mid_blocks = blocks_per_stage if mid_blocks is None else mid_blocks
        self.stem = nn.Conv2d(latent_dim, widths[0], 3, padding=1)
        self.mid = nn.Sequential(*[ResBlock(widths[0]) for _ in range(mid_blocks)])

        stages = []
        for i, w in enumerate(widths):
            nxt = widths[i + 1] if i + 1 < len(widths) else widths[-1]
            stages.append(nn.Sequential(
                Upsample(w, nxt),
                *[ResBlock(nxt) for _ in range(blocks_per_stage)],
            ))
        self.stages = nn.ModuleList(stages)

        g = math.gcd(32, widths[-1])
        self.out_norm = nn.GroupNorm(g, widths[-1])
        self.out_conv = nn.Conv2d(widths[-1], out_channels, 3, padding=1)

    @property
    def last_layer(self) -> nn.Parameter:
        return self.out_conv.weight

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.mid(self.stem(z))
        for stage in self.stages:
            h = stage(h)
        return torch.sigmoid(self.out_conv(F.silu(self.out_norm(h))))


# --------------------------------------------------------------------------- #
# RAE's pretrained ViT decoder, widened
# --------------------------------------------------------------------------- #


def _remap_pred_weight(
    w: torch.Tensor, b: torch.Tensor, patch: int, old_c: int, new_c: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scatter a (patch^2 * old_c, D) head into a (patch^2 * new_c, D) one.

    `unpatchify` reads the head's output as (patch, patch, C), so channel c of
    pixel (i, j) lives at row ((i * patch) + j) * C + c. Widening C therefore
    *restrides* every existing row rather than appending to the end -- a plain
    `cat` would silently scramble the pretrained RGB head across pixels.
    """
    out = w.new_zeros(patch * patch * new_c, w.shape[1])
    out_b = b.new_zeros(patch * patch * new_c)
    for p in range(patch * patch):
        for c in range(old_c):
            out[p * new_c + c] = w[p * old_c + c]
            out_b[p * new_c + c] = b[p * old_c + c]
    return out, out_b


class ViTDecoder(nn.Module):
    """RAE `GeneralDecoder`, optionally loaded pretrained and widened to N channels."""

    def __init__(
        self,
        rae_root: str | Path,
        decoder_config_path: str = "configs/decoder/ViTXL",
        latent_dim: int = 768,
        num_patches: int = 1024,
        decoder_patch_size: int = 16,
        out_channels: int = 4,
        pretrained_path: str | Path | None = None,
        unfreeze_last_n_blocks: int | None = None,
    ) -> None:
        super().__init__()
        import sys

        rae_root = Path(rae_root)
        for p in (str(rae_root / "src"), str(rae_root)):
            if p not in sys.path:
                sys.path.insert(0, p)
        from stage1.decoders.decoder import GeneralDecoder  # noqa: E402
        from transformers.models.vit_mae.configuration_vit_mae import (  # noqa: E402
            ViTMAEConfig,
        )

        # RAE's decoder configs ship `"patch_size": "SHOULD BE RELOADED"` and
        # overwrite it after construction. transformers >= 5 type-checks config
        # fields *during* construction and rejects the placeholder, so it has to
        # be substituted in the raw dict first.
        raw = json.loads((rae_root / decoder_config_path / "config.json").read_text())
        raw.pop("architectures", None)
        raw.pop("_name_or_path", None)
        raw.update(
            patch_size=decoder_patch_size,
            hidden_size=latent_dim,
            image_size=int(decoder_patch_size * math.sqrt(num_patches)),
            num_channels=3,  # build in RGB shape so pretrained weights load
        )
        cfg = ViTMAEConfig(**raw)
        self.decoder = GeneralDecoder(cfg, num_patches=num_patches)
        self.num_patches = num_patches
        self.out_channels = out_channels

        if pretrained_path is not None:
            sd = torch.load(pretrained_path, map_location="cpu")
            sd = sd.get("model", sd)
            # Position embeddings are fixed 2D sin-cos regenerated for this grid
            # in initialize_weights(); a checkpoint built at a different token
            # count carries the wrong shape and must not be loaded.
            sd = {k: v for k, v in sd.items() if "pos_embed" not in k}
            missing, unexpected = self.decoder.load_state_dict(sd, strict=False)
            print(f"[ViTDecoder] loaded pretrained: {len(sd)} tensors, "
                  f"{len(missing)} missing, {len(unexpected)} unexpected")

        if out_channels != 3:
            old = self.decoder.decoder_pred
            new = nn.Linear(old.in_features, decoder_patch_size**2 * out_channels)
            with torch.no_grad():
                w, b = _remap_pred_weight(
                    old.weight.data, old.bias.data, decoder_patch_size, 3, out_channels
                )
                new.weight.copy_(w)
                new.bias.copy_(b)
            self.decoder.decoder_pred = new
            self.decoder.config.num_channels = out_channels

        self.register_buffer("enc_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("enc_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        if unfreeze_last_n_blocks is not None:
            self._freeze_early_blocks(unfreeze_last_n_blocks)

    def _freeze_early_blocks(self, n: int) -> None:
        """Freeze everything but the last `n` transformer blocks.

        `decoder_pred` is not touched here -- it's already a fresh head after
        the 3->out_channels widening above and stays trainable regardless of
        `n`, since it has no pretrained prior to protect and needs full
        capacity to learn the new channel. `decoder_norm` is left trainable
        too (cheap, and feeds directly into that head). Everything upstream of
        the kept blocks (patch->decoder-hidden projection, the early/mid
        transformer blocks) is frozen to preserve the pretrained RGB prior.
        """
        layers = self.decoder.decoder_layers
        if not 0 <= n <= len(layers):
            raise ValueError(f"unfreeze_last_n_blocks={n} out of range for {len(layers)} layers")
        self.decoder.decoder_embed.requires_grad_(False)
        for layer in layers[: len(layers) - n]:
            layer.requires_grad_(False)

    @property
    def last_layer(self) -> nn.Parameter:
        return self.decoder.decoder_pred.weight

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        b, c, h, w = z.shape
        tokens = z.reshape(b, c, h * w).transpose(1, 2)
        if tokens.shape[1] != self.num_patches:
            raise RuntimeError(
                f"latent has {tokens.shape[1]} tokens but the decoder was built for "
                f"{self.num_patches}. GeneralDecoder.interpolate_latent would silently "
                "resize it and emit the wrong resolution."
            )
        logits = self.decoder(tokens, drop_cls_token=False).logits
        raw = self.decoder.unpatchify(logits)
        # RAE's head emits ImageNet-normalised values and `RAE.decode` inverts
        # that with the encoder's mean/std -- it never squashes. Putting a
        # sigmoid here instead costs ~2 dB on the pretrained weights, because
        # the head was never trained to produce [0, 1]. Channels beyond RGB are
        # new heads with no such history, so those do get a sigmoid.
        rgb = raw[:, :3] * self.enc_std + self.enc_mean
        if raw.shape[1] == 3:
            return rgb
        return torch.cat([rgb, torch.sigmoid(raw[:, 3:])], dim=1)


def build_decoder(kind: str, **kw) -> nn.Module:
    if kind == "conv":
        return ConvDecoder(**{k: v for k, v in kw.items()
                              if k in ("latent_dim", "out_channels", "widths",
                                       "blocks_per_stage", "mid_blocks")})
    if kind == "vit":
        return ViTDecoder(**{k: v for k, v in kw.items()
                             if k in ("rae_root", "decoder_config_path", "latent_dim",
                                      "num_patches", "decoder_patch_size",
                                      "out_channels", "pretrained_path",
                                      "unfreeze_last_n_blocks")})
    raise ValueError(f"unknown decoder kind {kind!r}")
