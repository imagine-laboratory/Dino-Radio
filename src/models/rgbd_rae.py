"""Frozen ViT encoder (DINOv2 or AM-RADIO) + a decoder that emits RGB and depth.

Arm 0 of DESIGN.md §4: the encoder never sees depth. Depth is produced from the
RGB latent alone, so the flow model in stage 2 inherits an unchanged latent and
gets depth for free -- if the latent carries it. A ridge probe on frozen
features already reaches R2 0.70 for depth, so it does.

`encoder_kind="dinov2"` copies RAE's `RAE.encode` exactly: bicubic resize to
`encoder_input_size`, ImageNet normalisation, `noise_tau` latent noising while
training (RAE's published decoder is the tau=0.8 one), no normalisation stats
(they cancel between encode and decode and only matter for stage 2).

`encoder_kind="radio"` swaps in NVIDIA's AM-RADIO (a distillation of DINOv2,
CLIP, SAM and others into one backbone) as the frozen trunk instead, loaded
from a local RADIO checkout the same way `ViTDecoder` loads RAE's decoder
source -- via `radio_root` on `sys.path`, not a pip package. RADIO's own
`RADIOModel.forward` does its input normalisation internally (OpenAI CLIP
stats, not ImageNet) and already strips summary/register tokens from the
spatial features it returns, so no manual token slicing or mean/std buffers
are needed on that path -- only the bicubic resize and the `noise_tau`
latent noise are shared with the dinov2 path below.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .decoders import build_decoder

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class RGBDRae(nn.Module):
    """RGB in, (RGB, depth[, box maps]) out, through a frozen ViT latent."""

    def __init__(
        self,
        decoder_kind: str = "conv",
        encoder_kind: str = "dinov2",
        encoder_id: str = "facebook/dinov2-with-registers-base",
        radio_root: str | Path = "../RADIO",
        radio_version: str = "radio_v2.5-b",
        encoder_input_size: int = 448,
        out_channels: int = 4,
        noise_tau: float = 0.8,
        normalize_tokens: bool = True,
        **decoder_kw,
    ) -> None:
        super().__init__()
        self.encoder_kind = encoder_kind
        if encoder_kind == "dinov2":
            from transformers import AutoModel

            self.encoder = AutoModel.from_pretrained(encoder_id).eval()
            self.encoder.requires_grad_(False)
            if normalize_tokens:
                # RAE's `Dinov2withNorm(normalize=True)` drops the learned affine from
                # DINOv2's final LayerNorm, so its latents are pure per-token
                # standardisation. Every released RAE decoder was trained on those.
                # Feeding plain `last_hidden_state` (affine included) instead costs
                # ~2.5 dB with the pretrained weights.
                self.encoder.layernorm.elementwise_affine = False
                self.encoder.layernorm.weight = None
                self.encoder.layernorm.bias = None
            self.patch_size = self.encoder.config.patch_size
            self.latent_dim = self.encoder.config.hidden_size
            self.n_register = getattr(self.encoder.config, "num_register_tokens", 0)
        elif encoder_kind == "radio":
            import sys

            radio_root = Path(radio_root)
            if str(radio_root) not in sys.path:
                sys.path.insert(0, str(radio_root))
            # RADIO's torch-hub entrypoint, imported as local source -- same trick
            # as `ViTDecoder` and RAE -- so loading needs only the checkpoint
            # download, not a git/network round-trip to the NVlabs/RADIO repo.
            from hubconf import radio_model

            # `.float()`: released checkpoints may carry half-precision weights;
            # the training loop already autocasts to bf16 itself and expects fp32
            # parameters underneath, same as the dinov2 path above.
            self.encoder = radio_model(version=radio_version).eval().float()
            self.encoder.requires_grad_(False)
            self.patch_size = self.encoder.patch_size
            self.latent_dim = self.encoder.embed_dim
            self.n_register = 0
        else:
            raise ValueError(f"unknown encoder_kind {encoder_kind!r}")

        if encoder_input_size % self.patch_size:
            raise ValueError(
                f"encoder_input_size {encoder_input_size} is not divisible by "
                f"patch size {self.patch_size}"
            )
        self.encoder_input_size = encoder_input_size
        self.grid = encoder_input_size // self.patch_size
        self.noise_tau = noise_tau
        self.out_channels = out_channels

        self.decoder = build_decoder(
            decoder_kind,
            latent_dim=self.latent_dim,
            out_channels=out_channels,
            num_patches=self.grid**2,
            **decoder_kw,
        )

        self.register_buffer("enc_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("enc_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    @property
    def last_layer(self) -> nn.Parameter:
        return self.decoder.last_layer

    def trainable_parameters(self):
        return (p for p in self.decoder.parameters() if p.requires_grad)

    @torch.no_grad()
    def encode(self, rgb: torch.Tensor) -> torch.Tensor:
        """(B, 3, H, W) in [0, 1] -> (B, C, grid, grid)."""
        x = rgb
        if x.shape[-1] != self.encoder_input_size or x.shape[-2] != self.encoder_input_size:
            x = F.interpolate(
                x, size=(self.encoder_input_size,) * 2, mode="bicubic", align_corners=False
            )
        if self.encoder_kind == "dinov2":
            x = (x - self.enc_mean) / self.enc_std
            tokens = self.encoder(pixel_values=x).last_hidden_state[:, 1 + self.n_register:]
        else:  # radio -- normalises internally, no register-token slicing needed
            tokens = self.encoder(x, feature_fmt="NLC").features
        b, n, c = tokens.shape
        if n != self.grid**2:
            raise RuntimeError(f"expected {self.grid**2} patch tokens, got {n}")
        z = tokens.transpose(1, 2).reshape(b, c, self.grid, self.grid)
        if self.training and self.noise_tau > 0:
            sigma = self.noise_tau * torch.rand(
                (b,) + (1,) * (z.dim() - 1), device=z.device, dtype=z.dtype
            )
            z = z + sigma * torch.randn_like(z)
        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        """-> (B, out_channels, S, S) in [0, 1]; channels 0:3 RGB, 3 depth."""
        return self.decode(self.encode(rgb))

    @staticmethod
    def split(out: torch.Tensor) -> dict[str, torch.Tensor]:
        parts = {"rgb": out[:, :3]}
        if out.shape[1] > 3:
            parts["depth"] = out[:, 3:4]
        if out.shape[1] > 4:
            parts["heat"] = out[:, 4:5]
            parts["size_map"] = out[:, 5:7]
        return parts
