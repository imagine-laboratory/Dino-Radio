"""RAE's stage-1 objective, with depth added.

The schedule is the point. RAE does not train the decoder against its full
objective from step zero -- it phases the terms in, because an adversarial
gradient applied to an untrained decoder collapses it, and a discriminator that
starts from noise gives a useless signal:

    phase 1   L1 + LPIPS                 from the start
    phase 2   + discriminator *updates*  the critic learns, the decoder does
                                         not yet see it (RAE: epoch 6 of 16)
    phase 3   + adversarial gradient     the decoder finally optimises against
                                         the critic (RAE: epoch 8 of 16)

RAE expresses the boundaries in epochs over ImageNet-1k, where 16 epochs is
~40k steps. Sixteen epochs over 3926 pineapple frames is ~2k steps, a different
thing entirely, so the boundaries here are **fractions of total training** with
defaults equal to RAE's ratios (0.0, 6/16 = 0.375, 8/16 = 0.5). Same schedule,
correct scaling. Pass absolute steps to override.

RAE's phase 3 switches on at full `disc_weight` the instant `disc_start` is
crossed. On a low-diversity dataset (pineapple aerial frames are close to a
single texture) the adaptive weight has little to normalise against, so that
switch lands closer to a step function than a soft transition and visibly
knocks recon metrics (see stage1_vit_fix.yaml's logged val dip at the step-10k
switch). `disc_ramp_frac` linearly ramps the G-adversarial contribution from
~0 to full weight over the given fraction of total steps after `disc_start`,
the same fix used in Hybrid_Latent_Space_AE/losses/gan.py's `ramp_epochs`.
Default 0.0 reproduces RAE's original instant switch.

Depth is trained from step 0 with L1 plus a gradient term, and is deliberately
kept out of LPIPS and the GAN: both judge photographic realism, which is not a
meaningful notion for a depth map, and the perceptual nets expect RGB
statistics.

Keeping depth out of the GAN means out of the *adaptive weight* too, not just
out of the loss term -- see the note in `generator`. Getting that wrong is
silent: it leaves the objective looking correct while roughly doubling the
adversarial gradient that reaches the shared trunk.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


def calculate_adaptive_weight(
    recon_loss: torch.Tensor,
    gan_loss: torch.Tensor,
    layer: nn.Parameter,
    max_d_weight: float = 1e4,
) -> torch.Tensor:
    """RAE/VQGAN adaptive weight: balance the two gradients at the output layer."""
    recon_grads = torch.autograd.grad(recon_loss, layer, retain_graph=True)[0]
    gan_grads = torch.autograd.grad(gan_loss, layer, retain_graph=True)[0]
    w = torch.norm(recon_grads) / (torch.norm(gan_grads) + 1e-6)
    return torch.clamp(w, 0.0, max_d_weight).detach()


def hinge_d_loss(logits_real: torch.Tensor, logits_fake: torch.Tensor) -> torch.Tensor:
    return 0.5 * (F.relu(1.0 - logits_real).mean() + F.relu(1.0 + logits_fake).mean())


def vanilla_d_loss(logits_real: torch.Tensor, logits_fake: torch.Tensor) -> torch.Tensor:
    return 0.5 * (F.softplus(-logits_real).mean() + F.softplus(logits_fake).mean())


def vanilla_g_loss(logits_fake: torch.Tensor) -> torch.Tensor:
    return -logits_fake.mean()


def gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """First-difference matching -- keeps depth edges from smearing under L1."""
    dx_p, dx_t = pred[..., :, 1:] - pred[..., :, :-1], target[..., :, 1:] - target[..., :, :-1]
    dy_p, dy_t = pred[..., 1:, :] - pred[..., :-1, :], target[..., 1:, :] - target[..., :-1, :]
    return (dx_p - dx_t).abs().mean() + (dy_p - dy_t).abs().mean()


@dataclass
class Phase:
    use_lpips: bool
    train_disc: bool
    gan_ramp: float  # 0.0 = inactive; ramps 0 -> 1 over disc_ramp_frac, then holds at 1

    @property
    def use_gan(self) -> bool:
        return self.gan_ramp > 0.0

    @property
    def name(self) -> str:
        if self.use_gan:
            return f"3:L1+LPIPS+GAN(ramp={self.gan_ramp:.2f})"
        if self.train_disc:
            return "2:L1+LPIPS,D-warmup"
        return "1:L1+LPIPS" if self.use_lpips else "0:L1"


class Stage1Loss(nn.Module):
    def __init__(
        self,
        total_steps: int,
        discriminator: nn.Module | None = None,
        lpips_frac: float = 0.0,
        disc_upd_frac: float = 6 / 16,
        disc_start_frac: float = 8 / 16,
        disc_ramp_frac: float = 0.0,
        lpips_start_step: int | None = None,
        disc_upd_step: int | None = None,
        disc_start_step: int | None = None,
        disc_ramp_step: int | None = None,
        perceptual_weight: float = 1.0,
        disc_weight: float = 0.75,
        max_d_weight: float = 1e4,
        depth_weight: float = 1.0,
        depth_grad_weight: float = 0.5,
        disc_depth: bool = False,
        disc_loss: str = "hinge",
        lpips_net: str = "vgg",
    ) -> None:
        super().__init__()
        self.total_steps = total_steps
        self.lpips_start = (lpips_start_step if lpips_start_step is not None
                            else int(lpips_frac * total_steps))
        self.disc_upd = (disc_upd_step if disc_upd_step is not None
                         else int(disc_upd_frac * total_steps))
        self.disc_start = (disc_start_step if disc_start_step is not None
                           else int(disc_start_frac * total_steps))
        # max(1, ...): a 1-step ramp reproduces RAE's original instant switch
        # exactly (default disc_ramp_frac=0.0) without a div-by-zero.
        self.disc_ramp_steps = max(1, disc_ramp_step if disc_ramp_step is not None
                                    else int(disc_ramp_frac * total_steps))
        if self.disc_upd > self.disc_start:
            raise ValueError(
                f"discriminator updates must begin no later than the adversarial "
                f"gradient (got upd={self.disc_upd}, start={self.disc_start}); "
                "otherwise the decoder optimises against an untrained critic"
            )

        self.perceptual_weight = perceptual_weight
        self.disc_weight = disc_weight
        self.max_d_weight = max_d_weight
        self.depth_weight = depth_weight
        self.depth_grad_weight = depth_grad_weight
        # Joint RGB-D critic. The point is not depth realism on its own -- it is
        # cross-modal *consistency*: an RGB edge with no depth discontinuity
        # under it is a failure only a critic seeing both channels can name.
        # The discriminator must have been built with in_ch=4.
        self.disc_depth = disc_depth
        self.discriminator = discriminator
        self.d_loss_fn = hinge_d_loss if disc_loss == "hinge" else vanilla_d_loss

        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

        # RAE uses the taming-transformers VGG LPIPS; torchmetrics' VGG variant is
        # the same network and loss, and takes [-1, 1] exactly as RAE's call does.
        self.lpips = LearnedPerceptualImagePatchSimilarity(
            net_type=lpips_net, normalize=False
        )
        self.lpips.requires_grad_(False)

    def phase(self, step: int) -> Phase:
        gan_active = (self.discriminator is not None and step >= self.disc_start
                      and self.disc_weight > 0)
        # Linear ramp 1/R, 2/R, ..., 1 over the first disc_ramp_steps active steps.
        ramp = min(1.0, (step - self.disc_start + 1) / self.disc_ramp_steps) if gan_active else 0.0
        return Phase(
            use_lpips=step >= self.lpips_start and self.perceptual_weight > 0,
            train_disc=(self.discriminator is not None and step >= self.disc_upd
                        and self.disc_weight > 0),
            gan_ramp=ramp,
        )

    def schedule_table(self) -> str:
        ramp_end = self.disc_start + self.disc_ramp_steps
        rows = [f"  total steps        {self.total_steps}",
                f"  L1                 from step 0",
                f"  + LPIPS            from step {self.lpips_start}"
                f"  ({self.lpips_start / max(self.total_steps,1):.0%})",
                f"  + D updates        from step {self.disc_upd}"
                f"  ({self.disc_upd / max(self.total_steps,1):.0%})",
                f"  + adversarial G    from step {self.disc_start}"
                f"  ({self.disc_start / max(self.total_steps,1):.0%})",
                f"    ramping to full weight over {self.disc_ramp_steps} steps"
                f", full by step {ramp_end} ({ramp_end / max(self.total_steps,1):.0%})"]
        return "\n".join(rows)

    def critic_input(self, rgb_t: torch.Tensor, depth_t: torch.Tensor | None) -> torch.Tensor:
        """Assemble what the critic scores, in [-1, 1].

        One place decides the critic's channel count, because the same decision
        also fixes which reconstruction terms belong in the adaptive weight.
        """
        x = rgb_t
        if self.disc_depth:
            if depth_t is None:
                raise ValueError("disc_depth=True but no depth was supplied")
            x = torch.cat([rgb_t, depth_t], dim=1)
        return x * 2 - 1

    # ---------------------------------------------------------------- generator

    def generator(
        self,
        out: torch.Tensor,
        rgb: torch.Tensor,
        depth: torch.Tensor | None,
        step: int,
        last_layer: nn.Parameter,
        disc_aug=None,
    ) -> tuple[torch.Tensor, dict]:
        """All tensors in [0, 1]. `out` is (B, C, S, S) with RGB in 0:3."""
        ph = self.phase(step)
        rgb_hat = out[:, :3]

        rec = (rgb_hat - rgb).abs().mean()
        metrics = {"l1_rgb": rec.detach()}

        if ph.use_lpips:
            # The ViT head de-normalises with ImageNet stats and is unbounded, so
            # it routinely lands outside [0, 1]; torchmetrics' LPIPS rejects that
            # outright (RAE's vendored copy silently accepts it). Clamp only the
            # LPIPS input -- L1 above still sees the raw output and is what pulls
            # saturated pixels back into range.
            lp = self.lpips((rgb_hat * 2 - 1).clamp(-1, 1), rgb * 2 - 1)
            metrics["lpips"] = lp.detach()
            metrics["oob_frac"] = ((rgb_hat < 0) | (rgb_hat > 1)).float().mean().detach()
        else:
            lp = rec.new_zeros(())
        # Kept separate from recon_total: this is the numerator of the adaptive
        # GAN weight below, and it must cover exactly the channels the
        # discriminator scores. See the note there.
        recon_rgb = rec + self.perceptual_weight * lp
        recon_total = recon_rgb

        if depth is not None and out.shape[1] > 3:
            d_hat = out[:, 3:4]
            d_l1 = (d_hat - depth).abs().mean()
            d_gr = gradient_loss(d_hat, depth)
            recon_total = (recon_total + self.depth_weight * d_l1
                           + self.depth_grad_weight * d_gr)
            metrics["l1_depth"] = d_l1.detach()
            metrics["grad_depth"] = d_gr.detach()

        if ph.use_gan:
            has_depth = depth is not None and out.shape[1] > 3
            fake = self.critic_input(rgb_hat, out[:, 3:4] if has_depth else None)
            if disc_aug is not None:
                fake = disc_aug.aug(fake)
            logits_fake, _ = self.discriminator(fake, None)
            g_loss = vanilla_g_loss(logits_fake)
            # Numerator must cover exactly the channels the critic scores.
            numerator = recon_total if self.disc_depth else recon_rgb
            # The adaptive rule balances the two gradients at the output layer,
            # so both sides must refer to the same channels -- that is what
            # `numerator` above enforces. With an RGB-only critic, `g_loss`'s
            # gradient on the depth rows of `last_layer` is exactly zero, so
            # feeding the depth-inclusive `recon_total` inflates the numerator
            # by ~2x on this data (measured 1.4-4.5x across batches, varying
            # with the current depth error) and applies a correspondingly
            # over-strong and noisy adversarial gradient to the whole shared
            # trunk. RAE cannot hit this: it has no depth channel, so its recon
            # loss *is* the RGB loss.
            w = calculate_adaptive_weight(numerator, g_loss, last_layer, self.max_d_weight)
            total = recon_total + self.disc_weight * ph.gan_ramp * w * g_loss
            metrics.update(g_loss=g_loss.detach(), adaptive_w=w, gan_ramp=ph.gan_ramp)
        else:
            total = recon_total

        metrics["total"] = total.detach()
        metrics["phase"] = ph.name
        return total, metrics

    # ------------------------------------------------------------ discriminator

    def discriminator_step(
        self, out: torch.Tensor, rgb: torch.Tensor, depth: torch.Tensor | None = None,
        disc_aug=None
    ) -> tuple[torch.Tensor, dict]:
        """`out` is the detached decoder output; all inputs in [0, 1].

        Slices `out` to the critic's channel count here rather than at the call
        site, so `generator` and this method cannot disagree about what the
        critic sees.
        """
        has_depth = depth is not None and out.shape[1] > 3
        fake = self.critic_input(out[:, :3], out[:, 3:4] if has_depth else None).clamp(-1, 1)
        # RAE quantises the fake to uint8 levels first, so the critic cannot win
        # on sub-quantisation artefacts that never survive saving an image.
        fake = torch.round((fake + 1.0) * 127.5) / 127.5 - 1.0
        real = self.critic_input(rgb, depth if has_depth else None)
        if disc_aug is not None:
            fake, real = disc_aug.aug(fake), disc_aug.aug(real)
        logits_fake, logits_real = self.discriminator(fake, real)
        d = self.d_loss_fn(logits_real, logits_fake)
        return d, {
            "d_loss": d.detach(),
            "logits_real": logits_real.detach().mean(),
            "logits_fake": logits_fake.detach().mean(),
            "d_acc": (logits_real > logits_fake).float().mean().detach(),
        }
