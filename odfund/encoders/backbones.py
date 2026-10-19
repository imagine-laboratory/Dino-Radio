"""Frozen backbones and the on-disk feature cache.

Wraps DINOv2 and AM-RADIO behind one ``extract`` call and materialises patch
tokens into a cache, so an episode sweep never re-runs an encoder."""

from __future__ import annotations

from pathlib import Path
import torch
import torch.nn.functional as F
from odfund import paths
from odfund.data.h5 import PineappleH5


MODEL_ID = "facebook/dinov2-with-registers-base"


# Resolved from paths so a checkout location is configured once. Empty when
# unset; _load_encoder raises with an actionable message if RADIO is asked for.
RADIO_ROOT = paths.path("radio_root")


RADIO_VERSION = paths.get("radio_checkpoint")


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)


STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


MODES = ("rgb", "depth", "rgb+depth")


def _load_encoder(encoder, device, encoder_id, radio_root, radio_version, radio_adaptor=None):
    """-> (model, patch_size, apply_fn). apply_fn(x_01) -> (B, N, C) tokens.

    The two backbones differ in what they expect and what they return: DINOv2
    needs manual ImageNet normalisation and register/CLS token slicing; RADIO
    does its own normalisation (OpenAI CLIP stats) and already strips
    summary/register tokens from what it returns.

    `radio_adaptor` (--encoder radio only) swaps the raw backbone features for
    one of RADIO's distilled adaptor heads -- e.g. 'sam', which radio_v2.5-b
    was trained against as one of four teachers. Confirmed by direct
    inspection of the checkpoint: the adaptor's spatial features live on the
    exact same token grid as the backbone (1024 tokens at 512px, same as
    plain radio), just a different (1280-d, vs 768-d) channel space -- no
    upsampling to reconcile, unlike some of RADIO's other adaptors.
    """
    if encoder == "dinov2":
        from transformers import AutoModel

        # Redirect the download cache before the first fetch, for clusters
        # where $HOME is small or not shared between nodes.
        paths.apply_hf_home()
        model = AutoModel.from_pretrained(encoder_id).to(device).eval()
        # match RAE: the released decoders were trained on affine-free tokens
        model.layernorm.elementwise_affine = False
        model.layernorm.weight = None
        model.layernorm.bias = None
        patch = model.config.patch_size
        n_skip = 1 + getattr(model.config, "num_register_tokens", 0)
        mean, std = MEAN.to(device), STD.to(device)

        def apply_fn(x_01):
            x = (x_01 - mean) / std
            return model(pixel_values=x).last_hidden_state[:, n_skip:]

    elif encoder == "radio":
        import sys

        # A version name such as "radio_v2.5-b" makes hubconf download the
        # checkpoint itself; a path to an existing file is loaded directly.
        paths.apply_torch_home()
        radio_root = Path(radio_root) if str(radio_root or "") \
            else paths.require("radio_root")
        if not radio_version:
            radio_version = str(paths.require("radio_checkpoint"))
        if str(radio_root) not in sys.path:
            sys.path.insert(0, str(radio_root))
        from hubconf import radio_model

        adaptor_names = [radio_adaptor] if radio_adaptor else None
        model = radio_model(version=radio_version,
                            adaptor_names=adaptor_names).to(device).eval().float()
        patch = model.patch_size

        def apply_fn(x_01):
            out = model(x_01, feature_fmt="NLC")
            return out[radio_adaptor].features if radio_adaptor else out.features

    elif encoder == "resnet50":
        # The non-foundation control: ImageNet-supervised ResNet-50, read out
        # at layer3 (stride 16), so 512px gives the same 32x32 grid as RADIO.
        from torchvision.models import ResNet50_Weights, resnet50

        paths.apply_torch_home()
        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2).to(device).eval()
        patch = 16
        mean, std = MEAN.to(device), STD.to(device)

        def apply_fn(x_01):
            x = (x_01 - mean) / std
            x = model.maxpool(model.relu(model.bn1(model.conv1(x))))
            x = model.layer3(model.layer2(model.layer1(x)))
            return x.flatten(2).transpose(1, 2)

    else:
        raise ValueError(f"unknown encoder {encoder!r}")

    return model, patch, apply_fn


@torch.no_grad()
def extract(ds, rows, res, batch, device, encoder="dinov2", encoder_id=MODEL_ID,
            radio_root=RADIO_ROOT, radio_version=RADIO_VERSION, radio_adaptor=None):
    """-> rgb_feat, depth_feat (N, G, G, C) float16, boxes list, grid."""
    model, patch, apply_fn = _load_encoder(encoder, device, encoder_id, radio_root,
                                           radio_version, radio_adaptor)
    if res % patch:
        raise ValueError(f"res {res} is not divisible by patch size {patch}")
    grid = res // patch

    out = {"rgb": [], "depth": []}
    boxes = []
    for start in range(0, len(rows), batch):
        chunk = rows[start:start + batch]
        samples = [ds[i] for i in chunk]
        boxes.extend(s["boxes"].numpy() for s in samples)
        for key in ("rgb", "depth"):
            x = torch.stack([s[key] for s in samples]).to(device)
            if x.shape[1] == 1:
                x = x.repeat(1, 3, 1, 1)
            x = F.interpolate(x, res, mode="bicubic", align_corners=False)
            x = (x + 1) / 2
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                tok = apply_fn(x)
            b, n, c = tok.shape
            # detach before storing: .cpu() preserves grad_fn, so without this
            # every batch's autograd graph stays alive on the GPU through the
            # tensors held in `out`, and the cache build OOMs part-way through
            # a full split no matter how small the batch is.
            out[key].append(
                tok.reshape(b, grid, grid, c).detach().float().cpu().half())
        print(f"  {min(start + batch, len(rows))}/{len(rows)}", end="\r", flush=True)

    del model
    torch.cuda.empty_cache()
    return torch.cat(out["rgb"]), torch.cat(out["depth"]), boxes, grid


def build_feature_cache(h5_path: Path, cache_path: Path, *, encoder="dinov2",
                        encoder_id=MODEL_ID, radio_root=RADIO_ROOT,
                        radio_version=RADIO_VERSION, radio_adaptor=None,
                        res: int | None = None, batch: int = 16,
                        device: str | None = None,
                        query_split: str = "val",
                        dataset_size: int = 544) -> Path:
    """Encode annotated train/query images and persist their features.

    Existing caches are reused rather than overwritten. Detection prototypes,
    thresholds, and peak-separation distances deliberately do not belong in
    this cache: they are fitted independently for every support draw by
    `odfund/episodes.py`.
    """
    h5_path, cache_path = Path(h5_path), Path(cache_path)
    if cache_path.exists():
        print(f"feature cache already exists: {cache_path}")
        return cache_path

    if res is None:
        res = 512 if encoder == "radio" else 448
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    tr = PineappleH5(h5_path, "train", size=dataset_size, augment=False,
                     render_box_targets=False)
    va = PineappleH5(h5_path, query_split, size=dataset_size, augment=False,
                     render_box_targets=False)
    # Support images must contain at least one retained target. Query images
    # remain all fully annotated images, including verified empty negatives.
    tr_rows = [i for i in range(len(tr))
               if tr._has_labels[tr.indices[i]] and
               tr._box_count[tr.indices[i]] > 0]
    va_rows = [i for i in range(len(va)) if va._has_labels[va.indices[i]]]
    print(f"annotated: {len(tr_rows)} train, {len(va_rows)} {query_split}")

    enc_kw = dict(encoder=encoder, encoder_id=encoder_id,
                  radio_root=radio_root, radio_version=radio_version,
                  radio_adaptor=radio_adaptor)
    print(f"extracting {encoder} features (train: rgb + depth)")
    rtr, dtr, btr, grid = extract(tr, tr_rows, res, batch, device, **enc_kw)
    print(f"\nextracting {encoder} features (val: rgb + depth)")
    rva, dva, bva, va_grid = extract(va, va_rows, res, batch, device, **enc_kw)
    if va_grid != grid:
        raise RuntimeError(f"train/query grid mismatch: {grid} != {va_grid}")

    cache = {
        "rtr": rtr, "dtr": dtr, "btr": btr,
        "rva": rva, "dva": dva, "bva": bva,
        "grid": grid,
        "metadata": {
            "encoder": encoder,
            "encoder_id": encoder_id if encoder == "dinov2" else None,
            "radio_version": str(radio_version) if encoder == "radio" else None,
            "radio_adaptor": radio_adaptor,
            "resolution": int(res),
            "dataset_size": int(dataset_size),
            "query_split": query_split,
            "n_train_annotated": len(tr_rows),
            "n_query_annotated": len(va_rows),
        },
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, cache_path)
    print(f"\ncached to {cache_path}")
    return cache_path


def descriptors(rgb_f, depth_f, mode):
    """L2-normalise per modality, then concatenate if both are used."""
    r = F.normalize(rgb_f.float(), dim=-1)
    d = F.normalize(depth_f.float(), dim=-1)
    if mode == "rgb":
        return r
    if mode == "depth":
        return d
    # normalise each half first so one modality cannot dominate by norm alone,
    # then renormalise the concatenation so cosine stays in [-1, 1]
    return F.normalize(torch.cat([r, d], dim=-1), dim=-1)
