# Frozen backbones: DINOv2 and AM-RADIO

Neither backbone is ever fine-tuned. Both are used only to turn an image into a
grid of patch tokens, which is why they can be swapped without touching
anything downstream. Both are configured to produce a **32 x 32 token grid**, so
the detector's decoding stage is identical for either.

| encoder key   | model                      | input | grid    | token dim |
|---------------|----------------------------|-------|---------|-----------|
| `dinov2`      | DINOv2-B with registers    | 448   | 32 x 32 | 768       |
| `radio`       | AM-RADIO v2.5-B            | 512   | 32 x 32 | 768       |
| `radiosam`    | AM-RADIO -> SAM head       | 512   | 32 x 32 | 1280      |
| `radioclip`   | AM-RADIO -> CLIP head      | 512   | 32 x 32 | 1280      |
| `radiosiglip` | AM-RADIO -> SigLIP head    | 512   | 32 x 32 | 1152      |
| `radiodino`   | AM-RADIO -> DINOv2 head    | 512   | 32 x 32 | 1536      |

The resolutions differ because the patch sizes do (14 for DINOv2, 16 for RADIO);
448/14 and 512/16 both give 32.

## DINOv2

Nothing to install and nothing to download by hand. It is pulled from the
Hugging Face hub on first use:

```
facebook/dinov2-with-registers-base
```

87M parameters, about 331 MB on disk, cached under `$HF_HOME`
(`~/.cache/huggingface` by default). Set `hf_home` in `paths.local.yaml` to
move it.

Two details in `odfund/encoders/backbones.py` matter and are easy to get wrong
if you reimplement it:

* **Normalisation is manual.** The model is fed ImageNet-normalised pixels
  (`MEAN`/`STD` in that module); it does not normalise internally.
* **The leading tokens are not patches.** The first `1 + num_register_tokens`
  entries of `last_hidden_state` are the CLS token and the registers, and are
  sliced off. Keeping them silently shifts the whole token grid.
* The final layernorm's affine parameters are disabled, so tokens are
  comparable across the two backbones.

## AM-RADIO

RADIO is **not** on PyPI and is not vendored here. It is loaded through its own
`hubconf.py`, so you need a source checkout:

```bash
git clone https://github.com/NVlabs/RADIO.git /path/to/RADIO
```

**You do not need to download the checkpoint yourself.** Give
`radio_checkpoint` a *version name* and RADIO's `hubconf` fetches it through
`torch.hub` on first use:

```yaml
# paths.local.yaml
radio_root: /path/to/RADIO
radio_checkpoint: radio_v2.5-b      # the paper's backbone; downloads on demand
```

or `export RADIO_ROOT=... RADIO_CHECKPOINT=radio_v2.5-b`.

`radio_v2.5-b` is 649 MB and lands in `$TORCH_HOME/hub/checkpoints`
(`~/.cache/torch` by default). Set `torch_home` in `paths.local.yaml` to put it
elsewhere — worth doing on a cluster where `$HOME` is small or not shared
between nodes.

The version names come from `RESOURCE_MAP` in RADIO's `radio/common.py`;
`radio_v2.5-l`, `radio_v2.5-h` and `radio_v2.5-g` are the larger variants. The
paper uses **`radio_v2.5-b`** throughout.

If you would rather manage the file yourself, `radio_checkpoint` also accepts a
path to an existing checkpoint, which `hubconf` loads directly:

```bash
wget https://huggingface.co/nvidia/RADIO/resolve/main/radio-v2.5-b_half.pth.tar
```

`_load_encoder` prepends `radio_root` to `sys.path` and imports `radio_model`
from `hubconf`, so the checkout must be the repository root (the directory that
*contains* `hubconf.py`), not `RADIO/radio`. RADIO needs `timm` and `einops`,
both already in `environment.yml`.

Unlike DINOv2, RADIO normalises internally (OpenAI CLIP statistics) and already
strips summary and register tokens, so it is fed pixels in `[0, 1]` and its
output needs no slicing.

### Readout heads

`radio-v2.5-b` was distilled against four teachers and ships an adaptor head for
each. Passing `--encoders radiosam` (or `radioclip`, `radiosiglip`, `radiodino`)
loads the same trunk and reads out through that head instead. The heads sit on
the *same* token grid as the trunk -- only the channel dimension changes -- so
no resampling is involved. These are what the readout-space table ablates.

## Adding another backbone

Add a branch to `_load_encoder` returning `(model, patch_size, apply_fn)` where
`apply_fn(x_01) -> (B, N, C)` patch tokens, then add an entry to `ENCODERS` in
`odfund/episodes.py` giving its cache filename, label, input resolution, kind,
adaptor and cache batch size. Nothing else changes: prototypes, thresholding,
decoding and evaluation are all dimension-agnostic.
