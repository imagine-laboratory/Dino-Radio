# Datasets

Every dataset is packed into a single HDF5 file with the same layout, so the
detector and both baselines read all three through one code path
(`odfund/data/h5.py`):

| key            | contents                                                |
|----------------|---------------------------------------------------------|
| `image`        | RGB, uint8                                              |
| `depth`        | single channel, float32                                 |
| `boxes`        | per-image object boxes                                  |
| `split`        | train / val / test                                      |
| `block`        | capture block, used to draw leakage-free episodes       |

`block` is what makes the protocol sound: episodes draw whole capture blocks,
so near-duplicate frames of the same physical scene cannot straddle the
support/query boundary.

## Pineapple (main dataset)

**Download:** <https://drive.google.com/drive/folders/1qwCKYL6I73P6g1lWUdH5O3QfE5WmM_D6>

Two archives are offered.

**`pineapple_splits_only.zip` (1.9 GB) — recommended.** Ordinary `train/ val/
test/` directories of PNGs and YOLO labels. Pack them into the file the code
reads:

```bash
unzip pineapple_splits_only.zip -d $DATA
python -m odfund.data.builders.pineapple_from_splits \
    --splits $DATA/pineapple_splits \
    --out    $DATA/pineapple_960x544.h5
```

This path is verified to reproduce the published pineapple numbers
bit-identically (all five seeds, all 21 metrics, to within 1e-12). See the
README's step-by-step section.

**`pineapple_splits_and_h5.zip` (12.1 GB).** The same directories plus the
prebuilt `pineapple_960x544.h5`, if you would rather not run the packing step.

The archives hold the 1,770 **annotated** frames (1500 / 115 / 155 with 14,097 /
769 / 1,083 boxes). The detector filters on `has_labels` for support and query
alike, so the unannotated frames the full capture also contains never influenced
a reported number; the prebuilt `.h5` still carries all 4,908 frames.

Depth is predicted with Depth Anything, not measured by a sensor.

To rebuild from the original 1920x1088 captures instead:

```bash
python -m odfund.data.builders.pineapple --out $DATA/pineapple_960x544.h5
python -m odfund.data.builders.splits    --h5  $DATA/pineapple_960x544.h5
```

## AmodalAppleSize_RGB-D

Public release: <https://zenodo.org/records/8102217>.

```bash
python -m odfund.data.builders.amodal_apple \
    --root /path/to/AmodalAppleSize_RGB-D --content-crop \
    --out $DATA/amodal_apple_content_544.h5
```

The released **sensor depth is not usable as-is**: 24.5% of pixels are invalid
and the channel is noisier than the dataset's own RGB. The paper therefore also
reports predicted depth, which lifts every method including both baselines:

```bash
$DA3_PYTHON -m odfund.data.builders.replace_depth \
    --h5 $DATA/amodal_apple_content_544.h5 \
    --out $DATA/amodal_apple_content_544_da3.h5
```

## PhenoBench

Public release: <https://www.phenobench.org>. Crop is the target class
(semantic ids 1 and 3); plot id is the capture block.

```bash
python -m odfund.data.builders.phenobench \
    --root /path/to/PhenoBench --out $DATA/phenobench_544.h5
```

Depth is predicted, as PhenoBench ships none. Shots stop at 20 because the
train split holds only 21 field plots, and **val** is the query split because
PhenoBench withholds its test annotations.

## Predicted depth (Depth Anything 3)

`odfund/data/builders/depth_da3.py` runs DA3 in its own environment
(`da3_python` in `paths.local.yaml`).

> **Batch size must stay 1.** DA3 is an any-view model: given a batch it
> performs *joint* inference across the batch and the per-image results change
> (measured max difference 0.0055). The default is 1 for that reason -- raising
> it silently alters the depth.
