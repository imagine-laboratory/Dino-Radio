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

<!-- TODO: replace with the public download URL once the dataset is released. -->
**Download:** _to be published -- link pending._

Once downloaded, build the packed file and the splits:

```bash
python odfund/data/builders/pineapple.py --raw /path/to/raw --out $DATA/pineapple_960x544.h5
python odfund/data/builders/splits.py --h5 $DATA/pineapple_960x544.h5
```

Depth is predicted with Depth Anything, not measured by a sensor.

## AmodalAppleSize_RGB-D

Public release: <https://zenodo.org/records/8102217>.

```bash
python odfund/data/builders/amodal_apple.py --raw /path/to/AmodalAppleSize_RGB-D \
    --out $DATA/amodal_apple_content_544.h5
```

The released **sensor depth is not usable as-is**: 24.5% of pixels are invalid
and the channel is noisier than the dataset's own RGB. The paper therefore also
reports predicted depth, which lifts every method including both baselines:

```bash
python odfund/data/builders/depth_da3.py --h5 $DATA/amodal_apple_content_544.h5 \
    --out $DATA/apple_depth_da3.npy
python odfund/data/builders/replace_depth.py --h5 $DATA/amodal_apple_content_544.h5 \
    --depth $DATA/apple_depth_da3.npy --out $DATA/amodal_apple_content_544_da3.h5
```

## PhenoBench

Public release: <https://www.phenobench.org>. Crop is the target class
(semantic ids 1 and 3); plot id is the capture block.

```bash
python odfund/data/builders/phenobench.py --raw /path/to/PhenoBench \
    --out $DATA/phenobench_544.h5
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
