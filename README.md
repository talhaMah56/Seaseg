# BH-UNet

This folder contains a reusable PyTorch implementation of Benthic Habitat U-Net
(BH-UNet) and the dataset, training, and inference workflow extracted from
`world_view.ipynb`.

BH-UNet is a lightweight semantic segmentation model for eight-band
WorldView-2/3 imagery. The model uses bias-free convolutions, GroupNorm,
channel-wise attention gates, attention-refined skip connections, and bilinear
decoder upsampling. With the default settings it has 213,655 trainable
parameters and predicts seven classes:

| ID | Class |
| --- | --- |
| 0 | Seagrass |
| 1 | Coral |
| 2 | Macroalgae |
| 3 | Sand |
| 4 | Land |
| 5 | Ocean |
| 6 | Background |

## Files

- `model.py`: BH-UNet architecture.
- `dataset.py`: overlapping patch extraction, caching, oversampling, and targeted spectral augmentation.
- `normalize.py`: balanced multi-AOI spectral reference normalization.
- `create_dataset.py`: optional command for pre-generating patch caches.
- `train.py`: weighted training loop with early stopping.
- `infer.py`: sliding-window GeoTIFF inference with majority voting.

## Installation

```bash
pip install -r requirements.txt
```

## Expected Dataset Layout

```text
dataset_root/
  train/
    dataset_annotations.csv
    images/
    annotations/
  val/
    dataset_annotations.csv
    images/
    annotations/
```

Each CSV row must contain the image TIFF filename in the first column and its
mask TIFF filename in the second column. Masks use class IDs `0` through `6`.
Class `6` is ignored by the weighted training loss.

## Normalize Scenes

The paper aligns all scenes to a shared spectral reference before patch
extraction. For each AOI, `normalize.py` selects the scene whose per-band means
are closest to the local median, excluding black pixels. It then averages the
selected AOI anchor statistics and aligns every input scene to that reference.

Pass `--anchor-dir` once for each geographic AOI:

```bash
python normalize.py \
  --input-dir /path/to/raw_scenes \
  --output-dir /path/to/normalized_scenes \
  --anchor-dir /path/to/aoi_1_scenes \
  --anchor-dir /path/to/aoi_2_scenes
```

The command writes normalized GeoTIFF scenes plus `reference_means.npy` and
`reference_stds.npy`. Skip this step when the input scenes are already
normalized with the same reference.

## Create Patch Caches

Patch caches are also created automatically during training. To create one
explicitly:

```bash
python create_dataset.py \
  --csv /path/to/dataset_root/train/dataset_annotations.csv \
  --data-dir /path/to/dataset_root/train \
  --cache outputs/train_patches.pt
```

## Train

```bash
python train.py \
  --data-dir /path/to/dataset_root \
  --output-dir outputs/experiment_01 \
  --augment
```

The best weights are saved as `outputs/experiment_01/model.pth`.
Training uses the paper-aligned AdamW configuration: an initial learning rate
of `1e-3`, cosine decay, explicit L1 and L2 penalties of `1e-5` and `1e-4`,
and AdamW weight decay of `1e-5`.

The default training loss uses uniform weights for classes `0` through `5`.
Class `6` remains ignored. Custom loss weights can be supplied for separate
experiments:

```bash
python train.py \
  --data-dir /path/to/dataset_root \
  --class-weights <seagrass> <coral> <macroalgae> <sand> <land> <ocean>
```

The repository does not enable custom class weights by default because the
paper addresses class imbalance through patch-level oversampling and does not
report a fixed loss-weight vector.

When `--augment` is enabled, patches with more than 80% combined seagrass,
coral, macroalgae, and sand coverage receive three cumulative spectral
variants: brightness and contrast adjustment, band-specific Gaussian noise,
and Red-Edge/NIR intensity scaling. The original patch is retained, producing
a four-fold sample increase for each selected patch. Spatial flips and
rotations are intentionally omitted.

Patch extraction uses `256 x 256` windows with a `64`-pixel stride and appends
the final valid window position on each axis when necessary, ensuring complete
border coverage without resizing scenes.

## Inference

```bash
python infer.py \
  --weights outputs/experiment_01/model.pth \
  --input-dir /path/to/normalized_tiffs \
  --background-dir /path/to/original_tiffs \
  --output-dir outputs/predictions
```

The optional `--background-dir` restores black background pixels from the
original scenes. Inference writes geospatial TIFF masks, colored PNG images,
and PDF visualizations. By default, BH-UNet uses the paper-aligned
non-overlapping `256 x 256` patch grid. To enable overlapping patches and
pixel-wise majority voting, pass `--stride 64`.
