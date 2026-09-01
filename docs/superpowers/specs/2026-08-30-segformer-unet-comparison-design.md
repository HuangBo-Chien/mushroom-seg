# SegFormer-B0 versus Existing UNet Experiment

## Status

Approved design. The project directory is not a Git repository, so this file
cannot be committed from the current workspace.

## Goal

Add a reproducible SegFormer-B0 semantic-segmentation experiment to the
existing mushroom-skirt project and compare it with the existing UNet
checkpoint. The comparison must use the same local data split and evaluation
conventions without replacing the current UNet artifacts.

## Current Context

- The processed dataset currently contains 101 labeled images: 81 train and 20
  validation images listed in `data/processed/splits.json`.
- The current model is an SMP UNet with a ResNet34 ImageNet encoder and about
  24.4 million parameters.
- `checkpoints/best.pt` is an existing UNet checkpoint. Its recorded best
  validation Dice is about 0.8820 at epoch 17, with a 20-epoch maximum,
  batch size 8, learning rate 1e-4, seed 42, and patience 15.
- The existing checkpoint does not record training duration. Its training time
  will be reported as `not recorded`; the UNet will not be retrained for this
  experiment.
- The runtime is the project's existing uv-managed environment with Python
  3.10, PyTorch 2.13, CUDA 12.6, and an RTX 4080.

## Scope

### In scope

- Add `transformers` through `uv add` in the existing project environment.
- Add a selectable `segformer_b0` model backend using the Hugging Face
  implementation of the NVIDIA SegFormer architecture.
- Load the ImageNet-pretrained `nvidia/mit-b0` encoder and initialize a binary
  segmentation head with one output channel. Do not load an ADE20K class head.
- Reuse the current Dataset, augmentation, Dice+BCE loss, optimizer, scheduler,
  early stopping, and validation metric conventions.
- Train SegFormer-B0 for the same maximum 20 epochs and hyperparameters recorded
  in the existing UNet checkpoint.
- Add a comparison command that evaluates both checkpoints on the same
  validation names and writes numerical and qualitative outputs.
- Preserve the existing UNet command behavior and checkpoint files.

### Out of scope

- Replacing the existing training stack with the old NVlabs MMSegmentation
  0.13/mmcv stack.
- Retraining UNet to obtain a new timing measurement.
- Adding a separate test split or claiming test-set generalization.
- Hyperparameter search, multi-scale inference, or model ensembles.

## Model Interface

`src/model.py` will expose a model selector with the existing UNet behavior as
the default:

- `unet`: current SMP UNet with ResNet34 and ImageNet weights.
- `segformer_b0`: Hugging Face SegFormer-B0 with the `nvidia/mit-b0`
  ImageNet-pretrained encoder and a newly initialized one-channel binary
  segmentation head.

Both models must accept an image tensor shaped `[B, 3, H, W]` and return logits
shaped `[B, 1, H, W]`. SegFormer's lower-resolution decoder output will be
bilinearly resized inside its wrapper, with `align_corners=False`, to match the
input spatial dimensions before the shared loss and metric code sees it.

The model name will be stored in each newly written checkpoint configuration.
Checkpoint loading will require the caller to select the matching model, which
prevents silently loading a UNet state dict into SegFormer or vice versa.

## Training Flow

`src/train.py` will accept `--model` while retaining `unet` as the default.
Both model choices will use the following settings for this comparison:

| Setting | Value |
|---|---|
| Data root | `data/processed` |
| Image size | 512 x 512 |
| Batch size | 8 |
| Maximum epochs | 20 |
| Learning rate | 1e-4 |
| Optimizer | AdamW, weight decay 1e-4 |
| Scheduler | CosineAnnealingLR |
| Loss | BCEWithLogitsLoss + binary DiceLoss |
| Augmentation | Existing training transform |
| Validation transform | Existing validation transform |
| Early stopping patience | 15 |
| Seed | 42 |
| Best-model criterion | Mean validation Dice |

The SegFormer run will use separate paths:

- Checkpoints: `checkpoints/segformer_b0/last.pt` and `best.pt`
- Curves and run metadata: `outputs/segformer_b0/`

Training wall-clock duration for SegFormer will be measured around the epoch
loop and stored in run metadata. The existing UNet checkpoint's duration will
be explicitly represented as `not recorded` in the comparison report.

## Evaluation and Comparison

`src/compare.py` will load:

- UNet: `checkpoints/best.pt`
- SegFormer: `checkpoints/segformer_b0/best.pt`

It will use the exact `valid` names in `splits.json`, the existing validation
transform, and threshold 0.5. Dice and IoU will follow the current project
implementation: compute each image's score and report the mean over validation
images. The report will include the values recomputed from the checkpoint
predictions rather than relying only on metadata saved during training.

The comparison will report:

- Mean validation Dice and IoU for each model.
- Validation loss where available from the common criterion.
- Parameter count.
- Best epoch and best checkpoint Dice metadata.
- SegFormer training duration and `not recorded` for existing UNet duration.
- CUDA-synchronized average inference time per validation image.

The comparison command will write to `outputs/comparison/`:

- `metrics.json` for machine-readable values.
- `report.md` containing a concise table and experiment limitations.
- Per-model masks and overlays for the validation images.
- A same-image comparison artifact showing input, ground truth, UNet mask, and
  SegFormer mask/overlay for visual inspection.

`src/predict.py` will also accept `--model` so a SegFormer checkpoint can be
used for normal single-image or directory inference without changing the
existing UNet default.

## Error Handling

- Fail early if `splits.json`, a requested checkpoint, or required model metadata
  is missing.
- Fail with a clear message if the selected model and checkpoint architecture
  do not match.
- Surface pretrained-weight download errors rather than continuing with an
  unintended randomly initialized encoder.
- Reject or clearly report invalid/empty validation data; never write a
  successful-looking comparison from zero evaluated samples.
- Keep existing outputs and checkpoints untouched by using model-specific
  directories for the new run.

## Verification

Before the full run:

- Run model contract tests for both selectors, including output shape
  `[B, 1, 512, 512]` and one-channel head behavior.
- Run a checkpoint save/load round-trip test for both model types.
- Confirm the existing UNet checkpoint remains loadable and the existing
  prediction command remains compatible.
- Run `uv run python -m compileall src`.

After the full run:

- Train SegFormer with the agreed 20-epoch configuration in the project `.venv`
  through uv.
- Recompute both models' validation Dice/IoU with the comparison command.
- Check that JSON, Markdown, masks, overlays, and comparison images are
  created, and that metrics are finite and validation images are non-empty.
- Record any limitation caused by the small validation set and the missing
  historical UNet training duration.

## Acceptance Criteria

The experiment is complete when:

1. `uv.lock` and `pyproject.toml` include the SegFormer runtime dependency
   installed through `uv add`.
2. Existing UNet training and prediction commands still work unchanged when
   their default model/checkpoint arguments are used.
3. SegFormer-B0 trains from the local data using the agreed settings and writes
   a loadable best checkpoint.
4. One comparison command produces recomputed validation metrics for both
   models and the requested report artifacts.
5. The final response states the measured results and clearly distinguishes
   measured values from the unavailable historical UNet training duration.
