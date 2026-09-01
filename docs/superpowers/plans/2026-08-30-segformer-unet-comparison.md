# SegFormer-B0 Comparison Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a selectable Hugging Face SegFormer-B0 training path and produce a reproducible comparison against the existing UNet checkpoint.

**Architecture:** Keep the current Dataset, augmentation, loss, optimizer, scheduler, and metric code shared by both models. Add a model factory with a SegFormer wrapper that copies only NVIDIA's ImageNet MiT-B0 encoder weights into a newly initialized one-channel semantic-segmentation head; add a standalone comparison command for recomputed metrics, timing, and visual artifacts.

**Tech Stack:** Python 3.10, PyTorch 2.13/CUDA 12.6, `segmentation-models-pytorch`, Hugging Face `transformers`, Albumentations, OpenCV, pytest, and uv.

---

## File Map

- Create: `tests/conftest.py` to make the existing `src/` script-style modules importable to pytest.
- Create: `tests/test_model.py` for model-selector, output-shape, and checkpoint-loader contracts.
- Create: `tests/test_train.py` for model-specific default output directories.
- Create: `tests/test_predict.py` for architecture mismatch protection in inference loading.
- Create: `tests/test_compare.py` for deterministic comparison-report rendering.
- Create: `src/compare.py` for validation evaluation, timing, visual artifacts, JSON, and Markdown output.
- Modify: `src/model.py` to add the `segformer_b0` wrapper, model selector, parameter counter, and safe checkpoint loader.
- Modify: `src/train.py` to select a model, avoid overwriting model-specific outputs, save model metadata, and record run duration.
- Modify: `src/predict.py` to select the model and load SegFormer checkpoints while preserving the UNet defaults.
- Modify: `src/utils.py` to provide shared strict numeric argument validators used by training and prediction.
- Modify: `README.md` to document installation, training, comparison, and inference commands.
- Modify through commands: `pyproject.toml` and `uv.lock` via `uv add transformers` and `uv add --dev pytest`.

The workspace has no Git metadata, so commit steps are intentionally omitted. Do not initialize a repository as part of this work.

## Task 1: Add Runtime and Test Dependencies

**Files:**
- Modify through command: `pyproject.toml`
- Modify through command: `uv.lock`

- [ ] **Step 1: Add SegFormer and test dependencies using the existing uv environment**

Run from `/home/bchuang/python/mushroom`:

```bash
uv add transformers
uv add --dev pytest
```

Expected result: both commands update `pyproject.toml` and `uv.lock` without changing the configured PyTorch CUDA index.

- [ ] **Step 2: Verify imports and CUDA through the repo environment**

Run:

```bash
uv run python -c "import torch, transformers; print(torch.__version__); print(transformers.__version__); print(torch.cuda.is_available())"
```

Expected result: the command prints the existing PyTorch version, a Transformers version, and `True` for CUDA availability. If dependency resolution fails, stop before editing application code and report the resolver error.

## Task 2: Write the Failing Model Contract Tests

**Files:**
- Create: `tests/conftest.py`
- Create: `tests/test_model.py`

- [ ] **Step 1: Add the pytest import path hook**

Create `tests/conftest.py` with:

```python
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
```

- [ ] **Step 2: Add model-selector and output-shape tests before implementation**

Create `tests/test_model.py` with:

```python
import pytest
import torch

from model import build_model


@pytest.mark.parametrize("model_name", ["unet", "segformer_b0"])
def test_model_returns_binary_full_resolution_logits(model_name):
    # The checkpoint contains the complete model; do not require a second
    # pretrained-weight download just to reconstruct its architecture.
    model = build_model(model_name, pretrained=False)
    model.eval()

    with torch.no_grad():
        logits = model(torch.randn(1, 3, 128, 160))

    assert logits.shape == (1, 1, 128, 160)
    assert torch.isfinite(logits).all()


def test_unknown_model_name_is_rejected():
    with pytest.raises(ValueError, match="Unsupported model"):
        build_model("does_not_exist")
```

- [ ] **Step 3: Run the focused tests and verify they fail for the missing selector**

Run:

```bash
uv run pytest tests/test_model.py -q
```

Expected result before implementation: failure because `build_model` does not yet accept a model name and does not provide `segformer_b0`. Do not treat this expected failure as a completed test.

## Task 3: Implement the SegFormer Model Factory and Checkpoint Loader

**Files:**
- Modify: `src/model.py`
- Test: `tests/test_model.py`

- [ ] **Step 1: Replace `src/model.py` with the shared model interface**

Keep the current UNet construction unchanged and add the following interface and wrapper:

```python
from collections.abc import Mapping
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp


MODEL_NAMES = ("unet", "segformer_b0")
SEGFORMER_CHECKPOINT = "nvidia/mit-b0"


def build_unet(pretrained: bool = True) -> nn.Module:
    return smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet" if pretrained else None,
        in_channels=3,
        classes=1,
    )


class SegFormerBinary(nn.Module):
    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        from transformers import (
            SegformerConfig,
            SegformerForImageClassification,
            SegformerForSemanticSegmentation,
        )

        if pretrained:
            # Load only the ImageNet MiT-B0 encoder. The segmentation decoder
            # and one-channel classifier are initialized for this binary task.
            encoder = SegformerForImageClassification.from_pretrained(SEGFORMER_CHECKPOINT)
            config = SegformerConfig.from_pretrained(SEGFORMER_CHECKPOINT)
        else:
            encoder = None
            config = SegformerConfig()
        config.num_labels = 1
        config.id2label = {0: "mushroom_skirt"}
        config.label2id = {"mushroom_skirt": 0}

        self.network = SegformerForSemanticSegmentation(config)
        if encoder is not None:
            self.network.segformer.load_state_dict(encoder.segformer.state_dict())
            del encoder

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        output = self.network(pixel_values=images)
        return F.interpolate(
            output.logits,
            size=images.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )


def build_model(model_name: str = "unet", pretrained: bool = True) -> nn.Module:
    if model_name == "unet":
        return build_unet(pretrained=pretrained)
    if model_name == "segformer_b0":
        return SegFormerBinary(pretrained=pretrained)
    choices = ", ".join(MODEL_NAMES)
    raise ValueError(f"Unsupported model {model_name!r}; choose one of: {choices}")


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def checkpoint_model_name(state: Mapping, checkpoint_path: str | Path) -> str:
    path = Path(checkpoint_path)
    if "config" not in state:
        return "unet"
    config = state["config"]
    if not isinstance(config, Mapping):
        raise ValueError(f"Checkpoint {path} config must be a mapping")
    if "model" not in config:
        return "unet"
    stored_model = config["model"]
    choices = ", ".join(MODEL_NAMES)
    if not isinstance(stored_model, str) or stored_model not in MODEL_NAMES:
        raise ValueError(
            f"Checkpoint {path} config model must be one of: {choices}"
        )
    return stored_model


def load_checkpoint(
    checkpoint_path: str | Path,
    model_name: str,
    device: torch.device,
) -> tuple[nn.Module, dict]:
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    state = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(state, Mapping):
        raise ValueError(f"Checkpoint {path} is not a checkpoint state dict")
    stored_model = checkpoint_model_name(state, path)
    if stored_model != model_name:
        raise ValueError(
            f"Checkpoint {path} contains model {stored_model!r}, "
            f"but {model_name!r} was requested"
        )
    if "model" not in state:
        raise ValueError(f"Checkpoint {path} does not contain a model state dict")
    if not isinstance(state["model"], Mapping):
        raise ValueError(f"Checkpoint {path} contains an invalid model state dict")

    model = build_model(model_name, pretrained=False)
    model.load_state_dict(state["model"])
    model.to(device).eval()
    return model, state


class DiceBCELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.dice = smp.losses.DiceLoss(mode="binary", from_logits=True)
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.bce(logits, targets) + self.dice(logits, targets)
```

The `nvidia/mit-b0` classification checkpoint supplies only the encoder state.
Constructing `SegformerForSemanticSegmentation` from the edited config ensures
that the decoder and one-channel classifier are not imported from ADE20K.

- [ ] **Step 2: Run the model contract tests**

Run:

```bash
uv run pytest tests/test_model.py -q
```

Expected result: both parameterized model tests and the unsupported-name test pass. The first SegFormer run may download and cache `nvidia/mit-b0`; random initialization is not an acceptable substitute.

- [ ] **Step 3: Run a direct model smoke check**

Run:

```bash
PYTHONPATH=src uv run python -c "import torch; from model import build_model, count_parameters; m=build_model('segformer_b0').eval(); x=torch.randn(1,3,512,512); y=m(x); print(tuple(y.shape), count_parameters(m))"
```

Expected result: output shape `(1, 1, 512, 512)` and a finite parameter count. This command must execute with the repo environment and CUDA-capable PyTorch, even though the direct tensor defaults to CPU.

## Task 4: Add Model-Aware Training Metadata and Safe Output Defaults

**Files:**
- Create: `tests/test_train.py`
- Modify: `src/train.py`

- [ ] **Step 1: Write the failing output-directory tests**

Create `tests/test_train.py` with:

```python
from pathlib import Path

from train import resolve_run_dir


def test_unet_default_keeps_existing_paths():
    assert resolve_run_dir(None, "checkpoints", "unet") == Path("checkpoints")


def test_new_model_default_gets_a_private_path():
    assert resolve_run_dir(None, "checkpoints", "segformer_b0") == Path("checkpoints/segformer_b0")


def test_explicit_path_wins_for_any_model():
    assert resolve_run_dir("runs/custom", "checkpoints", "segformer_b0") == Path("runs/custom")
```

- [ ] **Step 2: Run the focused training tests and verify the helper is missing**

Run:

```bash
uv run pytest tests/test_train.py -q
```

Expected result before implementation: import failure because `resolve_run_dir` does not exist.

- [ ] **Step 3: Add model selection, directory resolution, and timing to `src/train.py`**

Make these exact changes:

```python
import time
```

Import the model constants and factory:

```python
from model import MODEL_NAMES, DiceBCELoss, build_model
```

Add this helper before `train`:

```python
def resolve_run_dir(value: str | None, base: str, model_name: str) -> Path:
    if value:
        return Path(value)
    return Path(base) if model_name == "unet" else Path(base) / model_name
```

Inside `train(args)`, replace the model construction and path setup with:

```python
    model = build_model(args.model).to(device)
    criterion = DiceBCELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    checkpoint_dir = resolve_run_dir(args.checkpoint_dir, "checkpoints", args.model)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    output_dir = resolve_run_dir(args.output_dir, "outputs", args.model)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_config = vars(args).copy()
    run_config["model"] = args.model
    run_config["checkpoint_dir"] = str(checkpoint_dir)
    run_config["output_dir"] = str(output_dir)
```

Before the epoch loop, initialize:

```python
    best_epoch = None
    train_started = time.perf_counter()
```

Use `run_config` instead of `vars(args)` in each checkpoint state, and set the
best epoch when a new best Dice is saved:

```python
        state = {
            "model": model.state_dict(),
            "epoch": epoch,
            "val_dice": val_dice,
            "config": run_config,
        }
        torch.save(state, checkpoint_dir / "last.pt")
        if val_dice > best_dice:
            best_dice = val_dice
            best_epoch = epoch
            patience_left = args.patience
            torch.save(state, checkpoint_dir / "best.pt")
            print(f"  -> saved new best (dice={best_dice:.4f})")
```

After the loop and before plotting, write run metadata:

```python
    elapsed_seconds = time.perf_counter() - train_started
    summary = {
        "model": args.model,
        "training_seconds": elapsed_seconds,
        "best_epoch": best_epoch,
        "best_val_dice": best_dice,
        "config": run_config,
        "history": history,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
```

Change the parser options to:

```python
    parser.add_argument("--model", choices=MODEL_NAMES, default="unet")
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--output-dir", default=None)
```

Leave all existing defaults for image size, batch size, epochs, learning rate,
patience, workers, and seed unchanged. The no-argument UNet command therefore
continues to use `checkpoints/` and `outputs/`, while a no-path SegFormer run
uses private model directories.

Use shared strict validators from `src/utils.py` for integer fields, finite real
fields, and the NumPy-compatible seed range. Validate arguments and split lists
before seeding, constructing loaders, or creating output directories. Serialize
the summary with `allow_nan=False` and reject an empty validation loader.

- [ ] **Step 4: Run the training helper tests**

Run:

```bash
uv run pytest tests/test_train.py -q
```

Expected result: all three tests pass.

- [ ] **Step 5: Check the training CLI without starting a run**

Run:

```bash
uv run python src/train.py --help
```

Expected result: help lists `--model {unet,segformer_b0}`, and no model-specific output directory is created by the help command.

## Task 5: Make Inference Model-Aware Without Breaking UNet Defaults

**Files:**
- Create: `tests/test_predict.py`
- Modify: `src/predict.py`

- [ ] **Step 1: Write the failing mismatch-protection test**

Create `tests/test_predict.py` with:

```python
import pytest
import torch

from predict import load_model


def test_load_model_rejects_checkpoint_for_a_different_architecture(tmp_path):
    checkpoint = tmp_path / "wrong.pt"
    torch.save(
        {
            "model": {},
            "config": {"model": "segformer_b0"},
        },
        checkpoint,
    )

    with pytest.raises(ValueError, match="contains model"):
        load_model(checkpoint, torch.device("cpu"), "unet")
```

- [ ] **Step 2: Run the focused test and verify it fails because the loader has no model argument**

Run:

```bash
uv run pytest tests/test_predict.py -q
```

Expected result before implementation: failure because `load_model` does not accept the third model argument.

- [ ] **Step 3: Delegate checkpoint loading to `model.load_checkpoint`**

Change the imports in `src/predict.py` to:

```python
from model import MODEL_NAMES, load_checkpoint
```

Replace `load_model` with:

```python
def load_model(
    checkpoint_path: str,
    device: torch.device,
    model_name: str = "unet",
) -> torch.nn.Module:
    model, state = load_checkpoint(checkpoint_path, model_name, device)
    print(
        f"Loaded {checkpoint_path} (model={model_name}, "
        f"epoch={state.get('epoch')}, val_dice={state.get('val_dice', 0):.4f})"
    )
    return model
```

Add the parser option and model-aware default checkpoint:

```python
    parser.add_argument("--model", choices=MODEL_NAMES, default="unet")
    parser.add_argument("--checkpoint", default=None)
```

Immediately after parsing arguments, resolve:

```python
    checkpoint = args.checkpoint or (
        "checkpoints/best.pt" if args.model == "unet" else "checkpoints/segformer_b0/best.pt"
    )
```

Call the loader with `load_model(checkpoint, device, args.model)`. Keep all
image preprocessing, thresholding, and output naming unchanged.

- [ ] **Step 4: Run the inference test and a legacy load check**

Run:

```bash
uv run pytest tests/test_predict.py -q
uv run python src/predict.py --input data/processed/images/pb0001.jpg --checkpoint checkpoints/best.pt
```

Expected result: the test passes, and the existing UNet checkpoint still writes
one mask and one overlay under the default prediction output directory.

## Task 6: Add the Comparison Command and Its Report Contract

**Files:**
- Create: `tests/test_compare.py`
- Create: `src/compare.py`

- [ ] **Step 1: Write the failing report-format test**

Create `tests/test_compare.py` with:

```python
from compare import render_report


def test_report_contains_metrics_and_unavailable_historical_duration():
    metrics = {
        "dataset": {"validation_count": 20, "threshold": 0.5},
        "models": {
            "unet": {
                "mean_loss": 0.123456,
                "mean_dice": 0.88,
                "mean_iou": 0.80,
                "parameter_count": 24_436_369,
                "best_epoch": 17,
                "checkpoint_val_dice": 0.889901,
                "training_seconds": None,
                "inference_ms_per_image": 3.2,
            },
            "segformer_b0": {
                "mean_loss": 0.234567,
                "mean_dice": 0.86,
                "mean_iou": 0.76,
                "parameter_count": 3_700_000,
                "best_epoch": 12,
                "checkpoint_val_dice": 0.823456,
                "training_seconds": 42.0,
                "inference_ms_per_image": 2.1,
            },
        },
    }

    report = render_report(metrics)

    assert "0.8800" in report
    assert "0.8600" in report
    assert "not recorded" in report
    assert "20" in report
```

- [ ] **Step 2: Run the report test and verify the renderer is missing**

Run:

```bash
uv run pytest tests/test_compare.py -q
```

Expected result before implementation: import failure because `src/compare.py`
does not exist.

- [ ] **Step 3: Implement `src/compare.py` with deterministic validation evaluation**

Implement these functions with the stated signatures:

```python
def render_report(metrics: dict) -> str:
    """Render the comparison metrics as a concise Markdown report."""


def evaluate_model(
    model_name: str,
    checkpoint_path: Path,
    data_root: Path,
    names: list[str],
    img_size: int,
    threshold: float,
    output_dir: Path,
    device: torch.device,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Evaluate one checkpoint and return metrics plus original-size masks."""


def write_comparison_panels(
    data_root: Path,
    names: list[str],
    unet_masks: dict[str, np.ndarray],
    segformer_masks: dict[str, np.ndarray],
    output_dir: Path,
) -> None:
    """Write side-by-side input, ground truth, and model overlays."""
```

The implementation must follow this concrete algorithm:

1. Validate that every requested validation image and mask exists, is readable, and
   matches the image dimensions. Raise `FileNotFoundError` with the first missing path
   instead of allowing broken or missing-mask data to be hidden by dataset handling.
   Readable, dimension-matched all-zero masks are valid; missing, unreadable, or
   dimension-mismatched masks must be rejected.
2. Build `MushroomSegDataset(data_root, names, get_val_transform(img_size))` and
   a non-shuffled `DataLoader` with `batch_size=1` and `num_workers=0`. Batch size
   one preserves the name-to-prediction mapping and makes per-image inference
   timing unambiguous.
3. Call `load_checkpoint(checkpoint_path, model_name, device)`, retain the
   returned state metadata, and count parameters with `count_parameters`.
4. Run one unmeasured warm-up inference on the first validation image. For each
   validation image, synchronize CUDA before and after `model(images)`, measure
   `time.perf_counter()` around that forward pass, and compute the current
   project Dice, IoU, and Dice+BCE loss from the 512x512 tensors.
5. Average the per-image scores and timing. Return `mean_loss`, `mean_dice`,
   `mean_iou`, `parameter_count`, `best_epoch`, `checkpoint_val_dice`, and
   `inference_ms_per_image`. Raise `ValueError` when zero images are evaluated.
6. Resize each predicted binary mask back to its source image dimensions with
   nearest-neighbor interpolation. Save `<stem>_mask.png` and
   `<stem>_overlay.jpg` under `outputs/comparison/<model_name>/`, and return the
   original-size masks for panel creation.
7. `write_comparison_panels` must write one JPEG per validation name under
   `outputs/comparison/panels/`. Each panel must contain labeled, equal-height
   columns for input, ground truth, UNet overlay, and SegFormer overlay.
8. The command must read `outputs/segformer_b0/summary.json` when present and
   put its finite `training_seconds` into the SegFormer result. The existing
   UNet result must use JSON `null` for training duration because its historical
   duration was not recorded.
9. Write `metrics.json` with the dataset settings and both model result dicts,
   then write `report.md` using `render_report(metrics)`.

`render_report` must include a table with model name, Dice, IoU, parameter
count, best epoch, training time, and inference milliseconds per image. Format
floating metrics to four decimals, parameter counts with separators, and render
`None` training time exactly as `not recorded`. Include a note that results are
from the validation split only and that UNet training duration is unavailable.

Use these CLI options:

```python
    parser.add_argument("--data-root", default="data/processed")
    parser.add_argument("--unet-checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--segformer-checkpoint", default="checkpoints/segformer_b0/best.pt")
    parser.add_argument("--segformer-summary", default="outputs/segformer_b0/summary.json")
    parser.add_argument("--output-dir", default="outputs/comparison")
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--threshold", type=float, default=0.5)
```

The command must reject an empty `valid` list before creating a successful
report and must use `torch.device("cuda" if torch.cuda.is_available() else
"cpu")` consistently for both models.

- [ ] **Step 4: Run the report unit test**

Run:

```bash
uv run pytest tests/test_compare.py -q
```

Expected result: the renderer test passes without downloading a model.

## Task 7: Run the Full Unit and Static Verification Suite

**Files:**
- Test: `tests/conftest.py`
- Test: `tests/test_model.py`
- Test: `tests/test_train.py`
- Test: `tests/test_predict.py`
- Test: `tests/test_compare.py`

- [ ] **Step 1: Run all project tests**

Run:

```bash
uv run pytest -q
```

Expected result: all newly added tests pass. Existing third-party tests are not
part of this repository and should not be collected from `.venv`.

- [ ] **Step 2: Compile all application modules**

Run:

```bash
uv run python -m compileall src
```

Expected result: every file in `src/` compiles without a syntax error.

- [ ] **Step 3: Verify the existing UNet checkpoint can be loaded through the shared loader**

Run:

```bash
PYTHONPATH=src uv run python -c "import torch; from model import load_checkpoint; m,s=load_checkpoint('checkpoints/best.pt','unet',torch.device('cpu')); print(type(m).__name__, s['epoch'], s['val_dice'])"
```

Expected result: the command prints the UNet class name, epoch 17, and its
recorded validation Dice near 0.8820.

## Task 8: Update the README with the Reproducible Experiment Commands

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Add the dependency and model notes**

Document that the old NVlabs repository uses legacy MMSegmentation/mmcv
dependencies, while this project uses the current Transformers implementation
of the same SegFormer architecture with NVIDIA's `nvidia/mit-b0` encoder.

- [ ] **Step 2: Add exact training and comparison commands**

Add this command block:

```bash
# Install into this project environment
uv add transformers
uv add --dev pytest

# Train SegFormer-B0 with the same budget recorded in the existing UNet checkpoint
uv run python src/train.py \
  --model segformer_b0 \
  --epochs 20 \
  --batch-size 8 \
  --lr 1e-4 \
  --patience 15 \
  --img-size 512 \
  --num-workers 4 \
  --seed 42

# Compare the existing UNet checkpoint with SegFormer-B0
uv run python src/compare.py

# Run SegFormer inference on a new image
uv run python src/predict.py \
  --model segformer_b0 \
  --input 香菇照片/pb0207.jpg \
  --output-dir outputs/predictions/segformer_b0
```

Explain that the default SegFormer paths are `checkpoints/segformer_b0/` and
`outputs/segformer_b0/`, while the existing no-argument UNet paths remain
unchanged. List the comparison artifacts under `outputs/comparison/` and state
that the report uses the 20-image validation set, not an independent test set.

- [ ] **Step 3: Check the documented command syntax**

Run:

```bash
uv run python src/train.py --help
uv run python src/compare.py --help
uv run python src/predict.py --help
```

Expected result: all three help commands exit successfully and expose the
documented options.

## Task 9: Execute the SegFormer Experiment and Generate the Comparison

**Files:**
- Create ignored runtime artifacts: `checkpoints/segformer_b0/`, `outputs/segformer_b0/`, `outputs/comparison/`

- [ ] **Step 1: Run a one-epoch end-to-end smoke test in isolated output paths**

Run:

```bash
uv run python src/train.py \
  --model segformer_b0 \
  --epochs 1 \
  --batch-size 2 \
  --num-workers 0 \
  --checkpoint-dir checkpoints/segformer_b0_smoke \
  --output-dir outputs/segformer_b0_smoke
```

Expected result: one epoch completes on CPU or CUDA, `best.pt`, `last.pt`,
`summary.json`, and `training_curves.png` exist under the smoke-test paths, and
the summary contains finite `training_seconds`.

- [ ] **Step 2: Run the agreed 20-epoch SegFormer experiment**

Run:

```bash
uv run python src/train.py \
  --model segformer_b0 \
  --epochs 20 \
  --batch-size 8 \
  --lr 1e-4 \
  --patience 15 \
  --img-size 512 \
  --num-workers 4 \
  --seed 42 \
  --checkpoint-dir checkpoints/segformer_b0 \
  --output-dir outputs/segformer_b0
```

Expected result: training completes or early-stops, and
`checkpoints/segformer_b0/best.pt` is loadable with
`load_checkpoint(..., "segformer_b0", ...)`. The run must not overwrite
`checkpoints/best.pt` or `outputs/training_curves.png`.

- [ ] **Step 3: Generate the numerical and visual comparison**

Run:

```bash
uv run python src/compare.py \
  --unet-checkpoint checkpoints/best.pt \
  --segformer-checkpoint checkpoints/segformer_b0/best.pt \
  --segformer-summary outputs/segformer_b0/summary.json \
  --output-dir outputs/comparison
```

Expected result: the command evaluates all 20 validation images and creates:

```text
outputs/comparison/metrics.json
outputs/comparison/report.md
outputs/comparison/unet/*_mask.png
outputs/comparison/unet/*_overlay.jpg
outputs/comparison/segformer_b0/*_mask.png
outputs/comparison/segformer_b0/*_overlay.jpg
outputs/comparison/panels/*.jpg
```

- [ ] **Step 4: Verify artifacts and finite metrics**

Run:

```bash
uv run python -c "import json, math; from pathlib import Path; p=Path('outputs/comparison/metrics.json'); data=json.loads(p.read_text()); assert data['dataset']['validation_count'] == 20; assert all(math.isfinite(data['models'][name]['mean_dice']) and math.isfinite(data['models'][name]['mean_iou']) for name in ('unet','segformer_b0')); print(data['models'])"
```

Expected result: the command prints both model result dictionaries without an
assertion failure. Inspect `outputs/comparison/report.md` and at least one panel
to ensure labels and overlays correspond to the same input image.

- [ ] **Step 5: Run the final complete test suite after the experiment**

Run:

```bash
uv run pytest -q
uv run python -m compileall src
```

Expected result: all tests pass and the source compiles after the actual model
run.

## Plan Self-Review

- Dependency installation is explicitly performed with `uv add` in the current
  project environment.
- SegFormer uses the approved B0/Hugging Face approach and copies only the
  ImageNet encoder, not an ADE20K head.
- Existing UNet training/prediction defaults and artifacts remain intact.
- The agreed 20-epoch configuration is used for the new SegFormer run.
- The comparison recomputes validation metrics, reports parameter count and
  inference timing, records SegFormer training duration, and renders the missing
  historical UNet duration as `not recorded`.
- Unit tests precede each application-code change, followed by static checks,
  an isolated smoke run, the full run, and artifact validation.
- No placeholder requirements remain; the only intentionally unavailable value
  is the historical UNet training duration, which is explicitly represented.
