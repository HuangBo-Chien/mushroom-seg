import argparse
import json
import math
import os
import shutil
import tempfile
import time
from collections.abc import Mapping
from numbers import Integral, Real
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import MushroomSegDataset, get_val_transform
from model import DiceBCELoss, checkpoint_model_name, count_parameters, load_checkpoint
from utils import (
    dice_coef,
    iou_coef,
    overlay_mask,
    validate_dataset_names,
    validate_int_range,
    validate_real_range,
)


def _validate_compare_args(img_size: int, threshold: float) -> None:
    validate_int_range(img_size, "img_size", 1)
    validate_real_range(threshold, "threshold", 0, 1)


def _validate_names(names: list[str]) -> list[str]:
    names = validate_dataset_names(names, "validation split")
    seen_stems: dict[str, str] = {}
    for name in names:
        path = Path(name)
        stem = path.stem
        stem_key = stem.casefold()
        previous = seen_stems.get(stem_key)
        if previous is not None:
            raise ValueError(
                f"output stem collision between validation names {previous!r} and {name!r}"
            )
        seen_stems[stem_key] = name

    return names


def _validation_paths(data_root: Path, name: str) -> tuple[Path, Path]:
    return (
        data_root / "images" / f"{name}.jpg",
        data_root / "masks" / f"{name}_mask.png",
    )


def _validate_validation_files(data_root: Path, names: list[str]) -> None:
    for name in names:
        image_path, mask_path = _validation_paths(data_root, name)
        if not image_path.is_file():
            raise FileNotFoundError(f"Validation image not found: {image_path}")
        if not mask_path.is_file():
            raise FileNotFoundError(f"Validation mask not found: {mask_path}")


def _read_rgb_image(image_path: Path) -> np.ndarray:
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Could not read validation image: {image_path}")
    if bgr.ndim != 3 or bgr.shape[2] != 3 or not bgr.shape[0] or not bgr.shape[1]:
        raise ValueError(f"Validation image has an invalid shape: {image_path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _read_ground_truth(mask_path: Path, size: tuple[int, int]) -> np.ndarray:
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Could not read validation mask: {mask_path}")
    if mask.ndim != 2 or not mask.shape[0] or not mask.shape[1]:
        raise ValueError(f"Validation mask has an invalid shape: {mask_path}")
    width, height = size
    if mask.shape != (height, width):
        actual_height, actual_width = mask.shape
        raise ValueError(
            f"Image/mask dimensions mismatch for {mask_path}: "
            f"expected {height}x{width}, got {actual_height}x{actual_width}"
        )
    mask = (mask > 127).astype(np.uint8) * 255
    return mask


def _read_validation_assets(
    data_root: Path,
    names: list[str],
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    assets: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name in names:
        image_path, mask_path = _validation_paths(data_root, name)
        rgb = _read_rgb_image(image_path)
        height, width = rgb.shape[:2]
        ground_truth = _read_ground_truth(mask_path, (width, height))
        assets[name] = (rgb, ground_truth)
    return assets


def _finite_float(value: object, field: str) -> float:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(f"{field} must be a scalar")
        value = value.detach().cpu().item()
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{field} must be a finite real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite")
    return result


def _nonnegative_float(value: object, field: str) -> float:
    result = _finite_float(value, field)
    if result < 0:
        raise ValueError(f"{field} must be non-negative")
    return result


def _bounded_float(value: object, field: str, minimum: float = 0.0, maximum: float = 1.0) -> float:
    result = _finite_float(value, field)
    if result < minimum or result > maximum:
        raise ValueError(f"{field} must be between {minimum} and {maximum}")
    return result


def _checkpoint_metadata(state: Mapping, checkpoint_path: Path) -> tuple[int, float]:
    if "epoch" not in state:
        raise ValueError(f"Checkpoint {checkpoint_path} is missing epoch metadata")
    epoch = state["epoch"]
    if isinstance(epoch, bool) or not isinstance(epoch, Integral) or epoch < 1:
        raise ValueError(f"Checkpoint {checkpoint_path} epoch must be at least 1")
    if "val_dice" not in state:
        raise ValueError(f"Checkpoint {checkpoint_path} is missing val_dice metadata")
    checkpoint_val_dice = _bounded_float(state["val_dice"], "checkpoint val_dice")
    return int(epoch), checkpoint_val_dice


def _load_checkpoint_state(checkpoint_path: Path) -> Mapping:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    try:
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"Could not read checkpoint: {checkpoint_path}") from exc
    if not isinstance(state, Mapping):
        raise ValueError(f"Checkpoint {checkpoint_path} is not a checkpoint state dict")
    return state


def _validate_checkpoint_for_comparison(checkpoint_path: Path, model_name: str) -> Mapping:
    state = _load_checkpoint_state(checkpoint_path)
    stored_model = checkpoint_model_name(state, checkpoint_path)
    if stored_model != model_name:
        raise ValueError(
            f"Checkpoint {checkpoint_path} contains model {stored_model!r}, "
            f"but {model_name!r} was requested"
        )
    if "model" not in state:
        raise ValueError(f"Checkpoint {checkpoint_path} does not contain a model state dict")
    if not isinstance(state["model"], Mapping):
        raise ValueError(f"Checkpoint {checkpoint_path} contains an invalid model state dict")
    _checkpoint_metadata(state, checkpoint_path)
    return state


def _synchronize_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _write_image(path: Path, image: np.ndarray, kind: str) -> None:
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Failed to write {kind} to {path}")


def _validate_logits(
    logits: object,
    images: torch.Tensor,
    model_name: str,
    image_name: str,
) -> torch.Tensor:
    if not isinstance(logits, torch.Tensor):
        raise ValueError(f"Model {model_name} returned a non-tensor output for {image_name}")
    if logits.ndim != 4 or logits.shape[0] != images.shape[0]:
        raise ValueError(f"Model {model_name} returned invalid logits batch for {image_name}")
    if logits.shape[1] != 1:
        raise ValueError(f"Model {model_name} returned invalid logits channel count for {image_name}")
    expected_spatial = tuple(images.shape[-2:])
    if tuple(logits.shape[-2:]) != expected_spatial:
        raise ValueError(f"Model {model_name} returned invalid logits spatial shape for {image_name}")
    if not torch.isfinite(logits).all().item():
        raise ValueError(f"Model {model_name} produced non-finite logits for {image_name}")
    return logits


def _validate_input_batch(images: torch.Tensor, image_name: str) -> None:
    if images.ndim != 4 or images.shape[0] != 1 or images.shape[1] != 3:
        raise ValueError(f"Validation image batch has an invalid shape for {image_name}")
    if not torch.isfinite(images).all().item():
        raise ValueError(f"Validation image tensor for {image_name} contains non-finite values")


def _validate_target_batch(target_masks: torch.Tensor, images: torch.Tensor, image_name: str) -> None:
    expected = (images.shape[0], 1, images.shape[2], images.shape[3])
    if tuple(target_masks.shape) != expected:
        raise ValueError(f"Validation mask tensor has an invalid shape for {image_name}")
    if not torch.isfinite(target_masks).all().item():
        raise ValueError(f"Validation mask tensor for {image_name} contains non-finite values")


@torch.no_grad()
def evaluate_model(
    model_name: str,
    checkpoint_path: Path,
    data_root: Path,
    names: list[str],
    img_size: int,
    threshold: float,
    output_dir: Path,
    device: torch.device,
    checkpoint_state: Mapping | None = None,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Evaluate one checkpoint and return metrics plus original-size masks."""
    _validate_compare_args(img_size, threshold)
    data_root = Path(data_root)
    checkpoint_path = Path(checkpoint_path)
    output_dir = Path(output_dir)
    names = _validate_names(names)
    _validate_validation_files(data_root, names)
    assets = _read_validation_assets(data_root, names)
    if checkpoint_state is None:
        checkpoint_state = _validate_checkpoint_for_comparison(checkpoint_path, model_name)

    dataset = MushroomSegDataset(data_root, names, get_val_transform(img_size))
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    model, state = load_checkpoint(
        checkpoint_path,
        model_name,
        device,
        checkpoint_state=checkpoint_state,
    )
    if not isinstance(state, Mapping):
        raise ValueError(f"Checkpoint {checkpoint_path} did not return metadata")
    best_epoch, checkpoint_val_dice = _checkpoint_metadata(state, checkpoint_path)
    parameter_count = count_parameters(model)
    if isinstance(parameter_count, bool) or not isinstance(parameter_count, Integral) or parameter_count < 0:
        raise ValueError(f"Parameter count for {model_name} must be a non-negative integer")

    model.eval()
    criterion = DiceBCELoss()
    model_output_dir = output_dir / model_name
    model_output_dir.mkdir(parents=True, exist_ok=True)

    try:
        first_images, _ = next(iter(loader))
    except StopIteration as exc:
        raise ValueError("No validation images were evaluated") from exc
    first_images = first_images.to(device)
    _validate_input_batch(first_images, names[0])
    _validate_logits(model(first_images), first_images, model_name, f"warmup/{names[0]}")

    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0
    total_time = 0.0
    evaluated = 0
    masks: dict[str, np.ndarray] = {}

    for index, (images, target_masks) in enumerate(loader):
        if index >= len(names):
            raise ValueError("Validation loader returned more images than requested")
        name = names[index]
        images = images.to(device)
        target_masks = target_masks.to(device)
        _validate_input_batch(images, name)
        _validate_target_batch(target_masks, images, name)

        _synchronize_cuda(device)
        started = time.perf_counter()
        logits = model(images)
        _synchronize_cuda(device)
        elapsed = _nonnegative_float(
            (time.perf_counter() - started) * 1000.0,
            f"inference time for {name}",
        )
        logits = _validate_logits(logits, images, model_name, name)

        loss = _nonnegative_float(criterion(logits, target_masks), f"loss for {name}")
        predictions = (torch.sigmoid(logits) > threshold).float()
        dice = _bounded_float(dice_coef(predictions, target_masks), f"Dice for {name}")
        iou = _bounded_float(iou_coef(predictions, target_masks), f"IoU for {name}")

        rgb = assets[name][0]
        original_height, original_width = rgb.shape[:2]
        predicted_mask = predictions[0, 0].detach().cpu().numpy().astype(np.uint8) * 255
        predicted_mask = cv2.resize(
            predicted_mask,
            (original_width, original_height),
            interpolation=cv2.INTER_NEAREST,
        )
        predicted_mask = (predicted_mask > 0).astype(np.uint8) * 255
        masks[name] = predicted_mask

        mask_path = model_output_dir / f"{name}_mask.png"
        _write_image(mask_path, predicted_mask, "mask")
        overlay = overlay_mask(rgb, predicted_mask)
        overlay_path = model_output_dir / f"{name}_overlay.jpg"
        _write_image(overlay_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR), "overlay")

        total_loss += loss
        total_dice += dice
        total_iou += iou
        total_time += elapsed
        evaluated += 1

    if evaluated == 0:
        raise ValueError("No validation images were evaluated")
    if evaluated != len(names):
        raise ValueError(f"Expected {len(names)} validation images but evaluated {evaluated}")

    metrics = {
        "mean_loss": _nonnegative_float(total_loss / evaluated, "mean_loss"),
        "mean_dice": _bounded_float(total_dice / evaluated, "mean_dice"),
        "mean_iou": _bounded_float(total_iou / evaluated, "mean_iou"),
        "parameter_count": int(parameter_count),
        "best_epoch": best_epoch,
        "checkpoint_val_dice": checkpoint_val_dice,
        "inference_ms_per_image": _nonnegative_float(
            total_time / evaluated,
            "inference_ms_per_image",
        ),
    }
    return metrics, masks


def _as_panel_mask(mask: np.ndarray, size: tuple[int, int], name: str) -> np.ndarray:
    if not isinstance(mask, np.ndarray) or mask.ndim != 2:
        raise ValueError(f"Mask for {name} must be a two-dimensional NumPy array")
    if not np.isfinite(mask).all():
        raise ValueError(f"Mask for {name} contains non-finite values")
    mask = (mask > 0).astype(np.uint8) * 255
    width, height = size
    if mask.shape != (height, width):
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    return mask


def _labeled_panel_column(image: np.ndarray, label: str) -> np.ndarray:
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Panel image for {label} must have three channels")
    image = np.ascontiguousarray(image.astype(np.uint8))
    header_height = 32
    column = np.full(
        (image.shape[0] + header_height, image.shape[1], 3),
        255,
        dtype=np.uint8,
    )
    cv2.putText(
        column,
        label,
        (8, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (20, 20, 20),
        1,
        cv2.LINE_AA,
    )
    column[header_height:] = image
    return column


def write_comparison_panels(
    data_root: Path,
    names: list[str],
    unet_masks: dict[str, np.ndarray],
    segformer_masks: dict[str, np.ndarray],
    output_dir: Path,
) -> None:
    """Write side-by-side input, ground truth, and model overlays."""
    data_root = Path(data_root)
    output_dir = Path(output_dir)
    names = _validate_names(names)
    _validate_validation_files(data_root, names)
    for name in names:
        if name not in unet_masks:
            raise ValueError(f"UNet mask is missing for validation image {name}")
        if name not in segformer_masks:
            raise ValueError(f"SegFormer mask is missing for validation image {name}")
    assets = _read_validation_assets(data_root, names)

    panels_dir = output_dir / "panels"
    panels_dir.mkdir(parents=True, exist_ok=True)

    for name in names:
        rgb, ground_truth = assets[name]
        height, width = rgb.shape[:2]
        size = (width, height)
        unet_mask = _as_panel_mask(unet_masks[name], size, f"UNet/{name}")
        segformer_mask = _as_panel_mask(segformer_masks[name], size, f"SegFormer/{name}")

        ground_truth_rgb = cv2.cvtColor(ground_truth, cv2.COLOR_GRAY2RGB)
        unet_overlay = overlay_mask(rgb, unet_mask)
        segformer_overlay = overlay_mask(rgb, segformer_mask)
        columns = [
            _labeled_panel_column(rgb, "Input"),
            _labeled_panel_column(ground_truth_rgb, "Ground Truth"),
            _labeled_panel_column(unet_overlay, "UNet Overlay"),
            _labeled_panel_column(segformer_overlay, "SegFormer Overlay"),
        ]
        panel = np.concatenate(columns, axis=1)
        panel_path = panels_dir / f"{name}.jpg"
        _write_image(panel_path, cv2.cvtColor(panel, cv2.COLOR_RGB2BGR), "comparison panel")


def _format_epoch(value: object, field: str) -> str:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{field} must be at least 1")
    return str(int(value))


def _format_parameter_count(value: object, field: str) -> str:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{field} must be a non-negative integer")
    return f"{int(value):,}"


def _validated_report_metrics(model_name: str, metrics: Mapping) -> dict:
    required = {
        "mean_loss",
        "mean_dice",
        "mean_iou",
        "parameter_count",
        "best_epoch",
        "checkpoint_val_dice",
        "inference_ms_per_image",
    }
    missing = sorted(required.difference(metrics))
    if missing:
        raise ValueError(f"{model_name} metrics are missing: {', '.join(missing)}")
    return {
        "mean_loss": _nonnegative_float(metrics["mean_loss"], f"{model_name}.mean_loss"),
        "mean_dice": _bounded_float(metrics["mean_dice"], f"{model_name}.mean_dice"),
        "mean_iou": _bounded_float(metrics["mean_iou"], f"{model_name}.mean_iou"),
        "parameter_count": _format_parameter_count(
            metrics["parameter_count"],
            f"{model_name}.parameter_count",
        ),
        "best_epoch": _format_epoch(metrics["best_epoch"], f"{model_name}.best_epoch"),
        "checkpoint_val_dice": _bounded_float(
            metrics["checkpoint_val_dice"],
            f"{model_name}.checkpoint_val_dice",
        ),
        "training_seconds": (
            None
            if metrics.get("training_seconds") is None
            else _nonnegative_float(
                metrics["training_seconds"],
                f"{model_name}.training_seconds",
            )
        ),
        "inference_ms_per_image": _nonnegative_float(
            metrics["inference_ms_per_image"],
            f"{model_name}.inference_ms_per_image",
        ),
    }


def render_report(metrics: dict) -> str:
    """Render the comparison metrics as a concise Markdown report."""
    if not isinstance(metrics, Mapping):
        raise ValueError("metrics must be a mapping")
    dataset = metrics.get("dataset")
    models = metrics.get("models")
    if not isinstance(dataset, Mapping) or not isinstance(models, Mapping):
        raise ValueError("metrics must contain dataset and models mappings")
    validation_count = dataset.get("validation_count")
    if (
        isinstance(validation_count, bool)
        or not isinstance(validation_count, Integral)
        or validation_count < 1
    ):
        raise ValueError("validation_count must be a positive integer")
    device = dataset.get("device")
    if device is not None and (not isinstance(device, str) or not device.strip()):
        raise ValueError("device must be a non-empty string")
    if "threshold" in dataset:
        validate_real_range(dataset["threshold"], "threshold", 0, 1)
        threshold = f"{float(dataset['threshold']):.4f}"
    else:
        threshold = None
    if "img_size" in dataset:
        validate_int_range(dataset["img_size"], "img_size", 1)
        img_size = str(int(dataset["img_size"]))
    else:
        img_size = None
    timing_note = (
        f"Timing is a device-synchronized model-forward measurement on {device}, excluding "
        "preprocessing, host/device transfer, postprocessing, and file I/O."
        if device is not None
        else "Timing is a device-synchronized model-forward measurement, excluding "
        "preprocessing, host/device transfer, postprocessing, and file I/O."
    )

    rows = []
    records = {}
    for model_name in ("unet", "segformer_b0"):
        model_metrics = models.get(model_name)
        if not isinstance(model_metrics, Mapping):
            raise ValueError(f"metrics are missing model {model_name}")
        record = _validated_report_metrics(model_name, model_metrics)
        records[model_name] = record
        training = (
            "not recorded"
            if record["training_seconds"] is None
            else f"{record['training_seconds']:.4f}"
        )
        rows.append(
            "| {name} | {dice:.4f} | {iou:.4f} | {loss:.4f} | {checkpoint_dice:.4f} | "
            "{params} | {epoch} | {training} | {inference:.4f} |".format(
                name=model_name,
                dice=record["mean_dice"],
                iou=record["mean_iou"],
                loss=record["mean_loss"],
                checkpoint_dice=record["checkpoint_val_dice"],
                params=record["parameter_count"],
                epoch=record["best_epoch"],
                training=training,
                inference=record["inference_ms_per_image"],
            )
        )

    lines = [
        "# UNet versus SegFormer-B0",
        "",
        f"Validation images: {int(validation_count)}",
        f"The validation set contains {int(validation_count)} images, which is a small sample; "
        "interpret results cautiously.",
    ]
    if device is not None:
        lines.append(f"Evaluation device: {device}")
    if threshold is not None:
        lines.append(f"Threshold: {threshold}")
    if img_size is not None:
        lines.append(f"Evaluation image size: {img_size} x {img_size}")
    lines.extend(
        [
            "",
            "| Model | Dice | IoU | Loss | Checkpoint Dice | Parameters | Best epoch | "
            "Epoch-loop duration (s) | Inference (ms/image) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *rows,
            "",
            "Comparison metrics are mean per-image scores and may differ from training's "
            "batch-weighted aggregation.",
            "Epoch-loop duration includes validation and checkpoint I/O; it excludes setup, "
            "pretrained-weight downloads, plotting, and summary writing.",
            timing_note,
            "",
        ]
    )
    if records["unet"]["training_seconds"] is None:
        lines.append("The historical UNet training duration was not recorded.")
    if records["segformer_b0"]["training_seconds"] is None:
        lines.append(
            "The SegFormer training duration was not recorded because its summary was unavailable."
        )
    lines.extend(
        [
            "",
            "> Results are from the validation split only, not an independent test set.",
            "",
        ]
    )
    return "\n".join(lines)


def _same_path(value: object, expected: Path) -> bool:
    return isinstance(value, str) and Path(value).resolve() == Path(expected).resolve()


def _validate_segformer_summary_config(
    summary_config: Mapping,
    checkpoint_config: Mapping,
    summary_path: Path,
) -> None:
    required_fields = (
        "model",
        "data_root",
        "checkpoint_dir",
        "img_size",
    )
    optional_fields = (
        "output_dir",
        "batch_size",
        "epochs",
        "lr",
        "patience",
        "num_workers",
        "seed",
    )
    path_fields = {"data_root", "checkpoint_dir", "output_dir"}
    for field in (*required_fields, *optional_fields):
        if field not in checkpoint_config:
            if field in required_fields:
                raise ValueError(
                    f"SegFormer checkpoint config is missing {field}: {summary_path}"
                )
            continue
        if field not in summary_config:
            raise ValueError(f"SegFormer summary config is missing {field}: {summary_path}")
        checkpoint_value = checkpoint_config[field]
        summary_value = summary_config[field]
        if field in path_fields:
            matches = (
                isinstance(checkpoint_value, str)
                and isinstance(summary_value, str)
                and Path(checkpoint_value).resolve() == Path(summary_value).resolve()
            )
        elif field == "lr":
            try:
                matches = math.isclose(
                    _finite_float(summary_value, "summary config lr"),
                    _finite_float(checkpoint_value, "checkpoint config lr"),
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                )
            except ValueError:
                matches = False
        else:
            matches = summary_value == checkpoint_value
        if not matches:
            raise ValueError(
                f"SegFormer summary config {field} does not match checkpoint: {summary_path}"
            )


def _read_segformer_training_seconds(
    summary_path: Path,
    *,
    checkpoint_state: Mapping | None = None,
    checkpoint_path: Path | None = None,
    data_root: Path | None = None,
    img_size: int | None = None,
) -> float | None:
    summary_path = Path(summary_path)
    if not summary_path.exists():
        return None
    if not summary_path.is_file():
        raise FileNotFoundError(f"SegFormer summary is not a file: {summary_path}")
    try:
        summary = json.loads(summary_path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid SegFormer summary JSON: {summary_path}") from exc
    if not isinstance(summary, Mapping):
        raise ValueError(f"SegFormer summary must contain an object: {summary_path}")
    if summary.get("model") != "segformer_b0":
        raise ValueError(f"SegFormer summary must identify model segformer_b0: {summary_path}")
    if "training_seconds" not in summary:
        raise ValueError(f"SegFormer summary is missing training_seconds: {summary_path}")

    if checkpoint_state is not None:
        checkpoint_epoch, checkpoint_val_dice = _checkpoint_metadata(
            checkpoint_state,
            checkpoint_path or Path("segformer_b0.pt"),
        )
        summary_epoch = summary.get("best_epoch")
        if (
            isinstance(summary_epoch, bool)
            or not isinstance(summary_epoch, Integral)
            or summary_epoch != checkpoint_epoch
        ):
            raise ValueError(
                f"SegFormer summary best_epoch does not match checkpoint: {summary_path}"
            )
        summary_val_dice = _bounded_float(summary.get("best_val_dice"), "best_val_dice")
        if not math.isclose(summary_val_dice, checkpoint_val_dice, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(
                f"SegFormer summary best_val_dice does not match checkpoint: {summary_path}"
            )
        config = summary.get("config")
        if not isinstance(config, Mapping):
            raise ValueError(f"SegFormer summary config must be an object: {summary_path}")
        if config.get("model") != "segformer_b0":
            raise ValueError(f"SegFormer summary config model is invalid: {summary_path}")
        checkpoint_config = checkpoint_state.get("config")
        if not isinstance(checkpoint_config, Mapping):
            raise ValueError(f"SegFormer checkpoint config must be an object: {summary_path}")
        _validate_segformer_summary_config(config, checkpoint_config, summary_path)
        if checkpoint_path is not None and not _same_path(
            config.get("checkpoint_dir"), Path(checkpoint_path).parent
        ):
            raise ValueError(
                f"SegFormer summary checkpoint_dir does not match checkpoint: {summary_path}"
            )
        if data_root is not None and not _same_path(config.get("data_root"), Path(data_root)):
            raise ValueError(
                f"SegFormer summary data_root does not match comparison data: {summary_path}"
            )
        if img_size is not None and config.get("img_size") != img_size:
            raise ValueError(
                f"SegFormer summary img_size does not match comparison: {summary_path}"
            )
    return _nonnegative_float(summary["training_seconds"], "training_seconds")


def _load_validation_names(data_root: Path) -> list[str]:
    splits_path = data_root / "splits.json"
    if not splits_path.is_file():
        raise FileNotFoundError(f"Splits file not found: {splits_path}")
    try:
        splits = json.loads(splits_path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid splits JSON: {splits_path}") from exc
    if not isinstance(splits, Mapping) or "valid" not in splits:
        raise ValueError(f"Splits file is missing the valid list: {splits_path}")
    valid_names = splits["valid"]
    if not isinstance(valid_names, list):
        raise ValueError(f"Splits valid entry must be a list: {splits_path}")
    valid_names = _validate_names(valid_names)
    _validate_validation_files(data_root, valid_names)
    _read_validation_assets(data_root, valid_names)
    return valid_names


def _remove_path(path: Path) -> None:
    if path.is_symlink():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def _path_present(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def _publish_staging(staging_dir: Path, output_dir: Path) -> None:
    parent = output_dir.parent
    backup_dir: Path | None = None
    moved_existing = False
    try:
        if _path_present(output_dir):
            backup_dir = Path(
                tempfile.mkdtemp(
                    prefix=f".{output_dir.name}.backup-",
                    dir=str(parent),
                )
            )
            backup_dir.rmdir()
            os.replace(output_dir, backup_dir)
            moved_existing = True
        os.replace(staging_dir, output_dir)
    except Exception:
        if moved_existing:
            if _path_present(output_dir):
                _remove_path(output_dir)
            if backup_dir is not None and _path_present(backup_dir):
                os.replace(backup_dir, output_dir)
        raise
    else:
        if backup_dir is not None:
            try:
                _remove_path(backup_dir)
            except Exception:
                if _path_present(output_dir):
                    os.replace(output_dir, staging_dir)
                if _path_present(backup_dir):
                    os.replace(backup_dir, output_dir)
                raise


def _validate_staged_artifacts(staging_dir: Path, names: list[str]) -> None:
    for model_name in ("unet", "segformer_b0"):
        model_dir = staging_dir / model_name
        for name in names:
            for suffix in ("_mask.png", "_overlay.jpg"):
                path = model_dir / f"{name}{suffix}"
                if not path.is_file():
                    raise OSError(f"Missing staged {model_name} artifact: {path}")
    for name in names:
        panel_path = staging_dir / "panels" / f"{name}.jpg"
        if not panel_path.is_file():
            raise OSError(f"Missing staged comparison panel: {panel_path}")
    for filename in ("metrics.json", "report.md"):
        path = staging_dir / filename
        if not path.is_file():
            raise OSError(f"Missing staged comparison report file: {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/processed")
    parser.add_argument("--unet-checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--segformer-checkpoint", default="checkpoints/segformer_b0/best.pt")
    parser.add_argument("--segformer-summary", default="outputs/segformer_b0/summary.json")
    parser.add_argument("--output-dir", default="outputs/comparison")
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    _validate_compare_args(args.img_size, args.threshold)
    data_root = Path(args.data_root)
    valid_names = _load_validation_names(data_root)
    unet_checkpoint = Path(args.unet_checkpoint)
    segformer_checkpoint = Path(args.segformer_checkpoint)
    unet_state = _validate_checkpoint_for_comparison(unet_checkpoint, "unet")
    segformer_state = _validate_checkpoint_for_comparison(segformer_checkpoint, "segformer_b0")
    segformer_training_seconds = _read_segformer_training_seconds(
        Path(args.segformer_summary),
        checkpoint_state=segformer_state,
        checkpoint_path=segformer_checkpoint,
        data_root=data_root,
        img_size=args.img_size,
    )

    output_dir = Path(args.output_dir)
    if _path_present(output_dir) and not output_dir.is_dir() and not output_dir.is_symlink():
        raise ValueError(f"Comparison output path is not a directory: {output_dir}")
    if output_dir.parent.exists() and not output_dir.parent.is_dir():
        raise ValueError(f"Comparison output parent is not a directory: {output_dir.parent}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    staging_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{output_dir.name}.staging-",
            dir=str(output_dir.parent),
        )
    )
    try:
        unet_metrics, unet_masks = evaluate_model(
            "unet",
            unet_checkpoint,
            data_root,
            valid_names,
            args.img_size,
            args.threshold,
            staging_dir,
            device,
            checkpoint_state=unet_state,
        )
        segformer_metrics, segformer_masks = evaluate_model(
            "segformer_b0",
            segformer_checkpoint,
            data_root,
            valid_names,
            args.img_size,
            args.threshold,
            staging_dir,
            device,
            checkpoint_state=segformer_state,
        )
        unet_metrics = dict(unet_metrics)
        segformer_metrics = dict(segformer_metrics)
        unet_metrics["training_seconds"] = None
        segformer_metrics["training_seconds"] = segformer_training_seconds

        write_comparison_panels(
            data_root,
            valid_names,
            unet_masks,
            segformer_masks,
            staging_dir,
        )
        metrics = {
            "dataset": {
                "data_root": str(data_root),
                "validation_count": len(valid_names),
                "img_size": args.img_size,
                "threshold": args.threshold,
                "device": str(device),
            },
            "models": {
                "unet": unet_metrics,
                "segformer_b0": segformer_metrics,
            },
        }
        metrics_json = json.dumps(metrics, indent=2, allow_nan=False)
        (staging_dir / "metrics.json").write_text(metrics_json + "\n")
        (staging_dir / "report.md").write_text(render_report(metrics))
        _validate_staged_artifacts(staging_dir, valid_names)
        _publish_staging(staging_dir, output_dir)
    finally:
        if _path_present(staging_dir):
            _remove_path(staging_dir)


if __name__ == "__main__":
    main()
