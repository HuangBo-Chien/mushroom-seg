import math
import random
from numbers import Integral, Real
from pathlib import Path

import numpy as np
import torch

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

WORKSPACE = "s-workspace-wgwoa"
PROJECT = "-eovuc"


def validate_int_range(
    value: object,
    name: str,
    minimum: int | None = None,
    maximum: int | None = None,
    *,
    error_message: str | None = None,
) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(error_message or f"{name} must be an integer")
    if minimum is not None and value < minimum:
        if error_message:
            raise ValueError(error_message)
        message = f"{name} must be non-negative" if minimum == 0 else f"{name} must be at least {minimum}"
        raise ValueError(message)
    if maximum is not None and value > maximum:
        if error_message:
            raise ValueError(error_message)
        raise ValueError(f"{name} must be at most {maximum}")


def validate_real_range(
    value: object,
    name: str,
    minimum: Real | None = None,
    maximum: Real | None = None,
    *,
    minimum_inclusive: bool = True,
    maximum_inclusive: bool = True,
    error_message: str | None = None,
) -> None:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(error_message or _real_range_message(name, minimum, maximum, minimum_inclusive, maximum_inclusive))
    below_minimum = minimum is not None and (
        value < minimum or (not minimum_inclusive and value == minimum)
    )
    above_maximum = maximum is not None and (
        value > maximum or (not maximum_inclusive and value == maximum)
    )
    if below_minimum or above_maximum:
        raise ValueError(error_message or _real_range_message(name, minimum, maximum, minimum_inclusive, maximum_inclusive))


def _real_range_message(
    name: str,
    minimum: Real | None,
    maximum: Real | None,
    minimum_inclusive: bool,
    maximum_inclusive: bool,
) -> str:
    if minimum is not None and maximum is not None:
        if minimum_inclusive and maximum_inclusive:
            description = f"between {minimum} and {maximum}"
        else:
            lower = f"at least {minimum}" if minimum_inclusive else f"greater than {minimum}"
            upper = f"at most {maximum}" if maximum_inclusive else f"less than {maximum}"
            description = f"{lower} and {upper}"
    elif minimum is not None:
        description = f"at least {minimum}" if minimum_inclusive else f"greater than {minimum}"
    elif maximum is not None:
        description = f"at most {maximum}" if maximum_inclusive else f"less than {maximum}"
    else:
        return f"{name} must be finite"
    return f"{name} must be finite and {description}"


def validate_dataset_names(names: object, split_name: str = "dataset") -> list[str]:
    if type(names) is not list:
        raise ValueError(f"{split_name} must be a list")
    if not names:
        raise ValueError(f"{split_name} must not be empty")

    seen_names: set[str] = set()
    for name in names:
        if not isinstance(name, str) or not name:
            raise ValueError(f"{split_name} names must be non-empty strings")
        if any(character.isspace() for character in name):
            raise ValueError(f"{split_name} names must not contain whitespace: {name!r}")
        if "\x00" in name:
            raise ValueError(f"{split_name} name contains a NUL character: {name!r}")
        if name in seen_names:
            raise ValueError(f"duplicate {split_name} name: {name!r}")
        seen_names.add(name)

        path = Path(name)
        if (
            name in {".", ".."}
            or path.is_absolute()
            or path.name != name
            or "/" in name
            or "\\" in name
        ):
            raise ValueError(f"{split_name} name must be a simple relative name: {name!r}")
        if path.suffix:
            raise ValueError(f"{split_name} name must not have a suffix: {name!r}")

    return names


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def dice_coef(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-7) -> float:
    pred = pred.bool()
    target = target.bool()
    intersection = (pred & target).sum()
    return float((2.0 * intersection + eps) / (pred.sum() + target.sum() + eps))


def iou_coef(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-7) -> float:
    pred = pred.bool()
    target = target.bool()
    intersection = (pred & target).sum()
    union = (pred | target).sum()
    return float((intersection + eps) / (union + eps))


def overlay_mask(image_rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.45, color=(0, 255, 0)) -> np.ndarray:
    overlay = image_rgb.astype(np.float32).copy()
    m = mask > 0
    for c in range(3):
        overlay[..., c][m] = overlay[..., c][m] * (1 - alpha) + color[c] * alpha
    return overlay.clip(0, 255).astype(np.uint8)
