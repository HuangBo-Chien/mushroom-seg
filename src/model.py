from collections.abc import Mapping
from pathlib import Path

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F


MODEL_NAMES = ("unet", "segformer_b0")
SEGFORMER_CHECKPOINT = "nvidia/mit-b0"


def checkpoint_model_name(state: Mapping, checkpoint_path: str | Path) -> str:
    """Return a checkpoint's model name using the legacy UNet fallback."""
    path = Path(checkpoint_path)
    if not isinstance(state, Mapping):
        raise ValueError(f"Checkpoint {path} is not a checkpoint state dict")
    if "config" not in state:
        return "unet"
    config = state["config"]
    if not isinstance(config, Mapping):
        raise ValueError(f"Checkpoint {path} config must be a mapping")
    if "model" not in config:
        return "unet"
    model_name = config["model"]
    choices = ", ".join(MODEL_NAMES)
    if not isinstance(model_name, str):
        raise ValueError(f"Checkpoint {path} config model must be a string; choose one of: {choices}")
    if model_name not in MODEL_NAMES:
        raise ValueError(
            f"Checkpoint {path} config model {model_name!r} is unsupported; "
            f"choose one of: {choices}"
        )
    return model_name


def default_model_dir(base: str | Path, model_name: str) -> Path:
    base_path = Path(base)
    return base_path if model_name == "unet" else base_path / model_name


def default_checkpoint_path(model_name: str, base: str | Path = "checkpoints") -> Path:
    return default_model_dir(base, model_name) / "best.pt"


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
            config = SegformerConfig.from_pretrained(SEGFORMER_CHECKPOINT)
            encoder = SegformerForImageClassification.from_pretrained(SEGFORMER_CHECKPOINT)
        else:
            config = SegformerConfig()
            encoder = None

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


def load_checkpoint(
    checkpoint_path: str | Path,
    model_name: str,
    device: torch.device,
    checkpoint_state: Mapping | None = None,
) -> tuple[nn.Module, Mapping]:
    try:
        path = Path(checkpoint_path)
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError(f"Could not read checkpoint: {checkpoint_path}") from exc

    if checkpoint_state is None:
        try:
            is_file = path.is_file()
        except OSError as exc:
            raise ValueError(f"Could not read checkpoint: {path}") from exc
        if not is_file:
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        try:
            state = torch.load(path, map_location=device, weights_only=True)
        except Exception as exc:
            raise ValueError(f"Could not read checkpoint: {path}") from exc
    else:
        state = checkpoint_state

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
    model_state = state["model"]
    if not isinstance(model_state, Mapping):
        raise ValueError(f"Checkpoint {path} contains an invalid model state dict")

    model = build_model(model_name, pretrained=False)
    model.load_state_dict(model_state)
    model.to(device).eval()
    return model, state


class DiceBCELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.dice = smp.losses.DiceLoss(mode="binary", from_logits=True)
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.bce(logits, targets) + self.dice(logits, targets)
