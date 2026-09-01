import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from dataset import get_val_transform
from model import MODEL_NAMES, default_checkpoint_path, load_checkpoint
from utils import overlay_mask, validate_int_range, validate_real_range


def validate_predict_args(img_size: int, threshold: float) -> None:
    validate_int_range(img_size, "img_size", 1, error_message="img_size must be a positive integer")
    validate_real_range(
        threshold,
        "threshold",
        0,
        1,
        error_message="threshold must be finite and between 0 and 1",
    )


def load_model(
    checkpoint_path: str | Path,
    device: torch.device,
    model_name: str = "unet",
) -> torch.nn.Module:
    model, state = load_checkpoint(checkpoint_path, model_name, device)
    print(
        f"Loaded {checkpoint_path} (model={model_name}, "
        f"epoch={state.get('epoch')}, val_dice={state.get('val_dice', 0):.4f})"
    )
    return model


@torch.no_grad()
def predict_image(
    model,
    image_path: str | Path,
    img_size: int,
    threshold: float,
    device: torch.device,
):
    validate_predict_args(img_size, threshold)
    model.eval()
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(image_path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    orig_h, orig_w = rgb.shape[:2]

    tensor = get_val_transform(img_size)(image=rgb)["image"].unsqueeze(0).to(device)
    logits = model(tensor)
    probs = torch.sigmoid(logits)[0, 0].cpu().numpy()
    mask = (probs > threshold).astype(np.uint8) * 255
    mask = cv2.resize(mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
    return rgb, mask


def validate_prediction_inputs(images: list[Path]) -> None:
    seen_stems: dict[str, Path] = {}
    for image_path in images:
        stem_key = image_path.stem.casefold()
        previous = seen_stems.get(stem_key)
        if previous is not None:
            raise ValueError(
                f"output stem collision between input images {previous!s} and {image_path!s}"
            )
        seen_stems[stem_key] = image_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Image file or directory of images")
    parser.add_argument("--model", choices=MODEL_NAMES, default="unet")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output-dir", default="outputs/predictions")
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    validate_predict_args(args.img_size, args.threshold)
    checkpoint = args.checkpoint or default_checkpoint_path(args.model)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(checkpoint, device, args.model)

    input_path = Path(args.input)
    if input_path.is_dir():
        images = sorted(p for p in input_path.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    else:
        images = [input_path]
    if not images:
        raise SystemExit(f"No images found at {input_path}")
    validate_prediction_inputs(images)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for image_path in images:
        rgb, mask = predict_image(model, image_path, args.img_size, args.threshold, device)
        stem = image_path.stem
        mask_path = output_dir / f"{stem}_mask.png"
        if not cv2.imwrite(str(mask_path), mask):
            raise OSError(f"Failed to write mask to {mask_path}")
        overlay = cv2.cvtColor(overlay_mask(rgb, mask), cv2.COLOR_RGB2BGR)
        overlay_path = output_dir / f"{stem}_overlay.jpg"
        if not cv2.imwrite(str(overlay_path), overlay):
            raise OSError(f"Failed to write overlay to {overlay_path}")
        coverage = float((mask > 0).mean())
        print(f"{image_path.name}: saved {mask_path} and overlay (coverage={coverage:.1%})")


if __name__ == "__main__":
    main()
