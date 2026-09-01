import argparse
import json
import math
import time
from collections.abc import Mapping
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import MushroomSegDataset, get_train_transform, get_val_transform, validate_dataset_files
from model import MODEL_NAMES, DiceBCELoss, build_model, default_model_dir
from utils import (
    dice_coef,
    iou_coef,
    seed_everything,
    validate_dataset_names,
    validate_int_range,
    validate_real_range,
)


@torch.no_grad()
def validate(model, loader, criterion, device) -> tuple[float, float, float]:
    if not len(loader.dataset):
        raise ValueError("validation loader must not be empty")
    model.eval()
    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0
    processed_samples = 0
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        logits = model(images)
        loss = criterion(logits, masks)
        preds = (torch.sigmoid(logits) > 0.5).float()
        total_loss += loss.item() * images.size(0)
        total_dice += dice_coef(preds, masks) * images.size(0)
        total_iou += iou_coef(preds, masks) * images.size(0)
        processed_samples += images.size(0)
    if processed_samples == 0:
        raise ValueError("validation loader yielded no samples")
    return (
        total_loss / processed_samples,
        total_dice / processed_samples,
        total_iou / processed_samples,
    )


def resolve_run_dir(value: str | None, base: str, model_name: str) -> Path:
    return Path(value) if value else default_model_dir(base, model_name)


def validate_train_args(args) -> None:
    for field, minimum in (
        ("epochs", 1),
        ("patience", 0),
        ("batch_size", 1),
        ("img_size", 1),
        ("num_workers", 0),
    ):
        validate_int_range(getattr(args, field), field, minimum)
    validate_int_range(args.seed, "seed", 0, 2**32 - 1)
    validate_real_range(args.lr, "lr", 0, minimum_inclusive=False)


def validate_split(train_names, valid_names) -> None:
    train_names = validate_dataset_names(train_names, "training split")
    valid_names = validate_dataset_names(valid_names, "validation split")
    overlap = set(train_names).intersection(valid_names)
    if overlap:
        name = sorted(overlap)[0]
        raise ValueError(f"training and validation splits overlap: {name!r}")


def build_summary(
    model: str,
    training_seconds: float,
    best_epoch: int | None,
    best_val_dice: float,
    config: dict,
    history: dict,
) -> dict:
    if not math.isfinite(training_seconds):
        raise ValueError("training_seconds must be finite")
    if not math.isfinite(best_val_dice):
        raise ValueError("best_val_dice must be finite")
    return {
        "model": model,
        "training_seconds": training_seconds,
        "best_epoch": best_epoch,
        "best_val_dice": best_val_dice,
        "config": config,
        "history": history,
    }


def write_summary(summary: dict, out_path: Path) -> None:
    out_path.write_text(json.dumps(summary, indent=2, allow_nan=False))


def train(args) -> None:
    validate_train_args(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    data_root = Path(args.data_root)
    splits = json.loads((data_root / "splits.json").read_text())
    if not isinstance(splits, Mapping):
        raise ValueError("splits must be a mapping with train and valid lists")
    if "train" not in splits or "valid" not in splits:
        raise ValueError("splits must contain train and valid lists")
    train_names, valid_names = splits["train"], splits["valid"]
    validate_split(train_names, valid_names)
    validate_dataset_files(data_root, train_names, "training split")
    validate_dataset_files(data_root, valid_names, "validation split")
    seed_everything(args.seed)
    print(f"train={len(train_names)} valid={len(valid_names)}")

    train_ds = MushroomSegDataset(data_root, train_names, get_train_transform(args.img_size))
    valid_ds = MushroomSegDataset(data_root, valid_names, get_val_transform(args.img_size))
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=len(train_ds) >= args.batch_size,
    )
    valid_loader = DataLoader(
        valid_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True
    )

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

    history = {"train_loss": [], "val_loss": [], "val_dice": [], "val_iou": []}
    best_dice = -1.0
    patience_left = args.patience
    best_epoch = None
    train_started = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        processed_samples = 0
        loop = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}", leave=False)
        for images, masks in loop:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * images.size(0)
            processed_samples += images.size(0)
            loop.set_postfix(loss=f"{loss.item():.4f}")
        if processed_samples == 0:
            raise ValueError("training loader yielded no samples")
        scheduler.step()

        val_loss, val_dice, val_iou = validate(model, valid_loader, criterion, device)
        train_loss = running_loss / processed_samples
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_dice"].append(val_dice)
        history["val_iou"].append(val_iou)
        print(
            f"epoch {epoch:3d} | train_loss {train_loss:.4f} | val_loss {val_loss:.4f}"
            f" | val_dice {val_dice:.4f} | val_iou {val_iou:.4f}"
        )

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
        else:
            patience_left -= 1
            if patience_left <= 0:
                print("Early stopping triggered.")
                break

    elapsed_seconds = time.perf_counter() - train_started
    summary = build_summary(args.model, elapsed_seconds, best_epoch, best_dice, run_config, history)
    write_summary(summary, output_dir / "summary.json")
    plot_history(history, output_dir / "training_curves.png")
    print(f"Best val dice: {best_dice:.4f}. Weights: {checkpoint_dir/'best.pt'}")


def plot_history(history: dict, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, history["train_loss"], label="train_loss")
    axes[0].plot(epochs, history["val_loss"], label="val_loss")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[1].plot(epochs, history["val_dice"], label="val_dice")
    axes[1].plot(epochs, history["val_iou"], label="val_iou")
    axes[1].set_title("Metrics")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/processed")
    parser.add_argument("--model", choices=MODEL_NAMES, default="unet")
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
