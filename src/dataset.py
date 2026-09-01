from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset

from utils import IMAGENET_MEAN, IMAGENET_STD, validate_dataset_names


def _read_asset(path: Path, kind: str, flags: int) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"{kind.capitalize()} not found: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"{kind.capitalize()} file is empty: {path}")

    asset = cv2.imread(str(path), flags)
    if asset is None:
        raise ValueError(f"Could not read {kind}: {path}")
    if asset.size == 0 or any(dimension == 0 for dimension in asset.shape):
        raise ValueError(f"{kind.capitalize()} is empty: {path}")
    return asset


def _read_dataset_pair(root: Path, name: str) -> tuple[np.ndarray, np.ndarray]:
    image_path = root / "images" / f"{name}.jpg"
    mask_path = root / "masks" / f"{name}_mask.png"
    image = _read_asset(image_path, "image", cv2.IMREAD_COLOR)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Image has an invalid shape: {image_path}")

    mask = _read_asset(mask_path, "mask", cv2.IMREAD_GRAYSCALE)
    if mask.ndim != 2:
        raise ValueError(f"Mask has an invalid shape: {mask_path}")
    if image.shape[:2] != mask.shape:
        image_height, image_width = image.shape[:2]
        mask_height, mask_width = mask.shape
        raise ValueError(
            f"Image/mask dimensions mismatch for {mask_path}: "
            f"image {image_height}x{image_width}, mask {mask_height}x{mask_width}"
        )
    return image, mask


def validate_dataset_files(
    root: str | Path,
    names: list[str],
    split_name: str = "dataset",
) -> None:
    root = Path(root)
    names = validate_dataset_names(names, split_name)
    for name in names:
        _read_dataset_pair(root, name)


class MushroomSegDataset(Dataset):
    def __init__(self, root: str | Path, names: list[str], transform: A.Compose | None = None):
        self.root = Path(root)
        self.names = validate_dataset_names(names, "dataset")
        self.transform = transform

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        name = self.names[idx]
        image, mask = _read_dataset_pair(self.root, name)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = (mask > 127).astype(np.float32)

        if self.transform is not None:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]

        if not isinstance(image, torch.Tensor):
            image = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float()
        if not isinstance(mask, torch.Tensor):
            mask = torch.from_numpy(np.ascontiguousarray(mask))

        return image, mask.unsqueeze(0).float()


def get_train_transform(img_size: int = 512) -> A.Compose:
    return A.Compose(
        [
            A.Resize(img_size, img_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Affine(rotate=(-15, 15), scale=(0.9, 1.1), p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def get_val_transform(img_size: int = 512) -> A.Compose:
    return A.Compose(
        [
            A.Resize(img_size, img_size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )
