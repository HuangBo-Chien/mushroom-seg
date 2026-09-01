"""Convert binary PNG masks -> YOLO-seg polygon label .txt files.

Output layout:
  data/yolo/
    images/train/   images/val/
    labels/train/   labels/val/
  mushroom.yaml
"""

import json
import shutil
from pathlib import Path

import cv2
import numpy as np


EPSILON = 2.0          # cv2.approxPolyDP tolerance (pixels) — smaller = more points
MIN_AREA_PX = 100      # skip contours smaller than this (noise)
CLASS_ID = 0           # single class: mushroom


def mask_to_polygons(mask: np.ndarray) -> list[list[float]]:
    """Return a list of normalised polygons from a binary mask.

    Each polygon is a flat list [x1, y1, x2, y2, ...] in 0‥1 range.
    """
    h, w = mask.shape
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for cnt in contours:
        if cv2.contourArea(cnt) < MIN_AREA_PX:
            continue
        # Simplify contour to reduce point count
        approx = cv2.approxPolyDP(cnt, EPSILON, closed=True)
        if len(approx) < 3:
            continue
        pts = approx.reshape(-1, 2).astype(float)
        pts[:, 0] /= w
        pts[:, 1] /= h
        pts = pts.clip(0.0, 1.0)
        polygons.append(pts.flatten().tolist())
    return polygons


def write_label(label_path: Path, polygons: list[list[float]]) -> None:
    lines = []
    for poly in polygons:
        coords = " ".join(f"{v:.6f}" for v in poly)
        lines.append(f"{CLASS_ID} {coords}")
    label_path.write_text("\n".join(lines))


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    processed = repo / "data" / "processed"
    yolo_root  = repo / "data" / "yolo"

    splits: dict[str, list[str]] = json.loads((processed / "splits.json").read_text())

    stats = {"train": {"images": 0, "no_mask": 0}, "val": {"images": 0, "no_mask": 0}}

    for split_name, names in [("train", splits["train"]), ("val", splits["valid"])]:
        img_dir = yolo_root / "images" / split_name
        lbl_dir = yolo_root / "labels" / split_name
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for name in names:
            # ── image ──────────────────────────────────────────────────────
            src_img = processed / "images" / f"{name}.jpg"
            dst_img = img_dir / f"{name}.jpg"
            if src_img.exists():
                shutil.copy2(src_img, dst_img)
            else:
                print(f"  [WARN] image not found: {src_img}")
                continue

            # ── mask → polygon label ────────────────────────────────────────
            mask_path = processed / "masks" / f"{name}_mask.png"
            if mask_path.exists():
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                binary = (mask > 127).astype(np.uint8)
                polygons = mask_to_polygons(binary)
            else:
                polygons = []
                stats[split_name]["no_mask"] += 1

            write_label(lbl_dir / f"{name}.txt", polygons)
            stats[split_name]["images"] += 1

    # ── dataset YAML ─────────────────────────────────────────────────────────
    yaml_path = yolo_root / "mushroom.yaml"
    yaml_path.write_text(
        f"path: {yolo_root.resolve()}\n"
        "train: images/train\n"
        "val:   images/val\n"
        "\n"
        "nc: 1\n"
        "names:\n"
        "  0: mushroom\n"
    )

    print("Done!")
    for split, s in stats.items():
        print(f"  {split}: {s['images']} images, {s['no_mask']} without mask")
    print(f"  YAML: {yaml_path}")


if __name__ == "__main__":
    main()
