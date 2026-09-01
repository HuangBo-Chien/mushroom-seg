"""Download annotated data from Roboflow into a unified local layout.

Two modes:

1. --mode version   Export an existing Roboflow dataset version (COCO format)
                    via the official SDK, then convert COCO polygons to
                    binary mask PNGs. Use this once you finish annotating and
                    press "Generate" on the Roboflow website.

2. --mode annotated Fetch only currently-annotated images directly through the
                    REST API together with Roboflow's rendered annotation PNGs.
                    Useful for early smoke tests while annotation is ongoing.
"""

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import requests
from dotenv import load_dotenv

from utils import PROJECT, WORKSPACE

API_BASE = "https://api.roboflow.com"


def require_api_key() -> str:
    load_dotenv()
    key = os.getenv("ROBOFLOW_API_KEY")
    if not key:
        raise SystemExit("ROBOFLOW_API_KEY not set. Add it to .env")
    return key


def fetch_annotated(api_key: str, out_dir: Path, valid_ratio: float, seed: int) -> None:
    search_url = f"{API_BASE}/{WORKSPACE}/{PROJECT}/search"
    resp = requests.post(
        search_url,
        params={"api_key": api_key},
        json={"fields": ["id", "name", "annotations"], "limit": 500},
        timeout=60,
    )
    resp.raise_for_status()
    results = resp.json()["results"]

    annotated = [
        r for r in results if isinstance(r.get("annotations"), dict) and r["annotations"].get("count", 0) > 0
    ]
    print(f"Found {len(results)} images, {len(annotated)} annotated.")
    if not annotated:
        raise SystemExit("No annotated images yet.")

    images_dir = out_dir / "images"
    masks_dir = out_dir / "masks"
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    names: list[str] = []
    for item in annotated:
        image_id = item["id"]
        name = Path(item["name"]).stem
        detail = requests.get(
            f"{API_BASE}/{WORKSPACE}/{PROJECT}/images/{image_id}", params={"api_key": api_key}, timeout=60
        ).json()
        urls = detail["image"].get("urls", {})
        original, annotation = urls.get("original"), urls.get("annotation")
        if not original or not annotation:
            print(f"  skip {name}: missing image/annotation url")
            continue

        img_bytes = requests.get(original, timeout=120).content
        ann_bytes = requests.get(annotation, timeout=120).content
        (images_dir / f"{name}.jpg").write_bytes(img_bytes)

        raw_mask = cv2.imdecode(np.frombuffer(ann_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
        if raw_mask is None:
            print(f"  skip {name}: annotation PNG unreadable")
            continue
        if raw_mask.ndim == 3 and raw_mask.shape[2] == 4:
            mask = (raw_mask[..., :3].max(axis=2) > 10).astype(np.uint8)
        elif raw_mask.ndim == 3:
            mask = (raw_mask.max(axis=2) > 10).astype(np.uint8)
        else:
            mask = (raw_mask > 10).astype(np.uint8)

        image = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
        if image is not None and image.shape[:2] != mask.shape[:2]:
            mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(masks_dir / f"{name}_mask.png"), mask * 255)
        names.append(name)
        print(f"  downloaded {name}")

    rng = np.random.default_rng(seed)
    shuffled = list(names)
    rng.shuffle(shuffled)
    n_valid = max(1, int(len(shuffled) * valid_ratio)) if len(shuffled) > 1 else 0
    splits = {"valid": sorted(shuffled[:n_valid]), "train": sorted(shuffled[n_valid:])}
    (out_dir / "splits.json").write_text(json.dumps(splits, indent=2))
    print(f"train={len(splits['train'])} valid={len(splits['valid'])} -> {out_dir/'splits.json'}")


def export_version(api_key: str, version: int, raw_dir: Path, out_dir: Path) -> None:
    from roboflow import Roboflow

    rf = Roboflow(api_key=api_key)
    project = rf.workspace(WORKSPACE).project(PROJECT)
    dataset = project.version(version).download("coco", location=str(raw_dir.resolve()))

    annotations_files = sorted(Path(dataset.location()).rglob("_annotations.coco.json"))
    if not annotations_files:
        raise SystemExit(f"No _annotations.coco.json found under {raw_dir}")

    images_dir = out_dir / "images"
    masks_dir = out_dir / "masks"
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    splits: dict[str, list[str]] = {}
    for ann_file in annotations_files:
        split_name = ann_file.parent.name
        coco = json.loads(ann_file.read_text())
        images_by_id = {img["id"]: img for img in coco.get("images", [])}
        split_names: list[str] = []

        for image_info in coco.get("images", []):
            stem = Path(image_info["file_name"]).stem
            src = ann_file.parent / image_info["file_name"]
            if not src.exists():
                continue
            dst = images_dir / f"{stem}.jpg"
            if not dst.exists():
                dst.write_bytes(src.read_bytes())

            mask = np.zeros((image_info["height"], image_info["width"]), dtype=np.uint8)
            for ann in coco.get("annotations", []):
                if ann.get("image_id") != image_info["id"] or ann.get("iscrowd"):
                    continue
                segmentation = ann.get("segmentation")
                if not isinstance(segmentation, list):
                    raise SystemExit(
                        "RLE segmentation encountered; this script only handles polygon exports."
                    )
                for poly in segmentation:
                    points = np.asarray(poly, dtype=np.float32).reshape(-1, 2).round().astype(np.int32)
                    cv2.fillPoly(mask, [points], 255)

            cv2.imwrite(str(masks_dir / f"{stem}_mask.png"), mask)
            split_names.append(stem)

        splits.setdefault(split_name if split_name != "test" else "valid", []).extend(split_names)
        print(f"processed {ann_file.parent.name}: {len(split_names)} images")

    train = splits.pop("train", [])
    valid = [n for names in splits.values() for n in names]
    (out_dir / "splits.json").write_text(json.dumps({"train": sorted(train), "valid": sorted(valid)}, indent=2))
    print(f"train={len(train)} valid={len(valid)} -> {out_dir/'splits.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["annotated", "version"], default="annotated")
    parser.add_argument("--version", type=int, default=1, help="Roboflow dataset version (version mode)")
    parser.add_argument("--out", default="data/processed", help="Output directory (unified layout)")
    parser.add_argument("--raw-dir", default="data/raw", help="Where COCO exports are stored (version mode)")
    parser.add_argument("--valid-ratio", type=float, default=0.2, help="Valid split ratio (annotated mode)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    api_key = require_api_key()
    out_dir = Path(args.out)

    if args.mode == "annotated":
        fetch_annotated(api_key, out_dir, args.valid_ratio, args.seed)
    else:
        export_version(api_key, args.version, Path(args.raw_dir), out_dir)


if __name__ == "__main__":
    main()
