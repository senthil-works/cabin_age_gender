"""Build compact uint8 grayscale cached arrays for faster CPU training.

Cache layout:
  data/utk_cache/train_images_128.npy  shape (N, 128, 128) uint8
  data/utk_cache/valid_images_128.npy  shape (N, 128, 128) uint8

The order matches the CSV manifests exactly.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nir_transforms import rgb_to_nir_grayscale


def build_one(split: str, manifest_path: Path, image_size: int, cache_dir: Path) -> int:
    rows = list(csv.DictReader(manifest_path.open("r", newline="")))
    cache_dir.mkdir(parents=True, exist_ok=True)
    imgs = np.empty((len(rows), image_size, image_size), dtype=np.uint8)

    for idx, row in enumerate(rows):
        img_path = Path(row["path"])
        if not img_path.is_absolute():
            img_path = ROOT / img_path
        img = Image.open(img_path)
        gray = rgb_to_nir_grayscale(img)
        gray = gray.resize((image_size, image_size), Image.Resampling.BILINEAR)
        imgs[idx] = np.asarray(gray, dtype=np.uint8)
        if idx % 500 == 0:
            print(f"{split}: cached {idx}/{len(rows)}")

    out_path = cache_dir / f"{split}_images_{image_size}.npy"
    np.save(out_path, imgs)
    print(f"{split}: wrote {out_path} shape={imgs.shape} dtype={imgs.dtype}")
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / args.config).read_text())
    image_size = cfg["data"]["image_size"]
    cache_dir = ROOT / cfg["data"].get("cache_dir", "data/utk_cache")

    train = build_one(
        "train",
        ROOT / cfg["data"]["train_manifest"],
        image_size,
        cache_dir,
    )
    valid = build_one(
        "valid",
        ROOT / cfg["data"]["valid_manifest"],
        image_size,
        cache_dir,
    )
    print(f"Compact cache ready: train={train}, valid={valid}, size={image_size}")


if __name__ == "__main__":
    main()
