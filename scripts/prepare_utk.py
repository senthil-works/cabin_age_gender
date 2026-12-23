"""Extract full UTKFace parquet files into JPEG images and stratified manifests.

Source dataset (internet): https://huggingface.co/datasets/nu-delta/utkface
Full dataset: 23,705 images, columns:
  image, file_name, age, gender, ethnicity, date.

The dataset has only a train split, so this script creates a deterministic
stratified train/valid split (default valid_fraction=0.10).
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from constants import GENDER_TO_INDEX, age_to_bin
RAW_DIR = ROOT / "data" / "raw"
IMAGE_ROOT = ROOT / "data" / "utk_images"
MANIFEST_TRAIN = ROOT / "data" / "utk_manifest_train.csv"
MANIFEST_VALID = ROOT / "data" / "utk_manifest_valid.csv"


def load_label_rows(raw_files: list[Path]) -> list[dict]:
    rows = []
    for f in raw_files:
        t = pq.read_table(f, columns=["file_name", "age", "gender", "ethnicity", "date"])
        rows.extend(t.to_pylist())
    return rows


def make_stratified_valid_mask(
    label_rows: list[dict],
    valid_fraction: float,
    seed: int,
) -> tuple[np.ndarray, dict]:
    age_bins = np.array([age_to_bin(int(r["age"])) for r in label_rows])
    gender_idx = np.array([GENDER_TO_INDEX[r["gender"]] for r in label_rows])
    groups: dict[tuple[int, int], list[int]] = {}
    for idx, key in enumerate(zip(age_bins, gender_idx)):
        groups.setdefault((int(key[0]), int(key[1])), []).append(idx)

    rng = np.random.default_rng(seed)
    valid_mask = np.zeros(len(label_rows), dtype=bool)
    split_counts = {"train": 0, "valid": 0}

    for key, indices in sorted(groups.items()):
        idxs = np.asarray(indices, dtype=np.int64)
        rng.shuffle(idxs)
        n_valid = max(1, int(round(len(idxs) * valid_fraction)))
        n_valid = min(n_valid, len(idxs) - 1) if len(idxs) > 1 else 0
        valid_mask[idxs[:n_valid]] = True
        split_counts["valid"] += n_valid
        split_counts["train"] += len(idxs) - n_valid

    return valid_mask, split_counts


def write_manifest(path: Path, rows: list[dict]) -> None:
    fieldnames = ["path", "age", "gender", "race", "file_name", "date"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--valid-fraction", type=float, default=0.10)
    args = parser.parse_args()

    raw_files = sorted(RAW_DIR.glob("train-*.parquet"))
    if not raw_files:
        raise FileNotFoundError(f"No train-*.parquet files found in {RAW_DIR}")

    label_rows = load_label_rows(raw_files)
    valid_mask, split_counts = make_stratified_valid_mask(
        label_rows,
        args.valid_fraction,
        args.seed,
    )
    print(f"Loaded {len(label_rows)} label rows; stratified split: {split_counts}")

    if IMAGE_ROOT.exists():
        # Rebuild from scratch to avoid stale images from another dataset version.
        import shutil

        shutil.rmtree(IMAGE_ROOT)
    train_dir = IMAGE_ROOT / "train"
    valid_dir = IMAGE_ROOT / "valid"
    train_dir.mkdir(parents=True, exist_ok=True)
    valid_dir.mkdir(parents=True, exist_ok=True)

    train_rows: list[dict] = []
    valid_rows: list[dict] = []
    global_idx = 0

    for f in raw_files:
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=256, columns=["image"]):
            images = batch.column(0).to_pylist()
            for img_struct in images:
                rec = label_rows[global_idx]
                split = "valid" if valid_mask[global_idx] else "train"
                out_dir = valid_dir if split == "valid" else train_dir
                rel_path = Path("data") / "utk_images" / split / f"{global_idx:06d}.jpg"
                img = Image.open(io.BytesIO(img_struct["bytes"])).convert("RGB")
                img.save(ROOT / rel_path, format="JPEG", quality=95)

                row = {
                    "path": rel_path.as_posix(),
                    "age": int(rec["age"]),
                    "gender": str(rec["gender"]),
                    "race": str(rec["ethnicity"]),
                    "file_name": str(rec["file_name"]),
                    "date": str(rec["date"]),
                }
                if split == "valid":
                    valid_rows.append(row)
                else:
                    train_rows.append(row)
                global_idx += 1
                if global_idx % 1000 == 0:
                    print(f"extracted {global_idx}/{len(label_rows)}")

    write_manifest(MANIFEST_TRAIN, train_rows)
    write_manifest(MANIFEST_VALID, valid_rows)
    print(
        f"Extraction complete: train={len(train_rows)}, valid={len(valid_rows)}, total={global_idx}"
    )


if __name__ == "__main__":
    main()
