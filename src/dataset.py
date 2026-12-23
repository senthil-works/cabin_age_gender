"""Dataset for the image-only UTKFace baseline.

Supports an optional compact uint8 grayscale cache for faster CPU data loading.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from constants import GENDER_TO_INDEX, age_to_bin, soft_age_target
from nir_transforms import (
    preprocess_nir_eval,
    preprocess_nir_eval_cached,
    preprocess_nir_train,
    preprocess_nir_train_cached,
)


class UTKFaceNIRDataset(Dataset):
    """Read UTKFace images and labels from a manifest and optional compact cache."""

    def __init__(
        self,
        manifest_path: str | Path,
        image_size: int = 224,
        train: bool = False,
        age_soft_sigma_years: float = 3.0,
        cache_dir: str | Path | None = None,
        cache_split: str | None = None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.image_size = image_size
        self.train = train
        self.age_soft_sigma_years = float(age_soft_sigma_years)
        self.rows: list[dict] = []

        root = self.manifest_path.parent.parent  # project root when manifest is in data/
        with self.manifest_path.open("r", newline="") as f:
            for row in csv.DictReader(f):
                img_path = Path(row["path"])
                if not img_path.is_absolute():
                    img_path = root / img_path
                age = int(row["age"])
                self.rows.append(
                    {
                        "path": img_path,
                        "age": age,
                        "age_bin": age_to_bin(age),
                        "age_soft": soft_age_target(age, self.age_soft_sigma_years),
                        "gender_idx": GENDER_TO_INDEX[row["gender"]],
                        "gender": row["gender"],
                    }
                )

        self.cache: np.ndarray | None = None
        if cache_dir is not None and cache_split is not None:
            cache_root = Path(cache_dir)
            if not cache_root.is_absolute():
                cache_root = root / cache_root
            cache_path = cache_root / f"{cache_split}_images_{image_size}.npy"
            if cache_path.exists():
                self.cache = np.load(cache_path, mmap_mode="r")
                if len(self.cache) != len(self.rows):
                    raise ValueError(
                        f"Cache length {len(self.cache)} does not match manifest ({len(self.rows)})"
                    )
                if self.cache.shape[1:] != (image_size, image_size):
                    raise ValueError(
                        f"Cache shape {self.cache.shape[1:]} does not match image_size {image_size}"
                    )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        if self.cache is not None:
            gray = self.cache[idx]
            if self.train:
                img = preprocess_nir_train_cached(gray, self.image_size)
            else:
                img = preprocess_nir_eval_cached(gray, self.image_size)
        else:
            pil_img = Image.open(row["path"])
            if self.train:
                img = preprocess_nir_train(pil_img, self.image_size)
            else:
                img = preprocess_nir_eval(pil_img, self.image_size)

        age_bin = torch.tensor(row["age_bin"], dtype=torch.long)
        age_soft = torch.tensor(row["age_soft"], dtype=torch.float32)
        gender_idx = torch.tensor(row["gender_idx"], dtype=torch.long)
        age_value = torch.tensor(row["age"], dtype=torch.float32)
        return img, age_bin, age_soft, gender_idx, age_value
