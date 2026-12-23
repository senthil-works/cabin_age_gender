"""Synthetic NIR-style preprocessing for the UTKFace baseline.

UTKFace is visible-light RGB. Since the free NIR datasets found online do not
include per-subject age/gender labels, the baseline maps RGB faces to a
grayscale NIR-style luminance representation and adds mild IR-like intensity
noise during training.
"""

from __future__ import annotations

import io
import random

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import torch


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def rgb_to_nir_grayscale(img: Image.Image) -> Image.Image:
    """Approximate NIR luminance using a grayscale RGB conversion."""
    return ImageOps.grayscale(img.convert("RGB"))


def _to_three_channel_tensor(gray: Image.Image, image_size: int) -> torch.Tensor:
    gray = gray.resize((image_size, image_size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.float32) / 255.0
    arr = np.stack([arr, arr, arr], axis=0)
    arr = (arr - IMAGENET_MEAN[:, None, None]) / IMAGENET_STD[:, None, None]
    return torch.from_numpy(arr)


def preprocess_nir_train(
    img: Image.Image,
    image_size: int,
    seed: int | None = None,
) -> torch.Tensor:
    """Deterministic or augmented grayscale NIR-style transform for training."""
    gray = rgb_to_nir_grayscale(img)

    if seed is not None:
        rand = random.Random(seed)
    else:
        rand = random

    # Geometric augmentation (safe for age/gender attributes).
    if rand.random() < 0.5:
        gray = ImageOps.mirror(gray)

    # NIR-style intensity perturbations. No hue/color jitter because NIR has no color channels.
    brightness = rand.uniform(0.65, 1.35)
    contrast = rand.uniform(0.65, 1.35)
    gray = ImageEnhance.Brightness(gray).enhance(brightness)
    gray = ImageEnhance.Contrast(gray).enhance(contrast)

    # Mild blur and sensor noise simulation.
    if rand.random() < 0.25:
        gray = gray.filter(ImageFilter.GaussianBlur(radius=rand.uniform(0.2, 1.0)))

    arr = np.asarray(gray, dtype=np.float32) / 255.0

    # Random gamma/exposure variation.
    gamma = rand.uniform(0.8, 1.2)
    arr = np.clip(arr ** gamma, 0.0, 1.0)

    # Random Gaussian sensor noise.
    if rand.random() < 0.5:
        sigma = rand.uniform(0.0, 0.04)
        noise = np.random.normal(0.0, sigma, arr.shape).astype(np.float32)
        arr = np.clip(arr + noise, 0.0, 1.0)

    arr = arr.astype(np.float32)
    arr = np.stack([arr, arr, arr], axis=0)
    arr = (arr - IMAGENET_MEAN[:, None, None]) / IMAGENET_STD[:, None, None]
    arr = arr[:, :image_size, :image_size]
    return torch.from_numpy(np.ascontiguousarray(arr)).float()


def preprocess_nir_eval(img: Image.Image, image_size: int) -> torch.Tensor:
    """Deterministic grayscale NIR-style transform for validation/test."""
    gray = rgb_to_nir_grayscale(img)
    gray = gray.resize((image_size, image_size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.float32) / 255.0
    arr = np.stack([arr, arr, arr], axis=0)
    arr = (arr - IMAGENET_MEAN[:, None, None]) / IMAGENET_STD[:, None, None]
    return torch.from_numpy(np.ascontiguousarray(arr)).float()


def preprocess_nir_train_cached(gray_uint8: np.ndarray, image_size: int, seed: int | None = None) -> torch.Tensor:
    """Fast augmentation directly from compact uint8 grayscale cache."""
    arr = gray_uint8.astype(np.float32) / 255.0
    rand = random.Random(seed) if seed is not None else random

    if rand.random() < 0.5:
        arr = arr[:, ::-1].copy()

    brightness = rand.uniform(0.65, 1.35)
    contrast = rand.uniform(0.65, 1.35)
    arr = np.clip(arr * brightness, 0.0, 1.0)
    mean = float(arr.mean())
    arr = np.clip((arr - mean) * contrast + mean, 0.0, 1.0)

    gamma = rand.uniform(0.8, 1.2)
    arr = np.clip(arr ** gamma, 0.0, 1.0)

    if rand.random() < 0.5:
        sigma = rand.uniform(0.0, 0.04)
        noise = np.random.normal(0.0, sigma, arr.shape).astype(np.float32)
        arr = np.clip(arr + noise, 0.0, 1.0)

    arr = arr.astype(np.float32)
    arr = np.stack([arr, arr, arr], axis=0)
    arr = (arr - IMAGENET_MEAN[:, None, None]) / IMAGENET_STD[:, None, None]
    arr = arr[:, :image_size, :image_size]
    return torch.from_numpy(np.ascontiguousarray(arr)).float()


def preprocess_nir_eval_cached(gray_uint8: np.ndarray, image_size: int) -> torch.Tensor:
    """Deterministic transform directly from compact uint8 grayscale cache."""
    arr = gray_uint8.astype(np.float32) / 255.0
    arr = np.stack([arr, arr, arr], axis=0)
    arr = (arr - IMAGENET_MEAN[:, None, None]) / IMAGENET_STD[:, None, None]
    arr = arr[:, :image_size, :image_size]
    return torch.from_numpy(np.ascontiguousarray(arr)).float()
