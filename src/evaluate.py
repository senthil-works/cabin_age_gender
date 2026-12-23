"""Evaluate the image-only age/gender baseline checkpoint.

Reports metrics at multiple confidence thresholds, including coverage,
abstention rate, accuracy and balanced accuracy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
import yaml

from dataset import UTKFaceNIRDataset
from metrics import full_evaluation
from model import AgeGenderModel


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--checkpoint", default="outputs/baseline/best.pt")
    parser.add_argument("--output", default="results/baseline_val_metrics.json")
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / args.config).read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    image_size = cfg["data"]["image_size"]
    cache_dir = cfg["data"].get("cache_dir", "data/utk_cache")
    age_sigma = cfg["data"].get("age_soft_sigma_years", 3.0)

    val_dataset = UTKFaceNIRDataset(
        ROOT / cfg["data"]["valid_manifest"],
        image_size=image_size,
        train=False,
        age_soft_sigma_years=age_sigma,
        cache_dir=cache_dir,
        cache_split="valid",
    )
    loader = DataLoader(
        val_dataset,
        batch_size=cfg["data"]["batch_size"],
        shuffle=False,
        num_workers=cfg["data"]["num_workers"],
    )

    model = AgeGenderModel(
        num_age_classes=cfg["model"]["num_age_classes"],
        num_gender_classes=cfg["model"]["num_gender_classes"],
        pretrained=False,
        dropout=cfg["model"]["dropout"],
    ).to(device)
    model.load_state_dict(torch.load(ROOT / args.checkpoint, map_location=device))
    model.eval()

    age_logits_list, gender_logits_list = [], []
    age_bins_list, gender_idx_list, age_values_list = [], [], []
    with torch.no_grad():
        for images, age_bin, age_soft, gender_idx, age_value in loader:
            images = images.to(device)
            age_logits, gender_logits = model(images)
            age_logits_list.append(age_logits.cpu())
            gender_logits_list.append(gender_logits.cpu())
            age_bins_list.append(age_bin)
            gender_idx_list.append(gender_idx)
            age_values_list.append(age_value)

    age_logits = torch.cat(age_logits_list)
    gender_logits = torch.cat(gender_logits_list)
    age_bins = torch.cat(age_bins_list)
    gender_idx = torch.cat(gender_idx_list)
    age_values = torch.cat(age_values_list)

    thresholds = cfg["evaluation"]["confidence_thresholds"]
    default_threshold = cfg["evaluation"].get("default_threshold", 0.5)
    metrics = full_evaluation(
        age_logits,
        gender_logits,
        age_bins,
        gender_idx,
        age_values,
        thresholds,
        default_threshold,
    )
    metrics["checkpoint"] = args.checkpoint

    output_path = ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
