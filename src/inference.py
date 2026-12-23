"""Run image-only age/gender inference on a directory of images.

The baseline assumes each image is already a cropped face. Confidence thresholds
can abstain on low-confidence predictions.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image
import torch
import yaml

from constants import AGE_BIN_LABELS, GENDER_LABELS
from model import AgeGenderModel
from nir_transforms import preprocess_nir_eval


ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--checkpoint", default="outputs/baseline/best.pt")
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--output", default="results/nir_inference.csv")
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=None,
        help="Override config default_threshold; abstain below this confidence.",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / args.config).read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    threshold = (
        float(args.confidence_threshold)
        if args.confidence_threshold is not None
        else float(cfg["evaluation"].get("default_threshold", 0.5))
    )

    model = AgeGenderModel(
        num_age_classes=cfg["model"]["num_age_classes"],
        num_gender_classes=cfg["model"]["num_gender_classes"],
        pretrained=False,
        dropout=cfg["model"]["dropout"],
    ).to(device)
    model.load_state_dict(torch.load(ROOT / args.checkpoint, map_location=device))
    model.eval()

    image_dir = Path(args.image_dir)
    files = sorted(p for p in image_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)

    rows = []
    with torch.no_grad():
        for idx, path in enumerate(files):
            img = Image.open(path)
            tensor = preprocess_nir_eval(img, cfg["data"]["image_size"]).unsqueeze(0).to(device)
            age_logits, gender_logits = model(tensor)
            age_probs = torch.softmax(age_logits, dim=1)[0].cpu().numpy()
            gender_probs = torch.softmax(gender_logits, dim=1)[0].cpu().numpy()

            age_idx = int(age_probs.argmax())
            gender_idx = int(gender_probs.argmax())
            age_conf = float(age_probs[age_idx])
            gender_conf = float(gender_probs[gender_idx])

            rows.append(
                {
                    "image": path.as_posix(),
                    "age_bin": AGE_BIN_LABELS[age_idx] if age_conf >= threshold else "abstain",
                    "age_confidence": age_conf,
                    "age_status": "ok" if age_conf >= threshold else "abstain",
                    "gender": GENDER_LABELS[gender_idx] if gender_conf >= threshold else "abstain",
                    "gender_confidence": gender_conf,
                    "gender_status": "ok" if gender_conf >= threshold else "abstain",
                    "threshold": threshold,
                }
            )
            if idx % 500 == 0:
                print(f"processed {idx}/{len(files)}")

    output_path = ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image",
                "age_bin",
                "age_confidence",
                "age_status",
                "gender",
                "gender_confidence",
                "gender_status",
                "threshold",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} predictions to {output_path}")


if __name__ == "__main__":
    main()
