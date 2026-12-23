"""Plot train/validation loss and accuracy curves from training_history.csv.

Usage:
  python3 scripts/plot_curves.py --history results/training_history.csv --out-dir results
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def _f(row: dict, key: str) -> float:
    value = row.get(key, "")
    if value == "":
        return float("nan")
    return float(value)


def load_rows(path: Path) -> list[dict]:
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def plot_loss_curves(rows: list[dict], out_path: Path) -> None:
    epochs = [int(r["epoch"]) for r in rows]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(epochs, [_f(r, "train_loss") for r in rows], label="train total loss")
    ax.plot(epochs, [_f(r, "val_loss") for r in rows], label="val total loss")
    ax.plot(epochs, [_f(r, "train_dldl_age_loss") for r in rows], label="train DLDL age loss", linestyle="--")
    ax.plot(epochs, [_f(r, "val_dldl_age_loss") for r in rows], label="val DLDL age loss", linestyle="--")
    ax.plot(epochs, [_f(r, "train_age_regression_loss") for r in rows], label="train age reg loss", linestyle=":")
    ax.plot(epochs, [_f(r, "val_age_regression_loss") for r in rows], label="val age reg loss", linestyle=":")
    ax.plot(epochs, [_f(r, "train_gender_loss") for r in rows], label="train gender loss", linestyle="-.")
    ax.plot(epochs, [_f(r, "val_gender_loss") for r in rows], label="val gender loss", linestyle="-.")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.set_title("Train / validation loss curves")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_accuracy_curves(rows: list[dict], out_path: Path, summary: dict | None) -> None:
    epochs = [int(r["epoch"]) for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    axes[0].plot(epochs, [_f(r, "train_age_accuracy") for r in rows], label="train age acc")
    axes[0].plot(epochs, [_f(r, "val_age_accuracy") for r in rows], label="val age acc")
    axes[0].plot(epochs, [_f(r, "train_gender_accuracy") for r in rows], label="train gender acc")
    axes[0].plot(epochs, [_f(r, "val_gender_accuracy") for r in rows], label="val gender acc")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("accuracy")
    axes[0].set_title("Train / validation accuracy")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].plot(epochs, [_f(r, "train_age_balanced_accuracy") for r in rows], label="train age balanced acc", linestyle="--")
    axes[1].plot(epochs, [_f(r, "train_gender_balanced_accuracy") for r in rows], label="train gender balanced acc", linestyle="--")
    axes[1].plot(epochs, [_f(r, "val_age_balanced_accuracy") for r in rows], label="val age balanced acc")
    axes[1].plot(epochs, [_f(r, "val_gender_balanced_accuracy") for r in rows], label="val gender balanced acc")
    axes[1].plot(epochs, [_f(r, "val_combined_balanced_accuracy") for r in rows], label="val combined balanced acc")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("balanced accuracy")
    axes[1].set_title("Train / validation balanced accuracy")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    if summary and summary.get("best_epoch"):
        best_epoch = int(summary["best_epoch"])
        for ax in axes:
            ax.axvline(best_epoch, color="red", linestyle="--", alpha=0.5)
            ax.annotate(f"best epoch {best_epoch}", (best_epoch, ax.get_ylim()[1] * 0.9), color="red", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_combined_curves(rows: list[dict], out_path: Path, summary: dict | None) -> None:
    epochs = [int(r["epoch"]) for r in rows]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(epochs, [_f(r, "val_combined_balanced_accuracy") for r in rows], label="val combined balanced accuracy")
    ax.plot(epochs, [_f(r, "val_age_expected_mae") for r in rows], label="val age MAE", linestyle="--")
    ax.set_xlabel("epoch")
    ax.set_ylabel("metric")
    ax.set_title("Validation performance / expected-age MAE")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    if summary and summary.get("best_epoch"):
        ax.axvline(int(summary["best_epoch"]), color="red", linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", default="results/training_history.csv")
    parser.add_argument("--summary", default="results/training_summary.json")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    history_path = ROOT / args.history
    summary_path = ROOT / args.summary
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(history_path)
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else None

    plot_loss_curves(rows, out_dir / "loss_curves.png")
    plot_accuracy_curves(rows, out_dir / "accuracy_curves.png", summary)
    plot_combined_curves(rows, out_dir / "combined_balanced_accuracy.png", summary)

    print("Saved curves:")
    print(" ", out_dir / "loss_curves.png")
    print(" ", out_dir / "accuracy_curves.png")
    print(" ", out_dir / "combined_balanced_accuracy.png")


if __name__ == "__main__":
    main()
