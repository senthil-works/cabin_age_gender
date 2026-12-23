"""Image-only age/gender baseline training script.

Features:
- MobileNetV3-Small backbone + age/gender heads
- DLDL-style ordinal soft age targets (10 bins, sigma=4.0 years)
- Focal loss for age (soft targets) and gender
- Auxiliary expected-age SmoothL1 regression alongside DLDL
- Compact uint8 NIR-style image cache
- Confidence-threshold evaluation sweep
- Train/validation loss/accuracy history and early stopping
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
import yaml

from constants import AGE_BIN_CENTERS
from dataset import UTKFaceNIRDataset
from losses import focal_loss
from metrics import full_evaluation
from model import AgeGenderModel


ROOT = Path(__file__).resolve().parents[1]
HISTORY_CSV_FIELDS = [
    "epoch",
    "lr",
    "train_loss",
    "train_dldl_age_loss",
    "train_age_regression_loss",
    "train_gender_loss",
    "train_age_accuracy",
    "train_age_balanced_accuracy",
    "train_gender_accuracy",
    "train_gender_balanced_accuracy",
    "val_loss",
    "val_dldl_age_loss",
    "val_age_regression_loss",
    "val_gender_loss",
    "val_age_accuracy",
    "val_age_balanced_accuracy",
    "val_gender_accuracy",
    "val_gender_balanced_accuracy",
    "val_combined_balanced_accuracy",
    "val_age_expected_mae",
    "val_age_default_coverage",
    "val_age_default_accuracy",
    "val_age_default_balanced_accuracy",
    "val_gender_default_coverage",
    "val_gender_default_accuracy",
    "val_gender_default_balanced_accuracy",
    "best_metric",
    "patience_counter",
]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_class_weights(
    dataset: UTKFaceNIRDataset,
    num_classes: int,
    kind: str,
    enabled: bool,
) -> torch.Tensor | None:
    if not enabled:
        return None
    counts = np.zeros(num_classes, dtype=np.float64)
    for row in dataset.rows:
        if kind == "age":
            counts[row["age_bin"]] += 1
        elif kind == "gender":
            counts[row["gender_idx"]] += 1
        else:
            raise ValueError(f"Unknown class-weight kind: {kind}")
    weights = len(dataset) / (num_classes * counts)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def find_sweep_entry(sweep: list[dict], threshold: float) -> dict:
    for entry in sweep:
        if entry["threshold"] == float(threshold):
            return entry
    raise ValueError(f"No threshold entry for {threshold}")


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    cfg: dict,
    age_weights: torch.Tensor | None,
    gender_weights: torch.Tensor | None,
) -> dict:
    model.eval()
    focal_gamma = float(cfg["train"].get("focal_gamma", 2.0))
    age_regression_weight = float(cfg["train"].get("age_regression_weight", 0.05))
    gender_label_smoothing = float(cfg["train"].get("gender_label_smoothing", 0.0))
    age_centers = torch.tensor(AGE_BIN_CENTERS, dtype=torch.float32, device=device)
    regression_criterion = nn.SmoothL1Loss(reduction="mean")

    age_logits_list, gender_logits_list = [], []
    age_bins_list, gender_idx_list, age_values_list = [], [], []
    val_loss_total = 0.0
    val_dldl_age_loss = 0.0
    val_age_regression_loss = 0.0
    val_gender_loss = 0.0
    n_batches = 0

    with torch.no_grad():
        for images, age_bin, age_soft, gender_idx, age_value in loader:
            images = images.to(device)
            age_soft = age_soft.to(device)
            gender_idx = gender_idx.to(device)
            age_value = age_value.to(device)

            age_logits, gender_logits = model(images)

            dldl_loss = focal_loss(
                age_logits,
                age_soft,
                weights=age_weights,
                gamma=focal_gamma,
                target_is_distribution=True,
                reduction="mean",
            )
            age_probs = torch.softmax(age_logits, dim=1)
            expected_age = (age_probs * age_centers.view(1, -1)).sum(dim=1)
            regression_loss = regression_criterion(expected_age, age_value)
            gender_loss = focal_loss(
                gender_logits,
                gender_idx,
                weights=gender_weights,
                gamma=focal_gamma,
                target_is_distribution=False,
                label_smoothing=gender_label_smoothing,
                reduction="mean",
            )
            total_loss = dldl_loss + gender_loss + age_regression_weight * regression_loss

            val_loss_total += total_loss.item()
            val_dldl_age_loss += dldl_loss.item()
            val_age_regression_loss += regression_loss.item()
            val_gender_loss += gender_loss.item()
            n_batches += 1

            age_logits_list.append(age_logits.cpu())
            gender_logits_list.append(gender_logits.cpu())
            age_bins_list.append(age_bin)
            gender_idx_list.append(gender_idx)
            age_values_list.append(age_value.cpu())

    age_logits = torch.cat(age_logits_list)
    gender_logits = torch.cat(gender_logits_list)
    age_bins = torch.cat(age_bins_list)
    gender_idx = torch.cat(gender_idx_list)
    age_values = torch.cat(age_values_list)

    thresholds = cfg["evaluation"]["confidence_thresholds"]
    checkpoint_threshold = cfg["train"].get("checkpoint_threshold", 0.0)
    thresholds = sorted(set(float(t) for t in thresholds) | {float(checkpoint_threshold)})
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

    checkpoint_entry = {
        "threshold": float(checkpoint_threshold),
        "age": find_sweep_entry(metrics["age_threshold_sweep"], checkpoint_threshold),
        "gender": find_sweep_entry(metrics["gender_threshold_sweep"], checkpoint_threshold),
    }
    checkpoint_entry["combined_balanced_accuracy"] = (
        checkpoint_entry["age"]["balanced_accuracy"]
        + checkpoint_entry["gender"]["balanced_accuracy"]
    ) / 2.0
    metrics["checkpoint_metrics"] = checkpoint_entry

    n = max(1, n_batches)
    metrics["val_loss"] = val_loss_total / n
    metrics["val_dldl_age_loss"] = val_dldl_age_loss / n
    metrics["val_age_regression_loss"] = val_age_regression_loss / n
    metrics["val_gender_loss"] = val_gender_loss / n

    return metrics


def monitor_value_and_mode(metrics: dict, monitor: str, mode: str | None) -> tuple[float, str]:
    ckpt = metrics["checkpoint_metrics"]
    if monitor == "val_loss":
        value = float(metrics["val_loss"])
        inferred_mode = "min"
    elif monitor == "combined_balanced_accuracy":
        value = float(ckpt["combined_balanced_accuracy"])
        inferred_mode = "max"
    elif monitor == "age_balanced_accuracy":
        value = float(ckpt["age"]["balanced_accuracy"])
        inferred_mode = "max"
    elif monitor == "age_accuracy":
        value = float(ckpt["age"]["accuracy"])
        inferred_mode = "max"
    elif monitor == "gender_balanced_accuracy":
        value = float(ckpt["gender"]["balanced_accuracy"])
        inferred_mode = "max"
    elif monitor == "gender_accuracy":
        value = float(ckpt["gender"]["accuracy"])
        inferred_mode = "max"
    elif monitor == "age_expected_mae":
        value = float(metrics["age_expected_mae"])
        inferred_mode = "min"
    else:
        raise ValueError(f"Unsupported early stopping monitor: {monitor}")

    resolved_mode = mode or inferred_mode
    if resolved_mode not in {"min", "max"}:
        raise ValueError(f"Unsupported early stopping mode: {resolved_mode}")
    return value, resolved_mode


def print_epoch_summary(
    epoch: int,
    lr: float,
    train_metrics: dict,
    val_metrics: dict,
) -> None:
    ckpt = val_metrics["checkpoint_metrics"]
    print(
        f"epoch {epoch}: lr={lr:.6g} train_loss={train_metrics['train_loss']:.4f} "
        f"val_loss={val_metrics['val_loss']:.4f}"
    )
    print(
        "train age_acc={:.4f} age_bal={:.4f} gender_acc={:.4f} gender_bal={:.4f}".format(
            train_metrics["train_age_accuracy"],
            train_metrics["train_age_balanced_accuracy"],
            train_metrics["train_gender_accuracy"],
            train_metrics["train_gender_balanced_accuracy"],
        )
    )
    print(
        "val checkpoint threshold={:.1f} age_acc={:.4f} age_bal={:.4f} gender_acc={:.4f} gender_bal={:.4f} combined={:.4f}".format(
            ckpt["threshold"],
            ckpt["age"]["accuracy"],
            ckpt["age"]["balanced_accuracy"],
            ckpt["gender"]["accuracy"],
            ckpt["gender"]["balanced_accuracy"],
            ckpt["combined_balanced_accuracy"],
        )
    )
    print(
        "val default threshold={:.1f} age_cov={:.4f} age_acc={:.4f} age_bal={:.4f} "
        "gender_cov={:.4f} gender_acc={:.4f} gender_bal={:.4f}".format(
            val_metrics["default_threshold"],
            val_metrics["age"]["coverage"],
            val_metrics["age"]["accuracy"],
            val_metrics["age"]["balanced_accuracy"],
            val_metrics["gender"]["coverage"],
            val_metrics["gender"]["accuracy"],
            val_metrics["gender"]["balanced_accuracy"],
        )
    )
    print(f"val age_expected_mae={val_metrics['age_expected_mae']:.4f}")
    print("val age confusion matrix:")
    print(np.array(val_metrics["age_confusion_matrix"]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / args.config).read_text())
    seed_everything(cfg["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    image_size = cfg["data"]["image_size"]
    cache_dir = cfg["data"].get("cache_dir", "data/utk_cache")
    age_sigma = cfg["data"].get("age_soft_sigma_years", 3.0)

    train_dataset = UTKFaceNIRDataset(
        ROOT / cfg["data"]["train_manifest"],
        image_size=image_size,
        train=True,
        age_soft_sigma_years=age_sigma,
        cache_dir=cache_dir,
        cache_split="train",
    )
    val_dataset = UTKFaceNIRDataset(
        ROOT / cfg["data"]["valid_manifest"],
        image_size=image_size,
        train=False,
        age_soft_sigma_years=age_sigma,
        cache_dir=cache_dir,
        cache_split="valid",
    )
    print(f"Train samples={len(train_dataset)}, Valid samples={len(val_dataset)}")
    print(f"Compact cache active: train={train_dataset.cache is not None}, valid={val_dataset.cache is not None}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg["data"]["batch_size"],
        shuffle=True,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg["data"]["batch_size"],
        shuffle=False,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=device.type == "cuda",
    )

    model = AgeGenderModel(
        num_age_classes=cfg["model"]["num_age_classes"],
        num_gender_classes=cfg["model"]["num_gender_classes"],
        pretrained=cfg["model"]["pretrained"],
        dropout=cfg["model"]["dropout"],
    ).to(device)

    use_class_weights = cfg["train"].get("class_weights", True)
    age_weights = build_class_weights(
        train_dataset, cfg["model"]["num_age_classes"], "age", use_class_weights
    )
    gender_weights = build_class_weights(
        train_dataset, cfg["model"]["num_gender_classes"], "gender", use_class_weights
    )
    if age_weights is not None:
        age_weights = age_weights.to(device)
    if gender_weights is not None:
        gender_weights = gender_weights.to(device)

    focal_gamma = float(cfg["train"].get("focal_gamma", 2.0))
    age_regression_weight = float(cfg["train"].get("age_regression_weight", 0.05))
    gender_label_smoothing = float(cfg["train"].get("gender_label_smoothing", 0.0))
    age_centers = torch.tensor(AGE_BIN_CENTERS, dtype=torch.float32, device=device)
    regression_criterion = nn.SmoothL1Loss(reduction="mean")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["train"]["lr"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )
    epochs = cfg["train"]["epochs"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    output_dir = ROOT / cfg["train"]["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    history_csv_path = results_dir / "training_history.csv"
    history_json_path = results_dir / "baseline_train_history.json"
    summary_path = results_dir / "training_summary.json"
    history_metrics_path = output_dir / "metrics.json"

    es_cfg = cfg["train"].get("early_stopping", {})
    es_enabled = bool(es_cfg.get("enabled", True))
    es_monitor = str(es_cfg.get("monitor", "combined_balanced_accuracy"))
    es_patience = int(es_cfg.get("patience", 5))
    es_min_delta = float(es_cfg.get("min_delta", 0.0001))
    es_mode = es_cfg.get("mode")
    es_restore_best = bool(es_cfg.get("restore_best_weights", True))

    best_metric: float | None = None
    best_epoch: int | None = None
    patience_counter = 0
    stopped_early = False
    epochs_run = 0

    history = []
    csv_file = history_csv_path.open("w", newline="")
    csv_writer = csv.DictWriter(csv_file, fieldnames=HISTORY_CSV_FIELDS)
    csv_writer.writeheader()

    for epoch in range(1, epochs + 1):
        epochs_run = epoch
        model.train()
        lr = float(optimizer.param_groups[0]["lr"])

        running_total_loss = 0.0
        running_dldl_age_loss = 0.0
        running_age_regression_loss = 0.0
        running_gender_loss = 0.0
        train_age_correct = 0
        train_gender_correct = 0
        train_samples = 0
        n_batches = 0
        num_age_classes = cfg["model"]["num_age_classes"]
        num_gender_classes = cfg["model"]["num_gender_classes"]
        train_age_class_correct = np.zeros(num_age_classes, dtype=np.int64)
        train_age_class_total = np.zeros(num_age_classes, dtype=np.int64)
        train_gender_class_correct = np.zeros(num_gender_classes, dtype=np.int64)
        train_gender_class_total = np.zeros(num_gender_classes, dtype=np.int64)

        for step, (images, age_bin, age_soft, gender_idx, age_value) in enumerate(train_loader, start=1):
            images = images.to(device)
            age_bin = age_bin.to(device)
            age_soft = age_soft.to(device)
            gender_idx = gender_idx.to(device)
            age_value = age_value.to(device)

            optimizer.zero_grad()
            age_logits, gender_logits = model(images)
            dldl_age_loss = focal_loss(
                age_logits,
                age_soft,
                weights=age_weights,
                gamma=focal_gamma,
                target_is_distribution=True,
                reduction="mean",
            )
            age_probs = torch.softmax(age_logits, dim=1)
            expected_age = (age_probs * age_centers.view(1, -1)).sum(dim=1)
            age_regression_loss = regression_criterion(expected_age, age_value)
            gender_loss = focal_loss(
                gender_logits,
                gender_idx,
                weights=gender_weights,
                gamma=focal_gamma,
                target_is_distribution=False,
                label_smoothing=gender_label_smoothing,
                reduction="mean",
            )
            loss = dldl_age_loss + gender_loss + age_regression_weight * age_regression_loss
            loss.backward()
            optimizer.step()

            running_total_loss += loss.item()
            running_dldl_age_loss += dldl_age_loss.item()
            running_age_regression_loss += age_regression_loss.item()
            running_gender_loss += gender_loss.item()

            # Training-batch accuracy and per-class recall (full coverage, threshold 0.0).
            age_preds_np = age_logits.detach().argmax(dim=1).cpu().numpy()
            age_labels_np = age_bin.cpu().numpy()
            gender_preds_np = gender_logits.detach().argmax(dim=1).cpu().numpy()
            gender_labels_np = gender_idx.cpu().numpy()
            train_age_correct += int((age_preds_np == age_labels_np).sum())
            train_gender_correct += int((gender_preds_np == gender_labels_np).sum())
            for cls in range(num_age_classes):
                mask = age_labels_np == cls
                train_age_class_total[cls] += int(mask.sum())
                train_age_class_correct[cls] += int((age_preds_np[mask] == cls).sum())
            for cls in range(num_gender_classes):
                mask = gender_labels_np == cls
                train_gender_class_total[cls] += int(mask.sum())
                train_gender_class_correct[cls] += int((gender_preds_np[mask] == cls).sum())
            train_samples += int(images.size(0))
            n_batches += 1

            if step % cfg["train"]["log_interval"] == 0:
                print(
                    f"epoch {epoch} step {step}/{len(train_loader)} "
                    f"loss={loss.item():.4f} dldl={dldl_age_loss.item():.4f} "
                    f"age_reg={age_regression_loss.item():.4f} gender={gender_loss.item():.4f}"
                )

        n = max(1, n_batches)
        def mean_present_recall(correct: np.ndarray, total: np.ndarray) -> float:
            recalls = [float(correct[i] / total[i]) for i in range(len(total)) if total[i] > 0]
            return float(np.mean(recalls)) if recalls else 0.0

        train_metrics = {
            "epoch": epoch,
            "lr": lr,
            "train_loss": running_total_loss / n,
            "train_dldl_age_loss": running_dldl_age_loss / n,
            "train_age_regression_loss": running_age_regression_loss / n,
            "train_gender_loss": running_gender_loss / n,
            "train_age_accuracy": train_age_correct / max(1, train_samples),
            "train_age_balanced_accuracy": mean_present_recall(
                train_age_class_correct, train_age_class_total
            ),
            "train_gender_accuracy": train_gender_correct / max(1, train_samples),
            "train_gender_balanced_accuracy": mean_present_recall(
                train_gender_class_correct, train_gender_class_total
            ),
        }

        val_metrics = evaluate(model, val_loader, device, cfg, age_weights, gender_weights)
        scheduler.step()

        monitor_val, monitor_mode = monitor_value_and_mode(val_metrics, es_monitor, es_mode)
        improved = False
        if best_metric is None:
            improved = True
        elif monitor_mode == "max":
            improved = monitor_val > best_metric + es_min_delta
        else:
            improved = monitor_val < best_metric - es_min_delta

        if improved:
            best_metric = monitor_val
            best_epoch = epoch
            patience_counter = 0
            torch.save(model.state_dict(), output_dir / "best.pt")
            print(f"Saved best checkpoint (epoch={epoch}, {es_monitor}={monitor_val:.4f})")
        else:
            patience_counter += 1

        torch.save(model.state_dict(), output_dir / "last.pt")
        print_epoch_summary(epoch, lr, train_metrics, val_metrics)

        ckpt = val_metrics["checkpoint_metrics"]
        history_record = {
            "epoch": epoch,
            "lr": lr,
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
        }
        history.append(history_record)

        csv_row = {
            "epoch": epoch,
            "lr": lr,
            "train_loss": train_metrics["train_loss"],
            "train_dldl_age_loss": train_metrics["train_dldl_age_loss"],
            "train_age_regression_loss": train_metrics["train_age_regression_loss"],
            "train_gender_loss": train_metrics["train_gender_loss"],
            "train_age_accuracy": train_metrics["train_age_accuracy"],
            "train_age_balanced_accuracy": train_metrics["train_age_balanced_accuracy"],
            "train_gender_accuracy": train_metrics["train_gender_accuracy"],
            "train_gender_balanced_accuracy": train_metrics["train_gender_balanced_accuracy"],
            "val_loss": val_metrics["val_loss"],
            "val_dldl_age_loss": val_metrics["val_dldl_age_loss"],
            "val_age_regression_loss": val_metrics["val_age_regression_loss"],
            "val_gender_loss": val_metrics["val_gender_loss"],
            "val_age_accuracy": ckpt["age"]["accuracy"],
            "val_age_balanced_accuracy": ckpt["age"]["balanced_accuracy"],
            "val_gender_accuracy": ckpt["gender"]["accuracy"],
            "val_gender_balanced_accuracy": ckpt["gender"]["balanced_accuracy"],
            "val_combined_balanced_accuracy": ckpt["combined_balanced_accuracy"],
            "val_age_expected_mae": val_metrics["age_expected_mae"],
            "val_age_default_coverage": val_metrics["age"]["coverage"],
            "val_age_default_accuracy": val_metrics["age"]["accuracy"],
            "val_age_default_balanced_accuracy": val_metrics["age"]["balanced_accuracy"],
            "val_gender_default_coverage": val_metrics["gender"]["coverage"],
            "val_gender_default_accuracy": val_metrics["gender"]["accuracy"],
            "val_gender_default_balanced_accuracy": val_metrics["gender"]["balanced_accuracy"],
            "best_metric": "" if best_metric is None else best_metric,
            "patience_counter": patience_counter,
        }
        csv_writer.writerow(csv_row)
        csv_file.flush()

        history_metrics_path.write_text(json.dumps(history, indent=2))
        history_json_path.write_text(json.dumps(history, indent=2))

        if es_enabled and patience_counter >= es_patience:
            stopped_early = True
            print(
                f"Early stopping triggered at epoch {epoch}: "
                f"no improvement in {es_monitor} for {es_patience} epochs."
            )
            break

    csv_file.close()

    if es_restore_best and best_epoch is not None:
        best_checkpoint_path = output_dir / "best.pt"
        if best_checkpoint_path.exists():
            model.load_state_dict(torch.load(best_checkpoint_path, map_location=device))
            print(f"Restored best checkpoint weights from epoch {best_epoch}.")

    summary = {
        "monitor": es_monitor,
        "mode": es_mode,
        "early_stopping_enabled": es_enabled,
        "patience": es_patience,
        "min_delta": es_min_delta,
        "best_epoch": best_epoch,
        "best_metric": best_metric,
        "epochs_configured": epochs,
        "epochs_run": epochs_run,
        "stopped_early": stopped_early,
        "restore_best_weights": es_restore_best,
        "history_csv": str(history_csv_path.relative_to(ROOT)),
        "history_json": str(history_json_path.relative_to(ROOT)),
        "best_checkpoint": str((output_dir / "best.pt").relative_to(ROOT)),
    }
    summary_path.write_text(json.dumps(summary, indent=2))

    print(f"Training done. epochs_run={epochs_run}, stopped_early={stopped_early}")
    print(f"Best epoch={best_epoch}, {es_monitor}={best_metric}")
    print(f"History CSV: {history_csv_path}")
    print(f"History JSON: {history_json_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
