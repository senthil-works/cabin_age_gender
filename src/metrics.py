"""Evaluation metrics including confidence-threshold abstention."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from constants import AGE_BIN_CENTERS, AGE_BIN_LABELS, GENDER_LABELS


def threshold_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    labels_human: list[str],
    threshold: float,
) -> dict:
    """Metrics after abstaining when max confidence < threshold."""
    probs = F.softmax(logits, dim=1)
    conf, preds = probs.max(dim=1)
    labels_np = labels.cpu().numpy()
    preds_np = preds.cpu().numpy()
    conf_np = conf.cpu().numpy()

    keep = conf_np >= float(threshold)
    coverage = float(keep.mean()) if len(keep) else 0.0
    abstention_rate = 1.0 - coverage

    if keep.sum() == 0:
        return {
            "threshold": float(threshold),
            "coverage": 0.0,
            "abstention_rate": 1.0,
            "accuracy": 0.0,
            "balanced_accuracy": 0.0,
            "per_class_recall": {name: 0.0 for name in labels_human},
            "num_retained": 0,
        }

    retained_labels = labels_np[keep]
    retained_preds = preds_np[keep]
    accuracy = float((retained_preds == retained_labels).mean())

    recalls = {}
    present_classes = []
    for cls_idx, name in enumerate(labels_human):
        mask = retained_labels == cls_idx
        if mask.sum() > 0:
            recalls[name] = float((retained_preds[mask] == cls_idx).mean())
            present_classes.append(cls_idx)
        else:
            recalls[name] = 0.0
    balanced_accuracy = (
        float(np.mean([recalls[labels_human[c]] for c in present_classes]))
        if present_classes
        else 0.0
    )

    return {
        "threshold": float(threshold),
        "coverage": coverage,
        "abstention_rate": abstention_rate,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "per_class_recall": recalls,
        "num_retained": int(keep.sum()),
    }


def confusion_matrix(logits: torch.Tensor, labels: torch.Tensor, num_classes: int) -> list[list[int]]:
    preds = logits.argmax(dim=1).cpu().numpy()
    labels_np = labels.cpu().numpy()
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(labels_np, preds):
        cm[t, p] += 1
    return cm.tolist()


def expected_age_mae(age_logits: torch.Tensor, age_values: torch.Tensor) -> float:
    probs = F.softmax(age_logits, dim=1)
    centers = torch.tensor(AGE_BIN_CENTERS, dtype=torch.float32, device=age_logits.device)
    expected = (probs * centers.view(1, -1)).sum(dim=1)
    return float((expected - age_values.to(age_logits.device).float()).abs().mean().item())


def full_evaluation(
    age_logits: torch.Tensor,
    gender_logits: torch.Tensor,
    age_bins: torch.Tensor,
    gender_idx: torch.Tensor,
    age_values: torch.Tensor,
    confidence_thresholds: list[float],
    default_threshold: float,
) -> dict:
    age_probs = F.softmax(age_logits, dim=1)
    age_conf = age_probs.max(dim=1).values
    gender_probs = F.softmax(gender_logits, dim=1)
    gender_conf = gender_probs.max(dim=1).values
    # Ensure threshold 0.0 is present for the confusion matrix / raw metrics.
    thresholds = sorted(set(float(t) for t in confidence_thresholds) | {0.0, float(default_threshold)})

    age_sweep = [threshold_metrics(age_logits, age_bins, AGE_BIN_LABELS, t) for t in thresholds]
    gender_sweep = [threshold_metrics(gender_logits, gender_idx, GENDER_LABELS, t) for t in thresholds]

    def find_entry(sweep: list[dict], threshold: float) -> dict:
        for entry in sweep:
            if entry["threshold"] == float(threshold):
                return entry
        raise ValueError(f"threshold {threshold} not found")

    return {
        "thresholds": thresholds,
        "default_threshold": float(default_threshold),
        "age": find_entry(age_sweep, default_threshold),
        "gender": find_entry(gender_sweep, default_threshold),
        "age_threshold_sweep": age_sweep,
        "gender_threshold_sweep": gender_sweep,
        "age_confusion_matrix": confusion_matrix(age_logits, age_bins, len(AGE_BIN_LABELS)),
        "age_confusion_matrix_labels": AGE_BIN_LABELS,
        "age_expected_mae": expected_age_mae(age_logits, age_values),
        "num_age_samples": int(age_bins.numel()),
        "num_gender_samples": int(gender_idx.numel()),
        "age_mean_confidence": float(age_conf.mean().item()),
        "gender_mean_confidence": float(gender_conf.mean().item()),
    }
