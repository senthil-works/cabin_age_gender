"""Focal loss supporting hard labels and DLDL-style soft distributions."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor | None = None,
    gamma: float = 2.0,
    target_is_distribution: bool = False,
    label_smoothing: float = 0.0,
    reduction: str = "mean",
) -> torch.Tensor:
    """Multiclass focal loss.

    Args:
        logits: (B, C) raw logits.
        targets: (B,) integer labels when target_is_distribution=False, or
                 (B, C) normalized soft distributions when True.
        weights: optional per-class weights, shape (C,).
        gamma: focal modulation exponent.
        target_is_distribution: use DLDL soft target distribution.
        label_smoothing: optional smoothing for hard labels only.
    """
    log_probs = F.log_softmax(logits, dim=1)
    probs = log_probs.exp()
    num_classes = logits.size(1)

    if target_is_distribution:
        target = targets.to(logits.device).float()
    else:
        target = F.one_hot(targets.to(logits.device), num_classes=num_classes).float()
        if label_smoothing > 0.0:
            target = target * (1.0 - label_smoothing) + label_smoothing / num_classes

    focal_factor = (1.0 - probs).clamp(min=0.0).pow(gamma)
    loss = -target * focal_factor * log_probs

    if weights is not None:
        loss = loss * weights.to(logits.device).float().view(1, -1)

    loss = loss.sum(dim=1)
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    return loss
