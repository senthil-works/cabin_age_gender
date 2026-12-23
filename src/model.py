"""MobileNetV3-Small multi-task age/gender model baseline."""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights


class AgeGenderModel(nn.Module):
    def __init__(
        self,
        num_age_classes: int = 10,
        num_gender_classes: int = 2,
        pretrained: bool = True,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = mobilenet_v3_small(weights=weights)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.embed_dim = backbone.classifier[0].in_features  # 576 for MobileNetV3-Small

        self.age_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.embed_dim, num_age_classes),
        )
        self.gender_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.embed_dim, num_gender_classes),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.avgpool(self.features(x))
        feat = torch.flatten(feat, 1)
        return self.age_head(feat), self.gender_head(feat)
