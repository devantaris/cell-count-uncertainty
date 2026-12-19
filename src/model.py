"""Heteroscedastic ResNet-18 count regressor."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class CountRegressor(nn.Module):
    """torchvision resnet18(weights=IMAGENET1K_V1).
    fc replaced with nn.Linear(512, 2) -> (mu_z, log_var_z).

    Outputs are in STANDARDISED target space. The module stores
    target_mean and target_std as buffers and exposes:

      denormalise(mu_z, log_var_z) -> (mu_cells, var_cells)
        mu_cells  = mu_z * std + mean
        var_cells = exp(log_var_z) * std**2

    log_var is clamped to [-10, 10] before exponentiation.
    """

    LOG_VAR_MIN = -10.0
    LOG_VAR_MAX = 10.0

    def __init__(
        self,
        target_mean: float = 0.0,
        target_std: float = 1.0,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Linear(in_features, 2)
        self.backbone = backbone

        self.register_buffer("target_mean", torch.tensor(float(target_mean), dtype=torch.float32))
        self.register_buffer("target_std", torch.tensor(float(target_std), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.backbone(x)
        mu_z = out[:, 0]
        log_var_z = out[:, 1]
        return mu_z, log_var_z

    def denormalise(
        self,
        mu_z: torch.Tensor,
        log_var_z: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        clamped = log_var_z.clamp(self.LOG_VAR_MIN, self.LOG_VAR_MAX)
        mu_cells = mu_z * self.target_std + self.target_mean
        var_cells = torch.exp(clamped) * (self.target_std ** 2)
        return mu_cells, var_cells
