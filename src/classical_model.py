"""Classical baselines on the same cached features, splits and seeds as the hybrid model.

- ``ClassicalMatchedHead``: identical to the hybrid head, except the quantum layer is
  replaced by a tiny MLP whose parameter count is as close as possible to the
  circuit's (so any difference is not just "more parameters").
- ``NoMiddleHead``: projection → classifier with nothing in between (the
  "quantum layer vs none" ablation).
- ``LinearProbe``: logistic regression on the 512-d features (the strong default).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def matched_hidden_size(n_qubits: int, target_params: int) -> int:
    """Hidden width h so that Linear(n→h) + Linear(h→n) has about ``target_params`` parameters."""
    # params = n*h + h + h*n + n = h(2n + 1) + n
    return max(1, round((target_params - n_qubits) / (2 * n_qubits + 1)))


class ClassicalMatchedHead(nn.Module):
    def __init__(self, num_classes: int, n_qubits: int, target_params: int, feature_dim: int = 512):
        super().__init__()
        h = matched_hidden_size(n_qubits, target_params)
        self.projection = nn.Linear(feature_dim, n_qubits)
        self.middle = nn.Sequential(nn.Linear(n_qubits, h), nn.Tanh(), nn.Linear(h, n_qubits), nn.Tanh())
        self.classifier = nn.Linear(n_qubits, num_classes)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        z = torch.tanh(self.projection(features)) * math.pi  # same input range the circuit sees
        return self.classifier(self.middle(z))

    def middle_parameter_count(self) -> int:
        return sum(p.numel() for p in self.middle.parameters())


class NoMiddleHead(nn.Module):
    def __init__(self, num_classes: int, n_qubits: int, feature_dim: int = 512):
        super().__init__()
        self.projection = nn.Linear(feature_dim, n_qubits)
        self.classifier = nn.Linear(n_qubits, num_classes)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.classifier(torch.tanh(self.projection(features)) * math.pi)


class LinearProbe(nn.Module):
    def __init__(self, num_classes: int, feature_dim: int = 512):
        super().__init__()
        self.classifier = nn.Linear(feature_dim, num_classes)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.classifier(features)


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
