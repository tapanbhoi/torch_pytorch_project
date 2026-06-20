from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from torch_pytorch_demo.config import TrainingConfig


class SimpleClassifier(nn.Module):
    def __init__(self, config: TrainingConfig) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(config.input_features, config.hidden_units),
            nn.ReLU(),
            nn.Linear(config.hidden_units, config.output_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)


def build_model(config: TrainingConfig) -> SimpleClassifier:
    torch.manual_seed(config.seed)
    return SimpleClassifier(config)


def save_model(model: nn.Module, model_path: Path) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_path)


def load_model(config: TrainingConfig, model_path: Path | None = None) -> SimpleClassifier:
    path = model_path or config.model_path
    model = build_model(config)
    state = torch.load(path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model
