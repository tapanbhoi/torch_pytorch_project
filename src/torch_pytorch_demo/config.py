from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TrainingConfig:
    input_features: int = 4
    hidden_units: int = 16
    output_classes: int = 2
    samples: int = 512
    epochs: int = 40
    learning_rate: float = 0.03
    batch_size: int = 32
    seed: int = 42
    model_path: Path = Path("models/classifier.pt")
