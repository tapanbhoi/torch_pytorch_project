from __future__ import annotations

import argparse
from pathlib import Path

import torch

from torch_pytorch_demo.config import TrainingConfig
from torch_pytorch_demo.model import load_model


def predict(features: list[float], config: TrainingConfig | None = None) -> int:
    active_config = config or TrainingConfig()
    if len(features) != active_config.input_features:
        raise ValueError(f"Expected {active_config.input_features} features, got {len(features)}.")

    model = load_model(active_config)
    tensor = torch.tensor([features], dtype=torch.float32)
    with torch.no_grad():
        return int(model(tensor).argmax(dim=1).item())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run prediction with a trained PyTorch model.")
    parser.add_argument("features", nargs="+", type=float)
    parser.add_argument("--model-path", default=str(TrainingConfig.model_path))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = TrainingConfig(model_path=Path(args.model_path))
    predicted_class = predict(args.features, config)
    print(f"predicted_class={predicted_class}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
