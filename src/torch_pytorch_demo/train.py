from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import torch
from torch import nn

from torch_pytorch_demo.config import TrainingConfig
from torch_pytorch_demo.data import create_data_loaders
from torch_pytorch_demo.model import build_model, save_model


def train_one_epoch(
    model: nn.Module,
    data_loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_function: nn.Module,
) -> float:
    model.train()
    total_loss = 0.0
    for features, labels in data_loader:
        optimizer.zero_grad()
        logits = model(features)
        loss = loss_function(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * features.size(0)
    return total_loss / len(data_loader.dataset)


def evaluate(model: nn.Module, data_loader: torch.utils.data.DataLoader) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for features, labels in data_loader:
            predictions = model(features).argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.numel()
    return correct / total


def train(config: TrainingConfig) -> dict[str, float]:
    train_loader, validation_loader = create_data_loaders(config)
    model = build_model(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    loss_function = nn.CrossEntropyLoss()

    final_loss = 0.0
    for _ in range(config.epochs):
        final_loss = train_one_epoch(model, train_loader, optimizer, loss_function)

    accuracy = evaluate(model, validation_loader)
    save_model(model, config.model_path)
    return {"loss": final_loss, "accuracy": accuracy}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the PyTorch demo classifier.")
    parser.add_argument("--epochs", type=int, default=TrainingConfig.epochs)
    parser.add_argument("--samples", type=int, default=TrainingConfig.samples)
    parser.add_argument("--learning-rate", type=float, default=TrainingConfig.learning_rate)
    parser.add_argument("--model-path", default=str(TrainingConfig.model_path))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = replace(
        TrainingConfig(),
        epochs=args.epochs,
        samples=args.samples,
        learning_rate=args.learning_rate,
        model_path=Path(args.model_path),
    )
    metrics = train(config)
    print(f"loss={metrics['loss']:.4f}")
    print(f"accuracy={metrics['accuracy']:.4f}")
    print(f"model={config.model_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
