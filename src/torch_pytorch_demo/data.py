from __future__ import annotations

import torch
from torch.utils.data import DataLoader, TensorDataset, random_split

from torch_pytorch_demo.config import TrainingConfig


def create_synthetic_classification_data(config: TrainingConfig) -> TensorDataset:
    generator = torch.Generator().manual_seed(config.seed)
    features = torch.randn(config.samples, config.input_features, generator=generator)
    linear_score = features[:, 0] + (0.6 * features[:, 1]) - (0.4 * features[:, 2])
    labels = (linear_score > 0).long()
    return TensorDataset(features, labels)


def create_data_loaders(config: TrainingConfig) -> tuple[DataLoader, DataLoader]:
    dataset = create_synthetic_classification_data(config)
    train_size = int(0.8 * len(dataset))
    validation_size = len(dataset) - train_size
    generator = torch.Generator().manual_seed(config.seed)
    train_dataset, validation_dataset = random_split(
        dataset,
        [train_size, validation_size],
        generator=generator,
    )
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    validation_loader = DataLoader(validation_dataset, batch_size=config.batch_size)
    return train_loader, validation_loader
