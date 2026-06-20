import torch

from torch_pytorch_demo.config import TrainingConfig
from torch_pytorch_demo.data import create_data_loaders, create_synthetic_classification_data


def test_synthetic_dataset_shape_and_label_type():
    config = TrainingConfig(samples=20, input_features=4)

    dataset = create_synthetic_classification_data(config)
    features, label = dataset[0]

    assert len(dataset) == 20
    assert features.shape == torch.Size([4])
    assert label.dtype == torch.long


def test_data_loaders_split_dataset():
    config = TrainingConfig(samples=50, batch_size=10)

    train_loader, validation_loader = create_data_loaders(config)

    assert len(train_loader.dataset) == 40
    assert len(validation_loader.dataset) == 10
