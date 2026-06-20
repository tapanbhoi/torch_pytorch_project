import torch

from torch_pytorch_demo.config import TrainingConfig
from torch_pytorch_demo.model import build_model


def test_model_forward_returns_class_logits():
    config = TrainingConfig(input_features=4, hidden_units=8, output_classes=2)
    model = build_model(config)
    features = torch.randn(5, config.input_features)

    output = model(features)

    assert output.shape == torch.Size([5, 2])
