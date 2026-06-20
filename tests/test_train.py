from pathlib import Path

from torch_pytorch_demo.config import TrainingConfig
from torch_pytorch_demo.train import train


def test_training_saves_model_and_returns_metrics(tmp_path: Path):
    config = TrainingConfig(samples=96, epochs=5, model_path=tmp_path / "classifier.pt")

    metrics = train(config)

    assert config.model_path.exists()
    assert metrics["loss"] > 0
    assert 0 <= metrics["accuracy"] <= 1
