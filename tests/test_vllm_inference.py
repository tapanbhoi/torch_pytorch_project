import sys
import types

import pytest

from torch_pytorch_demo.vllm_inference import (
    VllmConfig,
    VllmTextGenerator,
    is_vllm_available,
    server_command,
)


def test_vllm_availability_returns_boolean():
    assert isinstance(is_vllm_available(), bool)


def test_server_command_builds_openai_compatible_server_command():
    command = server_command(VllmConfig(model="facebook/opt-125m", port=9000))

    assert command[:3] == [sys.executable, "-m", "vllm.entrypoints.openai.api_server"]
    assert "--model" in command
    assert "facebook/opt-125m" in command
    assert "--port" in command
    assert "9000" in command


def test_generator_uses_vllm_lazy_import(monkeypatch):
    fake_vllm = types.ModuleType("vllm")

    class FakeSamplingParams:
        def __init__(self, temperature, max_tokens):
            self.temperature = temperature
            self.max_tokens = max_tokens

    class FakeLLM:
        def __init__(self, model, dtype):
            self.model = model
            self.dtype = dtype

        def generate(self, prompts, sampling_params):
            assert prompts == ["hello"]
            assert sampling_params.max_tokens == 5
            result = types.SimpleNamespace(
                outputs=[types.SimpleNamespace(text=" world")],
            )
            return [result]

    fake_vllm.LLM = FakeLLM
    fake_vllm.SamplingParams = FakeSamplingParams
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setattr("torch_pytorch_demo.vllm_inference.is_vllm_available", lambda: True)

    generator = VllmTextGenerator(VllmConfig(model="fake-model", max_tokens=5))

    assert generator.generate("hello") == " world"


def test_generator_fails_clearly_when_vllm_is_missing(monkeypatch):
    monkeypatch.setattr("torch_pytorch_demo.vllm_inference.is_vllm_available", lambda: False)

    with pytest.raises(RuntimeError, match="vLLM is not installed"):
        VllmTextGenerator(VllmConfig())
