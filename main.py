from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
VENV_DIR = PROJECT_ROOT / ".venv"
PYTHON = VENV_DIR / "bin" / "python"


def run(command: list[str]) -> int:
    print(f"\n$ {' '.join(command)}", flush=True)
    return subprocess.call(command, cwd=PROJECT_ROOT)


def ensure_venv() -> int:
    if PYTHON.exists():
        return 0
    return run([sys.executable, "-m", "venv", str(VENV_DIR)])


def setup(extra: str | None = None) -> int:
    result = ensure_venv()
    if result != 0:
        return result
    result = run([str(PYTHON), "-m", "pip", "install", "wheel"])
    if result != 0:
        return result
    package = f".[{extra}]" if extra else "."
    return run([str(PYTHON), "-m", "pip", "install", "--no-build-isolation", "-e", package])


def train(args: list[str]) -> int:
    result = ensure_venv()
    if result != 0:
        return result
    return run([str(PYTHON), "-m", "torch_pytorch_demo.train", *args])


def predict(args: list[str]) -> int:
    result = ensure_venv()
    if result != 0:
        return result
    return run([str(PYTHON), "-m", "torch_pytorch_demo.predict", *args])


def test(args: list[str]) -> int:
    result = ensure_venv()
    if result != 0:
        return result
    report_args = [
        "--junitxml=reports/junit/pytest-results.xml",
        "--alluredir=reports/allure-results",
    ]
    return run([str(PYTHON), "-m", "pytest", *report_args, *args])


def lint() -> int:
    result = ensure_venv()
    if result != 0:
        return result
    return run([str(PYTHON), "-m", "ruff", "check", "."])


def vllm(args: list[str]) -> int:
    result = ensure_venv()
    if result != 0:
        return result
    return run([str(PYTHON), "-m", "torch_pytorch_demo.vllm_inference", *args])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Main launcher for the PyTorch demo project.")
    parser.add_argument(
        "command",
        choices=[
            "setup",
            "setup-dev",
            "setup-vllm",
            "train",
            "predict",
            "test",
            "lint",
            "vllm",
        ],
    )
    parser.add_argument("args", nargs=argparse.REMAINDER)
    return parser.parse_args()


def main() -> int:
    parsed = parse_args()
    command_args = parsed.args
    if command_args and command_args[0] == "--":
        command_args = command_args[1:]

    if parsed.command == "setup":
        return setup()
    if parsed.command == "setup-dev":
        return setup("dev")
    if parsed.command == "setup-vllm":
        return setup("vllm")
    if parsed.command == "train":
        return train(command_args)
    if parsed.command == "predict":
        return predict(command_args)
    if parsed.command == "test":
        return test(command_args)
    if parsed.command == "lint":
        return lint()
    if parsed.command == "vllm":
        return vllm(command_args)
    raise ValueError(f"Unsupported command: {parsed.command}")


if __name__ == "__main__":
    raise SystemExit(main())
