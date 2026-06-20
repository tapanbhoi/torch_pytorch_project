from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class VllmConfig:
    model: str = "facebook/opt-125m"
    temperature: float = 0.7
    max_tokens: int = 64
    host: str = "127.0.0.1"
    port: int = 8000
    dtype: str = "auto"


def is_vllm_available() -> bool:
    return importlib.util.find_spec("vllm") is not None


def require_vllm() -> None:
    if is_vllm_available():
        return
    raise RuntimeError(
        "vLLM is not installed in this environment. "
        "Use Python 3.10+ and run `python3 main.py setup-vllm`, or install vLLM "
        "on a supported Linux/GPU or supported CPU runtime."
    )


class VllmTextGenerator:
    def __init__(self, config: VllmConfig) -> None:
        require_vllm()
        from vllm import LLM, SamplingParams

        self.config = config
        self.llm = LLM(model=config.model, dtype=config.dtype)
        self.sampling_params = SamplingParams(
            temperature=config.temperature,
            max_tokens=config.max_tokens,
        )

    def generate(self, prompt: str) -> str:
        outputs = self.llm.generate([prompt], self.sampling_params)
        return outputs[0].outputs[0].text


def server_command(config: VllmConfig) -> list[str]:
    return [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        config.model,
        "--host",
        config.host,
        "--port",
        str(config.port),
        "--dtype",
        config.dtype,
    ]


def serve(config: VllmConfig) -> int:
    require_vllm()
    return subprocess.call(server_command(config))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="vLLM inference utilities.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    check_parser = subparsers.add_parser("check", help="Check vLLM availability.")
    check_parser.set_defaults(command="check")

    generate_parser = subparsers.add_parser("generate", help="Generate text using vLLM.")
    generate_parser.add_argument("prompt")
    add_common_model_args(generate_parser)
    generate_parser.add_argument("--temperature", type=float, default=VllmConfig.temperature)
    generate_parser.add_argument("--max-tokens", type=int, default=VllmConfig.max_tokens)

    serve_parser = subparsers.add_parser("serve", help="Start vLLM OpenAI-compatible server.")
    add_common_model_args(serve_parser)
    serve_parser.add_argument("--host", default=VllmConfig.host)
    serve_parser.add_argument("--port", type=int, default=VllmConfig.port)

    return parser.parse_args()


def add_common_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default=VllmConfig.model)
    parser.add_argument("--dtype", default=VllmConfig.dtype)


def main() -> int:
    args = parse_args()
    if args.command == "check":
        available = is_vllm_available()
        print(f"vllm_available={str(available).lower()}")
        if not available:
            print("vLLM requires Python 3.10+ and a supported runtime.")
        return 0 if available else 1

    if args.command == "generate":
        config = VllmConfig(
            model=args.model,
            dtype=args.dtype,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        print(VllmTextGenerator(config).generate(args.prompt))
        return 0

    if args.command == "serve":
        config = VllmConfig(
            model=args.model,
            dtype=args.dtype,
            host=args.host,
            port=args.port,
        )
        return serve(config)

    raise ValueError(f"Unsupported vLLM command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
