# Torch PyTorch Project

Small PyTorch project that trains and tests a neural network classifier on synthetic tabular data.

## What It Contains

- `torch` model definition
- Synthetic dataset generation
- Training and evaluation loop
- Model save/load
- Prediction command
- Optional vLLM text generation wrapper
- Optional vLLM OpenAI-compatible server launcher
- Pytest test suite
- Single `main.py` launcher

## Project Structure

```text
torch_pytorch_project/
├── src/torch_pytorch_demo/
│   ├── config.py
│   ├── data.py
│   ├── model.py
│   ├── predict.py
│   ├── train.py
│   └── vllm_inference.py
├── tests/
├── models/
├── reports/
├── Jenkinsfile
├── main.py
├── pyproject.toml
└── README.md
```

## Setup

```bash
cd /Users/tapanbhoi/Documents/Container/torch_pytorch_project
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Run

Use the main launcher:

```bash
python3 main.py setup
python3 main.py train
python3 main.py predict -- 0.2 0.3 0.4 0.5
python3 main.py test
```

Direct commands also work:

```bash
pytorch-demo-train
pytorch-demo-predict 0.2 0.3 0.4 0.5
pytest
```

## vLLM

vLLM is implemented as an optional integration:

```bash
python3 main.py vllm -- check
python3 main.py vllm -- generate "Explain PyTorch in one sentence" --model facebook/opt-125m
python3 main.py vllm -- serve --model facebook/opt-125m --host 127.0.0.1 --port 8000
```

Install the vLLM extra on a supported Python/runtime:

```bash
python3 main.py setup-vllm
```

Current vLLM docs state that vLLM requires Python 3.10+ and recommends `uv`.
This Mac project is currently using Python 3.9, so the vLLM code is lazy-loaded
and tested with mocks. Real vLLM serving should run in a Python 3.10+ runtime,
ideally Linux with a supported GPU or another supported vLLM platform.

## Pipeline

The project uses Jenkins for CI:

- Jenkins pipeline: `Jenkinsfile`
- Local Jenkins multibranch installer: `scripts/install_local_jenkins_multibranch.py`

The pipeline runs lint, tests, a short training smoke run, and a non-blocking
vLLM availability check. Test execution writes JUnit and Allure raw results:

```text
reports/junit/pytest-results.xml
reports/allure-results/
```

Jenkins publishes JUnit results to the **Tests** tab and archives `reports/**`.
The Jenkinsfile also generates an Allure HTML report:

```text
reports/allure-report/index.html
```

Jenkins archives the generated report under `reports/allure-report/`, so
`index.html` is available from the build artifacts. The pipeline uses
`npx allure-commandline`, so it does not depend on global Jenkins Allure Tool
configuration.

Real vLLM serving should be run on a supported Python 3.10+ vLLM runtime.

Install the local Jenkins multibranch job:

```bash
python3 scripts/install_local_jenkins_multibranch.py --force
```

## Notes

The project uses a generated dataset, so it does not require downloading external data.
