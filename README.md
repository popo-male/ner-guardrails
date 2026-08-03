# NER Guardrails & PII Evaluator Service

An asynchronous, high-performance **gRPC microservice** and benchmarking framework for Named Entity Recognition (NER) and Personally Identifiable Information (PII) detection.

Built with **Python**, **gRPC**, **Pydantic**, **HuggingFace Transformers**, and **GLiNER** (with ONNX support), this service allows loading multi-model ensembles, standardizing entity labels across categories, and serving fast, deduplicated predictions. Fast package & project management is handled with **[`uv`](https://github.com/astral-sh/uv)**.

---

## Features

- **Asynchronous gRPC Service**: Built with `grpc.aio` supporting high concurrency, gRPC Health Checking (`grpc.health.v1`), and Reflection.
- **Multi-Model Ensemble Engine**: Dynamically load HuggingFace Transformers and GLiNER models (PyTorch or ONNX runtime).
- **Categorized Entity Standardization**: Maps diverse model labels to standardized categories (`General`, `Finance`, `IT`, etc.) defined in `config.yaml`.
- **Ensemble & Deduplication**: Combines predictions across multiple models using configurable strategies (`highest_confidence`, `longest_span`, `priority_order`, `union_all`).
- **Comprehensive Benchmarking Tools**:
  - **`benchmark.py`**: Latency and throughput benchmark against the gRPC service.
  - **`benchmark_llm.py`**: Latency benchmark against structured LLM completion endpoints using Pydantic JSON Schema.
  - **`benchmark_evaluator.py`**: In-process parallel model execution & latency analysis.
- **Configuration & Extensibility**: Centralized configuration via `config.yaml` and `.env`, with a modular `ModelFactory` architecture for adding custom model sources.

---

## 📁 Directory Structure

```
ner-guardrails/
├── config.yaml                # Model, category, and ensemble configuration
├── config.yaml.example        # Example configuration template
├── .env                       # Environment variable overrides
├── main.py                    # Service entrypoint to start the gRPC server
├── evaluator/                 # Core service implementation
│   ├── config.py              # Settings loader using Pydantic Settings
│   ├── server.py              # Async gRPC server & health check implementation
│   └── models/                # Model engine abstractions
│       ├── base.py            # Abstract BaseNERModel class & Entity model
│       ├── evaluator.py       # EvaluatorEngine (model runner & deduplication)
│       ├── factory.py         # ModelFactory for dynamic model loading
│       ├── gliner.py          # GLiNER model runner (ONNX & PyTorch)
│       └── huggingface.py     # HuggingFace token classification pipeline
├── proto/                     # Protocol Buffer definitions & compiled stubs
│   ├── ner_evaluator.proto    # gRPC service schema
│   ├── ner_evaluator_pb2.py
│   └── ner_evaluator_pb2_grpc.py
├── scripts/                   # Benchmarking & model management utilities
│   ├── benchmark.py           # gRPC service latency benchmark script
│   ├── benchmark_llm.py       # LLM API latency benchmark script (Pydantic JSON schema)
│   ├── benchmark_evaluator.py # In-process engine latency evaluator
│   ├── check_model_sizes.py   # Utility to check model parameter & disk sizes
│   ├── download_models.py     # Helper to download models from HuggingFace
│   └── test.txt               # Benchmark sample dataset
└── tests/                     # Pytest unit & integration test suite
```

---

## Getting Started with `uv`

### 1. Installation

Ensure [`uv`](https://github.com/astral-sh/uv) is installed. Install dependencies and set up your virtual environment using `uv`:

```bash
# Sync dependencies using uv
uv sync
```

### 2. Download Models

Use `uv` to run the model downloader script:

```bash
# Download enabled models defined in config.yaml
uv run python scripts/download_models.py
```

### 3. Start the gRPC Server

Launch the gRPC server using `uv`:

```bash
uv run python main.py
```

Output:

```
2026-08-03 10:00:00 [INFO] Main: Starting gRPC server...
2026-08-03 10:00:00 [INFO] gRPCServer: Initializing models...
2026-08-03 10:00:02 [INFO] gRPCServer: Warmup completed.
2026-08-03 10:00:02 [INFO] gRPCServer: Starting gRPC server on [::]:50051...
```

---

## Model Downloader Arguments (`scripts/download_models.py`)

The `download_models.py` script provides flexible CLI options for downloading models from Hugging Face:

```bash
# 1. Download enabled models configured in config.yaml (default)
uv run python scripts/download_models.py

# 2. Include disabled models from config.yaml as well
uv run python scripts/download_models.py --all

# 3. Download a specific Hugging Face repository directly by ID
uv run python scripts/download_models.py --model ab-ai/pii_model

# 4. Download a specific model to a custom output directory
uv run python scripts/download_models.py --model ab-ai/pii_model --output models/custom/pii_model

# 5. Provide a Hugging Face token directly via CLI (overrides .env)
uv run python scripts/download_models.py --token hf_xxxxxxxxxxxxxxxxx

# 6. Force re-downloading existing model files
uv run python scripts/download_models.py --force
```

### Available Arguments

| Argument | Short | Description |
| :--- | :--- | :--- |
| `--model` | `-m` | Hugging Face repository ID (e.g. `ab-ai/pii_model`). If omitted, reads models from `config.yaml`. |
| `--output` | `-o` | Local target output directory. Defaults to `models/<repo_id>` or `model_path` in `config.yaml`. |
| `--token` | `-t` | Hugging Face API Token (overrides `HF_TOKEN` from `.env`). |
| `--all` | | Include disabled models (`enabled: false`) when reading from `config.yaml`. |
| `--force` | `-f` | Force re-downloading files even if they already exist locally. |

---

## How to Add a New Model Source

Adding a custom model type (e.g. SpaCy, Flair, Triton, or custom API/ONNX runner) requires three simple steps:

### Step 1: Create a Model Handler Class

Create a new script in `evaluator/models/` (for example, `evaluator/models/spacy.py`) that inherits from `BaseNERModel` (`evaluator/models/base.py`):

```python
# evaluator/models/spacy.py
import spacy
from evaluator.models.base import BaseNERModel, Entity

class SpacyNERModel(BaseNERModel):
    def load(self) -> None:
        model_path = self.config.model_path or self.config.name
        self.model = spacy.load(model_path)
        self.is_loaded = True

    def predict(self, text: str) -> list[Entity]:
        doc = self.model(text)
        entities = []
        for ent in doc.ents:
            # Map model output label to standardized category if configured
            mapped_label = self._map_category(ent.label_)
            if mapped_label:
                entities.append(
                    Entity(
                        text=ent.text,
                        label=mapped_label,
                        confidence=1.0,
                        start=ent.start_char,
                        end=ent.end_char,
                    )
                )
        return entities
```

### Step 2: Register the Handler in `ModelFactory`

Open `evaluator/models/factory.py`, import your new model class, and register it in `_handlers`:

```python
# evaluator/models/factory.py
from typing import ClassVar
from evaluator.config import ModelConfig
from evaluator.models.base import BaseNERModel
from evaluator.models.gliner import GlinerNERModel
from evaluator.models.huggingface import HuggingFaceNERModel
from evaluator.models.spacy import SpacyNERModel  # 1. Import new class

class ModelFactory:
    _handlers: ClassVar[dict[str, type[BaseNERModel]]] = {
        "huggingface": HuggingFaceNERModel,
        "gliner": GlinerNERModel,
        "spacy": SpacyNERModel,                    # 2. Register new model type key
    }

    @classmethod
    def create(cls, config: ModelConfig, device: str) -> BaseNERModel:
        handler_cls = cls._handlers.get(config.type.lower())
        if not handler_cls:
            raise ValueError(
                f"Unsupported model type '{config.type}' for model '{config.name}'"
            )
        return handler_cls(config, device)
```

### Step 3: Configure the Model in `config.yaml`

Add the new model block under `evaluator.models` in `config.yaml` and set `enabled: true`:

```yaml
evaluator:
  models:
    - name: "en_core_web_sm"
      type: "spacy"              # Must match key registered in ModelFactory
      model_path: "models/spacy/en_core_web_sm"
      enabled: true              # Set to true to activate in the ensemble
      optional: true
      categories:
        - "General"
```

---

## ⚙️ Configuration & Environment Variables

### `config.yaml`

```yaml
evaluator:
  ensemble:
    strategy: "highest_confidence"  # Options: highest_confidence, longest_span, priority_order, union_all

  categories:
    General:
      - "Name"
      - "Phone"
      - "Email"
      - "Address"
      - "Age"
      - "Username"
      - "Password"
      - "Driver ID"
      - "License plate"
      - "Vehicle Identification number (VIN)"
    Finance:
      - "CVV"
      - "Credit/Debit card expiry"
      - "Credit/Debit card number"
      - "Personal identification number (PIN)"
      - "International Bank Account Number"
      - "SWIFT code"
    IT:
      - "IPv4 address"
      - "Media access control (MAC) address"
      - "Web address"
      - "AWS access key"
      - "AWS secret key"

  models:
    - name: "ab-ai/pii_model"
      type: "huggingface"
      model_path: "models/ab-ai/pii_model"
      enabled: true
      optional: true
      categories:
        - "General"
        - "Finance"

    - name: "nvidia/gliner-PII"
      type: "gliner"
      model_path: "models/nvidia/gliner-PII"
      enabled: true
      optional: true
      categories:
        - "General"
        - "Finance"
        - "IT"
```

### Environment Variables (`.env`)

```env
GRPC_PORT=50051
MAX_WORKERS=10
LOG_LEVEL=INFO
DEVICE=cpu              # cpu | gpu | cuda
CONFIG_PATH=config.yaml
```

---

## Benchmarking Scripts

Run benchmark commands using `uv`:

### 1. gRPC Service Benchmark (`scripts/benchmark.py`)

Measures request latency and entity detection against the running gRPC service:

```bash
uv run python scripts/benchmark.py
```

### 2. LLM API Latency Benchmark (`scripts/benchmark_llm.py`)

Measures PII detection latency against an OpenAI-compatible LLM completion endpoint using structured outputs powered by **Pydantic JSON Schema** dynamically loaded from `config.yaml`.

```bash
uv run python scripts/benchmark_llm.py
```

Options:

- Override target endpoint: `export LLM_API_URL="http://192.168.2.134:32099/v1/chat/completions"`
- Override target model: `export LLM_MODEL="gemma-4-E4B"`
- Pass custom dataset: `uv run python scripts/benchmark_llm.py /path/to/custom_input.txt`

### 3. In-Process Model Benchmark (`scripts/benchmark_evaluator.py`)

Runs parallel model predictions directly in-process to measure per-model inference latencies:

```bash
uv run python scripts/benchmark_evaluator.py
```

---

## 🧪 Running Tests

Execute the test suite using `uv`:

```bash
uv run pytest
```

---

## 🤝 Protocol Buffer Compilation

If you modify `proto/ner_evaluator.proto`, recompile the stubs using `uv`:

```bash
uv run python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. proto/ner_evaluator.proto
```
