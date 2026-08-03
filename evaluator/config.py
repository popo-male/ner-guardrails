from enum import Enum
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Device(str, Enum):
    CPU = "cpu"
    GPU = "gpu"
    CUDA = "cuda"


class EnsembleStrategy(str, Enum):
    LONGEST_SPAN = "longest_span"
    HIGHEST_CONFIDENCE = "highest_confidence"
    PRIORITY_ORDER = "priority_order"
    UNION_ALL = "union_all"


# YAML configuration models
class EnsembleConfig(BaseModel):
    strategy: EnsembleStrategy = EnsembleStrategy.HIGHEST_CONFIDENCE


class ModelConfig(BaseModel):
    name: str
    type: str = "huggingface"
    model_path: str | None = None
    optional: bool = True
    enabled: bool = True
    # ONNX specific settings
    onnx_model: bool = False
    onnx_model_file: str | None = None
    # Supports both list of categories or dictionary of category mappings
    categories: list[str] | dict[str, list[str]]


class EvaluatorConfig(BaseModel):
    ensemble: EnsembleConfig
    categories: dict[str, list[str]]
    models: list[ModelConfig]


class Settings(BaseSettings):
    grpc_port: int = Field(default=50051, validation_alias="GRPC_PORT")
    max_workers: int = Field(default=10, validation_alias="MAX_WORKERS")
    log_level: str = Field(default="INFO", validation_alias="LOG_LEVEL")
    log_dir: str = Field(default="logs", validation_alias="LOG_DIR")
    log_file: str = Field(default="app.log", validation_alias="LOG_FILE")
    device: Device = Field(default=Device.CPU, validation_alias="DEVICE")
    global_timeout_ms: int = Field(default=500, validation_alias="GLOBAL_TIMEOUT_MS")
    config_path: str = Field(default="config.yaml", validation_alias="CONFIG_PATH")
    hf_token: str | None = Field(default=None, validation_alias="HF_TOKEN")

    evaluator: EvaluatorConfig | None = Field(default=None)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @model_validator(mode="after")
    def load_yaml_config(self) -> "Settings":
        config_file = Path(self.config_path)

        # Resolve relative config paths if CWD does not contain config.yaml
        if not config_file.is_absolute() and not config_file.exists():
            base_dir = Path(__file__).resolve().parent

            # 1. Check same directory as config.py
            if (base_dir / self.config_path).exists():
                config_file = base_dir / self.config_path
            # 2. Check parent directory (if config.py is in src/ or tests/)
            elif (base_dir.parent / self.config_path).exists():
                config_file = base_dir.parent / self.config_path

        if not config_file.exists():
            raise FileNotFoundError(
                f"Configuration YAML file not found at path: '{self.config_path}' "
                f"(resolved to '{config_file.resolve()}')"
            )

        with open(config_file, "r", encoding="utf-8") as f:
            yaml_data = yaml.safe_load(f)

        if not yaml_data or "evaluator" not in yaml_data:
            raise ValueError(
                f"Invalid configuration file: missing root key 'evaluator' in {config_file}"
            )

        self.evaluator = EvaluatorConfig(**yaml_data["evaluator"])
        return self


settings = Settings()
