import os
from enum import Enum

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


# YAML configuration
class EnsembleConfig(BaseModel):
    strategy: EnsembleStrategy = EnsembleStrategy.HIGHEST_CONFIDENCE


class ModelConfig(BaseModel):
    name: str
    type: str = "huggingface"
    model_path: str | None = None
    optional: bool = True
    enabled: bool = True
    categories: list[str]


class EvaluatorConfig(BaseModel):
    ensemble: EnsembleConfig
    categories: dict[str, list[str]]
    models: list[ModelConfig]


class Settings(BaseSettings):
    grpc_port: int = Field(default=50051, validation_alias="GRPC_PORT")
    max_workers: int = Field(default=10, validation_alias="MAX_WORKERS")
    log_level: str = Field(default="INFO", validation_alias="LOG_LEVEL")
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
    def load_yaml_config(self):
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(
                f"Configuration YAML file not found at path: '{self.config_path}'"
            )

        with open(self.config_path, "r", encoding="utf-8") as f:
            yaml_data = yaml.safe_load(f)

        if not yaml_data or "evaluator" not in yaml_data:
            raise ValueError(
                f"Invalid configuration file: missing root key 'evaluator' in {self.config_path}"
            )

        self.evaluator = EvaluatorConfig(**yaml_data["evaluator"])
        return self


settings = Settings()
