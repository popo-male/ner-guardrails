from typing import ClassVar

from evaluator.config import ModelConfig
from evaluator.models.base import BaseNERModel
from evaluator.models.gliner import GlinerNERModel
from evaluator.models.huggingface import HuggingFaceNERModel


class ModelFactory:
    """Factory class to instantiate handlers based on model source type."""

    _handlers: ClassVar[dict[str, type[BaseNERModel]]] = {
        "huggingface": HuggingFaceNERModel,
        "gliner": GlinerNERModel,
    }

    @classmethod
    def create(cls, config: ModelConfig, device: str) -> BaseNERModel:
        handler_cls = cls._handlers.get(config.type.lower())
        if not handler_cls:
            raise ValueError(
                f"Unsupported model type '{config.type}' for model '{config.name}'"
            )
        return handler_cls(config, device)
