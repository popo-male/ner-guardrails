from abc import ABC, abstractmethod
from dataclasses import dataclass

from evaluator.config import ModelConfig


@dataclass
class Entity:
    text: str
    label: str
    confidence: float


class BaseNERModel(ABC):
    def __init__(self, config: ModelConfig, device: str):
        self.config = config
        self.device = device
        self.is_loaded = False

    @abstractmethod
    def load(self) -> None:
        """Load the model into memory."""
        pass

    @abstractmethod
    def predict(self, text: str, labels: list[str] | None = None) -> list[Entity]:
        """Run inference on input text and return standardized entities."""
        pass
