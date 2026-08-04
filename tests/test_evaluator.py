import pytest

from evaluator.config import ModelConfig
from evaluator.models.base import BaseNERModel, Entity
from evaluator.models.evaluator import EvaluatorEngine


class MockNERModel(BaseNERModel):
    def load(self) -> None:
        self.is_loaded = True

    def predict(self, text: str, labels: list[str] | None = None) -> list[Entity]:
        self.last_labels = labels
        results = []
        if "John" in text:
            results.append(Entity(text="John", label="Name", confidence=0.90))
        if "john@example.com" in text:
            results.append(Entity(text="john@example.com", label="Email", confidence=0.95))
        return results


class SecondaryMockNERModel(BaseNERModel):
    def load(self) -> None:
        self.is_loaded = True

    def predict(self, text: str, labels: list[str] | None = None) -> list[Entity]:
        self.last_labels = labels
        results = []
        if "John" in text:
            results.append(Entity(text="John", label="Name", confidence=0.99))
        return results


@pytest.mark.asyncio
async def test_evaluator_engine_evaluate():
    engine = EvaluatorEngine()

    m1 = MockNERModel(ModelConfig(name="m1", categories=["General"]), "cpu")
    m2 = SecondaryMockNERModel(ModelConfig(name="m2", categories=["General"]), "cpu")
    m1.load()
    m2.load()

    engine.models = [m1, m2]

    results = await engine.evaluate("Hello John at john@example.com")

    assert len(results) == 2

    # Verify highest confidence entity for 'John' (0.99 from m2) was retained
    john_entity = next(e for e in results if e.text == "John")
    assert john_entity.confidence == 0.99


@pytest.mark.asyncio
async def test_evaluator_engine_custom_labels():
    engine = EvaluatorEngine()

    m1 = MockNERModel(ModelConfig(name="m1", categories=["General"]), "cpu")
    m1.load()
    engine.models = [m1]

    custom_labels = ["CustomLabel1", "CustomLabel2"]
    await engine.evaluate("Hello John", labels=custom_labels)

    assert m1.last_labels == custom_labels


@pytest.mark.asyncio
async def test_evaluator_engine_empty_models():
    engine = EvaluatorEngine()
    results = await engine.evaluate("Some text")
    assert results == []


@pytest.mark.asyncio
async def test_evaluator_warmup():
    engine = EvaluatorEngine()
    m = MockNERModel(ModelConfig(name="m1", categories=["General"]), "cpu")
    m.load()
    engine.models = [m]

    await engine.warmup()
