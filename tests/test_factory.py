import pytest

from evaluator.config import ModelConfig
from evaluator.models.factory import ModelFactory
from evaluator.models.gliner import GlinerNERModel
from evaluator.models.huggingface import HuggingFaceNERModel


def test_factory_creates_huggingface_model():
    cfg = ModelConfig(name="hf-test", type="huggingface", categories=["General"])
    model = ModelFactory.create(cfg, "cpu")
    assert isinstance(model, HuggingFaceNERModel)
    assert model.device == "cpu"


def test_factory_creates_gliner_model():
    cfg = ModelConfig(name="gliner-test", type="gliner", categories=["General"])
    model = ModelFactory.create(cfg, "cpu")
    assert isinstance(model, GlinerNERModel)
    assert model.device == "cpu"


def test_factory_invalid_type_raises():
    cfg = ModelConfig(name="invalid-test", type="unsupported_type", categories=["General"])
    with pytest.raises(ValueError, match="Unsupported model type"):
        ModelFactory.create(cfg, "cpu")
