from unittest.mock import MagicMock, patch

from evaluator.config import ModelConfig
from evaluator.models.base import Entity
from evaluator.models.huggingface import HuggingFaceNERModel


def test_huggingface_predict():
    cfg = ModelConfig(
        name="hf-test",
        type="huggingface",
        categories=["General"],
    )
    model = HuggingFaceNERModel(cfg, "cpu")

    mock_pipeline = MagicMock()
    mock_pipeline.return_value = [
        {"word": "Alice", "entity_group": "Name", "score": 0.96},
        {"word": "alice@example.com", "entity": "Email", "score": 0.99},
    ]
    model.nlp = mock_pipeline

    entities = model.predict("Alice alice@example.com")

    assert len(entities) == 2
    assert entities[0] == Entity(text="Alice", label="Name", confidence=0.96)
    assert entities[1] == Entity(text="alice@example.com", label="Email", confidence=0.99)


@patch("evaluator.models.huggingface.pipeline")
def test_huggingface_load_device_id(mock_pipeline):
    mock_pipeline.return_value = MagicMock()

    cfg = ModelConfig(
        name="dslim/bert-base-NER",
        type="huggingface",
        categories=["General"],
    )

    # Test CPU device ID (-1)
    model_cpu = HuggingFaceNERModel(cfg, "cpu")
    model_cpu.load()
    assert mock_pipeline.call_args.kwargs["device"] == -1

    # Test GPU device ID (0)
    model_gpu = HuggingFaceNERModel(cfg, "gpu")
    model_gpu.load()
    assert mock_pipeline.call_args.kwargs["device"] == 0
