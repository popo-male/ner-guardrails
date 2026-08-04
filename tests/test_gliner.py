from unittest.mock import MagicMock, patch

from evaluator.config import ModelConfig
from evaluator.models.base import Entity
from evaluator.models.gliner import GlinerNERModel


def test_gliner_target_labels_resolution():
    cfg = ModelConfig(
        name="gliner-test",
        type="gliner",
        categories=["General", "Finance"],
    )
    model = GlinerNERModel(cfg, "cpu")
    labels = model._get_target_labels()

    assert isinstance(labels, list)
    assert "Name" in labels
    assert "Phone" in labels
    assert "Credit/Debit card number" in labels


def test_gliner_target_labels_unmapped_category():
    cfg = ModelConfig(
        name="gliner-test",
        type="gliner",
        categories=["NonExistentCategory"],
    )
    model = GlinerNERModel(cfg, "cpu")
    labels = model._get_target_labels()

    assert labels == []


def test_gliner_predict():
    cfg = ModelConfig(
        name="gliner-test",
        type="gliner",
        categories=["General"],
    )
    model = GlinerNERModel(cfg, "cpu")
    model.labels = ["Name", "Phone"]

    mock_gliner_instance = MagicMock()
    mock_gliner_instance.predict_entities.return_value = [
        {"text": "John Doe", "label": "Name", "score": 0.98},
        {"text": "+1-555-0199", "label": "Phone", "confidence": 0.85},
    ]
    model.model = mock_gliner_instance

    entities = model.predict("John Doe +1-555-0199")

    assert len(entities) == 2
    assert entities[0] == Entity(text="John Doe", label="Name", confidence=0.98)
    assert entities[1] == Entity(text="+1-555-0199", label="Phone", confidence=0.85)
    mock_gliner_instance.predict_entities.assert_called_with("John Doe +1-555-0199", ["Name", "Phone"])


def test_gliner_predict_custom_labels():
    cfg = ModelConfig(
        name="gliner-test",
        type="gliner",
        categories=["General"],
    )
    model = GlinerNERModel(cfg, "cpu")
    model.labels = ["Name", "Phone"]

    mock_gliner_instance = MagicMock()
    mock_gliner_instance.predict_entities.return_value = [
        {"text": "SecretProject", "label": "Project", "score": 0.95},
    ]
    model.model = mock_gliner_instance

    entities = model.predict("SecretProject", labels=["Project", "Project"])

    assert len(entities) == 1
    mock_gliner_instance.predict_entities.assert_called_with("SecretProject", ["Project"])


@patch("evaluator.models.gliner.GLiNER.from_pretrained")
def test_gliner_onnx_load_kwargs(mock_from_pretrained):
    mock_from_pretrained.return_value = MagicMock()

    cfg = ModelConfig(
        name="Sovraine/gliner-pii-onnx",
        type="gliner",
        onnx_model=True,
        onnx_model_file="onnx/model_int8.onnx",
        categories=["General"],
    )

    # Test CPU ONNX providers
    model_cpu = GlinerNERModel(cfg, "cpu")
    model_cpu.load()

    mock_from_pretrained.assert_called_with(
        "Sovraine/gliner-pii-onnx",
        load_onnx_model=True,
        onnx_model_file="onnx/model_int8.onnx",
        onnx_providers=["CPUExecutionProvider"],
    )

    # Test GPU ONNX providers
    model_gpu = GlinerNERModel(cfg, "cuda")
    model_gpu.load()

    mock_from_pretrained.assert_called_with(
        "Sovraine/gliner-pii-onnx",
        load_onnx_model=True,
        onnx_model_file="onnx/model_int8.onnx",
        onnx_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
