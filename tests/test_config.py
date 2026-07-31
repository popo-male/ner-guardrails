from evaluator.config import Device, EnsembleStrategy, ModelConfig, settings


def test_device_enum():
    assert Device.CPU.value == "cpu"
    assert Device.GPU.value == "gpu"
    assert Device.CUDA.value == "cuda"


def test_ensemble_strategy_enum():
    assert EnsembleStrategy.LONGEST_SPAN.value == "longest_span"
    assert EnsembleStrategy.HIGHEST_CONFIDENCE.value == "highest_confidence"
    assert EnsembleStrategy.PRIORITY_ORDER.value == "priority_order"
    assert EnsembleStrategy.UNION_ALL.value == "union_all"


def test_model_config_defaults():
    cfg = ModelConfig(name="test-model", categories=["General"])
    assert cfg.name == "test-model"
    assert cfg.type == "huggingface"
    assert cfg.model_path is None
    assert cfg.optional is True
    assert cfg.enabled is True
    assert cfg.onnx_model is False
    assert cfg.categories == ["General"]


def test_settings_loaded():
    assert settings is not None
    assert settings.evaluator is not None
    assert isinstance(settings.evaluator.categories, dict)
    assert "General" in settings.evaluator.categories
