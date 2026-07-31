from gliner import GLiNER

from evaluator.config import settings
from evaluator.models.base import BaseNERModel, Entity


class GlinerNERModel(BaseNERModel):
    def load(self) -> None:
        model_name_or_path = (
            self.config.model_path if self.config.model_path else self.config.name
        )

        kwargs = {}
        if getattr(self.config, "load_onnx_model", False):
            kwargs["load_onnx_model"] = True
            if getattr(self.config, "onnx_model_file", None):
                kwargs["onnx_model_file"] = self.config.onnx_model_file

            # Handle GLiNER library pre-check requirement for local ONNX-only directories
            from pathlib import Path
            model_dir = Path(model_name_or_path)
            if model_dir.exists() and model_dir.is_dir():
                safetensors_file = model_dir / "model.safetensors"
                bin_file = model_dir / "pytorch_model.bin"
                if not safetensors_file.exists() and not bin_file.exists():
                    safetensors_file.touch()

        self.model = GLiNER.from_pretrained(model_name_or_path, **kwargs)

        if self.device in ["gpu", "cuda"]:
            self.model.to("cuda")

        self.labels = self._get_target_labels()
        self.is_loaded = True

    def _get_target_labels(self) -> list[str]:
        """Resolves category names from model config to actual label strings."""
        labels = []
        configured_categories = getattr(self.config, "categories", [])
        all_categories = getattr(settings.evaluator, "categories", {})

        for cat_name in configured_categories:
            if cat_name in all_categories:
                labels.extend(all_categories[cat_name])

        return list(set(labels))

    def predict(self, text: str) -> list[Entity]:
        raw_results = self.model.predict_entities(text, self.labels)

        entities: list[Entity] = []
        for res in raw_results:
            score = res.get("score", res.get("confidence"))
            confidence = float(score) if score is not None else 0.0
            entities.append(
                Entity(
                    text=res.get("text"),
                    label=res.get("label"),
                    confidence=confidence,
                )
            )

        return entities
