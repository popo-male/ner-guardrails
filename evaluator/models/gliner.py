from gliner import GLiNER

from evaluator.config import settings
from evaluator.models.base import BaseNERModel, Entity


class GlinerNERModel(BaseNERModel):
    def load(self) -> None:
        target_device = "cuda" if self.device in ["gpu", "cuda"] else "cpu"

        model_name_or_path = (
            self.config.model_path if self.config.model_path else self.config.name
        )

        kwargs = {}
        if self.config.onnx_model:
            kwargs["load_onnx_model"] = True
            if self.config.onnx_model_file:
                kwargs["onnx_model_file"] = self.config.onnx_model_file

            if target_device == "cuda":
                kwargs["onnx_providers"] = [
                    "CUDAExecutionProvider",
                    "CPUExecutionProvider",
                ]
            else:
                kwargs["onnx_providers"] = ["CPUExecutionProvider"]

        self.model = GLiNER.from_pretrained(model_name_or_path, **kwargs)

        if hasattr(self.model, "to"):
            self.model.to(target_device)

        self.labels = self._get_target_labels()
        self.is_loaded = True

    def predict(self, text: str, labels: list[str] | None = None) -> list[Entity]:
        target_labels = list(dict.fromkeys(labels)) if labels else self.labels
        raw_results = self.model.predict_entities(text, target_labels)

        entities: list[Entity] = []
        for res in raw_results:
            score = res.get("score", res.get("confidence"))
            confidence = float(score) if score is not None else 0.0
            entities.append(
                Entity(
                    text=res.get("text", ""),
                    label=res.get("label", ""),
                    confidence=confidence,
                )
            )

        return entities

    def _get_target_labels(self) -> list[str]:
        """Resolves category names from model config to actual label strings defined in config.yaml."""
        labels = []
        configured_categories = getattr(self.config, "categories", [])
        all_categories = getattr(settings.evaluator, "categories", {})

        for cat_name in configured_categories:
            if cat_name in all_categories:
                labels.extend(all_categories[cat_name])

        return list(set(labels))
