from gliner import GLiNER

from config import settings
from evaluator.models.base import BaseNERModel, Entity


class GlinerNERModel(BaseNERModel):
    def load(self) -> None:
        model_name_or_path = self.config.model_path if self.config.model_path else self.config.name

        self.model = GLiNER.from_pretrained(model_name_or_path)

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

        # Fallback if no specific categories were configured
        if not labels:
            labels = ["Name", "Email", "Phone", "Address", "Credit Card", "Password", "IP Address"]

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