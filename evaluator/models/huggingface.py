
from transformers import pipeline

from evaluator.config import settings
from evaluator.models.base import BaseNERModel, Entity


class HuggingFaceNERModel(BaseNERModel):
    def load(self) -> None:
        device_id = 0 if self.device in ["gpu", "cuda"] else -1

        model_name_or_path = self.config.model_path if self.config.model_path else self.config.name

        self.nlp = pipeline(
            "ner",
            model=model_name_or_path,
            aggregation_strategy="simple",
            device=device_id,
            token=settings.hf_token
        )
        self.is_loaded = True

    def predict(self, text: str, labels: list[str] | None = None) -> list[Entity]:
        raw_results = self.nlp(text)

        entities: list[Entity] = []
        for res in raw_results:
            label = res.get("entity_group", res.get("entity"))
            score = res.get("score")
            confidence = float(score) if score is not None else 0.0
            entities.append(
                Entity(
                    text=res.get("word"),
                    label=label,
                    confidence=confidence,
                )
            )

        return entities
