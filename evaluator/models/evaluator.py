import asyncio
import logging

from evaluator.config import settings
from evaluator.models.base import BaseNERModel, Entity
from evaluator.models.factory import ModelFactory

logger = logging.getLogger(__name__)


class EvaluatorEngine:
    def __init__(self):
        self.models: list[BaseNERModel] = []

    def initialize(self):
        for model_cfg in settings.evaluator.models:
            if not model_cfg.enabled:
                logger.info(f"Model '{model_cfg.name}' is disabled. Skipping.")
                continue

            try:
                model_instance = ModelFactory.create(model_cfg, settings.device.value)
                logger.info(f"Loading model '{model_cfg.name}'...")
                model_instance.load()
                self.models.append(model_instance)
            except Exception as e:
                logger.error(f"Failed to load model '{model_cfg.name}': {e}")
                if not model_cfg.optional:
                    raise e

    async def evaluate(self, text: str, labels: list[str] | None = None) -> list[Entity]:
        if not self.models:
            return []

        tasks = [asyncio.to_thread(model.predict, text, labels) for model in self.models]

        results = await asyncio.gather(*tasks, return_exceptions=True)

        all_entities: list[Entity] = []

        for model, result in zip(self.models, results):
            if isinstance(result, Exception):
                logger.error(
                    f"Model '{model.config.name}' error during execution: {result}"
                )
                if not model.config.optional:
                    raise result
                continue

            all_entities.extend(result)

        return self._deduplicate_entities(all_entities)

    def _deduplicate_entities(self, entities: list[Entity]) -> list[Entity]:
        final_entities = {}
        for entity in entities:
            key = (entity.text.lower(), entity.label)
            if (
                key not in final_entities
                or entity.confidence > final_entities[key].confidence
            ):
                final_entities[key] = entity

        return list(final_entities.values())

    async def warmup(self):
        """Passes a dummy request to warm up runtime engines & memory allocation."""
        if not self.models:
            logger.warning("No models loaded to warm up.")
            return

        dummy_text = "John Doe at john.doe@example.com with password Secret123."

        try:
            await self.evaluate(dummy_text)
            logger.info("Warmup completed.")
        except Exception as e:
            logger.error(f"Warmup failed: {e}")

    def is_healthy(self) -> bool:
        """Returns True if the engine has at least one active model loaded."""
        if not self.models:
            return False
        return any(model.is_loaded for model in self.models)
