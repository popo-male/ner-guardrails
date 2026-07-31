import asyncio
import logging
import sys

import grpc
from models.evaluator import EvaluatorEngine

from evaluator.config import settings
from proto import ner_evaluator_pb2, ner_evaluator_pb2_grpc

# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("gRPCServer")


class NerEvaluatorServicer(ner_evaluator_pb2_grpc.NerEvaluatorServicer):
    def __init__(self, engine: EvaluatorEngine):
        self.engine = engine

    async def Evaluate(self, request, context):
        text = request.text
        if not text:
            return ner_evaluator_pb2.EvaluateResponse(entities=[])

        entities = await self.engine.evaluate(text)

        pb_entities = [
            ner_evaluator_pb2.Entity(
                text=entity.text, label=entity.label, confidence=entity.confidence
            )
            for entity in entities
        ]

        return ner_evaluator_pb2.EvaluateResponse(entities=pb_entities)


async def serve():
    engine = EvaluatorEngine()
    logger.info("Initializing models...")
    engine.initialize()

    await engine.warmup()

    # create gRPC Async Server
    server = grpc.aio.server(
        options=[
            ("grpc.max_receive_message_length", 10 * 1024 * 1024),  # 10MB
            ("grpc.max_send_message_length", 10 * 1024 * 1024),
        ]
    )

    ner_evaluator_pb2_grpc.add_NerEvaluatorServicer_to_server(
        NerEvaluatorServicer(engine), server
    )

    port = f"[::]:{settings.grpc_port}"
    server.add_insecure_port(port)

    logger.info(f"Starting gRPC server on {port}...")
    await server.start()

    # keep server running
    await server.wait_for_termination()


if __name__ == "__main__":
    try:
        asyncio.run(serve())
    except KeyboardInterrupt:
        logger.info("Received termination signal, shutting down server")
        sys.exit(0)
