import logging
import time

import grpc
from grpc_health.v1 import health, health_pb2, health_pb2_grpc
from grpc_reflection.v1alpha import reflection

from evaluator.config import settings
from evaluator.models.evaluator import EvaluatorEngine
from proto import ner_evaluator_pb2, ner_evaluator_pb2_grpc

logger = logging.getLogger("gRPCServer")


class NerEvaluatorServicer(ner_evaluator_pb2_grpc.NerEvaluatorServicer):
    def __init__(self, engine: EvaluatorEngine):
        self.engine = engine

    async def Evaluate(self, request, context):
        text = request.text
        labels = list(request.labels) if request.labels else None
        text_len = len(text) if text else 0
        labels_info = f"with {len(labels)} custom label(s)" if labels else "using default config labels"
        logger.info(f"Received Evaluate request (text length: {text_len} chars, {labels_info})")

        if not text:
            return ner_evaluator_pb2.EvaluateResponse(entities=[])

        start_time = time.perf_counter()
        entities = await self.engine.evaluate(text, labels=labels)
        duration_ms = (time.perf_counter() - start_time) * 1000

        logger.info(
            f"Evaluate request processed in {duration_ms:.2f} ms: found {len(entities)} entity/entities"
        )

        pb_entities = [
            ner_evaluator_pb2.Entity(
                text=entity.text, label=entity.label, confidence=entity.confidence
            )
            for entity in entities
        ]

        return ner_evaluator_pb2.EvaluateResponse(entities=pb_entities)

    async def Check(self, request, context):
        is_healthy = self.engine.is_healthy()
        status = (
            ner_evaluator_pb2.HealthResponse.SERVING
            if is_healthy
            else ner_evaluator_pb2.HealthResponse.NOT_SERVING
        )
        logger.debug(f"Health Check request processed: status={status}")
        return ner_evaluator_pb2.HealthResponse(status=status)


async def start_server():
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

    # register health check service
    health_servicer = health.HealthServicer()
    health_pb2_grpc.add_HealthServicer_to_server(health_servicer, server)

    health_servicer.set("", health_pb2.HealthCheckResponse.SERVING)
    health_servicer.set(
        ner_evaluator_pb2.DESCRIPTOR.services_by_name["NerEvaluator"].full_name,
        health_pb2.HealthCheckResponse.SERVING,
    )

    # enable reflection service
    SERVICE_NAMES = (
        ner_evaluator_pb2.DESCRIPTOR.services_by_name["NerEvaluator"].full_name,
        health.SERVICE_NAME,
        reflection.SERVICE_NAME,
    )
    reflection.enable_server_reflection(SERVICE_NAMES, server)

    port = f"[::]:{settings.grpc_port}"
    server.add_insecure_port(port)

    logger.info(f"Starting gRPC server on {port}...")
    await server.start()

    # keep server running
    await server.wait_for_termination()
