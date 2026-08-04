import pytest
import grpc
from grpc_health.v1 import health, health_pb2, health_pb2_grpc
from grpc_reflection.v1alpha import reflection, reflection_pb2, reflection_pb2_grpc

from proto import ner_evaluator_pb2, ner_evaluator_pb2_grpc


@pytest.mark.asyncio
async def test_server_reflection():
    server = grpc.aio.server()

    # Register health check
    health_servicer = health.HealthServicer()
    health_pb2_grpc.add_HealthServicer_to_server(health_servicer, server)

    # Enable reflection
    SERVICE_NAMES = (
        ner_evaluator_pb2.DESCRIPTOR.services_by_name["NerEvaluator"].full_name,
        health.SERVICE_NAME,
        reflection.SERVICE_NAME,
    )
    reflection.enable_server_reflection(SERVICE_NAMES, server)

    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()

    try:
        async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as channel:
            stub = reflection_pb2_grpc.ServerReflectionStub(channel)
            request = reflection_pb2.ServerReflectionRequest(list_services="")
            responses = []
            async for response in stub.ServerReflectionInfo(iter([request])):
                responses.append(response)

            assert len(responses) == 1
            services = [
                service.name for service in responses[0].list_services_response.service
            ]
            assert "grpc.health.v1.Health" in services
            assert "ner.evaluator.v1.NerEvaluator" in services
    finally:
        await server.stop(grace=None)


@pytest.mark.asyncio
async def test_server_evaluate_with_labels():
    from unittest.mock import AsyncMock, MagicMock
    from evaluator.server import NerEvaluatorServicer

    mock_engine = MagicMock()
    mock_engine.evaluate = AsyncMock(return_value=[])

    servicer = NerEvaluatorServicer(mock_engine)

    request = ner_evaluator_pb2.EvaluateRequest(
        text="Sample text",
        labels=["CustomLabelA", "CustomLabelB"]
    )
    context = MagicMock()

    response = await servicer.Evaluate(request, context)

    assert isinstance(response, ner_evaluator_pb2.EvaluateResponse)
    mock_engine.evaluate.assert_called_once_with("Sample text", labels=["CustomLabelA", "CustomLabelB"])

