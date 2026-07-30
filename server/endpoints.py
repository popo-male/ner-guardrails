import ner_evaluator_pb2
import ner_evaluator_pb2_grpc


class NerEvaluatorService(ner_evaluator_pb2_grpc.NerEvaluatorServicer):
    """
    Implementation of the NerEvaluator gRPC service.
    """

    def Evaluate(self, request, context):
        text = request.text

        # TODO:
        # Call your NLP / Guardrails model here.
        # Example:
        #
        # entities = evaluator.evaluate(text)

        entities = [
            ner_evaluator_pb2.Entity(
                text="John",
                label="PERSON",
                confidence=0.99,
            ),
            ner_evaluator_pb2.Entity(
                text="Malaysia",
                label="LOCATION",
                confidence=0.97,
            ),
        ]

        return ner_evaluator_pb2.EvaluateResponse(
            entities=entities
        )

    def Check(self, request, context):
        return ner_evaluator_pb2.HealthResponse(
            status=ner_evaluator_pb2.HealthResponse.SERVING
        )