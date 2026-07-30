from concurrent import futures
import grpc

import ner_evaluator_pb2_grpc
from endpoints import NerEvaluatorService


def serve():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))

    ner_evaluator_pb2_grpc.add_NerEvaluatorServicer_to_server(
        NerEvaluatorService(),
        server,
    )

    server.add_insecure_port("[::]:50051")

    server.start()
    print("gRPC server listening on :50051")

    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        print("Shutting down...")
        server.stop(grace=5)


if __name__ == "__main__":
    serve()