import asyncio
import os
import sys
import time
from statistics import mean, median

import grpc

# Ensure project root is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from evaluator.config import settings
from proto import ner_evaluator_pb2, ner_evaluator_pb2_grpc


async def run_benchmark(file_path: str):
    if not os.path.exists(file_path):
        print(f"Error: File '{file_path}' not found.")
        return

    # 1. Read input file
    with open(file_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    if not lines:
        print("File is empty or contains no non-empty lines.")
        return

    print(f"Loaded {len(lines)} samples from '{file_path}'.\n")

    # 2. Establish gRPC Channel
    target = f"localhost:{settings.grpc_port}"
    async with grpc.aio.insecure_channel(target) as channel:
        stub = ner_evaluator_pb2_grpc.NerEvaluatorStub(channel)

        latencies_ms = []
        total_entities_found = 0

        print(f"Connecting to gRPC server at {target}...")
        print("=" * 70)

        # 3. Process line by line, print response details, and measure latency
        for idx, text in enumerate(lines, 1):
            start_time = time.perf_counter()

            request = ner_evaluator_pb2.EvaluateRequest(text=text)
            response = await stub.Evaluate(request)

            end_time = time.perf_counter()

            # Calculate latency
            latency_ms = (end_time - start_time) * 1000
            latencies_ms.append(latency_ms)

            entities = response.entities
            total_entities_found += len(entities)

            # Print input line & timing
            print(f'[{idx}/{len(lines)}] Input: "{text}"')
            print(f"⏱️  Latency: {latency_ms:.2f} ms | Found {len(entities)} entities:")

            # Print entity responses
            if entities:
                for entity in entities:
                    print(
                        f"   └─ 🏷️  Label: {entity.label:<18} | "
                        f"Confidence: {entity.confidence:.4f} | "
                        f'Text: "{entity.text}"'
                    )
            else:
                print("   └─ (No entities detected)")

            print("-" * 70)

        # 4. Print Summary Statistics
        print("\n" + "=" * 70)
        print("BENCHMARK SUMMARY")
        print("=" * 70)
        print(f"Total Requests  : {len(latencies_ms)}")
        print(f"Total Entities  : {total_entities_found}")
        print(f"Min Latency     : {min(latencies_ms):.2f} ms")
        print(f"Max Latency     : {max(latencies_ms):.2f} ms")
        print(f"Mean Latency    : {mean(latencies_ms):.2f} ms")
        print(f"Median Latency  : {median(latencies_ms):.2f} ms")

        sorted_latencies = sorted(latencies_ms)
        p95_index = int(len(sorted_latencies) * 0.95)
        print(f"P95 Latency     : {sorted_latencies[p95_index]:.2f} ms")
        print("=" * 70)


if __name__ == "__main__":
    test_file_path = os.path.join(os.path.dirname(__file__), "test.txt")

    try:
        asyncio.run(run_benchmark(test_file_path))
    except KeyboardInterrupt:
        print("\nBenchmark interrupted by user.")
    except Exception as e:
        print(f"\nError running benchmark: {e}")
