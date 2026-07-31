import asyncio
import json
import logging
import os
import sys
import time
from dataclasses import asdict

# Ensure project root directory is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from evaluator.config import settings
from evaluator.models.evaluator import EvaluatorEngine

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("evaluator_benchmark")


DEFAULT_LONG_PARAGRAPH = (
    "Customer Support Audit Log - Ticket #982341:\n"
    "Primary Contact Information: Customer Alice Smith (Age: 32, Username: alicesmith_2026) submitted a request regarding "
    "unauthorized transactions on her account. Her primary contact email is alice.smith@enterprise-domain.com and alternate "
    "phone number is +1 (555) 234-5678. Primary address listed on profile: 742 Evergreen Terrace, Springfield, OR 97477. "
    "Identification details provided include Driver ID: DL-883920194, State License Plate: 6XYZ912, and Vehicle VIN: "
    "1HGCR2F83HA098765.\n\n"
    "Financial Claims & Billing Details:\n"
    "Alice reported suspicious charges on her corporate Credit Card: 4111-2222-3333-4444 (Expiry: 09/28, CVV: 739, PIN: 9012). "
    "Refund was requested to be routed via International Bank Account Number (IBAN): US33BOFA00012345678901 with SWIFT/BIC "
    "code: BOFAUS3NXXX. Temporary passkey for identity verification was set to: P@ssw0rd_Secure_99!.\n\n"
    "IT Systems & Security Logs:\n"
    "Audit trace indicated login attempt originated from IPv4 address 192.168.1.105 with MAC address 00:1B:44:11:3A:B7. "
    "Session HTTP referrer was recorded as https://secure.portal.example.com/auth/login?session=active. "
    "Compromised cloud access key detected: AWS Access Key ID AKIAIOSFODNN7EXAMPLE and AWS Secret Key "
    "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY."
)


async def run_benchmark(text: str):
    print("\n" + "=" * 85)
    print(" ⏱️  NER EVALUATOR BENCHMARK & LATENCY MEASUREMENT")
    print("=" * 85)
    print(f"📄 Config File Path : {settings.config_path}")
    print(f"💻 Execution Device : {settings.device.value}")
    print(f"📏 Text Length      : {len(text)} characters ({len(text.split())} words)")
    print("=" * 85 + "\n")

    # 1. Initialize Engine
    t_init_start = time.perf_counter()
    engine = EvaluatorEngine()
    print("⚙️  Initializing EvaluatorEngine and loading configured models...")
    engine.initialize()
    t_init_end = time.perf_counter()
    init_latency_ms = (t_init_end - t_init_start) * 1000
    print(
        f"✅ Engine Initialized in {init_latency_ms:.2f} ms ({len(engine.models)} model(s) loaded)\n"
    )

    if not engine.models:
        print("⚠️  No models loaded from config.yaml! Aborting benchmark.")
        return

    # 2. Per-Model & AsyncIO Latency Measurement
    print("-" * 85)
    print("🚀 Executing Parallel Model Inference & Recording Latencies...")
    print("-" * 85 + "\n")

    async def predict_with_timer(model, text_input):
        t0 = time.perf_counter()
        entities = await asyncio.to_thread(model.predict, text_input)
        t1 = time.perf_counter()
        latency_ms = (t1 - t0) * 1000
        return {
            "model_name": model.config.name,
            "model_type": model.config.type,
            "latency_ms": latency_ms,
            "latency_sec": latency_ms / 1000.0,
            "entities": entities,
            "entity_count": len(entities),
        }

    # Record total AsyncIO gather latency
    t_async_start = time.perf_counter()

    tasks = [predict_with_timer(m, text) for m in engine.models]
    model_results = await asyncio.gather(*tasks, return_exceptions=True)

    t_async_end = time.perf_counter()
    total_async_latency_ms = (t_async_end - t_async_start) * 1000

    # 3. Process & Display Results
    per_model_reports = []
    all_raw_entities = []

    for res in model_results:
        if isinstance(res, Exception):
            print(f"❌ Model execution error: {res}")
            continue
        per_model_reports.append(res)
        all_raw_entities.extend(res["entities"])

    deduplicated_entities = engine._deduplicate_entities(all_raw_entities)

    print("📊 PER-MODEL LATENCY & RAW OUTPUT REPORT:")
    print("=" * 85)
    print(
        f"{'Model Name':<35} | {'Model Type':<15} | {'Latency (ms)':<15} | {'Entities Found':<15}"
    )
    print("-" * 85)
    for r in per_model_reports:
        print(
            f"{r['model_name']:<35} | {r['model_type']:<15} | {r['latency_ms']:<15.2f} | {r['entity_count']:<15}"
        )
    print("-" * 85 + "\n")

    # 4. Print Original Raw Predictions per Model
    print("📦 ORIGINAL / RAW PREDICTIONS BY MODEL:")
    print("=" * 85)
    for r in per_model_reports:
        print(f"\n📌 Model: '{r['model_name']}' (Type: '{r['model_type']}')")
        print(f"⏱️ Latency: {r['latency_ms']:.2f} ms ({r['latency_sec']:.3f} s)")
        print(f"🔢 Raw Entity Count: {r['entity_count']}")
        print("🔍 Original Raw Outputs:")
        formatted_raw = [asdict(e) for e in r["entities"]]
        print(json.dumps(formatted_raw, indent=2))
        print("-" * 85)

    print("\n⚡ TOTAL ASYNCIO EXECUTION LATENCY SUMMARY:")
    print("=" * 85)
    print(
        f"  • Total Parallel AsyncIO Tasks Latency : {total_async_latency_ms:.2f} ms ({total_async_latency_ms / 1000.0:.3f} s)"
    )
    print(f"  • Total Raw Entities Detected          : {len(all_raw_entities)}")
    print(f"  • Deduplicated Final Entities Count     : {len(deduplicated_entities)}")
    print("=" * 85 + "\n")


if __name__ == "__main__":
    # Check if a custom input text or file was provided via command line
    input_text = DEFAULT_LONG_PARAGRAPH

    if len(sys.argv) > 1:
        arg = sys.argv[1]
        if arg.startswith("--file=") or arg.endswith(".txt"):
            filepath = arg.replace("--file=", "")
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    input_text = f.read()
                print(f"📖 Loaded long paragraph from file: '{filepath}'")
            except Exception as err:
                print(
                    f"⚠️ Could not read file '{filepath}': {err}. Using default long text."
                )
        else:
            input_text = " ".join(sys.argv[1:])

    asyncio.run(run_benchmark(input_text))
