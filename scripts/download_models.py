#!/usr/bin/env python3
"""
Script to download Hugging Face models into local repository directories.

Usage:
    # 1. Download all enabled models configured in config.yaml:
    python download_models.py

    # 2. Download all models in config.yaml (including disabled ones):
    python download_models.py --all

    # 3. Download a specific model repo by ID:
    python download_models.py --model ab-ai/pii_model

    # 4. Download a specific model repo to a custom output directory:
    python download_models.py --model ab-ai/pii_model --output models/custom/pii_model
"""

import argparse
import os
import sys
from pathlib import Path

# Ensure project root directory is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from huggingface_hub import snapshot_download

from evaluator.config import settings


def download_hf_model(
    repo_id: str,
    local_dir: str,
    token: str | None = None,
    force: bool = False,
) -> str:
    """Downloads a Hugging Face model repository to a local directory using snapshot_download."""
    path = Path(local_dir)
    print("\n" + "=" * 60)
    print("📥 Downloading Hugging Face model:")
    print(f"   - Repository ID : {repo_id}")
    print(f"   - Target Directory: {path.resolve()}")
    if token:
        print("   - HF Token      : [PROVIDED]")
    print("=" * 60)

    path.mkdir(parents=True, exist_ok=True)

    # Patterns to ignore non-essential files (training logs, cache folders, docs)
    ignore_patterns = [
        ".cache/*",
        ".git*",
        "runs/*",
        "*.msgpack",
        "*.h5",
        "*.ot",
        "*.pdf",
        "*.png",
        "*.jpg",
    ]

    try:
        downloaded_path = snapshot_download(
            repo_id=repo_id,
            local_dir=str(path),
            token=token,
            ignore_patterns=ignore_patterns,
            force_download=force,
            resume_download=True,
        )

        # Remove any lingering .cache directory created inside the local folder
        cache_dir = path / ".cache"
        if cache_dir.exists() and cache_dir.is_dir():
            import shutil

            shutil.rmtree(cache_dir, ignore_errors=True)

        # Ensure local ONNX compatibility by creating a dummy weight anchor file if needed
        safetensors_file = path / "model.safetensors"
        bin_file = path / "pytorch_model.bin"
        if not safetensors_file.exists() and not bin_file.exists():
            safetensors_file.touch()
            print("   - Created dummy 'model.safetensors' for local ONNX compatibility.")

        print(
            f"✅ Successfully downloaded essential files for '{repo_id}' to '{downloaded_path}'\n"
        )
        return downloaded_path
    except Exception as err:
        print(f"❌ Error downloading model '{repo_id}': {err}", file=sys.stderr)
        raise err


def main():
    parser = argparse.ArgumentParser(
        description="Download Hugging Face models to local repository directory."
    )
    parser.add_argument(
        "--model",
        "-m",
        type=str,
        help="Hugging Face repo ID (e.g., 'ab-ai/pii_model'). If omitted, reads models from config.yaml.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        help="Local output directory. Defaults to 'models/<repo_id>' or model_path from config.yaml.",
    )
    parser.add_argument(
        "--token",
        "-t",
        type=str,
        help="Hugging Face API token (overrides HF_TOKEN from .env or environment).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Include disabled models from config.yaml when downloading from config.",
    )
    parser.add_argument(
        "--force",
        "-f",
        action="store_true",
        help="Force re-downloading files even if they already exist locally.",
    )

    args = parser.parse_args()

    # Determine HF Token (CLI arg > config settings > env var)
    hf_token = args.token
    if not hf_token and settings:
        hf_token = settings.hf_token
    if not hf_token:
        hf_token = os.getenv("HF_TOKEN")

    if args.model:
        # Single model download specified via command line
        repo_id = args.model
        output_dir = args.output
        if not output_dir:
            output_dir = os.path.join("models", repo_id)

        try:
            download_hf_model(repo_id, output_dir, token=hf_token, force=args.force)
        except Exception:
            sys.exit(1)
    else:
        # Download models defined in config.yaml
        if not settings or not settings.evaluator or not settings.evaluator.models:
            print(
                "❌ Error: No models configured in config.yaml and no --model argument specified.",
                file=sys.stderr,
            )
            sys.exit(1)

        models_to_download = settings.evaluator.models
        if not args.all:
            models_to_download = [m for m in models_to_download if m.enabled]

        if not models_to_download:
            print("⚠️ No enabled models found in config.yaml to download.")
            return

        print(f"📋 Found {len(models_to_download)} model(s) in config.yaml:")
        for m in models_to_download:
            target = m.model_path if m.model_path else os.path.join("models", m.name)
            print(f"   - {m.name} -> {target}")

        failed = []
        for m in models_to_download:
            target = m.model_path if m.model_path else os.path.join("models", m.name)
            try:
                download_hf_model(m.name, target, token=hf_token, force=args.force)
            except Exception as e:
                failed.append((m.name, str(e)))

        if failed:
            print("\n❌ Summary of failed downloads:")
            for repo, err in failed:
                print(f"   - {repo}: {err}")
            sys.exit(1)
        else:
            print("🎉 All configured models downloaded successfully!")


if __name__ == "__main__":
    main()
