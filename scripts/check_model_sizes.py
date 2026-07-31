import os
from pathlib import Path

import yaml
from huggingface_hub import HfApi


def format_size(size_bytes: int) -> str:
    """Format bytes to human-readable string (MB or GB)."""
    if size_bytes >= 1024**3:
        return f"{size_bytes / (1024**3):.2f} GB"
    else:
        return f"{size_bytes / (1024**2):.2f} MB"


def get_dir_size(path: Path) -> int:
    """Calculate total size of a local directory in bytes."""
    total = 0
    if path.exists() and path.is_dir():
        for p in path.rglob("*"):
            if p.is_file() and not p.is_symlink():
                total += p.stat().st_size
    return total


def get_remote_hf_size(repo_id: str) -> int:
    """Query Hugging Face API to sum size of repository files."""
    api = HfApi()
    try:
        info = api.model_info(repo_id, files_metadata=True)
        total_size = 0
        if info.siblings:
            for file_info in info.siblings:
                if file_info.size is not None:
                    total_size += file_info.size
        return total_size
    except Exception as e:
        return -1


def main():
    config_path = Path("config.yaml")
    if not config_path.exists():
        print("config.yaml not found.")
        return

    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    models = data.get("evaluator", {}).get("models", [])

    print("=" * 85)
    print(
        f"{'Model Name':<42} | {'Enabled':<8} | {'Local Size':<12} | {'Remote (HF) Size'}"
    )
    print("=" * 85)

    total_enabled_local = 0
    total_all_local = 0

    for m in models:
        name = m.get("name", "Unknown")
        enabled = m.get("enabled", False)
        model_path_str = m.get("model_path", "")

        local_size_str = "Not Found"
        local_bytes = 0
        if model_path_str:
            p = Path(model_path_str)
            if p.exists():
                local_bytes = get_dir_size(p)
                local_size_str = format_size(local_bytes)
                total_all_local += local_bytes
                if enabled:
                    total_enabled_local += local_bytes

        remote_bytes = get_remote_hf_size(name)
        remote_size_str = format_size(remote_bytes) if remote_bytes >= 0 else "N/A"

        enabled_str = "YES" if enabled else "NO"
        print(
            f"{name:<42} | {enabled_str:<8} | {local_size_str:<12} | {remote_size_str}"
        )

    print("=" * 85)
    print(
        f"Total Local Size (Enabled Models Only) : {format_size(total_enabled_local)}"
    )
    print(f"Total Local Size (All Models on Disk)  : {format_size(total_all_local)}")
    print("=" * 85)


if __name__ == "__main__":
    main()
