import logging
import sys
from pathlib import Path

from evaluator.config import settings


def configure_logging(
    log_name: str | None = None,
    log_level: str | None = None,
    log_dir: str | None = None,
) -> None:
    """Configures root logger to output to both stdout and a file inside log_dir."""
    level_str = log_level or settings.log_level
    dir_str = log_dir or settings.log_dir
    file_name = log_name or settings.log_file

    target_dir = Path(dir_str)
    target_dir.mkdir(parents=True, exist_ok=True)
    target_file = target_dir / file_name

    logging.basicConfig(
        level=getattr(logging, level_str.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(target_file, encoding="utf-8"),
        ],
        force=True,
    )
