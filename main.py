import asyncio
import logging
import sys

from evaluator.config import settings
from evaluator.server import start_server

# Configure root logger
logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("Main")


def main():
    logger.info("Starting gRPC server...")
    try:
        asyncio.run(start_server())
    except KeyboardInterrupt:
        logger.info("Received termination signal, shutting down server")
        sys.exit(0)


if __name__ == "__main__":
    main()
