import asyncio
import logging
import sys

from evaluator.logger import configure_logging
from evaluator.server import start_server

configure_logging()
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
