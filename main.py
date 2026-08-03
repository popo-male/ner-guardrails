import asyncio
import logging
import signal
import sys

from evaluator.logger import configure_logging
from evaluator.server import start_server

configure_logging()
logger = logging.getLogger("Main")


def main():
    logger.info("Starting gRPC server...")

    def handle_signal(signum, frame):
        logger.info("Received termination signal, shutting down server")
        logging.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    try:
        asyncio.run(start_server())
    except (KeyboardInterrupt, SystemExit):
        pass


if __name__ == "__main__":
    main()
