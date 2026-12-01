import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


# Project root directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Directory where application logs will be stored.
LOG_DIR = PROJECT_ROOT / "logs"

# Log file path.
LOG_FILE = LOG_DIR / "bakery-ai.log"


def setup_logging() -> logging.Logger:
    """
    Configure centralized application logging.

    Logs are written to:
    1. Console
    2. Rotating log file

    Repeated calls will not create duplicate handlers.
    """

    # Create logs directory if it does not exist.
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    # Create application logger.
    logger = logging.getLogger("bakery_ai")

    # Set minimum logging level.
    logger.setLevel(logging.INFO)

    # Prevent logs from propagating to the root logger.
    logger.propagate = False

    # Avoid adding duplicate handlers.
    if logger.handlers:
        return logger

    # Define a common log format.
    formatter = logging.Formatter(
        fmt=(
            "%(asctime)s | "
            "%(levelname)s | "
            "%(name)s | "
            "%(message)s"
        ),
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler.
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    # Rotating file handler.
    file_handler = RotatingFileHandler(
        filename=LOG_FILE,
        maxBytes=5 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )

    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    # Register handlers with the application logger.
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    logger.info("Logging system initialized successfully.")

    return logger