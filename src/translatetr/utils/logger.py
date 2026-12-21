import logging
from pathlib import Path

from translatetr.config import PROJECT_ROOT


def setup_logger(
    name: str = "translatetr",
    level: str = "INFO",
    log_dir: str | Path = "logs",
) -> logging.Logger:
    """Configure console and file logging."""

    logger = logging.getLogger(name)

    logger.setLevel(level.upper())

    logger.propagate = False

    if logger.handlers:
        return logger

    log_path = PROJECT_ROOT / log_dir

    log_path.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(
        log_path / "translatetr.log",
        encoding="utf-8",
    )

    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger
