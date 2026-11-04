"""Logging infrastructure for ARBITER."""

import logging
import sys
from rich.logging import RichHandler


def get_logger(name: str = "arbiter", level: str = "INFO") -> logging.Logger:
    """Return a configured logger with Rich console formatting."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(getattr(logging, level.upper(), logging.INFO))
        console_handler = RichHandler(
            rich_tracebacks=True,
            markup=True,
            show_time=True,
            show_path=False
        )
        formatter = logging.Formatter("%(message)s", datefmt="[%X]")
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
        logger.propagate = False
    return logger
