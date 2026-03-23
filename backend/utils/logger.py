"""
logger.py — Centralised logging configuration for the RAG backend.

All modules obtain a logger via get_logger(__name__) so every log line
includes the originating module. Output goes to both the console (for
Docker/dev) and a rotating file (for persistent audit trails).

Log format:  2024-01-15 12:34:56,789 | INFO  | core.retriever | message text
"""

import logging
import logging.handlers
from pathlib import Path


# ── Constants ────────────────────────────────────────────────────────────────
_LOG_FORMAT = "%(asctime)s | %(levelname)-5s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_LOG_FILE = Path("logs/app.log")
_MAX_BYTES = 10 * 1024 * 1024   # 10 MB per file
_BACKUP_COUNT = 3                # keep last 3 rotated files
_ROOT_LOGGER_NAME = "rag"        # parent logger; all child loggers inherit its handlers


def _setup_root_logger() -> logging.Logger:
    """
    Create and configure the root 'rag' logger.

    What it does:
        - Creates logs/ directory if it doesn't exist.
        - Attaches a StreamHandler (console) and a RotatingFileHandler (disk).
        - Sets level to INFO by default.
        - Called exactly once at module import time.

    Returns:
        logging.Logger: The configured root logger named 'rag'.
    """
    # Ensure log directory exists before opening the file handler
    _LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(fmt=_LOG_FORMAT, datefmt=_DATE_FORMAT)

    # Console handler — always visible in terminal / Docker logs
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    # Rotating file handler — prevents unbounded log growth
    file_handler = logging.handlers.RotatingFileHandler(
        filename=_LOG_FILE,
        maxBytes=_MAX_BYTES,
        backupCount=_BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)   # capture DEBUG to file for troubleshooting
    file_handler.setFormatter(formatter)

    root = logging.getLogger(_ROOT_LOGGER_NAME)
    root.setLevel(logging.DEBUG)
    # Guard against duplicate handlers if module is reloaded (e.g. in tests)
    if not root.handlers:
        root.addHandler(console_handler)
        root.addHandler(file_handler)

    return root


# Initialise once at import
_ROOT = _setup_root_logger()


def get_logger(name: str) -> logging.Logger:
    """
    Return a child logger namespaced under the 'rag' root logger.

    Usage in every module:
        from utils.logger import get_logger
        logger = get_logger(__name__)
        logger.info("Processing started")

    Why child loggers?
        They inherit the root 'rag' logger's handlers automatically, so you
        don't attach handlers per module. Propagation is Python's built-in
        log hierarchy mechanism.

    Args:
        name (str): Typically __name__ of the calling module,
                    e.g. "backend.core.retriever".

    Returns:
        logging.Logger: A configured child logger. All writes propagate to
                        both console and the rotating log file.
    """
    # If name already starts with "rag.", don't double-prefix
    if name.startswith(_ROOT_LOGGER_NAME + "."):
        return logging.getLogger(name)
    return logging.getLogger(f"{_ROOT_LOGGER_NAME}.{name}")
