"""Structured JSON logger with per-request correlation ID tracking.

Usage:
    from observability.logger import get_logger, set_correlation_id, get_correlation_id

    set_correlation_id(generate_correlation_id())
    logger = get_logger(__name__)
    logger.info("Processing request")
"""

from __future__ import annotations

import json
import logging
import uuid
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any

# ---------------------------------------------------------------------------
# Correlation ID context variable
# ---------------------------------------------------------------------------
correlation_id_var: ContextVar[str] = ContextVar("correlation_id", default="")


def generate_correlation_id() -> str:
    """Return a new UUID4 string suitable for use as a correlation ID."""
    return str(uuid.uuid4())


def set_correlation_id(id: str) -> None:  # noqa: A002
    """Set the correlation ID in the current async context."""
    correlation_id_var.set(id)


def get_correlation_id() -> str:
    """Return the current correlation ID, generating one if not set."""
    current = correlation_id_var.get()
    if not current:
        new_id = generate_correlation_id()
        correlation_id_var.set(new_id)
        return new_id
    return current


# ---------------------------------------------------------------------------
# JSON log formatter
# ---------------------------------------------------------------------------
class JSONFormatter(logging.Formatter):
    """Formats log records as single-line JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        """Serialize the log record to a JSON string."""
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "correlation_id": get_correlation_id(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload)


# ---------------------------------------------------------------------------
# Logger factory
# ---------------------------------------------------------------------------
def get_logger(name: str) -> logging.Logger:
    """Return a logger that emits structured JSON to stdout.

    Adds a JSONFormatter StreamHandler only if the logger has no handlers yet.
    Sets propagate=False to prevent double-logging.
    """
    logger = logging.getLogger(name)

    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JSONFormatter())
        logger.addHandler(handler)

    logger.propagate = False
    return logger
