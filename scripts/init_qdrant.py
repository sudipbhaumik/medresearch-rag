"""Standalone script to initialise Qdrant collections and payload indexes.

Usage:
    poetry run python scripts/init_qdrant.py

Calls QdrantInitialiser.initialise() then logs verify_setup() result.
Safe to re-run: all operations are idempotent.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config.qdrant_initialiser import QdrantInitialiser
from config.settings import get_settings
from observability.logger import generate_correlation_id, get_logger, set_correlation_id

logger = get_logger(__name__)


def main() -> None:
    set_correlation_id(generate_correlation_id())
    settings = get_settings()
    initialiser = QdrantInitialiser(settings=settings)
    initialiser.initialise()
    status = initialiser.verify_setup()
    logger.info(json.dumps({"event": "init_qdrant_complete", "status": status}))


if __name__ == "__main__":
    main()
