"""Qdrant initialiser — creates collections, payload indexes, and verifies setup.

Idempotent: safe to run on every startup. All operations check existence first.

Usage:
    from config.qdrant_initialiser import QdrantInitialiser
    from config.settings import get_settings

    initialiser = QdrantInitialiser(settings=get_settings())
    initialiser.initialise()
"""

from __future__ import annotations

import json
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import HnswConfigDiff

from config.constants import VECTOR_DB_TIMEOUT
from config.qdrant_schema import (
    ALL_COLLECTION_CONFIGS,
    COLLECTION_INDEXES,
    CollectionConfig,
    PayloadIndex,
)
from config.settings import Settings
from observability.logger import get_correlation_id, get_logger

logger = get_logger(__name__)


class QdrantInitialiser:
    """Creates and configures Qdrant collections for the medresearch-rag service."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client = QdrantClient(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
            timeout=VECTOR_DB_TIMEOUT,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def create_collections(self) -> None:
        """Create all collections if they do not already exist (idempotent)."""
        for cfg in ALL_COLLECTION_CONFIGS:
            self._create_collection(cfg)

    def create_payload_indexes(self) -> None:
        """Create payload indexes for all collections (idempotent)."""
        for collection_name, indexes in COLLECTION_INDEXES.items():
            for idx in indexes:
                self._create_payload_index(collection_name, idx)

    def verify_setup(self) -> dict[str, Any]:
        """Return a status dict for both collections.

        Keys per collection: exists, vector_config, point_count, indexes.
        """
        result: dict[str, Any] = {}
        for cfg in ALL_COLLECTION_CONFIGS:
            try:
                info = self._client.get_collection(cfg.name)
                payload_schema = info.payload_schema or {}
                dense_cfg = {
                    name: {
                        "size": getattr(params, "size", None),
                        "distance": str(getattr(params, "distance", None)),
                    }
                    for name, params in (info.config.params.vectors or {}).items()
                }
                # Include sparse vector names so callers can assert their presence
                sparse_cfg = {
                    name: {"index": "sparse"}
                    for name in (info.config.params.sparse_vectors or {})
                }
                result[cfg.name] = {
                    "exists": True,
                    "vector_config": {**dense_cfg, **sparse_cfg},
                    "point_count": info.points_count,
                    "indexes": list(payload_schema.keys()),
                }
            except (UnexpectedResponse, Exception):
                result[cfg.name] = {"exists": False}
        return result

    def drop_and_recreate(self) -> None:
        """Delete and recreate all collections. Only allowed in development.

        Raises:
            RuntimeError: if app_env != 'development'.
        """
        if self._settings.app_env != "development":
            raise RuntimeError(
                "drop_and_recreate() is only allowed in development environment; "
                f"current app_env={self._settings.app_env!r}"
            )
        for cfg in ALL_COLLECTION_CONFIGS:
            try:
                self._client.delete_collection(cfg.name)
                logger.info(json.dumps({
                    "event": "collection_dropped",
                    "collection": cfg.name,
                    "correlation_id": get_correlation_id(),
                }))
            except Exception as exc:
                logger.warning(json.dumps({
                    "event": "collection_drop_skipped",
                    "collection": cfg.name,
                    "error": str(exc),
                    "correlation_id": get_correlation_id(),
                }))
        self.create_collections()
        self.create_payload_indexes()

    def initialise(self) -> None:
        """Full initialisation: create collections + indexes, then log verify_setup()."""
        self.create_collections()
        self.create_payload_indexes()
        status = self.verify_setup()
        logger.info(json.dumps({
            "event": "qdrant_initialised",
            "status": status,
            "correlation_id": get_correlation_id(),
        }))

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _create_collection(self, cfg: CollectionConfig) -> None:
        """Create a single collection if it does not exist."""
        existing = [c.name for c in self._client.get_collections().collections]
        if cfg.name in existing:
            logger.info(json.dumps({
                "event": "collection_already_exists",
                "collection": cfg.name,
                "correlation_id": get_correlation_id(),
            }))
            return

        self._client.create_collection(
            collection_name=cfg.name,
            vectors_config=cfg.dense_vectors_config(),
            sparse_vectors_config=cfg.sparse_vectors_config(),
            hnsw_config=HnswConfigDiff(
                m=cfg.hnsw_m,
                ef_construct=cfg.hnsw_ef_construct,
            ),
        )
        logger.info(json.dumps({
            "event": "collection_created",
            "collection": cfg.name,
            "vector_size": cfg.vector_size,
            "distance": str(cfg.distance),
            "hnsw_m": cfg.hnsw_m,
            "hnsw_ef_construct": cfg.hnsw_ef_construct,
            "correlation_id": get_correlation_id(),
        }))

    def _create_payload_index(self, collection_name: str, idx: PayloadIndex) -> None:
        """Create a single payload index (idempotent — Qdrant ignores duplicates)."""
        try:
            self._client.create_payload_index(
                collection_name=collection_name,
                field_name=idx.field_name,
                field_schema=idx.field_type,
            )
            logger.info(json.dumps({
                "event": "payload_index_created",
                "collection": collection_name,
                "field": idx.field_name,
                "type": str(idx.field_type),
                "correlation_id": get_correlation_id(),
            }))
        except Exception as exc:
            logger.warning(json.dumps({
                "event": "payload_index_skipped",
                "collection": collection_name,
                "field": idx.field_name,
                "error": str(exc),
                "correlation_id": get_correlation_id(),
            }))
