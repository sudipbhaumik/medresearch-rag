"""DenseRetriever — ANN search over Qdrant dense (nomic-embed-text) vectors."""

from __future__ import annotations

import hashlib
import time
from typing import Any, Optional

from qdrant_client import AsyncQdrantClient, QdrantClient

from config.constants import PUBMED_COLLECTION, TOP_K_DENSE
from config.settings import Settings
from observability.logger import get_correlation_id, get_logger
from pipeline.ingestion.dense_encoder import OllamaEmbedder
from pipeline.retrieval.filter_builder import FilterBuilder
from pipeline.retrieval.models import RetrievalResult

logger = get_logger(__name__)


def _query_hash(query: str) -> str:
    return hashlib.sha256(query[:50].encode()).hexdigest()[:16]


class DenseRetriever:
    """Retrieves documents using dense vector similarity (ANN)."""

    def __init__(
        self,
        settings: Settings,
        qdrant_client: QdrantClient,
        embedder: OllamaEmbedder,
    ) -> None:
        self._settings = settings
        self._client = qdrant_client
        self._embedder = embedder

    async def search(
        self,
        query: str,
        top_k: int = TOP_K_DENSE,
        filters: Optional[dict[str, Any]] = None,
        collection: str = PUBMED_COLLECTION,
    ) -> list[RetrievalResult]:
        """Embed *query* and retrieve top-*k* dense matches."""
        t0 = time.monotonic()

        query_vector = await self._embedder.embed(query)
        qdrant_filter = FilterBuilder.build(filters)

        hits = self._client.search(
            collection_name=collection,
            query_vector=("dense", query_vector),
            limit=top_k,
            query_filter=qdrant_filter,
            with_payload=True,
        )

        results: list[RetrievalResult] = []
        for rank, hit in enumerate(hits):
            payload = hit.payload or {}
            results.append(
                RetrievalResult(
                    chunk_id=str(hit.id),
                    text=payload.get("text", ""),
                    score=float(hit.score),
                    metadata={k: v for k, v in payload.items() if k != "text"},
                    source="dense",
                    rank=rank,
                )
            )

        latency_ms = int((time.monotonic() - t0) * 1000)
        top_score = results[0].score if results else 0.0
        bottom_score = results[-1].score if results else 0.0
        logger.info(
            f'{{"event":"dense_search","query_hash":"{_query_hash(query)}",'
            f'"top_score":{top_score:.4f},"bottom_score":{bottom_score:.4f},'
            f'"results":{len(results)},"latency_ms":{latency_ms},'
            f'"correlation_id":"{get_correlation_id()}"}}'
        )
        return results
