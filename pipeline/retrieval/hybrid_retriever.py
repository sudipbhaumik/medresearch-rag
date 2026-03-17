"""HybridRetriever — RRF fusion of dense and sparse results."""

from __future__ import annotations

import asyncio
import hashlib
import time
from typing import Any, Optional

from config.constants import RRF_K, TOP_K_DENSE
from config.settings import Settings
from observability.logger import get_correlation_id, get_logger
from pipeline.retrieval.dense_retriever import DenseRetriever
from pipeline.retrieval.models import RetrievalResult
from pipeline.retrieval.sparse_retriever import SparseRetriever

logger = get_logger(__name__)


def _query_hash(query: str) -> str:
    return hashlib.sha256(query[:50].encode()).hexdigest()[:16]


class HybridRetriever:
    """Fuses dense and sparse retrieval with Reciprocal Rank Fusion."""

    def __init__(
        self,
        settings: Settings,
        dense_retriever: DenseRetriever,
        sparse_retriever: SparseRetriever,
    ) -> None:
        self._settings = settings
        self._dense = dense_retriever
        self._sparse = sparse_retriever

    # ------------------------------------------------------------------
    # RRF helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _rrf_score(rank: int) -> float:
        """Reciprocal Rank Fusion score for a given 0-indexed rank."""
        return 1.0 / (RRF_K + rank + 1)

    def fuse(
        self,
        dense_results: list[RetrievalResult],
        sparse_results: list[RetrievalResult],
    ) -> list[RetrievalResult]:
        """Fuse two ranked lists via RRF, return combined list sorted by score."""
        score_map: dict[str, float] = {}
        # chunk_id → best RetrievalResult (for text/metadata)
        payload_map: dict[str, RetrievalResult] = {}

        for rank, r in enumerate(dense_results):
            score_map[r.chunk_id] = score_map.get(r.chunk_id, 0.0) + self._rrf_score(rank)
            payload_map[r.chunk_id] = r  # dense takes priority for text/metadata

        for rank, r in enumerate(sparse_results):
            score_map[r.chunk_id] = score_map.get(r.chunk_id, 0.0) + self._rrf_score(rank)
            if r.chunk_id not in payload_map:
                payload_map[r.chunk_id] = r

        fused: list[RetrievalResult] = []
        for chunk_id, combined_score in sorted(score_map.items(), key=lambda x: x[1], reverse=True):
            base = payload_map[chunk_id]
            fused.append(
                RetrievalResult(
                    chunk_id=chunk_id,
                    text=base.text,
                    score=combined_score,
                    metadata=base.metadata,
                    source="hybrid",
                )
            )

        for rank, r in enumerate(fused):
            r.rank = rank

        return fused

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    async def search(
        self,
        query: str,
        top_k: int = TOP_K_DENSE,
        filters: Optional[dict[str, Any]] = None,
        alpha: float = 0.5,
    ) -> list[RetrievalResult]:
        """Run dense + sparse concurrently, fuse with RRF, return top_k."""
        t0 = time.monotonic()

        dense_results, sparse_results = await asyncio.gather(
            self._dense.search(query, top_k=top_k, filters=filters),
            self._sparse.search(query, top_k=top_k, filters=filters),
        )

        fused = self.fuse(dense_results, sparse_results)[:top_k]

        latency_ms = int((time.monotonic() - t0) * 1000)
        logger.info(
            f'{{"event":"hybrid_search","query_hash":"{_query_hash(query)}",'
            f'"dense_count":{len(dense_results)},'
            f'"sparse_count":{len(sparse_results)},'
            f'"fused_count":{len(fused)},'
            f'"alpha":{alpha},"latency_ms":{latency_ms},'
            f'"correlation_id":"{get_correlation_id()}"}}'
        )
        return fused

    async def search_with_breakdown(
        self,
        query: str,
        top_k: int = TOP_K_DENSE,
        filters: Optional[dict[str, Any]] = None,
        alpha: float = 0.5,
    ) -> dict[str, list[RetrievalResult]]:
        """Return dense / sparse / fused breakdown for debugging."""
        dense_results, sparse_results = await asyncio.gather(
            self._dense.search(query, top_k=top_k, filters=filters),
            self._sparse.search(query, top_k=top_k, filters=filters),
        )
        fused = self.fuse(dense_results, sparse_results)[:top_k]
        return {"dense": dense_results, "sparse": sparse_results, "fused": fused}
