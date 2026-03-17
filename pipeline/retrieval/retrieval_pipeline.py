"""RetrievalPipeline — hybrid retrieval followed by cross-encoder reranking."""

from __future__ import annotations

import hashlib
import time
from typing import Any, Optional

from config.constants import TOP_K_DENSE, TOP_K_RERANK
from config.settings import Settings
from observability.logger import get_correlation_id, get_logger
from pipeline.retrieval.hybrid_retriever import HybridRetriever
from pipeline.retrieval.models import RetrievalResult
from pipeline.retrieval.reranker import CrossEncoderReranker

logger = get_logger(__name__)


def _query_hash(query: str) -> str:
    return hashlib.sha256(query[:50].encode()).hexdigest()[:16]


class RetrievalPipeline:
    """End-to-end pipeline: hybrid retrieval → cross-encoder reranking."""

    def __init__(
        self,
        settings: Settings,
        hybrid_retriever: HybridRetriever,
        reranker: CrossEncoderReranker,
    ) -> None:
        self._settings = settings
        self._hybrid = hybrid_retriever
        self._reranker = reranker

    async def retrieve(
        self,
        query: str,
        top_k_final: int = TOP_K_RERANK,
        filters: Optional[dict[str, Any]] = None,
        alpha: float = 0.5,
    ) -> list[RetrievalResult]:
        """Run hybrid search then rerank. Returns top_k_final results."""
        t0 = time.monotonic()

        # Step 1: hybrid retrieval — fetch a larger candidate pool
        candidates = await self._hybrid.search(
            query=query,
            top_k=TOP_K_DENSE,
            filters=filters,
            alpha=alpha,
        )

        # Step 2: rerank candidates
        final = self._reranker.rerank(query, candidates, top_k=top_k_final)

        total_latency_ms = int((time.monotonic() - t0) * 1000)
        top_score = final[0].rerank_score if final else 0.0

        logger.info(
            f'{{"event":"retrieval_pipeline","query_hash":"{_query_hash(query)}",'
            f'"hybrid_count":{len(candidates)},"final_count":{len(final)},'
            f'"top_result_score":{top_score:.4f},'
            f'"total_latency_ms":{total_latency_ms},'
            f'"correlation_id":"{get_correlation_id()}"}}'
        )
        return final
