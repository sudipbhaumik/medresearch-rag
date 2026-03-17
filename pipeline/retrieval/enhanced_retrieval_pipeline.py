"""EnhancedRetrievalPipeline — query transformation + hybrid retrieval + reranking."""

from __future__ import annotations

import asyncio
import hashlib
import time
from typing import Any, Optional

from config.constants import TOP_K_DENSE, TOP_K_RERANK
from config.settings import Settings
from observability.logger import get_correlation_id, get_logger
from pipeline.retrieval.models import RetrievalResult
from pipeline.retrieval.query_transformer import QueryRouter, QueryTransformer, TransformationStrategy
from pipeline.retrieval.retrieval_pipeline import RetrievalPipeline

logger = get_logger(__name__)


def _query_hash(query: str) -> str:
    return hashlib.sha256(query[:50].encode()).hexdigest()[:16]


def _merge_results(result_lists: list[list[RetrievalResult]]) -> list[RetrievalResult]:
    """Merge multiple ranked lists, keeping highest score per chunk_id."""
    best: dict[str, RetrievalResult] = {}
    for results in result_lists:
        for r in results:
            if r.chunk_id not in best or r.score > best[r.chunk_id].score:
                best[r.chunk_id] = r
    merged = sorted(best.values(), key=lambda r: r.score, reverse=True)
    for rank, r in enumerate(merged):
        r.rank = rank
    return merged


class EnhancedRetrievalPipeline:
    """Adds query transformation on top of RetrievalPipeline."""

    def __init__(
        self,
        settings: Settings,
        retrieval_pipeline: RetrievalPipeline,
        query_transformer: QueryTransformer,
    ) -> None:
        self._settings = settings
        self._pipeline = retrieval_pipeline
        self._transformer = query_transformer

    async def retrieve(
        self,
        query: str,
        top_k_final: int = TOP_K_RERANK,
        filters: Optional[dict[str, Any]] = None,
        alpha: float = 0.5,
    ) -> list[RetrievalResult]:
        """Transform query, retrieve candidates, rerank, return top_k_final."""
        t0 = time.monotonic()

        # Step 1: Route
        strategy = QueryRouter.route(query)

        # Step 2: Transform
        t_transform = time.monotonic()
        queries: list[str] = []
        hyde_document: Optional[str] = None

        if strategy == TransformationStrategy.DIRECT:
            queries = [query]

        elif strategy == TransformationStrategy.HYDE:
            hyde_document = await self._transformer.generate_hyde(query)
            queries = [query]  # sparse uses original; dense uses hyde_document below

        elif strategy == TransformationStrategy.MULTI_QUERY:
            queries = await self._transformer.decompose_query(query)

        elif strategy == TransformationStrategy.EXPAND:
            queries = await self._transformer.expand_query(query)

        transform_latency_ms = int((time.monotonic() - t_transform) * 1000)

        # Step 3: Retrieve
        t_retrieval = time.monotonic()
        all_results: list[list[RetrievalResult]] = []

        if strategy == TransformationStrategy.HYDE and hyde_document:
            # For HyDE: use hyde_document as the query (dense benefits from it,
            # sparse falls back gracefully on the richer sentence)
            hyde_results = await self._pipeline.retrieve(
                query=hyde_document,
                top_k_final=top_k_final * 2,
                filters=filters,
                alpha=alpha,
            )
            all_results.append(hyde_results)

        elif strategy in (TransformationStrategy.MULTI_QUERY, TransformationStrategy.EXPAND):
            # Run each variant concurrently
            tasks = [
                self._pipeline.retrieve(
                    query=q,
                    top_k_final=top_k_final * 2,
                    filters=filters,
                    alpha=alpha,
                )
                for q in queries
            ]
            variant_results = await asyncio.gather(*tasks, return_exceptions=True)
            for res in variant_results:
                if isinstance(res, list):
                    all_results.append(res)

        else:
            # DIRECT
            direct_results = await self._pipeline.retrieve(
                query=query,
                top_k_final=top_k_final,
                filters=filters,
                alpha=alpha,
            )
            retrieval_latency_ms = int((time.monotonic() - t_retrieval) * 1000)
            total_latency_ms = int((time.monotonic() - t0) * 1000)
            logger.info(
                f'{{"event":"enhanced_retrieval","query_hash":"{_query_hash(query)}",'
                f'"strategy":"{strategy.value}",'
                f'"transform_latency_ms":{transform_latency_ms},'
                f'"retrieval_latency_ms":{retrieval_latency_ms},'
                f'"total_results_before_merge":{len(direct_results)},'
                f'"correlation_id":"{get_correlation_id()}"}}'
            )
            return direct_results

        # Step 4: Merge + re-rerank for multi-query strategies
        total_before_merge = sum(len(r) for r in all_results)
        merged = _merge_results(all_results)
        candidate_pool = merged[: top_k_final * 2]

        # Re-rerank the merged pool
        final = self._pipeline._reranker.rerank(query, candidate_pool, top_k=top_k_final)

        retrieval_latency_ms = int((time.monotonic() - t_retrieval) * 1000)
        total_latency_ms = int((time.monotonic() - t0) * 1000)

        logger.info(
            f'{{"event":"enhanced_retrieval","query_hash":"{_query_hash(query)}",'
            f'"strategy":"{strategy.value}",'
            f'"transform_latency_ms":{transform_latency_ms},'
            f'"retrieval_latency_ms":{retrieval_latency_ms},'
            f'"total_results_before_merge":{total_before_merge},'
            f'"correlation_id":"{get_correlation_id()}"}}'
        )
        return final
