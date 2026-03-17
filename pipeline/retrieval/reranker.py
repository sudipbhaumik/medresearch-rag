"""CrossEncoderReranker — re-scores retrieval candidates with a cross-encoder.

Model: cross-encoder/ms-marco-MiniLM-L-6-v2 (~80 MB, CPU-friendly).
The model is loaded once via a cached classmethod to avoid repeated I/O.
"""

from __future__ import annotations

import hashlib
import time
from functools import lru_cache
from typing import TYPE_CHECKING

from sentence_transformers import CrossEncoder

from config.constants import TOP_K_RERANK
from observability.logger import get_correlation_id, get_logger
from pipeline.retrieval.models import RetrievalResult

logger = get_logger(__name__)

_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def _query_hash(query: str) -> str:
    return hashlib.sha256(query[:50].encode()).hexdigest()[:16]


@lru_cache(maxsize=1)
def _load_model() -> CrossEncoder:
    """Load the cross-encoder model exactly once (cached across calls)."""
    logger.info(
        f'{{"event":"cross_encoder_loading","model":"{_MODEL_NAME}",'
        f'"correlation_id":"{get_correlation_id()}"}}'
    )
    return CrossEncoder(_MODEL_NAME)


class CrossEncoderReranker:
    """Re-ranks a list of RetrievalResult objects using a cross-encoder model."""

    @classmethod
    def _get_model(cls) -> CrossEncoder:
        """Return the cached CrossEncoder model instance."""
        return _load_model()

    def rerank(
        self,
        query: str,
        results: list[RetrievalResult],
        top_k: int = TOP_K_RERANK,
    ) -> list[RetrievalResult]:
        """Score (query, text) pairs and return top_k re-sorted results.

        Sets rerank_score and pre_rerank_score on each returned result.
        """
        if not results:
            return []

        t0 = time.monotonic()
        model = self._get_model()

        pairs = [(query, r.text) for r in results]
        raw_scores = model.predict(pairs)

        # Annotate results
        annotated: list[RetrievalResult] = []
        for result, score in zip(results, raw_scores):
            annotated.append(
                result.model_copy(
                    update={
                        "pre_rerank_score": result.score,
                        "rerank_score": float(score),
                    }
                )
            )

        # Sort by rerank_score descending
        sorted_results = sorted(annotated, key=lambda r: r.rerank_score or 0.0, reverse=True)

        # Assign new ranks
        for rank, r in enumerate(sorted_results):
            r.rank = rank

        # Count position changes
        original_ids = [r.chunk_id for r in results]
        reranked_ids = [r.chunk_id for r in sorted_results[:top_k]]
        position_changes = sum(
            1 for i, cid in enumerate(reranked_ids)
            if i < len(original_ids) and original_ids[i] != cid
        )

        final = sorted_results[:top_k]
        latency_ms = int((time.monotonic() - t0) * 1000)

        rerank_scores = [r.rerank_score for r in final if r.rerank_score is not None]
        score_min = min(rerank_scores) if rerank_scores else 0.0
        score_max = max(rerank_scores) if rerank_scores else 0.0

        logger.info(
            f'{{"event":"rerank","query_hash":"{_query_hash(query)}",'
            f'"input_count":{len(results)},"output_count":{len(final)},'
            f'"latency_ms":{latency_ms},'
            f'"score_range":[{score_min:.4f},{score_max:.4f}],'
            f'"position_changes":{position_changes},'
            f'"correlation_id":"{get_correlation_id()}"}}'
        )
        return final
