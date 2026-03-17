"""SparseRetriever — BM25 sparse vector search over Qdrant."""

from __future__ import annotations

import hashlib
import time
from typing import Any, Optional

from qdrant_client import QdrantClient
from qdrant_client.models import NamedSparseVector, SparseVector

from config.constants import PUBMED_COLLECTION, TOP_K_SPARSE
from config.settings import Settings
from observability.logger import get_correlation_id, get_logger
from pipeline.ingestion.sparse_encoder import BM25Encoder
from pipeline.retrieval.filter_builder import FilterBuilder
from pipeline.retrieval.models import RetrievalResult

logger = get_logger(__name__)


def _query_hash(query: str) -> str:
    return hashlib.sha256(query[:50].encode()).hexdigest()[:16]


def _payload_matches(payload: dict, filters: dict[str, Any]) -> bool:
    """Return True if *payload* satisfies all *filters* (post-filter)."""
    for field, spec in filters.items():
        val = payload.get(field)

        if isinstance(spec, list):
            # "in" — value must be one of the list
            if str(val) not in [str(s) for s in spec]:
                return False

        elif isinstance(spec, dict):
            # Range — gte / lte / gt / lt
            try:
                num_val = float(val) if val is not None else None
            except (TypeError, ValueError):
                return False
            for op, threshold in spec.items():
                if op == "gte" and (num_val is None or num_val < threshold):
                    return False
                if op == "lte" and (num_val is None or num_val > threshold):
                    return False
                if op == "gt" and (num_val is None or num_val <= threshold):
                    return False
                if op == "lt" and (num_val is None or num_val >= threshold):
                    return False

        else:
            # Equality
            if str(val) != str(spec):
                return False

    return True


class SparseRetriever:
    """Retrieves documents using BM25 sparse vectors."""

    def __init__(
        self,
        settings: Settings,
        qdrant_client: QdrantClient,
        bm25_encoder: BM25Encoder,
    ) -> None:
        self._settings = settings
        self._client = qdrant_client
        self._encoder = bm25_encoder

    async def search(
        self,
        query: str,
        top_k: int = TOP_K_SPARSE,
        filters: Optional[dict[str, Any]] = None,
        collection: str = PUBMED_COLLECTION,
    ) -> list[RetrievalResult]:
        """BM25-encode *query* and retrieve sparse matches."""
        t0 = time.monotonic()

        sparse_dict = self._encoder.encode(query)
        if not sparse_dict:
            return []

        indices, values = self._encoder.to_sparse_indices_values(sparse_dict)
        sparse_vec = SparseVector(indices=indices, values=values)

        # Fetch top_k*2 to absorb post-filtering losses
        hits = self._client.search(
            collection_name=collection,
            query_vector=NamedSparseVector(name="sparse", vector=sparse_vec),
            limit=top_k * 2,
            with_payload=True,
        )

        results: list[RetrievalResult] = []
        for hit in hits:
            payload = hit.payload or {}
            if filters and not _payload_matches(payload, filters):
                continue
            results.append(
                RetrievalResult(
                    chunk_id=str(hit.id),
                    text=payload.get("text", ""),
                    score=float(hit.score),
                    metadata={k: v for k, v in payload.items() if k != "text"},
                    source="sparse",
                )
            )
            if len(results) >= top_k:
                break

        # Set rank after filtering
        for rank, r in enumerate(results):
            r.rank = rank

        latency_ms = int((time.monotonic() - t0) * 1000)
        logger.info(
            f'{{"event":"sparse_search","query_hash":"{_query_hash(query)}",'
            f'"top_score":{results[0].score if results else 0:.4f},'
            f'"matched_term_count":{len(sparse_dict)},'
            f'"results":{len(results)},"latency_ms":{latency_ms},'
            f'"correlation_id":"{get_correlation_id()}"}}'
        )
        return results
