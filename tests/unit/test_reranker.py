"""Unit tests for pipeline/retrieval/reranker.py.

Run with:
    pytest tests/unit/test_reranker.py -v
"""

from __future__ import annotations

from pipeline.retrieval.models import RetrievalResult
from pipeline.retrieval.reranker import CrossEncoderReranker


def _make_result(chunk_id: str, text: str, score: float = 0.5) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=chunk_id,
        text=text,
        score=score,
        metadata={},
        source="hybrid",
    )


def test_rerank_changes_order() -> None:
    """A relevant result injected at the last position must move to top-2 after reranking."""
    reranker = CrossEncoderReranker()
    query = "metformin treatment for type 2 diabetes"

    results = [
        _make_result("0", "The history of ancient Roman architecture and bridges.", 0.9),
        _make_result("1", "Photosynthesis in plants and chlorophyll production.", 0.8),
        _make_result("2", "Deep sea fish species and ocean pressure adaptation.", 0.7),
        _make_result("3", "Modern jazz music theory and improvisation techniques.", 0.6),
        _make_result(
            "4",
            "Metformin is the first-line medication for type 2 diabetes mellitus. "
            "It lowers blood glucose by reducing hepatic glucose production.",
            0.1,  # injected at last position with low retrieval score
        ),
    ]

    reranked = reranker.rerank(query, results, top_k=5)
    top_two_ids = [r.chunk_id for r in reranked[:2]]
    assert "4" in top_two_ids, (
        f"Relevant result (id='4') should be in top-2 after reranking, got: {top_two_ids}"
    )


def test_rerank_empty_input() -> None:
    """rerank([]) must return an empty list."""
    reranker = CrossEncoderReranker()
    result = reranker.rerank("any query", [], top_k=5)
    assert result == [], f"Expected [], got {result}"


def test_rerank_respects_top_k() -> None:
    """top_k=2 with 10 inputs must return exactly 2 results."""
    reranker = CrossEncoderReranker()
    query = "cancer immunotherapy"
    results = [
        _make_result(str(i), f"Medical text about topic {i} in oncology research", 1.0 / (i + 1))
        for i in range(10)
    ]
    reranked = reranker.rerank(query, results, top_k=2)
    assert len(reranked) == 2, f"Expected 2 results, got {len(reranked)}"
