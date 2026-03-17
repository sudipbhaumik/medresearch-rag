#!/usr/bin/env python3
"""Phase 9 validation — Cross-encoder reranking and full retrieval pipeline.

Run with:
    python scripts/validate_phase9.py
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qdrant_client import QdrantClient

from config.constants import TOP_K_RERANK, VECTOR_DB_TIMEOUT
from config.settings import get_settings
from pipeline.ingestion.dense_encoder import OllamaEmbedder
from pipeline.ingestion.sparse_encoder import BM25Encoder
from pipeline.retrieval.dense_retriever import DenseRetriever
from pipeline.retrieval.hybrid_retriever import HybridRetriever
from pipeline.retrieval.models import RetrievalResult
from pipeline.retrieval.reranker import CrossEncoderReranker
from pipeline.retrieval.retrieval_pipeline import RetrievalPipeline
from pipeline.retrieval.sparse_retriever import SparseRetriever

# ---------------------------------------------------------------------------
PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
passed = 0
failed = 0


def check(label: str, condition: bool, detail: str = "") -> None:
    global passed, failed
    if condition:
        print(f"  [{PASS}] {label}")
        passed += 1
    else:
        print(f"  [{FAIL}] {label}{': ' + detail if detail else ''}")
        failed += 1


def section(title: str) -> None:
    print(f"\n{'='*60}\n  {title}\n{'='*60}")


def _make_result(chunk_id: str, text: str, score: float = 0.5) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=chunk_id, text=text, score=score, metadata={}, source="hybrid"
    )


# ---------------------------------------------------------------------------
settings = get_settings()
qdrant = QdrantClient(
    host=settings.qdrant_host,
    port=settings.qdrant_port,
    timeout=VECTOR_DB_TIMEOUT,
)
embedder = OllamaEmbedder(settings=settings)
bm25 = BM25Encoder.load(Path("data/processed/bm25_model.pkl"))

dense_ret = DenseRetriever(settings=settings, qdrant_client=qdrant, embedder=embedder)
sparse_ret = SparseRetriever(settings=settings, qdrant_client=qdrant, bm25_encoder=bm25)
hybrid_ret = HybridRetriever(settings=settings, dense_retriever=dense_ret, sparse_retriever=sparse_ret)

# ---------------------------------------------------------------------------
# 1. CrossEncoderReranker instantiation + model load
# ---------------------------------------------------------------------------
section("1. CrossEncoderReranker instantiation and model load")

reranker: CrossEncoderReranker | None = None
try:
    reranker = CrossEncoderReranker()
    check("CrossEncoderReranker instantiates", True)
    # Force model load
    model = CrossEncoderReranker._get_model()
    check("CrossEncoder model loads", model is not None)
except Exception as e:
    check("CrossEncoderReranker instantiation", False, str(e))
    import traceback; traceback.print_exc()
    sys.exit(1)

# ---------------------------------------------------------------------------
# 2. Reranker with controlled data
# ---------------------------------------------------------------------------
section("2. Controlled reranker test")

query = "metformin treatment for type 2 diabetes glucose control"
controlled_results = [
    _make_result("0", "The history of ancient Roman architecture and construction.", 0.9),
    _make_result("1", "Photosynthesis in plants and chlorophyll light absorption.", 0.8),
    _make_result("2", "Deep sea fish species and high-pressure ocean adaptation.", 0.7),
    _make_result("3", "Modern jazz music theory and improvisation scale patterns.", 0.6),
    _make_result(
        "4",
        "Metformin is the first-line medication for type 2 diabetes mellitus. "
        "It reduces hepatic glucose production and improves insulin sensitivity, "
        "effectively lowering HbA1c and fasting blood glucose levels.",
        0.1,  # buried at last position
    ),
]

try:
    reranked = reranker.rerank(query, controlled_results, top_k=5)
    top_two_ids = [r.chunk_id for r in reranked[:2]]
    check(
        "relevant result (position 4) moves to top-2 after reranking",
        "4" in top_two_ids,
        f"top-2 ids: {top_two_ids}",
    )
    check(
        "rerank_score populated on all results",
        all(r.rerank_score is not None for r in reranked),
    )
    check(
        "pre_rerank_score populated on all results",
        all(r.pre_rerank_score is not None for r in reranked),
    )
    # Position changes
    orig_ids = [r.chunk_id for r in controlled_results]
    reranked_ids = [r.chunk_id for r in reranked]
    position_changes = sum(
        1 for i, cid in enumerate(reranked_ids)
        if i < len(orig_ids) and orig_ids[i] != cid
    )
    check(f"position_changes > 0 (got {position_changes})", position_changes > 0)
except Exception as e:
    check("controlled reranker test", False, str(e))
    import traceback; traceback.print_exc()

# ---------------------------------------------------------------------------
# 3. top_k_final assertion
# ---------------------------------------------------------------------------
section("3. top_k output count")

try:
    result_5 = reranker.rerank(query, controlled_results, top_k=5)
    check("top_k=5 returns 5 results", len(result_5) == 5, f"got {len(result_5)}")

    result_3 = reranker.rerank(query, controlled_results, top_k=3)
    check("top_k=3 returns exactly 3 results", len(result_3) == 3, f"got {len(result_3)}")

    # fewer inputs than top_k
    result_2_from_2 = reranker.rerank(query, controlled_results[:2], top_k=5)
    check(
        "top_k=5 with only 2 inputs returns 2 results",
        len(result_2_from_2) == 2,
        f"got {len(result_2_from_2)}",
    )
except Exception as e:
    check("top_k output count", False, str(e))

# ---------------------------------------------------------------------------
# 4. Latency test: 20 results < 2s
# ---------------------------------------------------------------------------
section("4. Latency: rerank 20 results < 2s")

try:
    twenty = [
        _make_result(str(i), f"Medical research about condition {i} treatment outcomes study", 1.0 / (i + 1))
        for i in range(20)
    ]
    t0 = time.monotonic()
    _ = reranker.rerank("diabetes insulin treatment", twenty, top_k=5)
    elapsed = time.monotonic() - t0
    check(
        f"rerank 20 results < 2s (got {elapsed:.2f}s)",
        elapsed < 2.0,
        f"elapsed={elapsed:.2f}s",
    )
except Exception as e:
    check("latency test", False, str(e))

# ---------------------------------------------------------------------------
# 5. Empty input
# ---------------------------------------------------------------------------
section("5. Empty input handling")

try:
    empty = reranker.rerank("test query", [], top_k=5)
    check("rerank([]) returns []", empty == [])
except Exception as e:
    check("rerank([]) handling", False, str(e))

# ---------------------------------------------------------------------------
# 6. Full RetrievalPipeline test
# ---------------------------------------------------------------------------
section("6. RetrievalPipeline.retrieve()")

try:
    pipeline = RetrievalPipeline(
        settings=settings,
        hybrid_retriever=hybrid_ret,
        reranker=reranker,
    )
    results = asyncio.run(pipeline.retrieve("diabetes treatment in elderly", top_k_final=TOP_K_RERANK))
    check("retrieve() returns list", isinstance(results, list))
    check(
        f"retrieve() returns TOP_K_RERANK={TOP_K_RERANK} results (got {len(results)})",
        len(results) == TOP_K_RERANK,
        f"got {len(results)}",
    )
    if results:
        check(
            "all pipeline results have rerank_score set",
            all(r.rerank_score is not None for r in results),
        )
        check(
            "all pipeline results have pre_rerank_score set",
            all(r.pre_rerank_score is not None for r in results),
        )
        scores = [r.rerank_score for r in results]
        check(
            "pipeline results sorted by rerank_score descending",
            all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1)),
            f"scores={[f'{s:.3f}' for s in scores]}",
        )
except Exception as e:
    check("RetrievalPipeline.retrieve()", False, str(e))
    import traceback; traceback.print_exc()

# ---------------------------------------------------------------------------
# 7. Save reranking benchmark
# ---------------------------------------------------------------------------
section("7. Save reranking_benchmark.json")

BENCHMARK_QUERIES = [
    "diabetes treatment in elderly patients",
    "Alzheimer disease amyloid beta",
    "blood pressure antihypertensive medication",
    "cancer immunotherapy checkpoint inhibitor",
    "asthma inhaled corticosteroid bronchial",
]

benchmark_records = []
try:
    async def _run_benchmarks() -> list[dict]:
        records = []
        for q in BENCHMARK_QUERIES:
            try:
                pre_results = await hybrid_ret.search(q, top_k=10)
                post_results = reranker.rerank(q, pre_results, top_k=5)
                orig_ids = [r.chunk_id for r in pre_results[:5]]
                post_ids = [r.chunk_id for r in post_results[:5]]
                changes = sum(1 for i, cid in enumerate(post_ids) if i < len(orig_ids) and orig_ids[i] != cid)
                records.append({
                    "query": q,
                    "pre_rerank_top5_chunk_ids": orig_ids,
                    "post_rerank_top5_chunk_ids": post_ids,
                    "position_changes": changes,
                })
            except Exception as exc:
                records.append({"query": q, "error": str(exc)})
        return records

    benchmark_records = asyncio.run(_run_benchmarks())
    out_path = ROOT / "data" / "processed" / "reranking_benchmark.json"
    out_path.write_text(json.dumps(benchmark_records, indent=2))
    check("reranking_benchmark.json saved", out_path.exists())
    check(
        f"benchmark has {len(BENCHMARK_QUERIES)} entries",
        len(benchmark_records) == len(BENCHMARK_QUERIES),
    )
except Exception as e:
    check("reranking benchmark save", False, str(e))
    import traceback; traceback.print_exc()

# ---------------------------------------------------------------------------
# 8. Unit tests
# ---------------------------------------------------------------------------
section("8. Unit tests (pytest tests/unit/test_reranker.py)")

try:
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/unit/test_reranker.py", "-v", "--tb=short"],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    output = result.stdout + result.stderr
    passed_tests = output.count(" PASSED")
    failed_tests = output.count(" FAILED")
    errors = output.count(" ERROR")
    check(
        f"unit tests pass ({passed_tests} passed, {failed_tests} failed, {errors} errors)",
        result.returncode == 0,
        output[-800:] if result.returncode != 0 else "",
    )
except Exception as e:
    check("unit tests run", False, str(e))

# ---------------------------------------------------------------------------
print(f"\n{'='*60}")
print(f"  Result: {passed} passed, {failed} failed")
print("=" * 60)
if failed:
    sys.exit(1)
