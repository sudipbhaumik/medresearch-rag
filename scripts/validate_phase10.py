#!/usr/bin/env python3
"""Phase 10 validation — Query Transformation + Enhanced Pipeline + API.

Run with:
    python scripts/validate_phase10.py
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
from pipeline.ingestion.neo4j_client import Neo4jClient
from pipeline.ingestion.sparse_encoder import BM25Encoder
from pipeline.retrieval.dense_retriever import DenseRetriever
from pipeline.retrieval.enhanced_retrieval_pipeline import EnhancedRetrievalPipeline
from pipeline.retrieval.hybrid_retriever import HybridRetriever
from pipeline.retrieval.query_transformer import (
    QueryRouter,
    QueryTransformer,
    TransformationStrategy,
)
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


settings = get_settings()
qdrant = QdrantClient(
    host=settings.qdrant_host, port=settings.qdrant_port, timeout=VECTOR_DB_TIMEOUT
)
embedder = OllamaEmbedder(settings=settings)
bm25 = BM25Encoder.load(Path("data/processed/bm25_model.pkl"))
dense_ret = DenseRetriever(settings=settings, qdrant_client=qdrant, embedder=embedder)
sparse_ret = SparseRetriever(settings=settings, qdrant_client=qdrant, bm25_encoder=bm25)
hybrid_ret = HybridRetriever(
    settings=settings, dense_retriever=dense_ret, sparse_retriever=sparse_ret
)
reranker = CrossEncoderReranker()
pipeline = RetrievalPipeline(settings=settings, hybrid_retriever=hybrid_ret, reranker=reranker)
transformer = QueryTransformer(settings=settings)
enhanced = EnhancedRetrievalPipeline(
    settings=settings, retrieval_pipeline=pipeline, query_transformer=transformer
)

# ---------------------------------------------------------------------------
# 1. QueryRouter (no LLM)
# ---------------------------------------------------------------------------
section("1. QueryRouter routing (no LLM)")

router_cases = [
    # word_count <= 3 → EXPAND
    ("T2DM", TransformationStrategy.EXPAND),
    ("T2DM insulin", TransformationStrategy.EXPAND),
    ("metformin side effects", TransformationStrategy.EXPAND),   # 3 words → EXPAND
    ("cancer immunotherapy", TransformationStrategy.EXPAND),     # 2 words → EXPAND
    # explain triggers → HYDE
    ("what is insulin resistance", TransformationStrategy.HYDE),
    ("how does metformin work in the body", TransformationStrategy.HYDE),
    ("define hyperglycemia in diabetic patients", TransformationStrategy.HYDE),
    # word_count >= 8 + connector → MULTI_QUERY
    (
        "diabetes treatment options for elderly patients with kidney disease",
        TransformationStrategy.MULTI_QUERY,
    ),
    (
        "hypertension treatment management with and without beta blocker medication",
        TransformationStrategy.MULTI_QUERY,  # 9 words + " and "
    ),
    # 4-7 words, no triggers, no connectors → DIRECT
    ("blood pressure treatment options", TransformationStrategy.DIRECT),
    ("Type 2 diabetes management", TransformationStrategy.DIRECT),
]

for query, expected in router_cases:
    result = QueryRouter.route(query)
    check(
        f"route({query!r}) → {expected.value}",
        result == expected,
        f"got {result.value}",
    )

# ---------------------------------------------------------------------------
# 2. TransformedQuery model
# ---------------------------------------------------------------------------
section("2. TransformedQuery + TransformationStrategy enum")

from pipeline.retrieval.query_transformer import TransformedQuery

try:
    tq = TransformedQuery(
        original="T2DM",
        strategy=TransformationStrategy.EXPAND,
        transformed_queries=["T2DM", "type 2 diabetes", "diabetes mellitus"],
    )
    check("TransformedQuery constructs correctly", tq.strategy == TransformationStrategy.EXPAND)
    check("TransformationStrategy values", set(TransformationStrategy) == {
        TransformationStrategy.DIRECT, TransformationStrategy.HYDE,
        TransformationStrategy.MULTI_QUERY, TransformationStrategy.EXPAND,
    })
except Exception as e:
    check("TransformedQuery", False, str(e))

# ---------------------------------------------------------------------------
# 3. LLM-based transformations
# ---------------------------------------------------------------------------
section("3. LLM-based query transformations (real Ollama calls)")

async def run_transformations():
    # expand_query
    try:
        expanded = await transformer.expand_query("T2DM")
        check("expand_query returns list", isinstance(expanded, list))
        check(
            f"expand_query returns >= 1 string (got {len(expanded)})",
            len(expanded) >= 1,
        )
        check(
            "expand_query all non-empty",
            all(isinstance(s, str) and len(s) > 0 for s in expanded),
        )
        check(
            "expand_query original is first element",
            expanded[0] == "T2DM",
        )
        if len(expanded) >= 2:
            unique = len(set(expanded)) == len(expanded)
            check("expand_query results are distinct", unique, f"got: {expanded}")
    except Exception as e:
        check("expand_query", False, str(e))
        import traceback; traceback.print_exc()

    # generate_hyde
    try:
        hyde_doc = await transformer.generate_hyde("what causes insulin resistance")
        check("generate_hyde returns string", isinstance(hyde_doc, str))
        check(
            f"generate_hyde > 10 words (got {len(hyde_doc.split())})",
            len(hyde_doc.split()) > 10,
            f"text: {hyde_doc[:100]}",
        )
    except Exception as e:
        check("generate_hyde", False, str(e))

    # decompose_query
    try:
        variants = await transformer.decompose_query(
            "diabetes drug interactions with blood pressure medication"
        )
        check("decompose_query returns list", isinstance(variants, list))
        check(
            f"decompose_query returns 3 strings (got {len(variants)})",
            len(variants) == 3,
            f"got: {variants}",
        )
        check("decompose_query all non-empty", all(len(v) > 0 for v in variants))
    except Exception as e:
        check("decompose_query", False, str(e))

asyncio.run(run_transformations())

# ---------------------------------------------------------------------------
# 4. EnhancedRetrievalPipeline - DIRECT strategy
# ---------------------------------------------------------------------------
section("4. EnhancedRetrievalPipeline — DIRECT strategy")

try:
    direct_results = asyncio.run(
        enhanced.retrieve("metformin side effects", top_k_final=TOP_K_RERANK)
    )
    check("DIRECT retrieve returns list", isinstance(direct_results, list))
    check(
        f"DIRECT returns <= TOP_K_RERANK results (got {len(direct_results)})",
        len(direct_results) <= TOP_K_RERANK,
    )
    chunk_ids = [r.chunk_id for r in direct_results]
    check("no duplicate chunk_ids in DIRECT output", len(chunk_ids) == len(set(chunk_ids)))
except Exception as e:
    check("DIRECT strategy", False, str(e))
    import traceback; traceback.print_exc()

# ---------------------------------------------------------------------------
# 5. HYDE vs DIRECT: result sets differ
# ---------------------------------------------------------------------------
section("5. HYDE vs DIRECT result sets differ")

async def compare_hyde_direct():
    query = "what is insulin resistance mechanism"
    try:
        direct = await pipeline.retrieve(query, top_k_final=5)
        hyde_doc = await transformer.generate_hyde(query)
        # HyDE uses the hypothetical document as query
        hyde_results = await pipeline.retrieve(hyde_doc, top_k_final=5)

        direct_ids = set(r.chunk_id for r in direct)
        hyde_ids = set(r.chunk_id for r in hyde_results)
        identical = direct_ids == hyde_ids
        check(
            "HYDE and DIRECT result sets differ (not identical top-5 chunk_ids)",
            not identical,
            f"direct={list(direct_ids)[:3]} hyde={list(hyde_ids)[:3]}",
        )
    except Exception as e:
        check("HYDE vs DIRECT comparison", False, str(e))
        import traceback; traceback.print_exc()

asyncio.run(compare_hyde_direct())

# ---------------------------------------------------------------------------
# 6. MULTI_QUERY: merged results > single query
# ---------------------------------------------------------------------------
section("6. MULTI_QUERY: merged results > single query")

async def test_multi_query():
    query = "diabetes treatment options for elderly patients with kidney disease"
    try:
        # Single query result count
        single = await pipeline.retrieve(query, top_k_final=10)
        single_ids = set(r.chunk_id for r in single)

        # Multi-query via transformer
        variants = await transformer.decompose_query(query)
        all_ids: set[str] = set()
        for v in variants:
            res = await pipeline.retrieve(v, top_k_final=10)
            all_ids.update(r.chunk_id for r in res)

        check(
            f"multi-query merged unique ids ({len(all_ids)}) >= single ({len(single_ids)})",
            len(all_ids) >= len(single_ids),
            f"merged={len(all_ids)}, single={len(single_ids)}",
        )
    except Exception as e:
        check("MULTI_QUERY merged results", False, str(e))

asyncio.run(test_multi_query())

# ---------------------------------------------------------------------------
# 7. Deduplication in enhanced pipeline
# ---------------------------------------------------------------------------
section("7. Deduplication — no duplicate chunk_ids in output")

async def test_dedup():
    query = "T2DM"
    try:
        results = await enhanced.retrieve(query, top_k_final=TOP_K_RERANK)
        ids = [r.chunk_id for r in results]
        check(
            f"no duplicates in EXPAND output (got {len(ids)} ids, {len(set(ids))} unique)",
            len(ids) == len(set(ids)),
        )
    except Exception as e:
        check("deduplication test", False, str(e))

asyncio.run(test_dedup())

# ---------------------------------------------------------------------------
# 8. End-to-end latency < 10s
# ---------------------------------------------------------------------------
section("8. End-to-end latency < 10s")

async def test_latency():
    query = "metformin side effects"
    try:
        t0 = time.monotonic()
        _ = await enhanced.retrieve(query, top_k_final=TOP_K_RERANK)
        elapsed = time.monotonic() - t0
        check(
            f"DIRECT pipeline latency < 10s (got {elapsed:.2f}s)",
            elapsed < 10.0,
            f"elapsed={elapsed:.2f}s",
        )
    except Exception as e:
        check("end-to-end latency", False, str(e))

asyncio.run(test_latency())

# ---------------------------------------------------------------------------
# 9. API layer: start server, hit endpoints
# ---------------------------------------------------------------------------
section("9. FastAPI API layer (/health, /retrieve, /kg/query)")

import time as _time

_server_proc = None
_api_base = "http://localhost:8001"

try:
    import httpx as _httpx

    # Start the server in background
    _server_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8001",
         "--log-level", "error"],
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    # Wait for server to be ready (up to 60s for model load)
    ready = False
    for _ in range(40):
        _time.sleep(1.5)
        try:
            r = _httpx.get(f"{_api_base}/health", timeout=3)
            if r.status_code == 200:
                ready = True
                break
        except Exception:
            pass

    check("API server starts and /health responds", ready)

    if ready:
        # GET /health
        r = _httpx.get(f"{_api_base}/health", timeout=10)
        health = r.json()
        check("/health returns 200", r.status_code == 200)
        check("/health has status field", "status" in health)
        check("/health has qdrant field", "qdrant" in health)
        check("/health has neo4j field", "neo4j" in health)
        check("/health has ollama field", "ollama" in health)

        # POST /retrieve
        r2 = _httpx.post(
            f"{_api_base}/retrieve",
            json={"query": "diabetes treatment", "top_k": 3},
            timeout=60,
        )
        check("/retrieve returns 200", r2.status_code == 200, str(r2.text[:200]))
        if r2.status_code == 200:
            body = r2.json()
            check("/retrieve has results list", "results" in body)
            check(f"/retrieve results count <= 3 (got {len(body['results'])})", len(body["results"]) <= 3)
            check("/retrieve has strategy_used", "strategy_used" in body)

        # POST /kg/query
        r3 = _httpx.post(
            f"{_api_base}/kg/query",
            json={"question": "what drugs treat diabetes"},
            timeout=30,
        )
        check("/kg/query returns 200", r3.status_code == 200, str(r3.text[:200]))
        if r3.status_code == 200:
            body3 = r3.json()
            check("/kg/query has result_text", "result_text" in body3)
            check("/kg/query has records list", "records" in body3)

except Exception as e:
    check("API server test", False, str(e))
    import traceback; traceback.print_exc()
finally:
    if _server_proc:
        _server_proc.terminate()
        _server_proc.wait()

# ---------------------------------------------------------------------------
print(f"\n{'='*60}")
print(f"  Result: {passed} passed, {failed} failed")
print("=" * 60)
if failed:
    sys.exit(1)
