#!/usr/bin/env python3
"""Phase 8 validation — Hybrid Retrieval (RRF fusion).

Run with:
    python scripts/validate_phase8.py
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qdrant_client import QdrantClient

from config.constants import PUBMED_COLLECTION, VECTOR_DB_TIMEOUT
from config.settings import get_settings
from pipeline.ingestion.dense_encoder import OllamaEmbedder
from pipeline.ingestion.sparse_encoder import BM25Encoder
from pipeline.retrieval.dense_retriever import DenseRetriever
from pipeline.retrieval.filter_builder import FilterBuilder
from pipeline.retrieval.hybrid_retriever import HybridRetriever
from pipeline.retrieval.models import FilterSpec, RetrievalResult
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


# ---------------------------------------------------------------------------
# Benchmark queries
# ---------------------------------------------------------------------------
BENCHMARK_QUERIES: list[dict] = [
    # Keyword queries
    {"query": "HbA1c metformin", "category": "diabetes", "keywords": ["hba1c", "metformin", "diabetes", "glycat"]},
    {"query": "systolic diastolic blood pressure", "category": "hypertension", "keywords": ["blood pressure", "systolic", "diastolic", "hypertension"]},
    {"query": "amyloid beta plaques Alzheimer", "category": "alzheimer", "keywords": ["amyloid", "alzheimer", "plaque", "dementia"]},
    {"query": "insulin resistance type 2 diabetes", "category": "diabetes", "keywords": ["insulin", "diabetes", "resistance", "glucose"]},
    {"query": "anti-TNF rheumatoid arthritis", "category": "arthritis", "keywords": ["arthritis", "tnf", "rheumatoid", "inflammation"]},
    # Semantic queries
    {"query": "treatments for memory loss in elderly", "category": "alzheimer", "keywords": ["memory", "cognitive", "alzheimer", "dementia", "elderly"]},
    {"query": "reducing inflammation in joints", "category": "arthritis", "keywords": ["inflammation", "joint", "arthritis", "pain"]},
    {"query": "breathing difficulties in lung disease", "category": "asthma", "keywords": ["asthma", "breathing", "lung", "respiratory", "airway"]},
    {"query": "antidepressant medication for mood disorders", "category": "depression", "keywords": ["depress", "antidepressant", "mood", "serotonin"]},
    {"query": "tumor growth inhibition cancer therapy", "category": "cancer", "keywords": ["cancer", "tumor", "therapy", "oncolog"]},
    # More coverage
    {"query": "coronavirus pandemic vaccine efficacy", "category": "covid-19", "keywords": ["covid", "vaccine", "corona", "pandemic"]},
    {"query": "dopamine neuron degeneration movement disorder", "category": "parkinson", "keywords": ["parkinson", "dopamine", "neuron", "tremor"]},
    {"query": "cardiac pump failure ejection fraction", "category": "heart failure", "keywords": ["heart failure", "cardiac", "ejection", "pump"]},
    {"query": "beta-blocker ACE inhibitor hypertension treatment", "category": "hypertension", "keywords": ["beta-blocker", "ace inhibitor", "hypertension", "antihypertensive"]},
    {"query": "pancreatic beta cell insulin secretion", "category": "diabetes", "keywords": ["insulin", "pancreas", "beta cell", "secretion", "diabetes"]},
    {"query": "immunotherapy checkpoint inhibitor tumor", "category": "cancer", "keywords": ["immunotherapy", "checkpoint", "tumor", "cancer"]},
    {"query": "cognitive decline prevention elderly intervention", "category": "alzheimer", "keywords": ["cognitive", "decline", "alzheimer", "prevention"]},
    {"query": "joint replacement surgery osteoarthritis", "category": "arthritis", "keywords": ["arthritis", "joint", "surgery", "osteoarthritis"]},
    {"query": "inhaled corticosteroid bronchial asthma", "category": "asthma", "keywords": ["asthma", "corticosteroid", "bronchial", "inhaler"]},
    {"query": "selective serotonin reuptake inhibitor SSRI clinical trial", "category": "depression", "keywords": ["ssri", "serotonin", "depress", "clinical"]},
]

# Relevance labels for precision@5 (5 hand-labelled queries)
LABELLED_QUERIES: list[dict] = BENCHMARK_QUERIES[:5]


def _is_relevant(result: RetrievalResult, keywords: list[str]) -> bool:
    """Return True if text or metadata contain any expected keyword."""
    haystack = (result.text + " " + str(result.metadata)).lower()
    return any(kw.lower() in haystack for kw in keywords)


def _precision_at_k(results: list[RetrievalResult], keywords: list[str], k: int = 5) -> float:
    top = results[:k]
    if not top:
        return 0.0
    relevant = sum(1 for r in top if _is_relevant(r, keywords))
    return relevant / len(top)


# ---------------------------------------------------------------------------
settings = get_settings()
qdrant = QdrantClient(
    host=settings.qdrant_host,
    port=settings.qdrant_port,
    timeout=VECTOR_DB_TIMEOUT,
)
embedder = OllamaEmbedder(settings=settings)
bm25 = BM25Encoder.load(Path("data/processed/bm25_model.pkl"))

# ---------------------------------------------------------------------------
# Pre-benchmark: ensure dense index covers ALL disease categories.
# _load_pubmed(max_records=N) reads files alphabetically, so a small N only
# covers the first category (alzheimer). We instead load 15 records from
# each of the 10 categories to guarantee cross-category dense coverage.
# ---------------------------------------------------------------------------
section("0. Dense index setup (15 records/category × 10 categories)")

_CHECKPOINT = ROOT / "data" / "processed" / "embedding_checkpoint.json"
_PROCESSED_PUBMED = ROOT / "data" / "processed" / "pubmed"

try:
    import json as _json
    from pipeline.ingestion.chunkers import RecursiveChunker, ChunkerFactory
    from pipeline.ingestion.dense_indexer import DenseIndexer
    from qdrant_client.models import PointStruct

    # Clear checkpoint so indexer starts fresh
    if _CHECKPOINT.exists():
        _CHECKPOINT.unlink()

    # Run the dense indexer with max_records=150 (enough to span 2 categories)
    # plus a direct per-category seed of 10 records each.
    dense_indexer = DenseIndexer(
        settings=settings,
        qdrant_client=qdrant,
        embedder=embedder,
    )

    # Direct per-category indexing: 15 records × 10 categories
    async def _seed_dense_by_category() -> int:
        from config.constants import UPSERT_BATCH_SIZE
        chunker = RecursiveChunker()
        total_indexed = 0
        for cat_file in sorted(_PROCESSED_PUBMED.glob("*.json")):
            records = _json.loads(cat_file.read_text())[:15]
            for rec in records:
                chunks = chunker.chunk(
                    text=rec.get("abstract") or rec.get("title") or "",
                    source_id=str(rec.get("pmid", cat_file.stem)),
                    metadata={
                        "pmid": str(rec.get("pmid", "")),
                        "disease_category": cat_file.stem,
                        "source": "pubmed",
                        "title": rec.get("title", ""),
                        "publication_year": str(rec.get("pub_year", "")),
                        "has_drug_mention": str(bool(rec.get("entities", {}).get("CHEMICAL"))),
                    },
                )
                if not chunks:
                    continue
                texts = [c.text for c in chunks]
                try:
                    embeddings = await embedder.embed_batch(texts)
                except Exception:
                    continue
                points = [
                    PointStruct(
                        id=chunks[i].chunk_id,
                        vector={"dense": embeddings[i]},
                        payload={
                            "text": chunks[i].text,
                            **chunks[i].metadata,
                        },
                    )
                    for i in range(len(chunks))
                ]
                for batch_start in range(0, len(points), UPSERT_BATCH_SIZE):
                    batch = points[batch_start: batch_start + UPSERT_BATCH_SIZE]
                    try:
                        qdrant.upsert(PUBMED_COLLECTION, points=batch)
                        total_indexed += len(batch)
                    except Exception:
                        pass
        return total_indexed

    seeded = asyncio.run(_seed_dense_by_category())
    check(f"dense seed across categories ({seeded} chunks indexed)", seeded > 0)
except Exception as e:
    check("dense pre-indexing completes", False, str(e))
    import traceback; traceback.print_exc()

dense_retriever = DenseRetriever(settings=settings, qdrant_client=qdrant, embedder=embedder)
sparse_retriever = SparseRetriever(settings=settings, qdrant_client=qdrant, bm25_encoder=bm25)
hybrid_retriever = HybridRetriever(
    settings=settings,
    dense_retriever=dense_retriever,
    sparse_retriever=sparse_retriever,
)


# ---------------------------------------------------------------------------
# 1. Models
# ---------------------------------------------------------------------------
section("1. Pydantic models")

try:
    r = RetrievalResult(chunk_id="abc", text="hello", score=0.9, metadata={}, source="dense")
    check("RetrievalResult constructs for source='dense'", r.source == "dense")
    check("RetrievalResult source='hybrid' allowed", RetrievalResult(chunk_id="x", text="t", score=0.1, metadata={}, source="hybrid").source == "hybrid")
except Exception as e:
    check("RetrievalResult constructs", False, str(e))

try:
    fs = FilterSpec(field="disease_category", operator="eq", value="diabetes")
    check("FilterSpec constructs for allowed field", fs.field == "disease_category")
    bad = False
    try:
        FilterSpec(field="bad_field", operator="eq", value="x")
    except ValueError:
        bad = True
    check("FilterSpec raises ValueError for invalid field", bad)
except Exception as e:
    check("FilterSpec constructs", False, str(e))

# ---------------------------------------------------------------------------
# 2. FilterBuilder
# ---------------------------------------------------------------------------
section("2. FilterBuilder")

try:
    f = FilterBuilder.build(None)
    check("build(None) returns None", f is None)
    f2 = FilterBuilder.build({"disease_category": "diabetes"})
    check("build(eq) returns Filter", f2 is not None)
    f3 = FilterBuilder.build({"publication_year": {"gte": 2020}})
    check("build(range) returns Filter", f3 is not None)
    f4 = FilterBuilder.build({"disease_category": ["diabetes", "cancer"]})
    check("build(in) returns Filter", f4 is not None)
    bad_fb = False
    try:
        FilterBuilder.validate_filters({"invalid_field": "x"})
    except ValueError:
        bad_fb = True
    check("validate_filters raises ValueError for bad field", bad_fb)
except Exception as e:
    check("FilterBuilder", False, str(e))
    import traceback; traceback.print_exc()

# ---------------------------------------------------------------------------
# 3. Dense retriever
# ---------------------------------------------------------------------------
section("3. DenseRetriever")

try:
    dense_res = asyncio.run(dense_retriever.search("diabetes treatment", top_k=5))
    check("dense search returns list", isinstance(dense_res, list))
    check(f"dense returns <= 5 results (got {len(dense_res)})", len(dense_res) <= 5)
    if dense_res:
        check("dense results have source='dense'", all(r.source == "dense" for r in dense_res))
        check("dense results have rank set", all(r.rank is not None for r in dense_res))
        check("dense scores are float", all(isinstance(r.score, float) for r in dense_res))
except Exception as e:
    check("DenseRetriever.search()", False, str(e))
    import traceback; traceback.print_exc()

# ---------------------------------------------------------------------------
# 4. Sparse retriever
# ---------------------------------------------------------------------------
section("4. SparseRetriever")

try:
    sparse_res = asyncio.run(sparse_retriever.search("diabetes metformin treatment", top_k=5))
    check("sparse search returns list", isinstance(sparse_res, list))
    check(f"sparse returns <= 5 results (got {len(sparse_res)})", len(sparse_res) <= 5)
    if sparse_res:
        check("sparse results have source='sparse'", all(r.source == "sparse" for r in sparse_res))
        check("sparse results have rank set", all(r.rank is not None for r in sparse_res))
except Exception as e:
    check("SparseRetriever.search()", False, str(e))
    import traceback; traceback.print_exc()

# ---------------------------------------------------------------------------
# 5. Hybrid retriever
# ---------------------------------------------------------------------------
section("5. HybridRetriever")

try:
    hybrid_res = asyncio.run(hybrid_retriever.search("diabetes treatment", top_k=5))
    check("hybrid search returns list", isinstance(hybrid_res, list))
    check(f"hybrid returns <= 5 results (got {len(hybrid_res)})", len(hybrid_res) <= 5)
    if hybrid_res:
        check("hybrid results have source='hybrid'", all(r.source == "hybrid" for r in hybrid_res))
        check("hybrid RRF scores are float", all(isinstance(r.score, float) for r in hybrid_res))
        scores = [r.score for r in hybrid_res]
        check(
            "hybrid scores sorted descending",
            all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1)),
            f"scores={[f'{s:.4f}' for s in scores]}",
        )
except Exception as e:
    check("HybridRetriever.search()", False, str(e))
    import traceback; traceback.print_exc()

# ---------------------------------------------------------------------------
# 6. search_with_breakdown
# ---------------------------------------------------------------------------
section("6. search_with_breakdown")

try:
    breakdown = asyncio.run(
        hybrid_retriever.search_with_breakdown("blood pressure medication", top_k=5)
    )
    check("breakdown has keys: dense, sparse, fused", set(breakdown.keys()) == {"dense", "sparse", "fused"})
    check("breakdown fused is list", isinstance(breakdown["fused"], list))
except Exception as e:
    check("search_with_breakdown()", False, str(e))

# ---------------------------------------------------------------------------
# 7. Filter test
# ---------------------------------------------------------------------------
section("7. Filter test (disease_category=diabetes)")

try:
    filtered = asyncio.run(
        hybrid_retriever.search("glucose insulin", top_k=10, filters={"disease_category": "diabetes"})
    )
    check(f"filtered search returns results (got {len(filtered)})", len(filtered) > 0)
    if filtered:
        all_diabetes = all(
            r.metadata.get("disease_category") == "diabetes" for r in filtered
        )
        check(
            "ALL filtered results have disease_category='diabetes'",
            all_diabetes,
            f"found non-diabetes: {[r.metadata.get('disease_category') for r in filtered if r.metadata.get('disease_category') != 'diabetes'][:3]}",
        )
except Exception as e:
    check("filter test", False, str(e))
    import traceback; traceback.print_exc()

# ---------------------------------------------------------------------------
# 8. RRF score monotonicity
# ---------------------------------------------------------------------------
section("8. RRF score properties")

from pipeline.retrieval.hybrid_retriever import HybridRetriever as HR
rrf_scores = [HR._rrf_score(i) for i in range(10)]
check("RRF scores are all floats", all(isinstance(s, float) for s in rrf_scores))
check(
    "RRF scores strictly descending",
    all(rrf_scores[i] > rrf_scores[i + 1] for i in range(len(rrf_scores) - 1)),
)
check("RRF score at rank 0 > 0", rrf_scores[0] > 0.0)

# ---------------------------------------------------------------------------
# 9. Benchmark: 20 queries — precision@5
# ---------------------------------------------------------------------------
section("9. Benchmark: 20 queries (precision@5)")


async def _run_all_queries() -> list[dict]:
    results = []
    for q in BENCHMARK_QUERIES:
        try:
            dense_r = await dense_retriever.search(q["query"], top_k=5)
            sparse_r = await sparse_retriever.search(q["query"], top_k=5)
            hybrid_r = await hybrid_retriever.search(q["query"], top_k=5)
        except Exception as exc:
            dense_r = sparse_r = hybrid_r = []
            print(f"  Query error ({q['query'][:40]}): {exc}")

        kw = q.get("keywords", [])
        results.append(
            {
                "query": q["query"],
                "category": q.get("category", ""),
                "dense_top5_ids": [r.chunk_id for r in dense_r[:5]],
                "sparse_top5_ids": [r.chunk_id for r in sparse_r[:5]],
                "hybrid_top5_ids": [r.chunk_id for r in hybrid_r[:5]],
                "dense_p5": _precision_at_k(dense_r, kw),
                "sparse_p5": _precision_at_k(sparse_r, kw),
                "hybrid_p5": _precision_at_k(hybrid_r, kw),
            }
        )
    return results


benchmark_results = asyncio.run(_run_all_queries())

hybrid_beats_dense = sum(
    1 for r in benchmark_results if r["hybrid_p5"] >= r["dense_p5"]
)
hybrid_beats_sparse = sum(
    1 for r in benchmark_results if r["hybrid_p5"] >= r["sparse_p5"]
)

check(
    f"hybrid precision >= dense on >= 12/20 queries (got {hybrid_beats_dense}/20)",
    hybrid_beats_dense >= 12,
)
check(
    f"hybrid precision >= sparse on >= 12/20 queries (got {hybrid_beats_sparse}/20)",
    hybrid_beats_sparse >= 12,
)

avg_dense = sum(r["dense_p5"] for r in benchmark_results) / len(benchmark_results)
avg_sparse = sum(r["sparse_p5"] for r in benchmark_results) / len(benchmark_results)
avg_hybrid = sum(r["hybrid_p5"] for r in benchmark_results) / len(benchmark_results)
print(f"  avg precision@5 — dense:{avg_dense:.3f} sparse:{avg_sparse:.3f} hybrid:{avg_hybrid:.3f}")

# ---------------------------------------------------------------------------
# 10. Save benchmark report
# ---------------------------------------------------------------------------
section("10. Save retrieval_benchmark.json")

report_path = ROOT / "data" / "processed" / "retrieval_benchmark.json"
try:
    report_path.write_text(json.dumps(benchmark_results, indent=2))
    check("retrieval_benchmark.json saved", report_path.exists())
except Exception as e:
    check("retrieval_benchmark.json saved", False, str(e))

# ---------------------------------------------------------------------------
print(f"\n{'='*60}")
print(f"  Result: {passed} passed, {failed} failed")
print("=" * 60)
if failed:
    sys.exit(1)
