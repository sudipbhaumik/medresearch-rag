#!/usr/bin/env python3
"""Phase 5 validation — BM25 sparse encoder and Qdrant sparse indexing.

Run with:
    python scripts/validate_phase5.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qdrant_client import QdrantClient
from qdrant_client.models import NamedSparseVector, SparseVector

from config.constants import (
    DISEASE_CATEGORIES,
    PUBMED_COLLECTION,
    TRIALS_COLLECTION,
    VECTOR_DB_TIMEOUT,
)
from config.settings import get_settings
from pipeline.ingestion.sparse_encoder import BM25Encoder
from pipeline.ingestion.sparse_indexer import SparseIndexer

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
client = QdrantClient(
    host=settings.qdrant_host,
    port=settings.qdrant_port,
    timeout=VECTOR_DB_TIMEOUT,
)

BM25_PATH = str(ROOT / "data" / "processed" / "bm25_model.pkl")

# ---------------------------------------------------------------------------
# 1. Run SparseIndexer
# ---------------------------------------------------------------------------
section("1. SparseIndexer.run()")

try:
    indexer = SparseIndexer(settings=settings, qdrant_client=client)
    indexer.run()
    check("SparseIndexer.run() completes without error", True)
except Exception as e:
    check("SparseIndexer.run() completes without error", False, str(e))
    import traceback; traceback.print_exc()

# ---------------------------------------------------------------------------
# 2. BM25 model file
# ---------------------------------------------------------------------------
section("2. BM25 model persistence")

bm25_path = Path(BM25_PATH)
check("bm25_model.pkl exists", bm25_path.exists(), str(bm25_path))

encoder: BM25Encoder | None = None
if bm25_path.exists():
    try:
        encoder = BM25Encoder.load(BM25_PATH)
        check("BM25Encoder.load() succeeds", True)
        check("encoder has vocab", len(encoder._vocab) > 0, f"vocab_size={len(encoder._vocab)}")
    except Exception as e:
        check("BM25Encoder.load() succeeds", False, str(e))

# ---------------------------------------------------------------------------
# 3. BM25 encode — correctness
# ---------------------------------------------------------------------------
section("3. BM25 encode correctness")

if encoder is not None:
    try:
        result = encoder.encode("diabetes insulin resistance")
        check("encode() returns dict", isinstance(result, dict))
        check("encode() returns non-empty dict", len(result) > 0, f"len={len(result)}")

        # At least one of diabetes/insulin should score (they may be lemmatized)
        keys_lower = {k.lower() for k in result}
        has_relevant = any(
            term in k
            for k in keys_lower
            for term in ("diabet", "insulin", "resist")
        )
        check(
            "encode() scores contain diabetes/insulin-related terms",
            has_relevant,
            f"keys sample: {list(result.keys())[:10]}",
        )

        # Non-zero scores only
        zero_scores = [k for k, v in result.items() if v <= 0.0]
        check(
            "encode() returns only non-zero scores",
            len(zero_scores) == 0,
            f"zero-score terms: {zero_scores[:5]}",
        )
    except Exception as e:
        check("encode() correctness", False, str(e))
else:
    check("encode correctness (skipped — encoder not loaded)", False, "encoder is None")

# ---------------------------------------------------------------------------
# 4. Qdrant point counts
# ---------------------------------------------------------------------------
section("4. Qdrant point counts")

try:
    pub_count = client.get_collection(PUBMED_COLLECTION).points_count or 0
    tri_count = client.get_collection(TRIALS_COLLECTION).points_count or 0

    check("pubmed_chunks point count > 0", pub_count > 0, f"count={pub_count}")
    check("clinical_trials point count > 0", tri_count > 0, f"count={tri_count}")

    # Compute expected totals: unique IDs (same record may appear in multiple categories)
    pub_ids: set[str] = set()
    for cat in DISEASE_CATEGORIES:
        p = ROOT / "data" / "processed" / "pubmed" / f"{cat}.json"
        if p.exists():
            for r in json.loads(p.read_text()):
                if r.get("pmid"):
                    pub_ids.add(str(r["pmid"]))
    expected_pub = len(pub_ids)

    tri_ids: set[str] = set()
    for cat in DISEASE_CATEGORIES:
        p = ROOT / "data" / "processed" / "clinicaltrials" / f"{cat}.json"
        if p.exists():
            for r in json.loads(p.read_text()):
                if r.get("nct_id"):
                    tri_ids.add(str(r["nct_id"]))
    expected_tri = len(tri_ids)

    check(
        f"pubmed_chunks count matches unique PMIDs ({expected_pub})",
        pub_count == expected_pub,
        f"actual={pub_count}",
    )
    check(
        f"clinical_trials count matches unique NCT IDs ({expected_tri})",
        tri_count == expected_tri,
        f"actual={tri_count}",
    )
    check(
        "total sparse-indexed count matches unique pubmed+trials IDs",
        pub_count + tri_count == expected_pub + expected_tri,
        f"indexed={pub_count + tri_count}, expected={expected_pub + expected_tri}",
    )
except Exception as e:
    check("Qdrant point counts", False, str(e))
    import traceback; traceback.print_exc()

# ---------------------------------------------------------------------------
# 5. Sparse search — relevance
# ---------------------------------------------------------------------------
section("5. Sparse search relevance")


def _sparse_search(query: str, collection: str, limit: int = 3) -> list[dict]:
    """Encode query with BM25 and search Qdrant sparse index."""
    if encoder is None:
        return []
    sparse_dict = encoder.encode(query)
    if not sparse_dict:
        return []
    indices, values = encoder.to_sparse_indices_values(sparse_dict)
    if not indices:
        return []
    results = client.search(
        collection_name=collection,
        query_vector=NamedSparseVector(
            name="sparse",
            vector=SparseVector(indices=indices, values=values),
        ),
        with_payload=True,
        limit=limit,
    )
    return [r.payload for r in results]


if encoder is not None:
    try:
        results = _sparse_search("HbA1c metformin treatment", PUBMED_COLLECTION, limit=3)
        check("sparse search returns results", len(results) > 0, f"got {len(results)}")
        if results:
            relevant = sum(
                1 for p in results
                if p and (
                    "metformin" in (p.get("text") or "").lower()
                    or "hba1c" in (p.get("text") or "").lower()
                    or "glycat" in (p.get("text") or "").lower()
                )
            )
            check(
                "top-3 sparse results for 'HbA1c metformin' contain relevant terms",
                relevant >= 1,
                f"relevant={relevant}/3",
            )
    except Exception as e:
        check("sparse search relevance", False, str(e))
        import traceback; traceback.print_exc()

    try:
        results_exact = _sparse_search("glycated hemoglobin", PUBMED_COLLECTION, limit=3)
        check("sparse search for 'glycated hemoglobin' returns results", len(results_exact) > 0)
        if results_exact:
            top_text = (results_exact[0].get("text") or "").lower()
            has_exact = "glycat" in top_text or "hemoglobin" in top_text or "hba1c" in top_text
            check(
                "top result for 'glycated hemoglobin' contains relevant terms",
                has_exact,
                f"top text snippet: {top_text[:120]}",
            )
    except Exception as e:
        check("sparse search exact term", False, str(e))
else:
    check("sparse search (skipped — encoder not loaded)", False, "encoder is None")

# ---------------------------------------------------------------------------
# 6. Unit tests
# ---------------------------------------------------------------------------
section("6. Unit tests (pytest tests/unit/test_sparse_encoder.py)")

try:
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/unit/test_sparse_encoder.py", "-v", "--tb=short"],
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
        output[-600:] if result.returncode != 0 else "",
    )
except Exception as e:
    check("unit tests run", False, str(e))

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
print(f"\n{'='*60}")
print(f"  Result: {passed} passed, {failed} failed")
print("=" * 60)
if failed:
    sys.exit(1)
