#!/usr/bin/env python3
"""Phase 6 validation — Ollama dense encoder and Qdrant dense indexing.

Run with:
    python scripts/validate_phase6.py
"""

from __future__ import annotations

import asyncio
import json
import math
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qdrant_client import QdrantClient

from config.constants import (
    DISEASE_CATEGORIES,
    EMBEDDING_DIM,
    PUBMED_COLLECTION,
    TRIALS_COLLECTION,
    VECTOR_DB_TIMEOUT,
)
from config.settings import get_settings
from pipeline.ingestion.dense_encoder import OllamaEmbedder
from pipeline.ingestion.dense_indexer import DenseIndexer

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


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


settings = get_settings()
client = QdrantClient(
    host=settings.qdrant_host,
    port=settings.qdrant_port,
    timeout=VECTOR_DB_TIMEOUT,
)
embedder = OllamaEmbedder(settings=settings)

CHECKPOINT_PATH = ROOT / "data" / "processed" / "embedding_checkpoint.json"

# ---------------------------------------------------------------------------
# 1. OllamaEmbedder basic embed
# ---------------------------------------------------------------------------
section("1. OllamaEmbedder embed()")

embedding: list[float] | None = None
try:
    embedding = asyncio.run(embedder.embed("test medical text"))
    check("embed() returns list", isinstance(embedding, list))
    check(
        f"embed() returns {EMBEDDING_DIM} floats",
        len(embedding) == EMBEDDING_DIM,
        f"got {len(embedding)}",
    )
    check(
        "embed() all values are float",
        all(isinstance(v, float) for v in embedding),
    )
    in_range = all(-10.0 <= v <= 10.0 for v in embedding)
    check(
        "embed() values in reasonable float range",
        in_range,
        f"min={min(embedding):.4f}, max={max(embedding):.4f}",
    )
except Exception as e:
    check("embed() completes without error", False, str(e))
    import traceback; traceback.print_exc()

# ---------------------------------------------------------------------------
# 2. verify_dimensions
# ---------------------------------------------------------------------------
section("2. verify_dimensions()")

if embedding is not None:
    check(
        "verify_dimensions returns True for 768-dim embedding",
        embedder.verify_dimensions(embedding),
    )
    check(
        "verify_dimensions returns False for wrong-dim embedding",
        not embedder.verify_dimensions([0.0] * 100),
    )

# ---------------------------------------------------------------------------
# 3. Paraphrase cosine similarity
# ---------------------------------------------------------------------------
section("3. Paraphrase cosine similarity")

try:
    async def _embed_pair() -> tuple[list[float], list[float]]:
        return await asyncio.gather(
            embedder.embed("Type 2 Diabetes treatment"),
            embedder.embed("T2DM therapy"),
        )

    vec_a, vec_b = asyncio.run(_embed_pair())
    sim = _cosine_similarity(vec_a, vec_b)
    check(
        f"paraphrase similarity > 0.70 (got {sim:.4f})",
        sim > 0.70,
        f"similarity={sim:.4f}",
    )
except Exception as e:
    check("paraphrase similarity test", False, str(e))
    import traceback; traceback.print_exc()

# ---------------------------------------------------------------------------
# 4. Run DenseIndexer (max_records=20 for speed)
# ---------------------------------------------------------------------------
section("4. DenseIndexer.run() with max_records=20")

try:
    # Clear any stale checkpoint so the indexer actually indexes
    if CHECKPOINT_PATH.exists():
        CHECKPOINT_PATH.unlink()

    indexer = DenseIndexer(
        settings=settings,
        qdrant_client=client,
        embedder=embedder,
    )
    asyncio.run(indexer.run(max_records=20))
    check("DenseIndexer.run() completes without error", True)
except Exception as e:
    check("DenseIndexer.run() completes without error", False, str(e))
    import traceback; traceback.print_exc()

# ---------------------------------------------------------------------------
# 5. Checkpoint file
# ---------------------------------------------------------------------------
section("5. Checkpoint file")

check(
    "embedding_checkpoint.json exists",
    CHECKPOINT_PATH.exists(),
    str(CHECKPOINT_PATH),
)

if CHECKPOINT_PATH.exists():
    try:
        ckpt = json.loads(CHECKPOINT_PATH.read_text())
        check("checkpoint is valid JSON with last_chunk_id", "last_chunk_id" in ckpt)
        check("checkpoint has indexed_count", "indexed_count" in ckpt)
        check("checkpoint has timestamp", "timestamp" in ckpt)
        check(
            "checkpoint indexed_count >= 0",
            isinstance(ckpt.get("indexed_count"), int) and ckpt["indexed_count"] >= 0,
        )
    except Exception as e:
        check("checkpoint JSON parse", False, str(e))

# ---------------------------------------------------------------------------
# 6. Qdrant dense vector counts
# ---------------------------------------------------------------------------
section("6. Qdrant dense vector counts")

try:
    pub_count = client.get_collection(PUBMED_COLLECTION).points_count or 0
    tri_count = client.get_collection(TRIALS_COLLECTION).points_count or 0

    check("pubmed_chunks has points", pub_count > 0, f"count={pub_count}")
    check("clinical_trials has points", tri_count > 0, f"count={tri_count}")
    check(
        "total dense points > 0",
        pub_count + tri_count > 0,
        f"total={pub_count + tri_count}",
    )
except Exception as e:
    check("Qdrant point counts", False, str(e))
    import traceback; traceback.print_exc()

# ---------------------------------------------------------------------------
# 7. Dense semantic search
# ---------------------------------------------------------------------------
section("7. Dense semantic search relevance")


def _dense_search(query: str, collection: str, limit: int = 5) -> list[dict]:
    """Encode query and search Qdrant dense index."""
    try:
        vec = asyncio.run(embedder.embed(query))
        results = client.search(
            collection_name=collection,
            query_vector=("dense", vec),
            with_payload=True,
            limit=limit,
        )
        return [r.payload for r in results]
    except Exception as exc:
        print(f"  Search error: {exc}")
        return []


try:
    results = _dense_search("insulin resistance in older adults", PUBMED_COLLECTION, limit=5)
    check(
        "dense search returns results for 'insulin resistance'",
        len(results) > 0,
        f"got {len(results)}",
    )
    if results:
        relevant = sum(
            1 for p in results
            if p and (
                "insulin" in (p.get("text") or "").lower()
                or "diabetes" in (p.get("text") or "").lower()
                or (p.get("disease_category") or "").lower() == "diabetes"
            )
        )
        check(
            f"top-5 results for 'insulin resistance' contain relevant terms (got {relevant}/5)",
            relevant >= 1,
            f"relevant={relevant}/5",
        )
except Exception as e:
    check("semantic search 1 (insulin resistance)", False, str(e))
    import traceback; traceback.print_exc()

try:
    results2 = _dense_search("blood pressure medication", PUBMED_COLLECTION, limit=5)
    check(
        "dense search returns results for 'blood pressure medication'",
        len(results2) > 0,
        f"got {len(results2)}",
    )
    if results2:
        relevant2 = sum(
            1 for p in results2
            if p and (
                "blood pressure" in (p.get("text") or "").lower()
                or "hypertension" in (p.get("text") or "").lower()
                or "antihypertensive" in (p.get("text") or "").lower()
            )
        )
        check(
            f"top-5 results for 'blood pressure' relate to hypertension (got {relevant2}/5)",
            relevant2 >= 1,
            f"relevant={relevant2}/5",
        )
except Exception as e:
    check("semantic search 2 (blood pressure)", False, str(e))
    import traceback; traceback.print_exc()

# ---------------------------------------------------------------------------
# 8. Checkpoint resume test
# ---------------------------------------------------------------------------
section("8. Checkpoint resume test")

try:
    # Write a dummy checkpoint with a very high chunk_id to force skip
    dummy_ckpt = {
        "last_chunk_id": "ffffffff-ffff-ffff-ffff-ffffffffffff",
        "indexed_count": 999999,
        "timestamp": "2099-01-01T00:00:00+00:00",
    }
    CHECKPOINT_PATH.write_text(json.dumps(dummy_ckpt))

    indexer2 = DenseIndexer(
        settings=settings,
        qdrant_client=client,
        embedder=embedder,
    )
    # Should complete immediately (no chunks to index)
    t0 = time.monotonic()
    asyncio.run(indexer2.run(max_records=5))
    elapsed = time.monotonic() - t0

    check(
        "indexer skips all chunks when checkpoint is ahead (completes < 30s)",
        elapsed < 30.0,
        f"elapsed={elapsed:.1f}s",
    )
    check("checkpoint file still exists after resume run", CHECKPOINT_PATH.exists())
except Exception as e:
    check("checkpoint resume test", False, str(e))
    import traceback; traceback.print_exc()
finally:
    # Restore checkpoint if it exists from the earlier run
    pass

# ---------------------------------------------------------------------------
# 9. Unit tests
# ---------------------------------------------------------------------------
section("9. Unit tests (pytest tests/unit/test_dense_encoder.py)")

try:
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/unit/test_dense_encoder.py", "-v", "--tb=short"],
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
