#!/usr/bin/env python3
"""Phase 4 validation — chunking strategies, models, benchmarker.

Run with:
    python scripts/validate_phase4.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config.constants import CHUNK_SIZE_FIXED, MIN_CHUNK_WORDS
from pipeline.ingestion.chunkers import (
    ChunkerFactory,
    FixedChunker,
    HierarchicalChunker,
    RecursiveChunker,
    SemanticChunker,
    TrialsDocumentBuilder,
)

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
_SAMPLE_TEXT = (
    "Diabetes mellitus is a chronic metabolic disorder characterized by elevated blood glucose. "
    "It affects millions worldwide and leads to serious complications including cardiovascular disease. "
    "Type 2 diabetes is associated with insulin resistance and relative insulin deficiency. "
    "Lifestyle interventions such as diet and exercise can reduce the risk. "
    "Pharmacological treatments include metformin, sulfonylureas, and GLP-1 receptor agonists. "
    "Regular monitoring of HbA1c is essential for management."
)
_LONG_TEXT = (_SAMPLE_TEXT + " ") * 25  # ensure multiple fixed chunks
_META = {"disease_category": "diabetes", "publication_year": 2022}
_SOURCE_ID = "pmid_validate_001"

# ---------------------------------------------------------------------------
# 1. ChunkerFactory
# ---------------------------------------------------------------------------
section("1. ChunkerFactory")

for strategy, expected_cls in [
    ("fixed", FixedChunker),
    ("recursive", RecursiveChunker),
    ("semantic", SemanticChunker),
    ("hierarchical", HierarchicalChunker),
]:
    try:
        chunker = ChunkerFactory.get_chunker(strategy)
        check(f"factory returns {expected_cls.__name__}", isinstance(chunker, expected_cls))
    except Exception as e:
        check(f"factory returns {expected_cls.__name__}", False, str(e))

try:
    ChunkerFactory.get_chunker("invalid_strategy")
    check("ValueError for invalid_strategy", False, "no exception raised")
except ValueError:
    check("ValueError for invalid_strategy", True)
except Exception as e:
    check("ValueError for invalid_strategy", False, f"wrong exception: {e}")

# ---------------------------------------------------------------------------
# 2. FixedChunker
# ---------------------------------------------------------------------------
section("2. FixedChunker")

try:
    fixed_chunks = FixedChunker().chunk(_LONG_TEXT, _META, _SOURCE_ID)
    check("FixedChunker produces chunks", len(fixed_chunks) > 0)

    word_counts = [c.word_count for c in fixed_chunks]
    oversized = [wc for wc in word_counts if wc > CHUNK_SIZE_FIXED * 1.5]
    check(
        "FixedChunker: no chunk exceeds CHUNK_SIZE_FIXED * 1.5 words",
        len(oversized) == 0,
        f"oversized word_counts: {oversized}",
    )
    # Most chunks should be at least MIN_CHUNK_WORDS (last chunk may be shorter)
    interior = word_counts[:-1] if len(word_counts) > 1 else word_counts
    too_small = [wc for wc in interior if wc < MIN_CHUNK_WORDS]
    check(
        "FixedChunker: interior chunks >= MIN_CHUNK_WORDS words",
        len(too_small) == 0,
        f"undersized: {too_small}",
    )
except Exception as e:
    check("FixedChunker runs", False, str(e))

# ---------------------------------------------------------------------------
# 3. RecursiveChunker
# ---------------------------------------------------------------------------
section("3. RecursiveChunker")

try:
    rec_chunks = RecursiveChunker().chunk(_LONG_TEXT, _META, _SOURCE_ID)
    check("RecursiveChunker produces chunks", len(rec_chunks) > 0)
    oversized_chars = [c.char_count for c in rec_chunks if c.char_count > CHUNK_SIZE_FIXED]
    check(
        "RecursiveChunker: no chunk exceeds CHUNK_SIZE_FIXED characters",
        len(oversized_chars) == 0,
        f"oversized char_counts: {oversized_chars}",
    )
except Exception as e:
    check("RecursiveChunker runs", False, str(e))

# ---------------------------------------------------------------------------
# 4. HierarchicalChunker
# ---------------------------------------------------------------------------
section("4. HierarchicalChunker")

try:
    hier_chunks = HierarchicalChunker().chunk(_SAMPLE_TEXT, _META, _SOURCE_ID)
    check("HierarchicalChunker produces chunks", len(hier_chunks) >= 2)

    parent = hier_chunks[0]
    children = hier_chunks[1:]
    check("parent has parent_id=None", parent.parent_id is None)
    bad_children = [c for c in children if c.parent_id != parent.chunk_id]
    check(
        "all children have parent_id == parent.chunk_id",
        len(bad_children) == 0,
        f"{len(bad_children)} children with wrong parent_id",
    )
except Exception as e:
    check("HierarchicalChunker runs", False, str(e))

# ---------------------------------------------------------------------------
# 5. UUID4 and source_id for all strategies
# ---------------------------------------------------------------------------
section("5. chunk_id (UUID4) and source_id for all strategies")

for strategy in ["fixed", "recursive", "semantic", "hierarchical"]:
    try:
        chunker = ChunkerFactory.get_chunker(strategy)
        chunks = chunker.chunk(_SAMPLE_TEXT, _META, _SOURCE_ID)
        if not chunks:
            check(f"{strategy}: chunks produced", False, "empty list")
            continue

        bad_uuid = []
        bad_source = []
        for c in chunks:
            try:
                uuid.UUID(c.chunk_id)  # parses as valid UUID (any version)
            except ValueError:
                bad_uuid.append(c.chunk_id)
            if c.source_id != _SOURCE_ID:
                bad_source.append(c.source_id)

        check(
            f"{strategy}: all chunk_ids are valid UUID4",
            len(bad_uuid) == 0,
            f"bad: {bad_uuid[:3]}",
        )
        check(
            f"{strategy}: source_id matches input",
            len(bad_source) == 0,
            f"bad: {bad_source[:3]}",
        )
    except Exception as e:
        check(f"{strategy}: UUID4 + source_id check", False, str(e))

# ---------------------------------------------------------------------------
# 6. TrialsDocumentBuilder
# ---------------------------------------------------------------------------
section("6. TrialsDocumentBuilder")

_TRIAL_RECORD = {
    "nct_id": "NCT0001234",
    "brief_title": "A Study on Diabetes",
    "conditions": ["Type 2 Diabetes"],
    "interventions": [{"name": "Metformin"}, {"name": "Placebo"}],
    "eligibility_criteria": "Age 18-75. Diagnosis of T2DM. No severe renal impairment.",
    "phase": "Phase 3",
    "phase_numeric": 3,
    "status": "RECRUITING",
    "is_recruiting": True,
    "has_results": False,
    "duration_days": 365,
    "country_count": 5,
    "intervention_types": ["drug"],
}

try:
    builder = TrialsDocumentBuilder()
    result = builder.build(_TRIAL_RECORD)
    check("TrialsDocumentBuilder returns ChunkModel", True)
    check("TrialsDocumentBuilder returns exactly 1 chunk (total_chunks=1)", result.total_chunks == 1)
    check("strategy = trials_full_document", result.strategy == "trials_full_document")
    check("source_id == nct_id", result.source_id == "NCT0001234")
    check("text contains brief_title", "Diabetes" in result.text)
    check("text contains conditions", "Type 2 Diabetes" in result.text)
    check("text contains intervention name", "Metformin" in result.text)
    check("metadata has phase_numeric", result.metadata.get("phase_numeric") == 3)
except Exception as e:
    check("TrialsDocumentBuilder", False, str(e))
    import traceback; traceback.print_exc()

# ---------------------------------------------------------------------------
# 7. Determinism — FixedChunker
# ---------------------------------------------------------------------------
section("7. Determinism (FixedChunker)")

try:
    chunker = FixedChunker()
    runs = [chunker.chunk(_SAMPLE_TEXT, _META, _SOURCE_ID) for _ in range(3)]
    ids_equal = (
        [c.chunk_id for c in runs[0]] == [c.chunk_id for c in runs[1]] == [c.chunk_id for c in runs[2]]
    )
    texts_equal = (
        [c.text for c in runs[0]] == [c.text for c in runs[1]] == [c.text for c in runs[2]]
    )
    check("FixedChunker determinism: identical chunk_ids across 3 runs", ids_equal)
    check("FixedChunker determinism: identical texts across 3 runs", texts_equal)
except Exception as e:
    check("FixedChunker determinism", False, str(e))

# ---------------------------------------------------------------------------
# 8. Benchmarker
# ---------------------------------------------------------------------------
section("8. Chunking benchmarker")

try:
    from pipeline.ingestion.chunking_benchmarker import run_benchmark
    results = run_benchmark()
    check("run_benchmark() returns dict", isinstance(results, dict))
    for s in ["fixed", "recursive", "semantic", "hierarchical"]:
        check(f"benchmark has '{s}' key", s in results)

    bench_path = ROOT / "data" / "processed" / "chunking_benchmark.json"
    check("chunking_benchmark.json exists", bench_path.exists())
    if bench_path.exists():
        data = json.loads(bench_path.read_text())
        check("benchmark JSON has all 4 strategies", len(data) == 4)
except Exception as e:
    check("benchmarker runs", False, str(e))
    import traceback; traceback.print_exc()

# ---------------------------------------------------------------------------
# 9. Unit tests
# ---------------------------------------------------------------------------
section("9. Unit tests (pytest tests/unit/test_chunkers.py)")

try:
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/unit/test_chunkers.py", "-v", "--tb=short"],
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
