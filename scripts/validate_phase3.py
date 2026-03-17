#!/usr/bin/env python3
"""Phase 3 validation — Qdrant collections, indexes, insert, filter search, HNSW config.

Run with:
    python scripts/validate_phase3.py
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

# Ensure project root is on sys.path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointIdsList,
    PointStruct,
)

from config.constants import EMBEDDING_DIM, PUBMED_COLLECTION, TRIALS_COLLECTION, VECTOR_DB_TIMEOUT
from config.qdrant_schema import (
    PUBMED_INDEXES,
    TRIALS_INDEXES,
    PUBMED_COLLECTION_CONFIG,
    TRIALS_COLLECTION_CONFIG,
)
from config.settings import get_settings
from config.qdrant_initialiser import QdrantInitialiser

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
# 1. Imports and config/qdrant_schema.py
# ---------------------------------------------------------------------------
section("1. Schema imports")

try:
    from config.qdrant_schema import CollectionConfig, PayloadIndex  # noqa: F401
    check("CollectionConfig importable", True)
    check("PayloadIndex importable", True)
except ImportError as e:
    check("Schema imports", False, str(e))

check(
    "PUBMED_COLLECTION_CONFIG name correct",
    PUBMED_COLLECTION_CONFIG.name == PUBMED_COLLECTION,
)
check(
    "PUBMED_COLLECTION_CONFIG vector_size=768",
    PUBMED_COLLECTION_CONFIG.vector_size == EMBEDDING_DIM,
)
check(
    "PUBMED_COLLECTION_CONFIG distance=COSINE",
    PUBMED_COLLECTION_CONFIG.distance == Distance.COSINE,
)
check(
    "TRIALS_COLLECTION_CONFIG name correct",
    TRIALS_COLLECTION_CONFIG.name == TRIALS_COLLECTION,
)
check(
    "TRIALS_COLLECTION_CONFIG vector_size=768",
    TRIALS_COLLECTION_CONFIG.vector_size == EMBEDDING_DIM,
)
check("PUBMED_INDEXES count==3", len(PUBMED_INDEXES) == 3)
check("TRIALS_INDEXES count==3", len(TRIALS_INDEXES) == 3)

pubmed_fields = {idx.field_name for idx in PUBMED_INDEXES}
check(
    "PUBMED_INDEXES contains disease_category",
    "disease_category" in pubmed_fields,
)
check(
    "PUBMED_INDEXES contains publication_year",
    "publication_year" in pubmed_fields,
)
check(
    "PUBMED_INDEXES contains has_drug_mention",
    "has_drug_mention" in pubmed_fields,
)

trials_fields = {idx.field_name for idx in TRIALS_INDEXES}
check("TRIALS_INDEXES contains is_recruiting", "is_recruiting" in trials_fields)
check("TRIALS_INDEXES contains phase_numeric", "phase_numeric" in trials_fields)
check(
    "TRIALS_INDEXES contains intervention_types",
    "intervention_types" in trials_fields,
)

# vectors_config returns dict with "dense" and "sparse"
vc = PUBMED_COLLECTION_CONFIG.vectors_config()
check(
    "vectors_config() has 'dense' key",
    "dense" in vc,
    str(list(vc.keys())),
)
check(
    "vectors_config() has 'sparse' key",
    "sparse" in vc,
    str(list(vc.keys())),
)

# ---------------------------------------------------------------------------
# 2. QdrantInitialiser — initialise()
# ---------------------------------------------------------------------------
section("2. QdrantInitialiser.initialise()")

settings = get_settings()
initialiser = QdrantInitialiser(settings=settings)
client = QdrantClient(
    host=settings.qdrant_host,
    port=settings.qdrant_port,
    timeout=VECTOR_DB_TIMEOUT,
)

try:
    initialiser.initialise()
    check("initialise() runs without error", True)
except Exception as e:
    check("initialise() runs without error", False, str(e))
    traceback.print_exc()

# ---------------------------------------------------------------------------
# 3. verify_setup()
# ---------------------------------------------------------------------------
section("3. verify_setup()")

try:
    status = initialiser.verify_setup()
    check("verify_setup() returns dict", isinstance(status, dict))

    pub_status = status.get(PUBMED_COLLECTION, {})
    tri_status = status.get(TRIALS_COLLECTION, {})

    check(f"{PUBMED_COLLECTION} exists=True", pub_status.get("exists") is True)
    check(f"{TRIALS_COLLECTION} exists=True", tri_status.get("exists") is True)

    # Dense vector config
    pub_vc = pub_status.get("vector_config", {})
    dense_cfg = pub_vc.get("dense", {})
    check(
        "pubmed dense vector size=768",
        dense_cfg.get("size") == EMBEDDING_DIM,
        str(dense_cfg),
    )
    check(
        "pubmed dense distance=COSINE",
        "cosine" in str(dense_cfg.get("distance", "")).lower(),
        str(dense_cfg),
    )

    # Sparse index exists
    check(
        "pubmed sparse vector config present",
        "sparse" in pub_vc,
        str(list(pub_vc.keys())),
    )

except Exception as e:
    check("verify_setup() passes", False, str(e))
    traceback.print_exc()

# ---------------------------------------------------------------------------
# 4. Payload indexes present
# ---------------------------------------------------------------------------
section("4. Payload indexes")

try:
    pub_info = client.get_collection(PUBMED_COLLECTION)
    pub_schema = pub_info.payload_schema or {}
    for idx in PUBMED_INDEXES:
        check(
            f"pubmed index '{idx.field_name}' exists",
            idx.field_name in pub_schema,
            f"found keys: {list(pub_schema.keys())}",
        )

    tri_info = client.get_collection(TRIALS_COLLECTION)
    tri_schema = tri_info.payload_schema or {}
    for idx in TRIALS_INDEXES:
        check(
            f"trials index '{idx.field_name}' exists",
            idx.field_name in tri_schema,
            f"found keys: {list(tri_schema.keys())}",
        )
except Exception as e:
    check("Payload indexes check", False, str(e))
    traceback.print_exc()

# ---------------------------------------------------------------------------
# 5. Insert 10 test points
# ---------------------------------------------------------------------------
section("5. Insert test points")

TEST_IDS = list(range(9001, 9011))  # IDs 9001-9010
TEST_COLLECTION = PUBMED_COLLECTION
np.random.seed(42)

try:
    points = [
        PointStruct(
            id=pid,
            vector={
                "dense": np.random.rand(EMBEDDING_DIM).tolist(),
                "sparse": {"indices": [1, 2, 3], "values": [0.1, 0.2, 0.3]},
            },
            payload={
                "disease_category": "diabetes" if pid % 2 == 1 else "hypertension",
                "publication_year": 2020 + (pid % 5),
                "has_drug_mention": pid % 3 == 0,
                "pmid": str(pid),
                "title": f"Test record {pid}",
            },
        )
        for pid in TEST_IDS
    ]
    client.upsert(collection_name=TEST_COLLECTION, points=points)
    check("10 test points inserted", True)
except Exception as e:
    check("10 test points inserted", False, str(e))
    traceback.print_exc()

# ---------------------------------------------------------------------------
# 6. Retrieve by ID and verify payload
# ---------------------------------------------------------------------------
section("6. Retrieve by ID")

try:
    results = client.retrieve(
        collection_name=TEST_COLLECTION,
        ids=[9001, 9005],
        with_payload=True,
    )
    check("retrieve returns 2 results", len(results) == 2, str(len(results)))
    ids_returned = {r.id for r in results}
    check("IDs 9001 and 9005 returned", {9001, 9005} == ids_returned)
    for r in results:
        check(
            f"point {r.id} has correct payload pmid",
            r.payload.get("pmid") == str(r.id),
            str(r.payload),
        )
except Exception as e:
    check("Retrieve by ID", False, str(e))
    traceback.print_exc()

# ---------------------------------------------------------------------------
# 7. Filtered search — disease_category="diabetes"
# ---------------------------------------------------------------------------
section("7. Filtered search")

try:
    diabetes_filter = Filter(
        must=[
            FieldCondition(
                key="disease_category",
                match=MatchValue(value="diabetes"),
            )
        ]
    )
    search_results = client.scroll(
        collection_name=TEST_COLLECTION,
        scroll_filter=diabetes_filter,
        with_payload=True,
        limit=20,
    )
    diabetes_points = search_results[0]
    # All returned points must be for diabetes IDs from our test set
    test_diabetes_ids = {pid for pid in TEST_IDS if pid % 2 == 1}
    returned_ids = {p.id for p in diabetes_points if p.id in set(TEST_IDS)}
    check(
        "filtered scroll returns only diabetes points",
        returned_ids == test_diabetes_ids or returned_ids.issubset(test_diabetes_ids),
        f"returned={returned_ids}, expected={test_diabetes_ids}",
    )
    check(
        "all returned payloads have disease_category=diabetes",
        all(
            p.payload.get("disease_category") == "diabetes"
            for p in diabetes_points
            if p.id in set(TEST_IDS)
        ),
    )
except Exception as e:
    check("Filtered search", False, str(e))
    traceback.print_exc()

# ---------------------------------------------------------------------------
# 8. HNSW config m=16
# ---------------------------------------------------------------------------
section("8. HNSW config")

try:
    pub_info = client.get_collection(PUBMED_COLLECTION)
    hnsw = pub_info.config.hnsw_config
    check(
        "HNSW m=16",
        hnsw.m == 16,
        f"m={hnsw.m}",
    )
    check(
        "HNSW ef_construct=100",
        hnsw.ef_construct == 100,
        f"ef_construct={hnsw.ef_construct}",
    )
except Exception as e:
    check("HNSW config", False, str(e))
    traceback.print_exc()

# ---------------------------------------------------------------------------
# 9. Delete test points (cleanup)
# ---------------------------------------------------------------------------
section("9. Cleanup")

try:
    client.delete(
        collection_name=TEST_COLLECTION,
        points_selector=PointIdsList(points=TEST_IDS),
    )
    check("Test points deleted", True)
except Exception as e:
    check("Test points deleted", False, str(e))

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
print(f"\n{'='*60}")
print(f"  Result: {passed} passed, {failed} failed")
print("=" * 60)
if failed:
    sys.exit(1)
