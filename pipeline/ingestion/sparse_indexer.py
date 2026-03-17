"""Sparse indexer — fits BM25 on processed records and upserts sparse vectors to Qdrant.

Input:  data/processed/{pubmed|clinicaltrials}/{category}.json
Output: Qdrant collections with named 'sparse' vectors populated.
        data/processed/bm25_model.pkl

Idempotent: skips if Qdrant point count already matches total processed records.

Usage:
    python -m pipeline.ingestion.sparse_indexer
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, SparseVector

from config.constants import (
    DISEASE_CATEGORIES,
    PUBMED_COLLECTION,
    TRIALS_COLLECTION,
    UPSERT_BATCH_SIZE,
    VECTOR_DB_TIMEOUT,
)
from config.settings import Settings
from observability.logger import get_correlation_id, get_logger
from pipeline.ingestion.sparse_encoder import BM25Encoder

logger = get_logger(__name__)

_ROOT = Path(__file__).resolve().parent.parent.parent
_PROC_PUBMED = _ROOT / "data" / "processed" / "pubmed"
_PROC_TRIALS = _ROOT / "data" / "processed" / "clinicaltrials"
_BM25_MODEL_PATH = str(_ROOT / "data" / "processed" / "bm25_model.pkl")

# Phase 5 only populates sparse vectors; Phase 6 will fill dense vectors.
# Storing placeholder zeros causes Qdrant to run HNSW construction on every
# upsert batch, which is prohibitively slow for 59k records.  Qdrant accepts
# points that only specify the vectors present in the payload (others remain unset).


def _pubmed_text(rec: dict[str, Any]) -> str:
    """Primary text for BM25 encoding of a PubMed record."""
    return rec.get("abstract") or rec.get("title") or ""


def _trials_text(rec: dict[str, Any]) -> str:
    """Primary text for BM25 encoding of a ClinicalTrials record."""
    return rec.get("eligibility_criteria") or rec.get("brief_title") or ""


def _stable_hash(text: str) -> int:
    """Return a stable uint31 hash using MD5 (process-restart safe)."""
    return int(hashlib.md5(text.encode()).hexdigest()[:8], 16) % (2**31)


def _pubmed_id(rec: dict[str, Any]) -> int:
    """Deterministic Qdrant point ID for a PubMed record."""
    pmid = rec.get("pmid", "")
    try:
        return int(pmid)
    except (ValueError, TypeError):
        return _stable_hash(str(pmid))


def _trials_id(rec: dict[str, Any]) -> int:
    """Deterministic Qdrant point ID for a ClinicalTrials record.

    Offset by 2**31 to avoid collision with PubMed IDs.
    """
    nct_id = rec.get("nct_id", "")
    return _stable_hash(str(nct_id)) + 2**31


def _load_all_records(proc_dir: Path) -> list[dict[str, Any]]:
    """Load all processed records from all category JSON files in *proc_dir*."""
    records: list[dict[str, Any]] = []
    for cat in DISEASE_CATEGORIES:
        path = proc_dir / f"{cat}.json"
        if path.exists():
            try:
                records.extend(json.loads(path.read_text()))
            except Exception as exc:
                logger.warning(json.dumps({
                    "event": "load_records_failed",
                    "path": str(path),
                    "error": str(exc),
                    "correlation_id": get_correlation_id(),
                }))
    return records


class SparseIndexer:
    """Fits BM25 on processed records and upserts sparse vectors to Qdrant."""

    def __init__(self, settings: Settings, qdrant_client: QdrantClient) -> None:
        self._settings = settings
        self._client = qdrant_client

    def run(self) -> None:
        """Full indexing pipeline: fit BM25, encode, upsert to both collections."""
        t_start = time.monotonic()

        # ------------------------------------------------------------------
        # Step 1: Load all records
        # ------------------------------------------------------------------
        pubmed_records = _load_all_records(_PROC_PUBMED)
        trials_records = _load_all_records(_PROC_TRIALS)
        total_records = len(pubmed_records) + len(trials_records)

        logger.info(json.dumps({
            "event": "sparse_indexer_start",
            "pubmed_records": len(pubmed_records),
            "trials_records": len(trials_records),
            "correlation_id": get_correlation_id(),
        }))

        # ------------------------------------------------------------------
        # Idempotency check
        # ------------------------------------------------------------------
        pub_count = self._client.get_collection(PUBMED_COLLECTION).points_count or 0
        tri_count = self._client.get_collection(TRIALS_COLLECTION).points_count or 0
        existing_count = pub_count + tri_count

        if existing_count >= total_records:
            logger.info(json.dumps({
                "event": "sparse_indexer_skipped",
                "reason": "point count already matches",
                "existing": existing_count,
                "expected": total_records,
                "correlation_id": get_correlation_id(),
            }))
            return

        # ------------------------------------------------------------------
        # Step 2: Fit BM25Encoder on all texts
        # ------------------------------------------------------------------
        all_texts = (
            [_pubmed_text(r) for r in pubmed_records]
            + [_trials_text(r) for r in trials_records]
        )
        encoder = BM25Encoder()
        logger.info(json.dumps({
            "event": "bm25_fit_start",
            "corpus_size": len(all_texts),
            "correlation_id": get_correlation_id(),
        }))
        encoder.fit(all_texts)
        encoder.save(_BM25_MODEL_PATH)
        logger.info(json.dumps({
            "event": "bm25_fit_complete",
            "vocab_size": len(encoder._vocab),
            "model_path": _BM25_MODEL_PATH,
            "correlation_id": get_correlation_id(),
        }))

        # ------------------------------------------------------------------
        # Step 3 + 4: Upsert pubmed, then trials
        # ------------------------------------------------------------------
        total_indexed = 0
        total_failed = 0

        total_indexed, total_failed = self._upsert_collection(
            records=pubmed_records,
            collection_name=PUBMED_COLLECTION,
            text_fn=_pubmed_text,
            id_fn=_pubmed_id,
            encoder=encoder,
            total_indexed=0,
            total_failed=0,
        )

        t_idx, t_fail = self._upsert_collection(
            records=trials_records,
            collection_name=TRIALS_COLLECTION,
            text_fn=_trials_text,
            id_fn=_trials_id,
            encoder=encoder,
            total_indexed=0,
            total_failed=0,
        )
        total_indexed += t_idx
        total_failed += t_fail

        duration_ms = int((time.monotonic() - t_start) * 1000)
        logger.info(json.dumps({
            "event": "sparse_indexer_complete",
            "total_indexed": total_indexed,
            "total_failed": total_failed,
            "duration_ms": duration_ms,
            "correlation_id": get_correlation_id(),
        }))

    def _upsert_collection(
        self,
        records: list[dict[str, Any]],
        collection_name: str,
        text_fn: Any,
        id_fn: Any,
        encoder: BM25Encoder,
        total_indexed: int,
        total_failed: int,
    ) -> tuple[int, int]:
        """Encode and upsert all records into *collection_name* in batches."""
        t0 = time.monotonic()
        indexed = 0
        failed = 0

        for batch_start in range(0, len(records), UPSERT_BATCH_SIZE):
            batch = records[batch_start: batch_start + UPSERT_BATCH_SIZE]
            texts = [text_fn(r) for r in batch]
            sparse_dicts = encoder.encode_batch(texts)

            points: list[PointStruct] = []
            for rec, sparse_dict in zip(batch, sparse_dicts):
                try:
                    indices, values = encoder.to_sparse_indices_values(sparse_dict)
                    # Use at least one index/value so Qdrant accepts the vector
                    if not indices:
                        indices, values = [0], [0.0]
                    point = PointStruct(
                        id=id_fn(rec),
                        vector={
                            "sparse": SparseVector(
                                indices=indices,
                                values=values,
                            ),
                        },
                        payload=self._build_payload(rec, collection_name),
                    )
                    points.append(point)
                except Exception as exc:
                    failed += 1
                    logger.warning(json.dumps({
                        "event": "point_build_failed",
                        "collection": collection_name,
                        "error": str(exc),
                        "correlation_id": get_correlation_id(),
                    }))

            if points:
                try:
                    self._client.upsert(collection_name=collection_name, points=points)
                    indexed += len(points)
                except Exception as exc:
                    failed += len(points)
                    logger.warning(json.dumps({
                        "event": "upsert_failed",
                        "collection": collection_name,
                        "batch_start": batch_start,
                        "error": str(exc),
                        "correlation_id": get_correlation_id(),
                    }))

            # Progress log every 1000 records
            total_so_far = batch_start + len(batch)
            if total_so_far % 1000 < UPSERT_BATCH_SIZE:
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                logger.info(json.dumps({
                    "event": "upsert_progress",
                    "collection": collection_name,
                    "count": total_so_far,
                    "elapsed_ms": elapsed_ms,
                    "correlation_id": get_correlation_id(),
                }))

        logger.info(json.dumps({
            "event": "collection_indexed",
            "collection": collection_name,
            "indexed": indexed,
            "failed": failed,
            "correlation_id": get_correlation_id(),
        }))
        return indexed, failed

    @staticmethod
    def _build_payload(rec: dict[str, Any], collection_name: str) -> dict[str, Any]:
        """Build Qdrant payload dict from record metadata."""
        if collection_name == PUBMED_COLLECTION:
            return {
                "text": (rec.get("abstract") or rec.get("title") or "")[:2000],
                "pmid": rec.get("pmid"),
                "title": rec.get("title", ""),
                "disease_category": rec.get("metadata", {}).get("disease_category") or rec.get("disease_category"),
                "publication_year": rec.get("metadata", {}).get("publication_year") or rec.get("pub_year"),
                "has_drug_mention": rec.get("metadata", {}).get("has_drug_mention", False),
                "source": "pubmed",
            }
        else:
            return {
                "text": (rec.get("eligibility_criteria") or rec.get("brief_title") or "")[:2000],
                "nct_id": rec.get("nct_id"),
                "brief_title": rec.get("brief_title", ""),
                "is_recruiting": rec.get("is_recruiting", False),
                "phase_numeric": rec.get("phase_numeric"),
                "intervention_types": rec.get("intervention_types", []),
                "source": "clinicaltrials",
            }


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(_ROOT))
    from config.settings import get_settings
    from observability.logger import generate_correlation_id, set_correlation_id

    set_correlation_id(generate_correlation_id())
    _settings = get_settings()
    _client = QdrantClient(
        host=_settings.qdrant_host,
        port=_settings.qdrant_port,
        timeout=VECTOR_DB_TIMEOUT,
    )
    indexer = SparseIndexer(settings=_settings, qdrant_client=_client)
    indexer.run()
