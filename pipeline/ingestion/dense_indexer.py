"""Dense indexer — embeds chunks and upserts dense vectors to Qdrant.

Input:  data/processed/{pubmed|clinicaltrials}/{category}.json
Output: Qdrant collections with named 'dense' vectors populated (UUID point IDs).
        data/processed/embedding_checkpoint.json

Resumable via checkpoint: picks up from last indexed chunk_id.

Usage:
    python -m pipeline.ingestion.dense_indexer
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
from tqdm import tqdm

from config.constants import (
    DISEASE_CATEGORIES,
    PUBMED_COLLECTION,
    TRIALS_COLLECTION,
    UPSERT_BATCH_SIZE,
    VECTOR_DB_TIMEOUT,
)
from config.settings import Settings
from observability.logger import get_correlation_id, get_logger
from pipeline.ingestion.chunkers import ChunkModel, RecursiveChunker
from pipeline.ingestion.dense_encoder import OllamaEmbedder

logger = get_logger(__name__)

_ROOT = Path(__file__).resolve().parent.parent.parent
_PROC_PUBMED = _ROOT / "data" / "processed" / "pubmed"
_PROC_TRIALS = _ROOT / "data" / "processed" / "clinicaltrials"
_CHECKPOINT_PATH = _ROOT / "data" / "processed" / "embedding_checkpoint.json"


class DenseIndexer:
    """Embeds text chunks and upserts dense vectors to Qdrant."""

    def __init__(
        self,
        settings: Settings,
        qdrant_client: QdrantClient,
        embedder: OllamaEmbedder,
    ) -> None:
        self._settings = settings
        self._client = qdrant_client
        self._embedder = embedder

    # ------------------------------------------------------------------
    # Checkpoint
    # ------------------------------------------------------------------

    def _load_checkpoint(self) -> Optional[str]:
        """Return last_chunk_id from checkpoint, or None if no checkpoint."""
        if not _CHECKPOINT_PATH.exists():
            return None
        try:
            data = json.loads(_CHECKPOINT_PATH.read_text())
            return data.get("last_chunk_id")
        except Exception:
            return None

    def _save_checkpoint(self, chunk_id: str, count: int) -> None:
        """Persist checkpoint with last indexed chunk_id and count."""
        _CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
        _CHECKPOINT_PATH.write_text(json.dumps({
            "last_chunk_id": chunk_id,
            "indexed_count": count,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }, indent=2))

    # ------------------------------------------------------------------
    # Chunk loading
    # ------------------------------------------------------------------

    def _get_all_chunks(
        self,
        max_records: Optional[int] = None,
    ) -> list[ChunkModel]:
        """Load all processed records, apply RecursiveChunker, return all chunks.

        Args:
            max_records: if set, limit total records loaded (for testing).
        """
        chunker = RecursiveChunker()
        all_chunks: list[ChunkModel] = []

        # --- PubMed ---
        seen_pmids: set[str] = set()
        pub_records: list[dict[str, Any]] = []
        for cat in DISEASE_CATEGORIES:
            path = _PROC_PUBMED / f"{cat}.json"
            if not path.exists():
                continue
            try:
                for rec in json.loads(path.read_text()):
                    pmid = str(rec.get("pmid", ""))
                    if pmid and pmid not in seen_pmids:
                        seen_pmids.add(pmid)
                        pub_records.append(rec)
            except Exception:
                pass

        if max_records is not None:
            pub_records = pub_records[:max_records]

        for rec in pub_records:
            text = rec.get("abstract") or rec.get("title") or ""
            if not text:
                continue
            meta = {
                "pmid": rec.get("pmid"),
                "title": rec.get("title", ""),
                "disease_category": (
                    rec.get("metadata", {}).get("disease_category")
                    or rec.get("disease_category")
                ),
                "publication_year": (
                    rec.get("metadata", {}).get("publication_year")
                    or rec.get("pub_year")
                ),
                "has_drug_mention": rec.get("metadata", {}).get("has_drug_mention", False),
                "source": "pubmed",
            }
            source_id = str(rec.get("pmid", ""))
            all_chunks.extend(chunker.chunk(text, meta, source_id))

        # --- ClinicalTrials ---
        seen_ncts: set[str] = set()
        tri_records: list[dict[str, Any]] = []
        for cat in DISEASE_CATEGORIES:
            path = _PROC_TRIALS / f"{cat}.json"
            if not path.exists():
                continue
            try:
                for rec in json.loads(path.read_text()):
                    nct_id = str(rec.get("nct_id", ""))
                    if nct_id and nct_id not in seen_ncts:
                        seen_ncts.add(nct_id)
                        tri_records.append(rec)
            except Exception:
                pass

        if max_records is not None:
            tri_records = tri_records[:max_records]

        for rec in tri_records:
            text = rec.get("eligibility_criteria") or rec.get("brief_title") or ""
            if not text:
                continue
            conditions = rec.get("conditions") or []
            interventions = rec.get("interventions") or []
            intervention_names = [
                (i.get("name") or str(i)) if isinstance(i, dict) else str(i)
                for i in interventions
            ]
            # Build richer text for trials
            full_text = (
                f"{rec.get('brief_title', '')}. "
                f"Conditions: {', '.join(conditions)}. "
                f"Interventions: {', '.join(intervention_names)}. "
                f"Eligibility: {text[:300]}"
            )
            meta = {
                "nct_id": rec.get("nct_id"),
                "brief_title": rec.get("brief_title", ""),
                "is_recruiting": rec.get("is_recruiting", False),
                "phase_numeric": rec.get("phase_numeric"),
                "intervention_types": rec.get("intervention_types", []),
                "source": "clinicaltrials",
            }
            source_id = str(rec.get("nct_id", ""))
            all_chunks.extend(chunker.chunk(full_text, meta, source_id))

        return all_chunks

    # ------------------------------------------------------------------
    # Main run
    # ------------------------------------------------------------------

    async def run(self, max_records: Optional[int] = None) -> None:
        """Embed all chunks and upsert dense vectors to Qdrant.

        Args:
            max_records: if set, limit records per source (for fast testing).
        """
        t_start = time.monotonic()

        # Step 1: Load all chunks
        logger.info(json.dumps({
            "event": "dense_indexer_start",
            "correlation_id": get_correlation_id(),
        }))
        all_chunks = self._get_all_chunks(max_records=max_records)
        all_chunks.sort(key=lambda c: c.chunk_id)  # sort for deterministic checkpoint
        logger.info(json.dumps({
            "event": "chunks_loaded",
            "total_chunks": len(all_chunks),
            "correlation_id": get_correlation_id(),
        }))

        # Step 2: Filter by checkpoint
        last_chunk_id = self._load_checkpoint()
        if last_chunk_id:
            remaining = [c for c in all_chunks if c.chunk_id > last_chunk_id]
            logger.info(json.dumps({
                "event": "checkpoint_resume",
                "last_chunk_id": last_chunk_id,
                "remaining": len(remaining),
                "correlation_id": get_correlation_id(),
            }))
        else:
            remaining = all_chunks

        if not remaining:
            logger.info(json.dumps({"event": "dense_indexer_already_complete"}))
            return

        # Step 3: Embed and upsert in batches
        total_indexed = 0
        total_failed = 0

        pbar = tqdm(total=len(remaining), desc="Dense indexing", unit="chunks")

        for batch_start in range(0, len(remaining), UPSERT_BATCH_SIZE):
            batch: list[ChunkModel] = remaining[batch_start: batch_start + UPSERT_BATCH_SIZE]

            # Determine collection per chunk (pubmed vs trials by source field)
            pub_chunks = [c for c in batch if c.metadata.get("source") == "pubmed"]
            tri_chunks = [c for c in batch if c.metadata.get("source") != "pubmed"]

            for collection_name, sub_batch in [
                (PUBMED_COLLECTION, pub_chunks),
                (TRIALS_COLLECTION, tri_chunks),
            ]:
                if not sub_batch:
                    continue
                texts = [c.text for c in sub_batch]
                try:
                    embeddings = await self._embedder.embed_batch(texts)
                    points: list[PointStruct] = []
                    for chunk, embedding in zip(sub_batch, embeddings):
                        payload: dict[str, Any] = {
                            **chunk.metadata,
                            "text": chunk.text,
                            "source_id": chunk.source_id,
                            "strategy": chunk.strategy,
                            "chunk_index": chunk.chunk_index,
                        }
                        points.append(PointStruct(
                            id=chunk.chunk_id,
                            vector={"dense": embedding},
                            payload=payload,
                        ))
                    self._client.upsert(collection_name=collection_name, points=points)
                    total_indexed += len(points)
                except Exception as exc:
                    total_failed += len(sub_batch)
                    logger.warning(json.dumps({
                        "event": "dense_upsert_failed",
                        "collection": collection_name,
                        "batch_start": batch_start,
                        "error": str(exc),
                        "correlation_id": get_correlation_id(),
                    }))

            # Save checkpoint after each batch
            if batch:
                self._save_checkpoint(batch[-1].chunk_id, total_indexed)

            pbar.update(len(batch))

        pbar.close()

        # Step 4: Final report
        duration_ms = int((time.monotonic() - t_start) * 1000)
        avg_latency = duration_ms / total_indexed if total_indexed else 0
        logger.info(json.dumps({
            "event": "dense_indexer_complete",
            "total_indexed": total_indexed,
            "total_failed": total_failed,
            "duration_ms": duration_ms,
            "avg_latency_ms": round(avg_latency, 1),
            "correlation_id": get_correlation_id(),
        }))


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
    _embedder = OllamaEmbedder(settings=_settings)
    indexer = DenseIndexer(settings=_settings, qdrant_client=_client, embedder=_embedder)
    asyncio.run(indexer.run())
