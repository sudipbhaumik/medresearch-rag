"""Processing runner — orchestrates the full cleaning + NLP + tagging pipeline.

Input:  data/raw/{pubmed|clinicaltrials}/{category}.json
Output: data/processed/{pubmed|clinicaltrials}/{category}.json

Idempotent: skips a category if the processed file exists AND is newer than
the corresponding raw file.

Async with asyncio.Semaphore(3); NLP batch work runs in a thread executor
(spaCy releases the GIL, so threads give genuine parallelism).

Usage:
    python -m pipeline.ingestion.processing_runner
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config.constants import DISEASE_CATEGORIES
from config.settings import get_settings  # noqa: F401
from observability.logger import (
    generate_correlation_id,
    get_correlation_id,
    get_logger,
    set_correlation_id,
)
from pipeline.ingestion.cleaner import clean_record
from pipeline.ingestion.metadata_tagger import tag_clinicaltrials, tag_pubmed
from pipeline.ingestion.nlp_processor import process_records_batch
from pipeline.ingestion.pii_remover import remove_pii

logger = get_logger(__name__)

_ROOT = Path(__file__).resolve().parent.parent.parent
_RAW_PUBMED = _ROOT / "data" / "raw" / "pubmed"
_RAW_TRIALS = _ROOT / "data" / "raw" / "clinicaltrials"
_PROC_PUBMED = _ROOT / "data" / "processed" / "pubmed"
_PROC_TRIALS = _ROOT / "data" / "processed" / "clinicaltrials"
_REPORT_PATH = _ROOT / "data" / "processed" / "processing_report.json"


def _is_stale(raw_path: Path, processed_path: Path) -> bool:
    """Return True if processed file is missing or older than the raw file."""
    if not processed_path.exists():
        return True
    return os.path.getmtime(raw_path) > os.path.getmtime(processed_path)


# ---------------------------------------------------------------------------
# Synchronous batch processors (run in thread executor)
# ---------------------------------------------------------------------------

def _batch_pubmed(category: str, raw_records: list[dict[str, Any]]) -> tuple[list[dict], int]:
    """Clean → PII-remove → NLP-batch → tag every PubMed record in the category."""
    # Step 1+2: clean + PII (fast, per-record)
    pre: list[dict[str, Any]] = []
    for rec in raw_records:
        r = clean_record(rec, "pubmed")
        r["abstract"] = remove_pii(r.get("abstract", ""))
        r["title"] = remove_pii(r.get("title", ""))
        pre.append(r)

    # Step 3: batch NLP
    nlp_enriched = process_records_batch(pre, "pubmed")

    # Step 4: metadata tagging
    failed = 0
    tagged: list[dict[str, Any]] = []
    for r in nlp_enriched:
        try:
            tagged.append(tag_pubmed(r, disease_category=category))
        except Exception as exc:
            failed += 1
            logger.warning(
                json.dumps({
                    "event": "pubmed_tag_failed",
                    "category": category,
                    "pmid": r.get("pmid"),
                    "error": str(exc),
                    "correlation_id": get_correlation_id(),
                })
            )
    return tagged, failed


def _batch_trials(raw_records: list[dict[str, Any]]) -> tuple[list[dict], int]:
    """Clean → PII-remove → NLP-batch → tag every ClinicalTrials record."""
    pre: list[dict[str, Any]] = []
    for rec in raw_records:
        r = clean_record(rec, "clinicaltrials")
        r["eligibility_criteria"] = remove_pii(r.get("eligibility_criteria", ""))
        r["brief_title"] = remove_pii(r.get("brief_title", ""))
        pre.append(r)

    nlp_enriched = process_records_batch(pre, "clinicaltrials")

    failed = 0
    tagged: list[dict[str, Any]] = []
    for r in nlp_enriched:
        try:
            tagged.append(tag_clinicaltrials(r))
        except Exception as exc:
            failed += 1
            logger.warning(
                json.dumps({
                    "event": "trials_tag_failed",
                    "nct_id": r.get("nct_id"),
                    "error": str(exc),
                    "correlation_id": get_correlation_id(),
                })
            )
    return tagged, failed


# ---------------------------------------------------------------------------
# Async category processor
# ---------------------------------------------------------------------------

async def _process_category(
    category: str,
    semaphore: asyncio.Semaphore,
    stats: dict[str, Any],
) -> None:
    """Process one disease category (pubmed + trials) under the semaphore."""
    async with semaphore:
        loop = asyncio.get_event_loop()

        # --- PubMed ---
        raw_pub = _RAW_PUBMED / f"{category}.json"
        proc_pub = _PROC_PUBMED / f"{category}.json"

        if raw_pub.exists() and _is_stale(raw_pub, proc_pub):
            raw_records: list[dict] = json.loads(raw_pub.read_text())
            t0 = time.monotonic()
            tagged, failed = await loop.run_in_executor(
                None, _batch_pubmed, category, raw_records
            )
            proc_pub.write_text(json.dumps(tagged, indent=2))
            duration_ms = int((time.monotonic() - t0) * 1000)
            stats["records_processed"] += len(tagged)
            stats["records_failed"] += failed
            logger.info(json.dumps({
                "event": "pubmed_processed",
                "category": category,
                "count": len(tagged),
                "failed": failed,
                "duration_ms": duration_ms,
                "correlation_id": get_correlation_id(),
            }))
        else:
            logger.info(json.dumps({
                "event": "pubmed_skipped",
                "category": category,
                "correlation_id": get_correlation_id(),
            }))

        # --- ClinicalTrials ---
        raw_tri = _RAW_TRIALS / f"{category}.json"
        proc_tri = _PROC_TRIALS / f"{category}.json"

        if raw_tri.exists() and _is_stale(raw_tri, proc_tri):
            raw_records = json.loads(raw_tri.read_text())
            t0 = time.monotonic()
            tagged, failed = await loop.run_in_executor(
                None, _batch_trials, raw_records
            )
            proc_tri.write_text(json.dumps(tagged, indent=2))
            duration_ms = int((time.monotonic() - t0) * 1000)
            stats["records_processed"] += len(tagged)
            stats["records_failed"] += failed
            logger.info(json.dumps({
                "event": "trials_processed",
                "category": category,
                "count": len(tagged),
                "failed": failed,
                "duration_ms": duration_ms,
                "correlation_id": get_correlation_id(),
            }))
        else:
            logger.info(json.dumps({
                "event": "trials_skipped",
                "category": category,
                "correlation_id": get_correlation_id(),
            }))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

async def main() -> None:
    """Run the full processing pipeline for all disease categories."""
    set_correlation_id(generate_correlation_id())

    _PROC_PUBMED.mkdir(parents=True, exist_ok=True)
    _PROC_TRIALS.mkdir(parents=True, exist_ok=True)

    logger.info(json.dumps({
        "event": "processing_start",
        "categories": len(DISEASE_CATEGORIES),
        "correlation_id": get_correlation_id(),
    }))

    t_global = time.monotonic()
    semaphore = asyncio.Semaphore(3)
    stats: dict[str, Any] = {"records_processed": 0, "records_failed": 0}

    await asyncio.gather(
        *[_process_category(cat, semaphore, stats) for cat in DISEASE_CATEGORIES]
    )

    # Sample average entity count
    entity_sample: list[int] = []
    for cat in DISEASE_CATEGORIES:
        p = _PROC_PUBMED / f"{cat}.json"
        if p.exists():
            try:
                recs = json.loads(p.read_text())
                for r in recs[:5]:
                    ents = r.get("entities", {})
                    entity_sample.append(sum(len(v) for v in ents.values()))
            except Exception:
                pass

    avg_entities = sum(entity_sample) / len(entity_sample) if entity_sample else 0.0
    duration_ms = int((time.monotonic() - t_global) * 1000)

    report: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "records_processed": stats["records_processed"],
        "records_failed": stats["records_failed"],
        "pii_removed_count": 0,
        "avg_entities_per_pubmed_record": round(avg_entities, 2),
        "duration_ms": duration_ms,
    }
    _REPORT_PATH.write_text(json.dumps(report, indent=2))

    logger.info(json.dumps({
        "event": "processing_complete",
        **report,
        "correlation_id": get_correlation_id(),
    }))


if __name__ == "__main__":
    asyncio.run(main())
