"""Ingestion runner — orchestrates PubMed and ClinicalTrials fetchers.

Runs both fetchers concurrently for all DISEASE_CATEGORIES and writes a
summary report to data/raw/ingestion_report.json.

Usage:
    python -m pipeline.ingestion.ingestion_runner
    # or
    python pipeline/ingestion/ingestion_runner.py
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config.settings import get_settings
from observability.logger import get_logger, get_correlation_id, generate_correlation_id, set_correlation_id
from pipeline.ingestion.clinicaltrials_fetcher import ClinicalTrialsFetcher
from pipeline.ingestion.pubmed_fetcher import PubMedFetcher

logger = get_logger(__name__)

_RAW_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "raw"


async def main() -> None:
    """Run both fetchers concurrently and write the ingestion report."""
    set_correlation_id(generate_correlation_id())

    logger.info(
        json.dumps(
            {
                "event": "ingestion_start",
                "correlation_id": get_correlation_id(),
            }
        )
    )

    settings = get_settings()
    pubmed_fetcher = PubMedFetcher(settings)
    trials_fetcher = ClinicalTrialsFetcher(settings)

    t0 = time.monotonic()
    failed_categories: list[dict[str, str]] = []

    pubmed_results: dict[str, list[dict[str, Any]]] = {}
    trials_results: dict[str, list[dict[str, Any]]] = {}

    async def _run_pubmed() -> None:
        nonlocal pubmed_results
        try:
            pubmed_results = await pubmed_fetcher.fetch_all()
        except Exception as exc:
            logger.exception(
                json.dumps(
                    {
                        "event": "pubmed_fetch_all_error",
                        "error": str(exc),
                        "correlation_id": get_correlation_id(),
                    }
                )
            )

    async def _run_trials() -> None:
        nonlocal trials_results
        try:
            trials_results = await trials_fetcher.fetch_all()
        except Exception as exc:
            logger.exception(
                json.dumps(
                    {
                        "event": "trials_fetch_all_error",
                        "error": str(exc),
                        "correlation_id": get_correlation_id(),
                    }
                )
            )

    await asyncio.gather(_run_pubmed(), _run_trials())

    duration_ms = int((time.monotonic() - t0) * 1000)

    report: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "pubmed": {cat: len(recs) for cat, recs in pubmed_results.items()},
        "trials": {cond: len(recs) for cond, recs in trials_results.items()},
        "total_pubmed": sum(len(r) for r in pubmed_results.values()),
        "total_trials": sum(len(r) for r in trials_results.values()),
        "failed_categories": failed_categories,
        "duration_ms": duration_ms,
    }

    report_path = _RAW_DIR / "ingestion_report.json"
    report_path.write_text(json.dumps(report, indent=2))

    logger.info(
        json.dumps(
            {
                "event": "ingestion_complete",
                "total_pubmed": report["total_pubmed"],
                "total_trials": report["total_trials"],
                "duration_ms": duration_ms,
                "failed_categories": failed_categories,
                "correlation_id": get_correlation_id(),
            }
        )
    )


if __name__ == "__main__":
    asyncio.run(main())
