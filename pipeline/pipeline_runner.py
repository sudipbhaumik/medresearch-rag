"""Full ingestion-to-indexing pipeline runner for medresearch-rag.

Orchestrates all three stages end-to-end:
  Stage 1 — Ingest:   PubMed + ClinicalTrials fetchers (concurrent)
  Stage 2 — Process:  NLP cleaning, entity extraction, metadata tagging
  Stage 3 — Index:    Dense (Qdrant), Sparse BM25 (Qdrant), KG (Neo4j) (concurrent)

Usage:
  poetry run python pipeline/pipeline_runner.py               # incremental (skip existing)
  poetry run python pipeline/pipeline_runner.py --full        # full rebuild
  poetry run python pipeline/pipeline_runner.py --stages index  # one stage only
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config.constants import DISEASE_CATEGORIES
from config.settings import Settings, get_settings
from observability.logger import (
    generate_correlation_id,
    get_correlation_id,
    get_logger,
    set_correlation_id,
)

logger = get_logger(__name__)

_RAW_PUBMED = ROOT / "data" / "raw" / "pubmed"
_RAW_TRIALS = ROOT / "data" / "raw" / "clinicaltrials"
_PROC_PUBMED = ROOT / "data" / "processed" / "pubmed"
_PROC_TRIALS = ROOT / "data" / "processed" / "clinicaltrials"
_CHECKPOINT = ROOT / "data" / "processed" / "embedding_checkpoint.json"

VALID_STAGES = {"ingest", "process", "index"}


# ---------------------------------------------------------------------------
# Stage helpers
# ---------------------------------------------------------------------------

def _log_stage(event: str, stage: str, **kwargs: Any) -> None:
    import json
    logger.info(json.dumps({
        "event": event,
        "stage": stage,
        "correlation_id": get_correlation_id(),
        **kwargs,
    }))


def _raw_data_exists() -> bool:
    """Return True if all disease-category files are present in raw dirs."""
    for cat in DISEASE_CATEGORIES:
        if not (_RAW_PUBMED / f"{cat}.json").exists():
            return False
        if not (_RAW_TRIALS / f"{cat}.json").exists():
            return False
    return True


# ---------------------------------------------------------------------------
# Stage 1 — Ingest
# ---------------------------------------------------------------------------

async def _run_ingest(settings: Settings, incremental: bool) -> bool:
    """Fetch PubMed and ClinicalTrials data concurrently.

    Returns True on success, False on error.
    """
    stage = "ingest"

    if incremental and _raw_data_exists():
        _log_stage("stage_skipped", stage, reason="raw data already exists (incremental=True)")
        return True

    _log_stage("stage_start", stage)
    t0 = time.monotonic()

    try:
        from pipeline.ingestion.pubmed_fetcher import PubMedFetcher
        from pipeline.ingestion.clinicaltrials_fetcher import ClinicalTrialsFetcher

        _RAW_PUBMED.mkdir(parents=True, exist_ok=True)
        _RAW_TRIALS.mkdir(parents=True, exist_ok=True)

        pubmed_fetcher = PubMedFetcher(settings)
        trials_fetcher = ClinicalTrialsFetcher(settings)

        # Both fetchers run concurrently
        await asyncio.gather(
            pubmed_fetcher.fetch_all(),
            trials_fetcher.fetch_all(),
        )

        duration_ms = int((time.monotonic() - t0) * 1000)
        _log_stage("stage_complete", stage, duration_ms=duration_ms, status="ok")
        return True

    except Exception as exc:
        duration_ms = int((time.monotonic() - t0) * 1000)
        _log_stage("stage_error", stage, duration_ms=duration_ms, error=str(exc))
        logger.exception(f"Stage '{stage}' failed: {exc}")
        return False


# ---------------------------------------------------------------------------
# Stage 2 — Process
# ---------------------------------------------------------------------------

async def _run_process(incremental: bool) -> bool:
    """Clean, NLP-process, and tag all raw records.

    Returns True on success, False on error.
    """
    stage = "process"

    if incremental:
        # Skip if every processed file is newer than its raw counterpart
        all_fresh = all(
            (_PROC_PUBMED / f"{cat}.json").exists()
            and (_PROC_PUBMED / f"{cat}.json").stat().st_mtime
            >= (_RAW_PUBMED / f"{cat}.json").stat().st_mtime
            for cat in DISEASE_CATEGORIES
            if (_RAW_PUBMED / f"{cat}.json").exists()
        )
        if all_fresh and any(_PROC_PUBMED.glob("*.json")):
            _log_stage("stage_skipped", stage, reason="processed files up-to-date (incremental=True)")
            return True

    _log_stage("stage_start", stage)
    t0 = time.monotonic()

    try:
        from pipeline.ingestion import processing_runner
        await processing_runner.main()

        duration_ms = int((time.monotonic() - t0) * 1000)
        _log_stage("stage_complete", stage, duration_ms=duration_ms, status="ok")
        return True

    except Exception as exc:
        duration_ms = int((time.monotonic() - t0) * 1000)
        _log_stage("stage_error", stage, duration_ms=duration_ms, error=str(exc))
        logger.exception(f"Stage '{stage}' failed: {exc}")
        return False


# ---------------------------------------------------------------------------
# Stage 3 — Index (dense + sparse + KG, all concurrent)
# ---------------------------------------------------------------------------

async def _run_index(settings: Settings, incremental: bool) -> bool:
    """Index all processed records into Qdrant (dense + sparse) and Neo4j (KG).

    All three indexers run concurrently. Returns True if all succeed.
    """
    stage = "index"
    _log_stage("stage_start", stage)
    t0 = time.monotonic()

    try:
        from qdrant_client import QdrantClient
        from pipeline.ingestion.dense_encoder import OllamaEmbedder
        from pipeline.ingestion.dense_indexer import DenseIndexer
        from pipeline.ingestion.sparse_indexer import SparseIndexer
        from pipeline.ingestion.neo4j_client import Neo4jClient
        from pipeline.ingestion.kg_builder import KGBuilder

        qdrant = QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)
        embedder = OllamaEmbedder(settings=settings)

        # Clear dense checkpoint on full rebuild
        if not incremental and _CHECKPOINT.exists():
            _CHECKPOINT.unlink()
            _log_stage("checkpoint_cleared", stage, path=str(_CHECKPOINT))

        sub_results: dict[str, bool] = {}

        async def _index_dense() -> None:
            try:
                indexer = DenseIndexer(
                    settings=settings, qdrant_client=qdrant, embedder=embedder
                )
                await indexer.run()
                sub_results["dense"] = True
            except Exception as exc:
                logger.exception(f"Dense indexing failed: {exc}")
                sub_results["dense"] = False

        async def _index_sparse() -> None:
            try:
                indexer = SparseIndexer(settings=settings, qdrant_client=qdrant)
                # SparseIndexer.run() is synchronous — run in thread pool
                await asyncio.to_thread(indexer.run)
                sub_results["sparse"] = True
            except Exception as exc:
                logger.exception(f"Sparse indexing failed: {exc}")
                sub_results["sparse"] = False

        async def _index_kg() -> None:
            try:
                async with Neo4jClient(settings) as neo4j_client:
                    builder = KGBuilder(settings=settings, neo4j_client=neo4j_client)
                    await builder.run_full_build()
                sub_results["kg"] = True
            except Exception as exc:
                logger.exception(f"KG build failed: {exc}")
                sub_results["kg"] = False

        # All three run concurrently
        await asyncio.gather(_index_dense(), _index_sparse(), _index_kg())

        all_ok = all(sub_results.values())
        duration_ms = int((time.monotonic() - t0) * 1000)
        _log_stage(
            "stage_complete" if all_ok else "stage_partial",
            stage,
            duration_ms=duration_ms,
            sub_results=sub_results,
        )
        return all_ok

    except Exception as exc:
        duration_ms = int((time.monotonic() - t0) * 1000)
        _log_stage("stage_error", stage, duration_ms=duration_ms, error=str(exc))
        logger.exception(f"Stage '{stage}' failed: {exc}")
        return False


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

async def run_full_pipeline(
    settings: Settings,
    incremental: bool = True,
    stages: set[str] | None = None,
) -> dict[str, bool]:
    """Run the full ingestion-to-indexing pipeline.

    Args:
        settings:    Application settings (injected, not global).
        incremental: If True, skip stages whose output already exists.
                     If False, re-fetch and re-process everything.
        stages:      Optional subset of stages to run.
                     Defaults to all: {"ingest", "process", "index"}.

    Returns:
        Dict mapping stage name → success (True/False).
    """
    set_correlation_id(generate_correlation_id())

    if stages is None:
        stages = {"ingest", "process", "index"}

    unknown = stages - VALID_STAGES
    if unknown:
        raise ValueError(f"Unknown stages: {unknown}. Valid: {VALID_STAGES}")

    import json
    logger.info(json.dumps({
        "event": "pipeline_start",
        "stages": sorted(stages),
        "incremental": incremental,
        "correlation_id": get_correlation_id(),
    }))

    t_total = time.monotonic()
    results: dict[str, bool] = {}

    # Stage 1: Ingest
    if "ingest" in stages:
        results["ingest"] = await _run_ingest(settings, incremental)
        if not results["ingest"] and "process" in stages:
            _log_stage("stage_skipped", "process", reason="ingest failed upstream")
            results["process"] = False
            stages = stages - {"process"}

    # Stage 2: Process (sequential after ingest)
    if "process" in stages:
        results["process"] = await _run_process(incremental)

    # Stage 3: Index (concurrent sub-tasks)
    if "index" in stages:
        results["index"] = await _run_index(settings, incremental)

    total_ms = int((time.monotonic() - t_total) * 1000)
    succeeded = [s for s, ok in results.items() if ok]
    failed = [s for s, ok in results.items() if not ok]

    logger.info(json.dumps({
        "event": "pipeline_complete",
        "total_duration_ms": total_ms,
        "succeeded": succeeded,
        "failed": failed,
        "correlation_id": get_correlation_id(),
    }))

    if failed:
        logger.warning(json.dumps({
            "event": "pipeline_summary",
            "status": "partial" if succeeded else "failed",
            "failed_stages": failed,
            "correlation_id": get_correlation_id(),
        }))
    else:
        logger.info(json.dumps({
            "event": "pipeline_summary",
            "status": "ok",
            "correlation_id": get_correlation_id(),
        }))

    return results


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="pipeline_runner",
        description=(
            "medresearch-rag ingestion + indexing pipeline.\n\n"
            "Examples:\n"
            "  python pipeline/pipeline_runner.py               # incremental run\n"
            "  python pipeline/pipeline_runner.py --full        # full rebuild\n"
            "  python pipeline/pipeline_runner.py --stages index  # index only\n"
            "  python pipeline/pipeline_runner.py --stages ingest,process"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--full",
        action="store_true",
        default=False,
        help=(
            "Full rebuild: re-fetch raw data and re-process everything. "
            "Without this flag the runner skips stages whose output already exists."
        ),
    )
    parser.add_argument(
        "--stages",
        type=str,
        default=None,
        metavar="STAGE[,STAGE...]",
        help=(
            "Comma-separated list of stages to run. "
            f"Valid values: {', '.join(sorted(VALID_STAGES))}. "
            "Default: run all stages."
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    selected_stages: set[str] | None = None
    if args.stages:
        selected_stages = {s.strip().lower() for s in args.stages.split(",")}
        invalid = selected_stages - VALID_STAGES
        if invalid:
            print(f"Error: unknown stages {invalid}. Valid: {sorted(VALID_STAGES)}", file=sys.stderr)
            sys.exit(1)

    _settings = get_settings()
    results = asyncio.run(
        run_full_pipeline(
            settings=_settings,
            incremental=not args.full,
            stages=selected_stages,
        )
    )

    if any(not ok for ok in results.values()):
        sys.exit(1)
