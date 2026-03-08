"""Phase 1 validation script.

Prints GREEN ✓ / RED ✗ per check and exits with code 1 if any check fails.
Run from the project root:
    python scripts/validate_phase1.py
"""

from __future__ import annotations

import asyncio
import json
import random
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
GREEN = "\033[92m"
RED = "\033[91m"
RESET = "\033[0m"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

passed: list[str] = []
failed: list[str] = []


def ok(label: str) -> None:
    print(f"{GREEN}✓{RESET} {label}")
    passed.append(label)


def fail(label: str, reason: str = "") -> None:
    suffix = f" — {reason}" if reason else ""
    print(f"{RED}✗{RESET} {label}{suffix}")
    failed.append(label)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
from config.constants import DISEASE_CATEGORIES  # noqa: E402

PUBMED_DIR = ROOT / "data" / "raw" / "pubmed"
TRIALS_DIR = ROOT / "data" / "raw" / "clinicaltrials"
REPORT_PATH = ROOT / "data" / "raw" / "ingestion_report.json"

PUBMED_REQUIRED_FIELDS = {"pmid", "title", "abstract", "authors", "journal", "pub_year", "mesh_terms", "keywords"}
TRIALS_REQUIRED_FIELDS = {"nct_id", "brief_title", "status", "conditions", "interventions",
                           "eligibility_criteria", "enrollment", "start_date", "completion_date",
                           "locations", "primary_outcomes"}

# ---------------------------------------------------------------------------
# 1. File counts
# ---------------------------------------------------------------------------
pubmed_files = sorted(PUBMED_DIR.glob("*.json"))
trials_files = sorted(TRIALS_DIR.glob("*.json"))

expected_names = {cat.replace(" ", "_") for cat in DISEASE_CATEGORIES} | set(DISEASE_CATEGORIES)

if len(pubmed_files) == len(DISEASE_CATEGORIES):
    ok(f"pubmed: exactly {len(DISEASE_CATEGORIES)} files present")
else:
    fail(
        f"pubmed: exactly {len(DISEASE_CATEGORIES)} files present",
        f"found {len(pubmed_files)}",
    )

if len(trials_files) == len(DISEASE_CATEGORIES):
    ok(f"trials: exactly {len(DISEASE_CATEGORIES)} files present")
else:
    fail(
        f"trials: exactly {len(DISEASE_CATEGORIES)} files present",
        f"found {len(trials_files)}",
    )

# ---------------------------------------------------------------------------
# 2. Each pubmed file: valid JSON, len > 100
# ---------------------------------------------------------------------------
pubmed_data: dict[str, list] = {}
for fp in pubmed_files:
    try:
        records = json.loads(fp.read_text())
        pubmed_data[fp.stem] = records
        if len(records) > 100:
            ok(f"pubmed/{fp.name}: valid JSON, {len(records)} records (>100)")
        else:
            fail(
                f"pubmed/{fp.name}: >100 records",
                f"only {len(records)} records",
            )
    except json.JSONDecodeError as exc:
        fail(f"pubmed/{fp.name}: valid JSON", str(exc))
        pubmed_data[fp.stem] = []

# ---------------------------------------------------------------------------
# 3. Each trials file: valid JSON, len > 10
# ---------------------------------------------------------------------------
trials_data: dict[str, list] = {}
for fp in trials_files:
    try:
        records = json.loads(fp.read_text())
        trials_data[fp.stem] = records
        if len(records) > 10:
            ok(f"trials/{fp.name}: valid JSON, {len(records)} records (>10)")
        else:
            fail(
                f"trials/{fp.name}: >10 records",
                f"only {len(records)} records",
            )
    except json.JSONDecodeError as exc:
        fail(f"trials/{fp.name}: valid JSON", str(exc))
        trials_data[fp.stem] = []

# ---------------------------------------------------------------------------
# 4. Spot-check 5 random records per pubmed file
# ---------------------------------------------------------------------------
for stem, records in pubmed_data.items():
    if not records:
        fail(f"pubmed/{stem}: spot-check", "no records to sample")
        continue
    sample = random.sample(records, min(5, len(records)))
    all_ok = True
    for rec in sample:
        missing = PUBMED_REQUIRED_FIELDS - set(rec.keys())
        if missing:
            fail(f"pubmed/{stem}: spot-check fields", f"missing {missing} in pmid={rec.get('pmid')}")
            all_ok = False
        if not rec.get("abstract", "").strip():
            fail(f"pubmed/{stem}: spot-check abstract non-empty", f"pmid={rec.get('pmid')}")
            all_ok = False
    if all_ok:
        ok(f"pubmed/{stem}: spot-check 5 records — all fields present, abstracts non-empty")

# ---------------------------------------------------------------------------
# 5. Spot-check 5 random records per trials file
# ---------------------------------------------------------------------------
for stem, records in trials_data.items():
    if not records:
        fail(f"trials/{stem}: spot-check", "no records to sample")
        continue
    sample = random.sample(records, min(5, len(records)))
    all_ok = True
    for rec in sample:
        missing = TRIALS_REQUIRED_FIELDS - set(rec.keys())
        if missing:
            fail(f"trials/{stem}: spot-check fields", f"missing {missing} in nct_id={rec.get('nct_id')}")
            all_ok = False
    if all_ok:
        ok(f"trials/{stem}: spot-check 5 records — all required fields present")

# ---------------------------------------------------------------------------
# 6. ingestion_report.json exists and failed_categories is empty
# ---------------------------------------------------------------------------
if REPORT_PATH.exists():
    ok("ingestion_report.json exists")
    try:
        report = json.loads(REPORT_PATH.read_text())
        fc = report.get("failed_categories", ["placeholder"])
        if fc == []:
            ok("ingestion_report.json: failed_categories is empty list")
        else:
            fail("ingestion_report.json: failed_categories is empty list", f"got {fc}")
    except json.JSONDecodeError as exc:
        fail("ingestion_report.json: valid JSON", str(exc))
else:
    fail("ingestion_report.json exists", "file not found")

# ---------------------------------------------------------------------------
# 7. Idempotency test
# ---------------------------------------------------------------------------
import os  # noqa: E402

def _mtimes(directory: Path) -> dict[str, float]:
    return {fp.name: os.path.getmtime(fp) for fp in directory.glob("*.json")}


pubmed_before = _mtimes(PUBMED_DIR)
trials_before = _mtimes(TRIALS_DIR)

# Re-run fetchers — all files exist so they should be skipped
from config.settings import get_settings  # noqa: E402
from pipeline.ingestion.pubmed_fetcher import PubMedFetcher  # noqa: E402
from pipeline.ingestion.clinicaltrials_fetcher import ClinicalTrialsFetcher  # noqa: E402


async def _idempotency_run() -> None:
    settings = get_settings()
    await asyncio.gather(
        PubMedFetcher(settings).fetch_all(),
        ClinicalTrialsFetcher(settings).fetch_all(),
    )


asyncio.run(_idempotency_run())

pubmed_after = _mtimes(PUBMED_DIR)
trials_after = _mtimes(TRIALS_DIR)

pubmed_changed = {k: v for k, v in pubmed_after.items() if pubmed_before.get(k) != v}
trials_changed = {k: v for k, v in trials_after.items() if trials_before.get(k) != v}

if not pubmed_changed:
    ok("pubmed idempotency: no files modified on second run")
else:
    fail("pubmed idempotency: no files modified on second run", f"changed: {list(pubmed_changed)}")

if not trials_changed:
    ok("trials idempotency: no files modified on second run")
else:
    fail("trials idempotency: no files modified on second run", f"changed: {list(trials_changed)}")

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
print()
print(f"{'='*60}")
print(f"Results: {GREEN}{len(passed)} passed{RESET}, {RED}{len(failed)} failed{RESET}")
print(f"{'='*60}")

if failed:
    print(f"\n{RED}Failed checks:{RESET}")
    for f_item in failed:
        print(f"  {RED}✗{RESET} {f_item}")
    sys.exit(1)
else:
    print(f"\n{GREEN}All checks passed!{RESET}")
