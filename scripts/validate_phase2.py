"""Phase 2 validation script.

Prints GREEN ✓ / RED ✗ per check and exits with code 1 if any check fails.
Run from the project root:
    python scripts/validate_phase2.py
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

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


from config.constants import DISEASE_CATEGORIES  # noqa: E402

PROC_PUBMED = ROOT / "data" / "processed" / "pubmed"
PROC_TRIALS = ROOT / "data" / "processed" / "clinicaltrials"
REPORT_PATH = ROOT / "data" / "processed" / "processing_report.json"

_HTML_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")

PUBMED_META_FIELDS = {
    "disease_category": str,
    "publication_year": int,
    "entity_count": int,
    "has_drug_mention": bool,
    "has_trial_mention": bool,
    "word_count": int,
}
TRIALS_META_FIELDS = {
    "is_recruiting": bool,
    "has_results": bool,
    "country_count": int,
    "intervention_types": list,
}

# ---------------------------------------------------------------------------
# 1. Processed files exist for all 20 categories
# ---------------------------------------------------------------------------
for cat in DISEASE_CATEGORIES:
    pub_ok = (PROC_PUBMED / f"{cat}.json").exists()
    tri_ok = (PROC_TRIALS / f"{cat}.json").exists()
    if pub_ok:
        ok(f"processed pubmed/{cat}.json exists")
    else:
        fail(f"processed pubmed/{cat}.json exists")
    if tri_ok:
        ok(f"processed trials/{cat}.json exists")
    else:
        fail(f"processed trials/{cat}.json exists")

# ---------------------------------------------------------------------------
# Helper: load a sample of N records from a JSON file
# ---------------------------------------------------------------------------
import random  # noqa: E402


def _sample(path: Path, n: int = 10) -> list[dict]:
    try:
        records = json.loads(path.read_text())
        return random.sample(records, min(n, len(records)))
    except Exception:
        return []


# ---------------------------------------------------------------------------
# 2. No HTML tags in sample abstracts / titles
# ---------------------------------------------------------------------------
for cat in DISEASE_CATEGORIES:
    pub_path = PROC_PUBMED / f"{cat}.json"
    if not pub_path.exists():
        continue
    sample = _sample(pub_path)
    html_found = False
    for rec in sample:
        for field in ("title", "abstract"):
            text = rec.get(field, "")
            if _HTML_RE.search(text):
                fail(f"pubmed/{cat}: no HTML in {field}", f"found tag in: {text[:80]}")
                html_found = True
    if not html_found:
        ok(f"pubmed/{cat}: no HTML tags in sample")

# ---------------------------------------------------------------------------
# 3. No URLs in sample abstracts
# ---------------------------------------------------------------------------
for cat in DISEASE_CATEGORIES:
    pub_path = PROC_PUBMED / f"{cat}.json"
    if not pub_path.exists():
        continue
    sample = _sample(pub_path)
    url_found = False
    for rec in sample:
        text = rec.get("abstract", "")
        if _URL_RE.search(text):
            fail(f"pubmed/{cat}: no URLs in abstract", f"found URL in: {text[:80]}")
            url_found = True
    if not url_found:
        ok(f"pubmed/{cat}: no URLs in sample abstracts")

# ---------------------------------------------------------------------------
# 4. PII redaction test
# ---------------------------------------------------------------------------
try:
    from pipeline.ingestion.pii_remover import remove_pii
    from pipeline.ingestion.cleaner import clean_record

    test_record = {
        "pmid": "TEST001",
        "title": "Study on patient #12345",
        "abstract": "Contact researcher at john.doe@hospital.org for details. SSN: 123-45-6789",
        "authors": [],
        "journal": "",
        "pub_year": 2024,
        "mesh_terms": [],
        "keywords": [],
    }
    cleaned = clean_record(test_record, "pubmed")
    redacted_abstract = remove_pii(cleaned["abstract"])
    redacted_title = remove_pii(cleaned["title"])

    if "[REDACTED]" in redacted_abstract:
        ok("PII test: email/SSN replaced with [REDACTED] in abstract")
    else:
        fail("PII test: email/SSN replaced with [REDACTED]", f"got: {redacted_abstract}")

    if "[REDACTED]" in redacted_title:
        ok("PII test: patient ID replaced with [REDACTED] in title")
    else:
        fail("PII test: patient ID replaced with [REDACTED]", f"got: {redacted_title}")

except Exception as exc:
    fail("PII test: import/run failed", str(exc))

# ---------------------------------------------------------------------------
# 5. Entities field populated on pubmed records (len > 0 on sample)
# ---------------------------------------------------------------------------
for cat in DISEASE_CATEGORIES:
    pub_path = PROC_PUBMED / f"{cat}.json"
    if not pub_path.exists():
        continue
    sample = _sample(pub_path, 5)
    has_entities = any(
        sum(len(v) for v in rec.get("entities", {}).values()) > 0
        for rec in sample
    )
    if has_entities:
        ok(f"pubmed/{cat}: entities field populated in sample")
    else:
        fail(f"pubmed/{cat}: entities field populated in sample", "all sampled records have empty entities")

# ---------------------------------------------------------------------------
# 6. Metadata fields — pubmed
# ---------------------------------------------------------------------------
for cat in DISEASE_CATEGORIES:
    pub_path = PROC_PUBMED / f"{cat}.json"
    if not pub_path.exists():
        continue
    sample = _sample(pub_path, 5)
    all_ok = True
    for rec in sample:
        meta = rec.get("metadata", {})
        for field, ftype in PUBMED_META_FIELDS.items():
            if field not in meta:
                fail(f"pubmed/{cat}: metadata.{field} missing", f"pmid={rec.get('pmid')}")
                all_ok = False
            elif not isinstance(meta[field], ftype):
                fail(
                    f"pubmed/{cat}: metadata.{field} wrong type",
                    f"expected {ftype.__name__}, got {type(meta[field]).__name__}",
                )
                all_ok = False
    if all_ok:
        ok(f"pubmed/{cat}: all metadata fields present with correct types")

# ---------------------------------------------------------------------------
# 7. Metadata fields — trials
# ---------------------------------------------------------------------------
for cat in DISEASE_CATEGORIES:
    tri_path = PROC_TRIALS / f"{cat}.json"
    if not tri_path.exists():
        continue
    sample = _sample(tri_path, 5)
    all_ok = True
    for rec in sample:
        meta = rec.get("metadata", {})
        for field, ftype in TRIALS_META_FIELDS.items():
            if field not in meta:
                fail(f"trials/{cat}: metadata.{field} missing", f"nct_id={rec.get('nct_id')}")
                all_ok = False
            elif not isinstance(meta[field], ftype):
                fail(
                    f"trials/{cat}: metadata.{field} wrong type",
                    f"expected {ftype.__name__}, got {type(meta[field]).__name__}",
                )
                all_ok = False
        # phase_numeric must be int or None — never a string
        phase_num = meta.get("phase_numeric", "MISSING")
        if phase_num == "MISSING":
            fail(f"trials/{cat}: metadata.phase_numeric missing")
            all_ok = False
        elif phase_num is not None and not isinstance(phase_num, int):
            fail(
                f"trials/{cat}: metadata.phase_numeric is not int or None",
                f"got {type(phase_num).__name__}: {phase_num!r}",
            )
            all_ok = False
    if all_ok:
        ok(f"trials/{cat}: all metadata fields present with correct types (phase_numeric int|None)")

# ---------------------------------------------------------------------------
# 8. processing_report.json: records_failed == 0
# ---------------------------------------------------------------------------
if REPORT_PATH.exists():
    ok("processing_report.json exists")
    try:
        report = json.loads(REPORT_PATH.read_text())
        failed_count = report.get("records_failed", -1)
        if failed_count == 0:
            ok(f"processing_report.json: records_failed == 0")
        else:
            fail("processing_report.json: records_failed == 0", f"got {failed_count}")
        ok(
            f"processing_report.json: records_processed={report.get('records_processed')}, "
            f"avg_entities={report.get('avg_entities_per_pubmed_record')}"
        )
    except json.JSONDecodeError as exc:
        fail("processing_report.json: valid JSON", str(exc))
else:
    fail("processing_report.json exists")

# ---------------------------------------------------------------------------
# 9. Unit tests
# ---------------------------------------------------------------------------
result = subprocess.run(
    [sys.executable, "-m", "pytest", "tests/unit/test_cleaner.py", "-v", "--tb=short"],
    capture_output=True,
    text=True,
    cwd=str(ROOT),
)
if result.returncode == 0:
    ok("unit tests: tests/unit/test_cleaner.py — all passed")
else:
    fail("unit tests: tests/unit/test_cleaner.py", "see output below")
    print(result.stdout[-2000:])
    print(result.stderr[-500:])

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
