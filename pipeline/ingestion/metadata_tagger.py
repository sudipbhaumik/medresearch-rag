"""Metadata tagging — adds a ``metadata`` sub-dict to each processed record.

All functions are pure: they return a new dict and do not mutate the input.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Optional


# ---------------------------------------------------------------------------
# PubMed tagger
# ---------------------------------------------------------------------------

def tag_pubmed(record: dict[str, Any], disease_category: str) -> dict[str, Any]:
    """Enrich a PubMed record with a ``metadata`` sub-dict.

    Fields added:
      - disease_category (str): the category file the record came from
      - publication_year (int): parsed from record['pub_year']
      - entity_count (int): total number of extracted entities across all types
      - has_drug_mention (bool): True if "CHEMICAL" key has ≥1 entity
      - has_trial_mention (bool): True if "trial" or "study" appears in the text
      - word_count (int): word count of the abstract
    """
    entities: dict[str, list[str]] = record.get("entities", {})
    abstract: str = record.get("abstract", "")
    text_lower = abstract.lower()

    entity_count = sum(len(v) for v in entities.values())
    has_drug_mention = bool(entities.get("CHEMICAL"))
    has_trial_mention = "trial" in text_lower or "study" in text_lower
    word_count = len(abstract.split()) if abstract else 0

    result = dict(record)
    result["metadata"] = {
        "disease_category": disease_category,
        "publication_year": int(record.get("pub_year", 0) or 0),
        "entity_count": entity_count,
        "has_drug_mention": has_drug_mention,
        "has_trial_mention": has_trial_mention,
        "word_count": word_count,
    }
    return result


# ---------------------------------------------------------------------------
# ClinicalTrials tagger
# ---------------------------------------------------------------------------

_PHASE_RE = re.compile(r"[Pp]hase\s*(\d+)")
_DATE_FORMATS = ("%Y-%m-%d", "%B %d, %Y", "%Y-%m", "%Y")


def _parse_phase_numeric(phase_str: str) -> Optional[int]:
    """Return the first numeric phase value or None if not parseable.

    Examples:
        "PHASE1" → 1
        "PHASE2, PHASE3" → 2
        "" → None
    """
    if not phase_str:
        return None
    # Handle "PHASE1" / "Phase 1" / "Phase 2/3" style strings
    match = re.search(r"[Pp][Hh][Aa][Ss][Ee]\s*(\d)", phase_str)
    if match:
        return int(match.group(1))
    # Try plain digit
    digit = re.search(r"\b(\d)\b", phase_str)
    if digit:
        return int(digit.group(1))
    return None


def _parse_date(date_str: str) -> Optional[datetime]:
    """Try several date formats, returning None if none succeed."""
    if not date_str:
        return None
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(date_str[:len(fmt) + 2], fmt)
        except ValueError:
            continue
    # Last-ditch: try just the first 10 characters as YYYY-MM-DD
    try:
        return datetime.strptime(date_str[:10], "%Y-%m-%d")
    except ValueError:
        return None


def tag_clinicaltrials(record: dict[str, Any]) -> dict[str, Any]:
    """Enrich a ClinicalTrials record with a ``metadata`` sub-dict.

    Fields added:
      - phase_numeric (Optional[int]): first numeric phase value or None
      - is_recruiting (bool): True if status == "RECRUITING"
      - has_results (bool): True if a non-null 'results' field is present
      - duration_days (Optional[int]): days between start_date and completion_date
      - country_count (int): number of unique countries in locations
      - intervention_types (list[str]): unique type values from interventions
    """
    phase_str: str = record.get("phase", "") or ""
    phase_numeric = _parse_phase_numeric(phase_str)

    status: str = record.get("status", "") or ""
    is_recruiting = status.upper() == "RECRUITING"

    has_results = bool(record.get("results"))

    start_dt = _parse_date(record.get("start_date", ""))
    end_dt = _parse_date(record.get("completion_date", ""))
    duration_days: Optional[int] = None
    if start_dt and end_dt and end_dt > start_dt:
        duration_days = (end_dt - start_dt).days

    locations: list[str] = record.get("locations", []) or []
    country_count = len(set(locations))

    interventions: list[dict[str, str]] = record.get("interventions", []) or []
    intervention_types: list[str] = list(
        {iv.get("type", "") for iv in interventions if iv.get("type")}
    )

    result = dict(record)
    result["metadata"] = {
        "phase_numeric": phase_numeric,
        "is_recruiting": is_recruiting,
        "has_results": has_results,
        "duration_days": duration_days,
        "country_count": country_count,
        "intervention_types": intervention_types,
    }
    return result
