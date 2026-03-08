"""ClinicalTrials.gov fetcher — downloads trial records via API v2.

Fetches trials for each disease category in DISEASE_CATEGORIES and saves
them as JSON files under data/raw/clinicaltrials/{condition}.json.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import httpx

from config.constants import (
    DISEASE_CATEGORIES,
    EXTERNAL_API_TIMEOUT,
    MAX_TRIALS_PER_CONDITION,
)
from config.settings import Settings
from observability.logger import get_logger, get_correlation_id
from utils.retry import external_api_retry

logger = get_logger(__name__)

_TRIALS_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "raw" / "clinicaltrials"


class ClinicalTrialsFetcher:
    """Downloads ClinicalTrials.gov study records for medical conditions."""

    def __init__(self, settings: Settings) -> None:
        """Initialise with injected settings."""
        self._settings = settings
        self._base_url: str = settings.clinicaltrials_base_url
        _TRIALS_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def fetch_condition(self, condition: str) -> list[dict[str, Any]]:
        """Fetch trial records for one condition.

        Paginates via nextPageToken until exhausted or MAX_TRIALS_PER_CONDITION
        is reached. Saves result to disk (idempotent).

        Returns a list of parsed trial record dicts.
        """
        out_path = _TRIALS_DIR / f"{condition}.json"
        if out_path.exists():
            logger.info(
                json.dumps(
                    {
                        "event": "trials_skip_existing",
                        "condition": condition,
                        "correlation_id": get_correlation_id(),
                    }
                )
            )
            with out_path.open() as fh:
                return json.load(fh)

        t0 = time.monotonic()
        records: list[dict[str, Any]] = []

        async with httpx.AsyncClient(timeout=EXTERNAL_API_TIMEOUT) as client:
            next_page_token: str | None = None
            while len(records) < MAX_TRIALS_PER_CONDITION:
                page = await self._fetch_page(client, condition, next_page_token)
                studies = page.get("studies", [])
                for study in studies:
                    record = _parse_study(study)
                    if record:
                        records.append(record)
                    if len(records) >= MAX_TRIALS_PER_CONDITION:
                        break

                next_page_token = page.get("nextPageToken")
                if not next_page_token:
                    break

        out_path.write_text(json.dumps(records, indent=2))
        duration_ms = int((time.monotonic() - t0) * 1000)

        logger.info(
            json.dumps(
                {
                    "event": "trials_condition_done",
                    "condition": condition,
                    "fetched_count": len(records),
                    "duration_ms": duration_ms,
                    "correlation_id": get_correlation_id(),
                }
            )
        )
        return records

    async def fetch_all(self) -> dict[str, list[dict[str, Any]]]:
        """Fetch all disease conditions concurrently.

        Returns mapping of condition → records.
        """
        results: dict[str, list[dict[str, Any]]] = {}

        async def _fetch_one(condition: str) -> None:
            records = await self.fetch_condition(condition)
            results[condition] = records

        await asyncio.gather(*[_fetch_one(c) for c in DISEASE_CATEGORIES])
        return results

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @external_api_retry
    async def _fetch_page(
        self,
        client: httpx.AsyncClient,
        condition: str,
        page_token: str | None,
    ) -> dict[str, Any]:
        """Fetch one page of results from the ClinicalTrials v2 API."""
        params: dict[str, Any] = {
            "query.cond": condition,
            "pageSize": 100,
            "format": "json",
        }
        if page_token:
            params["pageToken"] = page_token

        response = await client.get(self._base_url, params=params)
        response.raise_for_status()
        return response.json()


# ---------------------------------------------------------------------------
# Record parsing
# ---------------------------------------------------------------------------

def _parse_study(study: dict[str, Any]) -> dict[str, Any] | None:
    """Extract normalised fields from one ClinicalTrials v2 study object."""
    try:
        protocol = study.get("protocolSection", {})

        id_mod = protocol.get("identificationModule", {})
        nct_id = id_mod.get("nctId", "")
        brief_title = id_mod.get("briefTitle", "")
        official_title = id_mod.get("officialTitle", "")

        status_mod = protocol.get("statusModule", {})
        status = status_mod.get("overallStatus", "")
        start_date = status_mod.get("startDateStruct", {}).get("date", "")
        completion_date = status_mod.get("completionDateStruct", {}).get("date", "")

        design_mod = protocol.get("designModule", {})
        phases: list[str] = design_mod.get("phases", [])
        phase = ", ".join(phases) if phases else ""
        enrollment = design_mod.get("enrollmentInfo", {}).get("count", 0)

        cond_mod = protocol.get("conditionsModule", {})
        conditions: list[str] = cond_mod.get("conditions", [])

        arms_mod = protocol.get("armsInterventionsModule", {})
        interventions: list[dict[str, str]] = [
            {"name": iv.get("name", ""), "type": iv.get("type", "")}
            for iv in arms_mod.get("interventions", [])
        ]

        elig_mod = protocol.get("eligibilityModule", {})
        eligibility_criteria = elig_mod.get("eligibilityCriteria", "")

        outcomes_mod = protocol.get("outcomesModule", {})
        primary_outcomes: list[str] = [
            o.get("measure", "")
            for o in outcomes_mod.get("primaryOutcomes", [])
        ]

        locations_mod = protocol.get("contactsLocationsModule", {})
        locations: list[str] = list(
            {
                loc.get("country", "")
                for loc in locations_mod.get("locations", [])
                if loc.get("country")
            }
        )

        return {
            "nct_id": nct_id,
            "brief_title": brief_title,
            "official_title": official_title,
            "status": status,
            "phase": phase,
            "conditions": conditions,
            "interventions": interventions,
            "eligibility_criteria": eligibility_criteria,
            "enrollment": enrollment,
            "start_date": start_date,
            "completion_date": completion_date,
            "locations": locations,
            "primary_outcomes": primary_outcomes,
        }
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            json.dumps(
                {
                    "event": "trials_parse_error",
                    "error": str(exc),
                    "correlation_id": get_correlation_id(),
                }
            )
        )
        return None
