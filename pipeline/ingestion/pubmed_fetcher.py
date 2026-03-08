"""PubMed fetcher — downloads abstracts via NCBI E-utilities.

Fetches articles for each disease category in DISEASE_CATEGORIES and saves
them as JSON files under data/raw/pubmed/{category}.json.
"""

from __future__ import annotations

import asyncio
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import httpx

from config.constants import (
    DISEASE_CATEGORIES,
    EXTERNAL_API_TIMEOUT,
    FETCH_BATCH_SIZE,
    MAX_ABSTRACTS_PER_CATEGORY,
    MIN_CHUNK_WORDS,
)
from config.settings import Settings
from observability.logger import get_logger, get_correlation_id
from utils.retry import external_api_retry

logger = get_logger(__name__)

_PUBMED_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "raw" / "pubmed"


class PubMedFetcher:
    """Downloads PubMed abstracts for medical research categories."""

    def __init__(self, settings: Settings) -> None:
        """Initialise with injected settings."""
        self._settings = settings
        self._base_url: str = settings.pubmed_base_url
        _PUBMED_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def fetch_category(self, category: str) -> list[dict[str, Any]]:
        """Fetch all abstracts for one disease category.

        Steps:
          1. esearch to obtain PMIDs.
          2. Split PMIDs into FETCH_BATCH_SIZE batches.
          3. efetch each batch → parse XML.
          4. Filter records with empty abstract or fewer than MIN_CHUNK_WORDS words.

        Returns a list of record dicts.
        """
        async with httpx.AsyncClient(timeout=EXTERNAL_API_TIMEOUT) as client:
            pmids = await self._esearch(client, category)
            if not pmids:
                logger.info(
                    json.dumps(
                        {
                            "event": "pubmed_no_pmids",
                            "category": category,
                            "correlation_id": get_correlation_id(),
                        }
                    )
                )
                return []

            batches = [
                pmids[i : i + FETCH_BATCH_SIZE]
                for i in range(0, len(pmids), FETCH_BATCH_SIZE)
            ]

            records: list[dict[str, Any]] = []
            for batch in batches:
                batch_records = await self._efetch_batch(client, batch)
                records.extend(batch_records)
                await asyncio.sleep(0.34)  # NCBI rate limit

        # Filter out records with empty/short abstracts
        filtered = [
            r
            for r in records
            if r.get("abstract") and len(r["abstract"].split()) >= MIN_CHUNK_WORDS
        ]
        return filtered

    async def fetch_all(self) -> dict[str, list[dict[str, Any]]]:
        """Fetch all disease categories, saving each to disk (idempotent).

        Uses asyncio.Semaphore(3) to cap concurrency at 3 categories at a time.
        Logs fetched_count, skipped_count, and duration_ms per category.

        Returns mapping of category → records.
        """
        semaphore = asyncio.Semaphore(3)
        results: dict[str, list[dict[str, Any]]] = {}

        async def _fetch_one(category: str) -> None:
            out_path = _PUBMED_DIR / f"{category}.json"
            if out_path.exists():
                logger.info(
                    json.dumps(
                        {
                            "event": "pubmed_skip_existing",
                            "category": category,
                            "skipped_count": 1,
                            "correlation_id": get_correlation_id(),
                        }
                    )
                )
                with out_path.open() as fh:
                    results[category] = json.load(fh)
                return

            async with semaphore:
                t0 = time.monotonic()
                records = await self.fetch_category(category)
                duration_ms = int((time.monotonic() - t0) * 1000)

                out_path.write_text(json.dumps(records, indent=2))
                results[category] = records

                logger.info(
                    json.dumps(
                        {
                            "event": "pubmed_category_done",
                            "category": category,
                            "fetched_count": len(records),
                            "skipped_count": 0,
                            "duration_ms": duration_ms,
                            "correlation_id": get_correlation_id(),
                        }
                    )
                )

        await asyncio.gather(*[_fetch_one(cat) for cat in DISEASE_CATEGORIES])
        return results

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @external_api_retry
    async def _esearch(self, client: httpx.AsyncClient, category: str) -> list[str]:
        """Call esearch to retrieve PMIDs for a category.

        Tries ``{category}[MeSH]`` first.  If the MeSH field tag returns zero
        results (e.g. "parkinson" is not an exact MeSH descriptor but
        "Parkinson Disease" is), falls back to ``{category}[Title/Abstract]``
        so we always get results.
        """
        url = f"{self._base_url}esearch.fcgi"
        base_params: dict[str, Any] = {
            "db": "pubmed",
            "retmax": MAX_ABSTRACTS_PER_CATEGORY,
            "retmode": "json",
        }

        # Primary: MeSH search
        response = await client.get(url, params={**base_params, "term": f"{category}[MeSH]"})
        response.raise_for_status()
        idlist: list[str] = response.json().get("esearchresult", {}).get("idlist", [])
        if idlist:
            return idlist

        # Fallback: Title/Abstract search (handles terms not exact in MeSH)
        logger.info(
            json.dumps(
                {
                    "event": "pubmed_mesh_fallback",
                    "category": category,
                    "reason": "MeSH returned 0 results, falling back to Title/Abstract",
                    "correlation_id": get_correlation_id(),
                }
            )
        )
        response2 = await client.get(
            url, params={**base_params, "term": f"{category}[Title/Abstract]"}
        )
        response2.raise_for_status()
        return response2.json().get("esearchresult", {}).get("idlist", [])

    @external_api_retry
    async def _efetch_batch(
        self, client: httpx.AsyncClient, pmids: list[str]
    ) -> list[dict[str, Any]]:
        """Fetch and parse one batch of PMIDs via efetch."""
        url = f"{self._base_url}efetch.fcgi"
        params = {
            "db": "pubmed",
            "id": ",".join(pmids),
            "retmode": "xml",
            "rettype": "abstract",
        }
        response = await client.get(url, params=params)
        response.raise_for_status()
        return _parse_pubmed_xml(response.text)


# ---------------------------------------------------------------------------
# XML parsing
# ---------------------------------------------------------------------------

def _parse_pubmed_xml(xml_text: str) -> list[dict[str, Any]]:
    """Parse PubMed efetch XML into a list of record dicts."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        logger.warning(
            json.dumps(
                {
                    "event": "pubmed_xml_parse_error",
                    "error": str(exc),
                    "correlation_id": get_correlation_id(),
                }
            )
        )
        return []

    records: list[dict[str, Any]] = []
    for article_el in root.findall(".//PubmedArticle"):
        record = _parse_article(article_el)
        if record:
            records.append(record)
    return records


def _parse_article(article_el: ET.Element) -> dict[str, Any] | None:
    """Extract fields from a single <PubmedArticle> element."""
    citation = article_el.find("MedlineCitation")
    if citation is None:
        return None

    pmid_el = citation.find("PMID")
    pmid = pmid_el.text.strip() if pmid_el is not None and pmid_el.text else ""

    article = citation.find("Article")
    if article is None:
        return None

    # Title
    title_el = article.find("ArticleTitle")
    title = _element_text(title_el)

    # Abstract — may have multiple AbstractText children (structured)
    abstract_parts: list[str] = []
    for at in article.findall(".//AbstractText"):
        text = _element_text(at)
        if text:
            abstract_parts.append(text)
    abstract = " ".join(abstract_parts)

    # Authors
    authors: list[str] = []
    for author in article.findall(".//AuthorList/Author"):
        last = _child_text(author, "LastName")
        fore = _child_text(author, "ForeName")
        if last:
            authors.append(f"{fore} {last}".strip() if fore else last)

    # Journal
    journal = _child_text(article.find("Journal"), "Title") if article.find("Journal") is not None else ""

    # Publication year
    pub_year = _extract_pub_year(article)

    # MeSH terms
    mesh_terms: list[str] = [
        el.text.strip()
        for el in citation.findall(".//MeshHeadingList/MeshHeading/DescriptorName")
        if el.text
    ]

    # Keywords
    keywords: list[str] = [
        el.text.strip()
        for el in citation.findall(".//KeywordList/Keyword")
        if el.text
    ]

    return {
        "pmid": pmid,
        "title": title,
        "abstract": abstract,
        "authors": authors,
        "journal": journal,
        "pub_year": pub_year,
        "mesh_terms": mesh_terms,
        "keywords": keywords,
    }


def _extract_pub_year(article: ET.Element) -> int:
    """Extract publication year from Article element, defaulting to 0."""
    year_el = article.find(".//JournalIssue/PubDate/Year")
    if year_el is not None and year_el.text:
        try:
            return int(year_el.text.strip())
        except ValueError:
            pass
    # Fallback: MedlineDate like "2023 Jan-Feb"
    medline_el = article.find(".//JournalIssue/PubDate/MedlineDate")
    if medline_el is not None and medline_el.text:
        try:
            return int(medline_el.text.strip()[:4])
        except ValueError:
            pass
    return 0


def _element_text(el: ET.Element | None) -> str:
    """Return all text content of an element (including tail-joined children)."""
    if el is None:
        return ""
    return "".join(el.itertext()).strip()


def _child_text(parent: ET.Element | None, tag: str) -> str:
    """Return text of a named child element."""
    if parent is None:
        return ""
    child = parent.find(tag)
    return child.text.strip() if child is not None and child.text else ""
