"""KGBuilder — constructs the Neo4j knowledge graph from processed records.

Workflow:
  1. build_from_pubmed()  — Paper + Disease + Drug nodes, REFERENCES_* rels
  2. build_from_trials()  — Trial + Disease + Drug nodes, INVESTIGATES / TESTS rels
  3. build_drug_disease_relationships()  — Drug-[:TREATS]->Disease with confidence
  4. run_full_build()     — orchestrates all of the above
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from config.constants import (
    DISEASE_NODE,
    DRUG_NODE,
    PAPER_NODE,
    REFERENCES_DISEASE,
    REFERENCES_DRUG,
    INVESTIGATES,
    TESTS,
    TREATS,
    TRIAL_NODE,
)
from config.settings import Settings
from observability.logger import get_correlation_id, get_logger
from pipeline.ingestion.neo4j_client import Neo4jClient

logger = get_logger(__name__)

_BATCH = 100
_PROCESSED_PUBMED = Path("data/processed/pubmed")
_PROCESSED_TRIALS = Path("data/processed/clinicaltrials")


def _safe_str(val: Any, max_len: int = 500) -> str:
    return str(val)[:max_len] if val is not None else ""


class KGBuilder:
    """Builds and enriches the Neo4j medical knowledge graph."""

    def __init__(self, settings: Settings, neo4j_client: Neo4jClient) -> None:
        self._settings = settings
        self._client = neo4j_client

    # ------------------------------------------------------------------
    # PubMed
    # ------------------------------------------------------------------

    async def build_from_pubmed(self, records: list[dict]) -> None:
        """Upsert Paper/Disease/Drug nodes and reference relationships from PubMed records."""
        total = len(records)
        logger.info(
            f'{{"event":"kg_pubmed_start","total":{total},'
            f'"correlation_id":"{get_correlation_id()}"}}'
        )

        for batch_start in range(0, total, _BATCH):
            batch = records[batch_start: batch_start + _BATCH]

            # --- Paper nodes (only those with ≥1 entity to avoid orphan nodes) ---
            paper_rows = [
                {
                    "pmid": str(r["pmid"]),
                    "title": _safe_str(r.get("title")),
                    "pub_year": r.get("pub_year"),
                    "journal": _safe_str(r.get("journal"), 200),
                }
                for r in batch
                if r.get("pmid")
                and (
                    r.get("entities", {}).get("DISEASE")
                    or r.get("entities", {}).get("CHEMICAL")
                )
            ]
            await self._client.batch_upsert_nodes(PAPER_NODE, paper_rows, "pmid")

            # --- Disease nodes + REFERENCES_DISEASE rels ---
            for rec in batch:
                pmid = str(rec.get("pmid", ""))
                if not pmid:
                    continue
                diseases: list[str] = rec.get("entities", {}).get("DISEASE", [])
                for disease in diseases:
                    name = disease.strip().lower()
                    if not name:
                        continue
                    await self._client.upsert_node(DISEASE_NODE, "name", {"name": name})
                    await self._client.upsert_relationship(
                        PAPER_NODE, "pmid", pmid,
                        REFERENCES_DISEASE,
                        DISEASE_NODE, "name", name,
                    )

                # --- Drug nodes + REFERENCES_DRUG rels ---
                chemicals: list[str] = rec.get("entities", {}).get("CHEMICAL", [])
                for chem in chemicals:
                    generic_name = chem.strip().lower()
                    if not generic_name:
                        continue
                    await self._client.upsert_node(
                        DRUG_NODE, "generic_name", {"generic_name": generic_name}
                    )
                    await self._client.upsert_relationship(
                        PAPER_NODE, "pmid", pmid,
                        REFERENCES_DRUG,
                        DRUG_NODE, "generic_name", generic_name,
                    )

            logger.info(
                f'{{"event":"kg_pubmed_batch","batch_start":{batch_start},'
                f'"batch_size":{len(batch)},"correlation_id":"{get_correlation_id()}"}}'
            )

        logger.info(
            f'{{"event":"kg_pubmed_done","total":{total},'
            f'"correlation_id":"{get_correlation_id()}"}}'
        )

    # ------------------------------------------------------------------
    # Trials
    # ------------------------------------------------------------------

    async def build_from_trials(self, records: list[dict]) -> None:
        """Upsert Trial/Disease/Drug nodes and INVESTIGATES/TESTS relationships."""
        total = len(records)
        logger.info(
            f'{{"event":"kg_trials_start","total":{total},'
            f'"correlation_id":"{get_correlation_id()}"}}'
        )

        for batch_start in range(0, total, _BATCH):
            batch = records[batch_start: batch_start + _BATCH]

            # --- Trial nodes ---
            trial_rows = [
                {
                    "nct_id": str(r["nct_id"]),
                    "brief_title": _safe_str(r.get("brief_title")),
                    "status": _safe_str(r.get("status")),
                    "phase_numeric": r.get("phase_numeric"),
                }
                for r in batch
                if r.get("nct_id")
            ]
            await self._client.batch_upsert_nodes(TRIAL_NODE, trial_rows, "nct_id")

            for rec in batch:
                nct_id = str(rec.get("nct_id", ""))
                if not nct_id:
                    continue

                # --- Disease nodes + INVESTIGATES rels ---
                for condition in rec.get("conditions", []):
                    name = condition.strip().lower()
                    if not name:
                        continue
                    await self._client.upsert_node(DISEASE_NODE, "name", {"name": name})
                    await self._client.upsert_relationship(
                        TRIAL_NODE, "nct_id", nct_id,
                        INVESTIGATES,
                        DISEASE_NODE, "name", name,
                    )

                # --- Drug nodes + TESTS rels ---
                for intervention in rec.get("interventions", []):
                    if not isinstance(intervention, dict):
                        continue
                    if "DRUG" not in (intervention.get("type") or "").upper():
                        continue
                    drug_name = (intervention.get("name") or "").strip().lower()
                    if not drug_name:
                        continue
                    await self._client.upsert_node(
                        DRUG_NODE, "generic_name", {"generic_name": drug_name}
                    )
                    await self._client.upsert_relationship(
                        TRIAL_NODE, "nct_id", nct_id,
                        TESTS,
                        DRUG_NODE, "generic_name", drug_name,
                    )

            logger.info(
                f'{{"event":"kg_trials_batch","batch_start":{batch_start},'
                f'"batch_size":{len(batch)},"correlation_id":"{get_correlation_id()}"}}'
            )

        logger.info(
            f'{{"event":"kg_trials_done","total":{total},'
            f'"correlation_id":"{get_correlation_id()}"}}'
        )

    # ------------------------------------------------------------------
    # Drug-Disease relationships
    # ------------------------------------------------------------------

    async def build_drug_disease_relationships(self) -> None:
        """MERGE Drug-[:TREATS {confidence}]->Disease using paper co-mention counts."""
        cypher = (
            "MATCH (p:Paper)-[:REFERENCES_DRUG]->(dr:Drug) "
            "MATCH (p)-[:REFERENCES_DISEASE]->(d:Disease) "
            "WITH dr, d, count(p) AS confidence "
            "MERGE (dr)-[r:TREATS]->(d) "
            "SET r.confidence = confidence"
        )
        await self._client.execute_query(cypher)
        logger.info(
            f'{{"event":"kg_drug_disease_rels_built",'
            f'"correlation_id":"{get_correlation_id()}"}}'
        )

    # ------------------------------------------------------------------
    # Full build
    # ------------------------------------------------------------------

    async def run_full_build(
        self,
        pubmed_records: list[dict] | None = None,
        trials_records: list[dict] | None = None,
    ) -> None:
        """End-to-end KG build: schema → pubmed → trials → drug-disease rels.

        If *pubmed_records* / *trials_records* are None, loads from disk.
        """
        await self._client.setup_schema()

        if pubmed_records is None:
            pubmed_records = _load_pubmed()
        if trials_records is None:
            trials_records = _load_trials()

        await self.build_from_pubmed(pubmed_records)
        await self.build_from_trials(trials_records)
        await self.build_drug_disease_relationships()

        logger.info(
            f'{{"event":"kg_full_build_done",'
            f'"pubmed_records":{len(pubmed_records)},'
            f'"trials_records":{len(trials_records)},'
            f'"correlation_id":"{get_correlation_id()}"}}'
        )


# ---------------------------------------------------------------------------
# Disk loaders
# ---------------------------------------------------------------------------

def _load_pubmed(max_records: int | None = None) -> list[dict]:
    import json
    records: list[dict] = []
    for f in sorted(_PROCESSED_PUBMED.glob("*.json")):
        records.extend(json.loads(f.read_text()))
        if max_records and len(records) >= max_records:
            break
    return records[:max_records] if max_records else records


def _load_trials(max_records: int | None = None) -> list[dict]:
    import json
    records: list[dict] = []
    for f in sorted(_PROCESSED_TRIALS.glob("*.json")):
        records.extend(json.loads(f.read_text()))
        if max_records and len(records) >= max_records:
            break
    return records[:max_records] if max_records else records
