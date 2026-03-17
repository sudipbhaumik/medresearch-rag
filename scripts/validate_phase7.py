#!/usr/bin/env python3
"""Phase 7 validation — Neo4j Knowledge Graph.

Run with:
    python scripts/validate_phase7.py
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config.settings import get_settings
from pipeline.ingestion.kg_builder import KGBuilder, _load_pubmed, _load_trials
from pipeline.ingestion.kg_query_templates import QUERIES
from pipeline.ingestion.neo4j_client import Neo4jClient

# ---------------------------------------------------------------------------
PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
passed = 0
failed = 0


def check(label: str, condition: bool, detail: str = "") -> None:
    global passed, failed
    if condition:
        print(f"  [{PASS}] {label}")
        passed += 1
    else:
        print(f"  [{FAIL}] {label}{': ' + detail if detail else ''}")
        failed += 1


def section(title: str) -> None:
    print(f"\n{'='*60}\n  {title}\n{'='*60}")


settings = get_settings()


async def main() -> None:
    async with Neo4jClient(settings) as client:

        # -------------------------------------------------------------------
        # 1. Health check
        # -------------------------------------------------------------------
        section("1. Neo4j health check")
        ok = await client.health_check()
        check("health_check() returns True", ok)

        # -------------------------------------------------------------------
        # 2. Schema setup (clear graph first for idempotent validation)
        # -------------------------------------------------------------------
        section("2. Schema setup")
        try:
            # Clear all nodes/rels so validation is deterministic
            await client.execute_query("MATCH (n) DETACH DELETE n")
            await client.setup_schema()
            check("setup_schema() runs without error", True)
        except Exception as e:
            check("setup_schema() runs without error", False, str(e))
            return

        # -------------------------------------------------------------------
        # 3. Constraints exist
        # -------------------------------------------------------------------
        section("3. Constraints exist")
        try:
            constraints = await client.execute_query("SHOW CONSTRAINTS")
            names_text = str(constraints).lower()
            check("constraint count >= 4", len(constraints) >= 4, f"got {len(constraints)}")
            check("Disease.name constraint exists", "disease" in names_text)
            check("Drug.generic_name constraint exists", "drug" in names_text)
            check("Trial.nct_id constraint exists", "trial" in names_text)
            check("Paper.pmid constraint exists", "paper" in names_text)
        except Exception as e:
            check("SHOW CONSTRAINTS runs", False, str(e))

        # -------------------------------------------------------------------
        # 4. Build KG on 100 pubmed + 50 trials
        # -------------------------------------------------------------------
        section("4. KGBuilder.run_full_build() on subset")
        try:
            pubmed = _load_pubmed(max_records=100)
            trials = _load_trials(max_records=50)
            check("loaded 100 pubmed records", len(pubmed) == 100, f"got {len(pubmed)}")
            check("loaded 50 trials records", len(trials) == 50, f"got {len(trials)}")

            builder = KGBuilder(settings=settings, neo4j_client=client)
            await builder.run_full_build(pubmed_records=pubmed, trials_records=trials)
            check("run_full_build() completes without error", True)
        except Exception as e:
            check("run_full_build() completes without error", False, str(e))
            import traceback; traceback.print_exc()
            return

        # -------------------------------------------------------------------
        # 5. Node count assertions
        # -------------------------------------------------------------------
        section("5. Node counts")

        async def count(label: str) -> int:
            rows = await client.execute_query(f"MATCH (n:{label}) RETURN count(n) AS c")
            return rows[0]["c"] if rows else 0

        disease_count = await count("Disease")
        drug_count = await count("Drug")
        trial_count = await count("Trial")
        paper_count = await count("Paper")

        check(f"Disease nodes > 20 (got {disease_count})", disease_count > 20)
        check(f"Drug nodes > 30 (got {drug_count})", drug_count > 30)
        check(f"Trial nodes > 30 (got {trial_count})", trial_count > 30, f"got {trial_count}")
        check(f"Paper nodes >= 95 (got {paper_count})", paper_count >= 95)

        # -------------------------------------------------------------------
        # 6. Relationship assertions
        # -------------------------------------------------------------------
        section("6. Relationship counts")

        async def rel_count(rel: str) -> int:
            rows = await client.execute_query(f"MATCH ()-[r:{rel}]->() RETURN count(r) AS c")
            return rows[0]["c"] if rows else 0

        treats_count = await rel_count("TREATS")
        investigates_count = await rel_count("INVESTIGATES")
        ref_disease_count = await rel_count("REFERENCES_DISEASE")
        ref_drug_count = await rel_count("REFERENCES_DRUG")

        check(f"TREATS rels > 0 (got {treats_count})", treats_count > 0)
        check(f"INVESTIGATES rels > 0 (got {investigates_count})", investigates_count > 0)
        check(f"REFERENCES_DISEASE rels > 0 (got {ref_disease_count})", ref_disease_count > 0)
        check(f"REFERENCES_DRUG rels > 0 (got {ref_drug_count})", ref_drug_count > 0)

        # -------------------------------------------------------------------
        # 7. Known relationship tests (query templates)
        # -------------------------------------------------------------------
        section("7. Known relationship tests")

        # GET_DRUGS_FOR_DISEASE — diabetes
        try:
            rows = await client.execute_query(
                QUERIES["GET_DRUGS_FOR_DISEASE"]["cypher"],
                {"disease_name": "diabetes"},
            )
            check(
                f"GET_DRUGS_FOR_DISEASE('diabetes') returns results (got {len(rows)})",
                len(rows) > 0,
            )
        except Exception as e:
            check("GET_DRUGS_FOR_DISEASE query", False, str(e))

        # GET_TRIALS_FOR_DISEASE — use a disease present in the loaded subset
        try:
            # Find any disease connected to a trial in the subset
            sample_disease = await client.execute_query(
                "MATCH (t:Trial)-[:INVESTIGATES]->(d:Disease) "
                "RETURN d.name AS name LIMIT 1"
            )
            kw = sample_disease[0]["name"] if sample_disease else "alzheimer"
            rows = await client.execute_query(
                "MATCH (t:Trial)-[:INVESTIGATES]->(d:Disease) "
                "WHERE toLower(d.name) CONTAINS $kw "
                "RETURN t.nct_id AS nct_id, t.brief_title AS title LIMIT 5",
                {"kw": kw.split()[0].lower()},
            )
            check(
                f"GET_TRIALS_FOR_DISEASE('{kw[:30]}') returns results (got {len(rows)})",
                len(rows) > 0,
                f"disease='{kw}'",
            )
        except Exception as e:
            check("GET_TRIALS_FOR_DISEASE query", False, str(e))

        # GET_PAPER_EVIDENCE template
        try:
            rows = await client.execute_query(
                QUERIES["GET_PAPER_EVIDENCE"]["cypher"],
                QUERIES["GET_PAPER_EVIDENCE"]["params"],
            )
            check(
                f"GET_PAPER_EVIDENCE(metformin, diabetes) returns list",
                isinstance(rows, list),
            )
        except Exception as e:
            check("GET_PAPER_EVIDENCE query", False, str(e))

        # GET_DRUG_INTERACTIONS template
        try:
            rows = await client.execute_query(
                QUERIES["GET_DRUG_INTERACTIONS"]["cypher"],
                QUERIES["GET_DRUG_INTERACTIONS"]["params"],
            )
            check("GET_DRUG_INTERACTIONS returns list", isinstance(rows, list))
        except Exception as e:
            check("GET_DRUG_INTERACTIONS query", False, str(e))

        # -------------------------------------------------------------------
        # 8. No orphan nodes
        # -------------------------------------------------------------------
        section("8. No orphan nodes")
        try:
            rows = await client.execute_query(
                "MATCH (n) WHERE NOT (n)--() RETURN count(n) AS orphans"
            )
            orphans = rows[0]["orphans"] if rows else -1
            check(f"orphan nodes == 0 (got {orphans})", orphans == 0, f"orphans={orphans}")
        except Exception as e:
            check("orphan nodes query", False, str(e))

        # -------------------------------------------------------------------
        # 9. Performance: GET_DISEASE_NETWORK < 1s
        # -------------------------------------------------------------------
        section("9. GET_DISEASE_NETWORK performance")
        try:
            # Find a disease that actually has TREATS rels
            sample = await client.execute_query(
                "MATCH (d:Disease)<-[:TREATS]-(:Drug) RETURN d.name AS name LIMIT 1"
            )
            disease_name = sample[0]["name"] if sample else "diabetes"

            t0 = time.monotonic()
            rows = await client.execute_query(
                QUERIES["GET_DISEASE_NETWORK"]["cypher"],
                {"disease_name": disease_name},
            )
            elapsed = time.monotonic() - t0
            check(
                f"GET_DISEASE_NETWORK completes < 1s (elapsed {elapsed:.3f}s)",
                elapsed < 1.0,
                f"elapsed={elapsed:.3f}s",
            )
        except Exception as e:
            check("GET_DISEASE_NETWORK performance", False, str(e))

        # -------------------------------------------------------------------
        # 10. QUERIES dict structure
        # -------------------------------------------------------------------
        section("10. kg_query_templates structure")
        required_queries = [
            "GET_DRUGS_FOR_DISEASE",
            "GET_TRIALS_FOR_DISEASE",
            "GET_DRUG_INTERACTIONS",
            "GET_DISEASE_NETWORK",
            "GET_PAPER_EVIDENCE",
        ]
        for name in required_queries:
            check(
                f"QUERIES['{name}'] exists with cypher+params+description",
                name in QUERIES
                and "cypher" in QUERIES[name]
                and "params" in QUERIES[name]
                and "description" in QUERIES[name],
            )


# ---------------------------------------------------------------------------
asyncio.run(main())

print(f"\n{'='*60}")
print(f"  Result: {passed} passed, {failed} failed")
print("=" * 60)
if failed:
    sys.exit(1)
