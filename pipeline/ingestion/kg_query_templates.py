"""Pre-defined Cypher query templates for knowledge graph retrieval.

All queries are parameterised with $param — never f-strings.
Usage:
    from pipeline.ingestion.kg_query_templates import QUERIES
    tmpl = QUERIES["GET_DRUGS_FOR_DISEASE"]
    records = await client.execute_query(tmpl["cypher"], {"disease_name": "diabetes"})
"""

from __future__ import annotations

QUERIES: dict[str, dict] = {
    "GET_DRUGS_FOR_DISEASE": {
        "description": "List drugs that treat a given disease, ordered by supporting paper count.",
        "cypher": (
            "MATCH (dr:Drug)-[rel:TREATS]->(d:Disease {name: $disease_name}) "
            "RETURN dr.generic_name AS drug, rel.confidence AS confidence "
            "ORDER BY rel.confidence DESC"
        ),
        "params": {"disease_name": "diabetes"},
    },
    "GET_TRIALS_FOR_DISEASE": {
        "description": "List recruiting clinical trials for a given disease.",
        "cypher": (
            "MATCH (t:Trial)-[:INVESTIGATES]->(d:Disease {name: $disease_name}) "
            "WHERE t.status = 'RECRUITING' "
            "RETURN t.nct_id AS nct_id, t.brief_title AS title, t.phase_numeric AS phase"
        ),
        "params": {"disease_name": "cancer"},
    },
    "GET_DRUG_INTERACTIONS": {
        "description": "Find drugs co-mentioned with a given drug in papers (proxy for interactions).",
        "cypher": (
            "MATCH (p:Paper)-[:REFERENCES_DRUG]->(dr:Drug) "
            "WHERE dr.generic_name = $drug_name "
            "WITH p "
            "MATCH (p)-[:REFERENCES_DRUG]->(other:Drug) "
            "WHERE other.generic_name <> $drug_name "
            "RETURN other.generic_name AS drug, count(p) AS co_occurrence "
            "ORDER BY co_occurrence DESC"
        ),
        "params": {"drug_name": "metformin"},
    },
    "GET_DISEASE_NETWORK": {
        "description": "Return the disease node, its treating drugs, and any caused symptoms.",
        "cypher": (
            "MATCH (d:Disease {name: $disease_name})<-[:TREATS]-(dr:Drug) "
            "OPTIONAL MATCH (dr)-[:CAUSES]->(s:Symptom) "
            "RETURN d, dr, s "
            "LIMIT 50"
        ),
        "params": {"disease_name": "diabetes"},
    },
    "GET_PAPER_EVIDENCE": {
        "description": "Papers that mention both a specific drug and a specific disease.",
        "cypher": (
            "MATCH (p:Paper)-[:REFERENCES_DRUG]->(dr:Drug {generic_name: $drug_name}) "
            "MATCH (p)-[:REFERENCES_DISEASE]->(d:Disease {name: $disease_name}) "
            "RETURN p.pmid AS pmid, p.title AS title, p.pub_year AS pub_year "
            "ORDER BY p.pub_year DESC"
        ),
        "params": {"drug_name": "metformin", "disease_name": "diabetes"},
    },
}
