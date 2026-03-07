# Phase 7 — Knowledge Graph

## 7.1 config/neo4j_schema.py
Node label constants (from constants.py — just import them here).
Relationship type constants: TREATS, CAUSES, INVESTIGATES, TESTS, REFERENCES_DISEASE, REFERENCES_DRUG, PUBLISHED_IN, RELATED_TO.
Constraint definitions as strings (Cypher):
  CREATE CONSTRAINT IF NOT EXISTS FOR (d:Disease) REQUIRE d.name IS UNIQUE
  CREATE CONSTRAINT IF NOT EXISTS FOR (dr:Drug) REQUIRE dr.generic_name IS UNIQUE
  CREATE CONSTRAINT IF NOT EXISTS FOR (t:Trial) REQUIRE t.nct_id IS UNIQUE
  CREATE CONSTRAINT IF NOT EXISTS FOR (p:Paper) REQUIRE p.pmid IS UNIQUE
Index definitions:
  CREATE INDEX IF NOT EXISTS FOR (d:Disease) ON (d.name)
  CREATE INDEX IF NOT EXISTS FOR (dr:Drug) ON (dr.generic_name)

## 7.2 pipeline/ingestion/neo4j_client.py
Neo4jClient class. Constructor: settings.
Uses neo4j.AsyncGraphDatabase.driver(uri, auth=(user, password)).
Context manager (__aenter__/__aexit__) — close driver on exit.
Methods (all async):
  execute_query(cypher: str, params: dict) → list[dict]: run query, return records as dicts.
  upsert_node(label: str, match_key: str, properties: dict) → None:
    MERGE ({match_key}: $match_val) ON CREATE SET n += $props ON MATCH SET n += $props.
  upsert_relationship(from_label, from_key, from_val, rel_type, to_label, to_key, to_val, rel_props) → None: MERGE pattern.
  batch_upsert_nodes(label: str, records: list[dict], match_key: str) → None:
    Use UNWIND for batching — single Cypher call per batch.
  setup_schema() → None: run all constraint + index Cypher from neo4j_schema.py.
  health_check() → bool: run "RETURN 1 AS n", return True if succeeds.

## 7.3 pipeline/ingestion/kg_builder.py
KGBuilder class. Constructor: settings, neo4j_client.
Method build_from_pubmed(records: list[dict]) → None:
  For each pubmed record:
    Upsert Paper node: pmid, title, pub_year, journal.
    For each entity in record["entities"]["DISEASE"]: upsert Disease node (name=entity), create Paper-[:REFERENCES_DISEASE]→Disease.
    For each entity in record["entities"]["CHEMICAL"]: upsert Drug node (generic_name=entity), create Paper-[:REFERENCES_DRUG]→Drug.
  Batch in groups of 100 for performance.
Method build_from_trials(records: list[dict]) → None:
  For each trial:
    Upsert Trial node: nct_id, brief_title, status, phase_numeric.
    For each condition: upsert Disease, create Trial-[:INVESTIGATES]→Disease.
    For each intervention where type contains "DRUG": upsert Drug, create Trial-[:TESTS]→Drug.
Method build_drug_disease_relationships() → None:
  Cypher: find Papers that REFERENCES_DRUG a Drug AND REFERENCES_DISEASE a Disease
  → MERGE Drug-[:TREATS {confidence: count}]→Disease.
  confidence = number of papers supporting the relationship.
Method run_full_build() → None: setup_schema → build_from_pubmed → build_from_trials → build_drug_disease_relationships.

## 7.4 pipeline/ingestion/kg_query_templates.py
QUERIES dict: {query_name: {"cypher": str, "params": dict, "description": str}}.
Entries (parameterised with $param — never f-strings):
  GET_DRUGS_FOR_DISEASE: MATCH (dr:Drug)-[:TREATS]->(d:Disease {name: $disease_name}) RETURN dr.generic_name, rel.confidence ORDER BY rel.confidence DESC.
  GET_TRIALS_FOR_DISEASE: MATCH (t:Trial)-[:INVESTIGATES]->(d:Disease {name: $disease_name}) WHERE t.status="RECRUITING" RETURN t.nct_id, t.brief_title, t.phase_numeric.
  GET_DRUG_INTERACTIONS: MATCH (p:Paper)-[:REFERENCES_DRUG]->(dr:Drug) WHERE dr.generic_name = $drug_name WITH p MATCH (p)-[:REFERENCES_DRUG]->(other:Drug) WHERE other.generic_name <> $drug_name RETURN other.generic_name, count(p) AS co_occurrence ORDER BY co_occurrence DESC.
  GET_DISEASE_NETWORK: MATCH (d:Disease {name: $disease_name})<-[:TREATS]-(dr:Drug) OPTIONAL MATCH (dr)-[:CAUSES]->(s:Symptom) RETURN d, dr, s LIMIT 50.
  GET_PAPER_EVIDENCE: MATCH (p:Paper)-[:REFERENCES_DRUG]->(dr:Drug {generic_name: $drug_name}) MATCH (p)-[:REFERENCES_DISEASE]->(d:Disease {name: $disease_name}) RETURN p.pmid, p.title, p.pub_year ORDER BY p.pub_year DESC.

## Validation: scripts/validate_phase7.py
- Neo4jClient.setup_schema() runs without error.
- Neo4jClient.health_check() returns True.
- Assert constraints exist: SHOW CONSTRAINTS.
- Run KGBuilder.run_full_build() on subset (100 pubmed + 50 trials).
- Node count assertions: Disease>20, Drug>30, Trial>50, Paper>100.
- Relationship assertions: (Drug)-[:TREATS]->(Disease) count > 0.
- Known relationship test: run GET_DRUGS_FOR_DISEASE with "diabetes" → result list not empty.
- Known relationship test: run GET_TRIALS_FOR_DISEASE with "cancer" → result list not empty.
- No orphan nodes: MATCH (n) WHERE NOT (n)--() RETURN count(n) → assert 0.
- Performance: GET_DISEASE_NETWORK completes < 1 second.
