"""Neo4j schema constants — node labels, relationship types, and Cypher DDL.

Node label constants are imported from config.constants.
Relationship types and DDL strings are defined here.
"""

from __future__ import annotations

from config.constants import (
    DISEASE_NODE,
    DRUG_NODE,
    PAPER_NODE,
    SYMPTOM_NODE,
    TRIAL_NODE,
)

# Re-export node labels for convenience
__all__ = [
    "DISEASE_NODE",
    "DRUG_NODE",
    "SYMPTOM_NODE",
    "TRIAL_NODE",
    "PAPER_NODE",
    # relationship types
    "TREATS",
    "CAUSES",
    "INVESTIGATES",
    "TESTS",
    "REFERENCES_DISEASE",
    "REFERENCES_DRUG",
    "PUBLISHED_IN",
    "RELATED_TO",
    # DDL
    "CONSTRAINTS",
    "INDEXES",
]

# ---------------------------------------------------------------------------
# Relationship type constants
# ---------------------------------------------------------------------------
TREATS: str = "TREATS"
CAUSES: str = "CAUSES"
INVESTIGATES: str = "INVESTIGATES"
TESTS: str = "TESTS"
REFERENCES_DISEASE: str = "REFERENCES_DISEASE"
REFERENCES_DRUG: str = "REFERENCES_DRUG"
PUBLISHED_IN: str = "PUBLISHED_IN"
RELATED_TO: str = "RELATED_TO"

# ---------------------------------------------------------------------------
# Constraint DDL
# ---------------------------------------------------------------------------
CONSTRAINTS: list[str] = [
    "CREATE CONSTRAINT IF NOT EXISTS FOR (d:Disease) REQUIRE d.name IS UNIQUE",
    "CREATE CONSTRAINT IF NOT EXISTS FOR (dr:Drug) REQUIRE dr.generic_name IS UNIQUE",
    "CREATE CONSTRAINT IF NOT EXISTS FOR (t:Trial) REQUIRE t.nct_id IS UNIQUE",
    "CREATE CONSTRAINT IF NOT EXISTS FOR (p:Paper) REQUIRE p.pmid IS UNIQUE",
]

# ---------------------------------------------------------------------------
# Index DDL
# ---------------------------------------------------------------------------
INDEXES: list[str] = [
    "CREATE INDEX IF NOT EXISTS FOR (d:Disease) ON (d.name)",
    "CREATE INDEX IF NOT EXISTS FOR (dr:Drug) ON (dr.generic_name)",
]
