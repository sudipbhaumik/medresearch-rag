"""POST /retrieve and POST /kg/query route handlers."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import APIRouter, Depends, HTTPException, Request

from api.schemas import (
    KGQueryRequest,
    KGQueryResponse,
    RetrieveRequest,
    RetrieveResponse,
)
from observability.logger import get_logger
from pipeline.ingestion.kg_query_templates import QUERIES
from pipeline.retrieval.query_transformer import TransformationStrategy

logger = get_logger(__name__)
router = APIRouter()


def _get_enhanced_pipeline(request: Request):
    return request.app.state.enhanced_pipeline


def _get_neo4j_client(request: Request):
    return request.app.state.neo4j_client


@router.post("/retrieve", response_model=RetrieveResponse)
async def retrieve(
    body: RetrieveRequest,
    enhanced_pipeline=Depends(_get_enhanced_pipeline),
):
    """Hybrid retrieval with optional query transformation."""
    from pipeline.retrieval.query_transformer import QueryRouter

    # Determine strategy
    if body.strategy:
        try:
            strategy = TransformationStrategy(body.strategy)
        except ValueError:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid strategy '{body.strategy}'. "
                       f"Allowed: {[s.value for s in TransformationStrategy]}",
            )
        strategy_used = strategy.value
    else:
        strategy_used = QueryRouter.route(body.query).value

    results = await enhanced_pipeline.retrieve(
        query=body.query,
        top_k_final=body.top_k,
        filters=body.filters,
        alpha=body.alpha,
    )

    return RetrieveResponse(
        query=body.query,
        results=results,
        strategy_used=strategy_used,
        result_count=len(results),
    )


_DISEASE_KEYWORDS = [
    "diabetes", "cancer", "hypertension", "alzheimer", "asthma",
    "depression", "arthritis", "parkinson", "heart failure", "covid",
]

# Common NLP false-positives stored as Drug nodes — filter these out
_NON_DRUG_BLOCKLIST = frozenset({
    # Common verbs / process words
    "evaluate", "investigate", "baseline", "control", "estimate", "state",
    "measure", "assess", "determine", "calculate", "increase", "decrease",
    "improve", "reduce", "inhibit", "activate", "stimulate", "promote",
    "regulate", "modulate", "affect", "express", "induce", "demonstrate",
    "indicate", "suggest", "support", "provide", "include", "involve",
    "associate", "correlate", "compare", "analyze", "observe", "detect",
    "identify", "characterize", "examine", "inhibits",
    # Generic pharmacological class terms (too broad to be a specific drug)
    "inhibitors", "inhibitor", "agonists", "agonist", "antagonists",
    "antagonist", "receptors", "receptor", "enzymes", "enzyme",
    "proteins", "protein", "antibodies", "antibody", "vaccines", "vaccine",
    "compounds", "compound", "agents", "agent",
    # Physiological / lab concepts — not drugs
    "levels", "activity", "function", "expression", "response", "signaling",
    "production", "release", "secretion", "concentration", "uptake",
    "plasma", "serum", "blood", "tissue", "cells", "cell",
    "patients", "subjects", "groups", "outcome", "outcomes",
    "results", "data", "methods", "study", "trial",
    "treatment", "therapy", "intervention",
    # Clinical biomarkers / concepts mistaken for drugs
    "glycemic control", "insulin resistance", "insulin sensitivity",
    "insulin secretion", "glucose tolerance", "glucose metabolism",
    "cognitive decline", "cognitive impairment", "cognitive function",
    "blood pressure", "blood glucose", "blood sugar", "blood flow",
    "estimated glomerular filtration rate", "glomerular filtration rate",
    "body mass index", "body weight", "lipid profile",
    "oxidative stress", "reactive oxygen", "inflammatory response",
    "dopaminergic", "adrenergic", "cholinergic", "serotonergic",
    "neurodegeneration", "inflammation", "apoptosis", "autophagy",
})


def _extract_disease_keyword(question_lower: str) -> str:
    """Return the first disease keyword found in the question, or 'diabetes'."""
    return next(
        (kw for kw in _DISEASE_KEYWORDS if kw in question_lower),
        "diabetes",
    )


# Word-final tokens that mark protein/biomarker/class — not a specific drug
_NON_DRUG_FINAL_WORDS = frozenset({
    "protein", "proteins", "receptor", "receptors", "factor", "factors",
    "peptide", "peptides", "antibody", "antibodies", "antigen", "antigens",
    "enzyme", "enzymes", "kinase", "kinases", "channel", "channels",
    "complex", "complexes", "pathway", "pathways", "precursor", "precursors",
    "marker", "markers", "biomarker", "biomarkers", "lipoprotein",
    "apolipoprotein", "aggregation", "misfolding", "interaction",
    # generic class endings
    "inhibitors", "agonists", "antagonists", "activators", "modulators",
    "blockers", "stimulants", "suppressors", "drugs", "medicines",
    "agents", "compounds", "supplements", "medications",
    "delivery", "positive", "negative", "positive",
    # physiological / lab concepts
    "control", "resistance", "sensitivity", "secretion", "tolerance",
    "metabolism", "function", "activity", "expression", "signaling",
    "response", "production", "release", "uptake", "clearance",
    "rate", "ratio", "score", "index", "level", "levels",
    "decline", "impairment", "dysfunction", "deficiency", "excess",
    "cholesterol", "triglycerides", "glucose", "sodium", "potassium",
    "calcium", "creatinine", "hemoglobin", "haemoglobin",
})

_NON_DRUG_WORDS_SINGLE = frozenset({
    "accurate", "worldwide", "moderate", "mitigate", "subjective",
    "significant", "associated", "elevated", "reduced", "altered",
    "enhanced", "mediated", "induced", "dependent", "related",
    "selective", "effective", "potential", "structural", "molecular",
    "cellular", "systemic", "chronic", "acute", "progressive",
    "bilateral", "peripheral", "central", "cognitive", "behavioral",
    "physiological", "biochemical", "pathological", "neurological",
    "cardiovascular", "metabolic", "examined", "inhibitory", "alleviate",
    "guideline", "protocol", "mortality", "prevalence", "incidence",
    # database / study design / statistical terms
    "medline", "pubmed", "cochrane", "univariate", "multivariate",
    "nationwide", "nationwide", "adequate", "murine", "prostate",
    # organs / tissues that appear as standalone entities
    "liver", "kidney", "heart", "lung", "brain", "pancreas", "thyroid",
    # clinical conditions mistaken for drugs
    "proteinuria", "hyperglycemia", "hypoglycemia", "dyslipidemia",
    "inadequate", "inappropriate", "insufficient",
})


def _is_plausible_drug(name: str) -> bool:
    """Basic quality gate: reject obviously non-drug entity names."""
    if not name or len(name) < 4:
        return False
    name_lower = name.lower().strip()
    if name_lower in _NON_DRUG_BLOCKLIST or name_lower in _NON_DRUG_WORDS_SINGLE:
        return False
    # Reject if the last word (or last hyphen-segment) is a non-drug class word
    last_token = name_lower.split()[-1]
    last_word = last_token.split("-")[-1].rstrip("s")  # handle "receptor-positive"
    if last_word in _NON_DRUG_FINAL_WORDS or last_token in _NON_DRUG_FINAL_WORDS:
        return False
    # Reject names that contain "apolipoprotein", "aggregation", "misfolding"
    if any(w in name_lower for w in ("apolipoprotein", "aggregation", "misfolding", "lipoprotein")):
        return False
    # Reject very short single all-lowercase words (< 6 chars) — likely not drug names
    if " " not in name_lower and name_lower.isalpha() and len(name_lower) < 6:
        return False
    return True


@router.post("/kg/query", response_model=KGQueryResponse)
async def kg_query(
    body: KGQueryRequest,
    neo4j_client=Depends(_get_neo4j_client),
):
    """Route natural language graph questions to the best Cypher template."""
    question_lower = body.question.lower()

    if any(kw in question_lower for kw in ["drug", "treat", "medication", "medicine"]):
        disease_kw = _extract_disease_keyword(question_lower)
        # Use CONTAINS so "diabetes mellitus", "type 2 diabetes" etc. all match
        cypher = (
            "MATCH (dr:Drug)-[r:TREATS]->(d:Disease) "
            "WHERE toLower(d.name) CONTAINS $kw "
            "RETURN dr.generic_name AS drug, r.confidence AS confidence "
            "ORDER BY r.confidence DESC LIMIT 50"
        )
        all_records = await neo4j_client.execute_query(cypher, {"kw": disease_kw})
        # Deduplicate and filter out non-drug entity noise
        seen: set[str] = set()
        records = []
        for r in all_records:
            name = (r.get("drug") or "").strip()
            if name and name not in seen and _is_plausible_drug(name):
                seen.add(name)
                records.append(r)
            if len(records) >= 20:
                break
        drug_names = [r["drug"] for r in records[:10]]
        result_text = (
            f"Drugs treating {disease_kw}: " + ", ".join(drug_names)
            if drug_names else f"No drugs found for {disease_kw}."
        )

    elif any(kw in question_lower for kw in ["interaction", "co-mention", "with"]):
        # Extract the target drug name from the question
        drug_name = next(
            (w for w in question_lower.split() if len(w) > 4 and w not in {"drugs", "which", "other", "about", "papers"}),
            "metformin",
        )
        cypher = (
            "MATCH (p:Paper)-[:REFERENCES_DRUG]->(dr:Drug) "
            "WHERE dr.generic_name = $drug_name "
            "WITH p MATCH (p)-[:REFERENCES_DRUG]->(other:Drug) "
            "WHERE other.generic_name <> $drug_name "
            "RETURN other.generic_name AS drug, count(p) AS co_occurrence "
            "ORDER BY co_occurrence DESC LIMIT 20"
        )
        all_records = await neo4j_client.execute_query(cypher, {"drug_name": drug_name})
        records = [r for r in all_records if _is_plausible_drug(r.get("drug", ""))]
        result_text = (
            f"Drugs co-mentioned with {drug_name}: "
            + ", ".join(f"{r['drug']} ({r['co_occurrence']} papers)" for r in records[:10])
            if records else f"No co-mentions found for {drug_name}."
        )

    elif any(kw in question_lower for kw in ["trial", "study", "recruit", "clinical"]):
        disease_kw = _extract_disease_keyword(question_lower)
        cypher = (
            "MATCH (t:Trial)-[:INVESTIGATES]->(d:Disease) "
            "WHERE toLower(d.name) CONTAINS $kw "
            "RETURN t.nct_id AS nct_id, t.brief_title AS title, "
            "t.status AS status, t.phase_numeric AS phase LIMIT 20"
        )
        records = await neo4j_client.execute_query(cypher, {"kw": disease_kw})
        result_text = (
            f"Clinical trials for {disease_kw}: {len(records)} found."
            + (" Statuses: " + ", ".join({r["status"] for r in records if r.get("status")}))
            if records else f"No trials found for {disease_kw}."
        )

    elif any(kw in question_lower for kw in ["paper", "evidence", "publication", "pubmed"]):
        disease_kw = _extract_disease_keyword(question_lower)
        drug_kw = next(
            (w for w in question_lower.split() if len(w) > 5 and w not in {"papers", "which", "about", "treats", "mention", "together", "related"}),
            "metformin",
        )
        cypher = (
            "MATCH (p:Paper)-[:REFERENCES_DRUG]->(dr:Drug) "
            "WHERE dr.generic_name = $drug_name "
            "MATCH (p)-[:REFERENCES_DISEASE]->(d:Disease) "
            "WHERE toLower(d.name) CONTAINS $disease_kw "
            "RETURN p.pmid AS pmid, p.title AS title, p.pub_year AS year "
            "ORDER BY p.pub_year DESC LIMIT 10"
        )
        records = await neo4j_client.execute_query(
            cypher, {"drug_name": drug_kw, "disease_kw": disease_kw}
        )
        result_text = (
            f"Papers linking {drug_kw} and {disease_kw}: {len(records)} found."
            if records else f"No papers found linking {drug_kw} and {disease_kw}."
        )

    else:
        # Fallback: disease network summary
        disease_kw = _extract_disease_keyword(question_lower)
        cypher = (
            "MATCH (d:Disease)<-[:TREATS]-(dr:Drug) "
            "WHERE toLower(d.name) CONTAINS $kw "
            "RETURN d.name AS disease, count(dr) AS drug_count "
            "ORDER BY drug_count DESC LIMIT 5"
        )
        records = await neo4j_client.execute_query(cypher, {"kw": disease_kw})
        result_text = (
            f"Disease network for '{disease_kw}': "
            + "; ".join(f"{r['disease']} ({r['drug_count']} drugs)" for r in records)
            if records else f"No graph data found for {disease_kw}."
        )

    return KGQueryResponse(
        question=body.question,
        result_text=result_text,
        records=records[:20],
    )
