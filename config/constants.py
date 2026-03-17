"""All project-wide constants for medresearch-rag.

Groups: Collections, Vectors, Chunking, Retrieval, BM25, Neo4j,
Fetch, TTL, Timeouts, Retry, Agents, Cache, Disease list,
Medical stopwords, Abbreviation map, Guardrails, Prompts, Admin.
"""

# ---------------------------------------------------------------------------
# Collections
# ---------------------------------------------------------------------------
PUBMED_COLLECTION: str = "pubmed_chunks"
TRIALS_COLLECTION: str = "clinical_trials"

# ---------------------------------------------------------------------------
# Vectors
# ---------------------------------------------------------------------------
EMBEDDING_DIM: int = 768
UPSERT_BATCH_SIZE: int = 100
EMBED_BATCH_SIZE: int = 32

# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
CHUNK_SIZE_FIXED: int = 512
CHUNK_OVERLAP: int = 50
MIN_CHUNK_WORDS: int = 30
SEMANTIC_SPLIT_THRESHOLD: float = 0.85

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
TOP_K_DENSE: int = 20
TOP_K_SPARSE: int = 20
TOP_K_RERANK: int = 5
RRF_K: int = 60

# ---------------------------------------------------------------------------
# BM25
# ---------------------------------------------------------------------------
BM25_K1: float = 1.5
BM25_B: float = 0.75

# ---------------------------------------------------------------------------
# Neo4j node labels
# ---------------------------------------------------------------------------
DISEASE_NODE: str = "Disease"
DRUG_NODE: str = "Drug"
SYMPTOM_NODE: str = "Symptom"
TRIAL_NODE: str = "Trial"
PAPER_NODE: str = "Paper"

# ---------------------------------------------------------------------------
# Neo4j relationship types
# ---------------------------------------------------------------------------
TREATS: str = "TREATS"
CAUSES: str = "CAUSES"
INVESTIGATES: str = "INVESTIGATES"
TESTS: str = "TESTS"
REFERENCES_DISEASE: str = "REFERENCES_DISEASE"
REFERENCES_DRUG: str = "REFERENCES_DRUG"

# ---------------------------------------------------------------------------
# Fetch
# ---------------------------------------------------------------------------
MAX_ABSTRACTS_PER_CATEGORY: int = 5000
FETCH_BATCH_SIZE: int = 100
MAX_TRIALS_PER_CONDITION: int = 1000

# ---------------------------------------------------------------------------
# TTL (seconds)
# ---------------------------------------------------------------------------
RAG_CACHE_TTL: int = 86400
LIVE_API_CACHE_TTL: int = 3600

# ---------------------------------------------------------------------------
# Timeouts (seconds)
# ---------------------------------------------------------------------------
LLM_TIMEOUT: int = 30
VECTOR_DB_TIMEOUT: int = 5
VECTOR_DB_UPSERT_TIMEOUT: int = 120  # longer timeout for bulk upsert operations
EXTERNAL_API_TIMEOUT: int = 10

# ---------------------------------------------------------------------------
# Retry
# ---------------------------------------------------------------------------
MAX_RETRIES: int = 3
RETRY_MIN_WAIT: int = 2
RETRY_MAX_WAIT: int = 10

# ---------------------------------------------------------------------------
# Agents
# ---------------------------------------------------------------------------
MAX_AGENT_ITERATIONS: int = 10
MAX_CONTEXT_TOKENS: int = 3000

# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------
SEMANTIC_CACHE_THRESHOLD: float = 0.95
IDEMPOTENCY_KEY_TTL: int = 86400

# ---------------------------------------------------------------------------
# Disease categories
# ---------------------------------------------------------------------------
DISEASE_CATEGORIES: list[str] = [
    "diabetes",
    "hypertension",
    "alzheimer",
    "cancer",
    "asthma",
    "depression",
    "arthritis",
    "covid-19",
    "parkinson",
    "heart failure",
]

# ---------------------------------------------------------------------------
# Medical stopwords
# ---------------------------------------------------------------------------
MEDICAL_STOPWORDS: list[str] = [
    "patient",
    "study",
    "result",
    "method",
    "conclusion",
    "objective",
    "background",
    "purpose",
    "group",
    "subjects",
    "data",
    "analysis",
    "trial",
    "report",
    "findings",
]

# ---------------------------------------------------------------------------
# Abbreviation map
# ---------------------------------------------------------------------------
ABBREVIATION_MAP: dict[str, str] = {
    "T2DM": "Type 2 Diabetes Mellitus",
    "HTN": "Hypertension",
    "MI": "Myocardial Infarction",
    "CAD": "Coronary Artery Disease",
    "HF": "Heart Failure",
    "COPD": "Chronic Obstructive Pulmonary Disease",
    "CKD": "Chronic Kidney Disease",
    "AF": "Atrial Fibrillation",
    "DM": "Diabetes Mellitus",
    "CVD": "Cardiovascular Disease",
    "HbA1c": "Glycated Hemoglobin",
    "BMI": "Body Mass Index",
    "BP": "Blood Pressure",
    "HR": "Hazard Ratio",
    "RCT": "Randomized Controlled Trial",
    "CI": "Confidence Interval",
    "OR": "Odds Ratio",
    "AE": "Adverse Event",
    "SAE": "Serious Adverse Event",
    "Heart Rate": "Heart Rate",
}

# ---------------------------------------------------------------------------
# Guardrails
# ---------------------------------------------------------------------------
GUARDRAIL_BLOCKED_RESPONSE: str = (
    "I can provide general medical research information but cannot give "
    "personalised medical advice. Please consult a healthcare professional."
)

MEDICAL_ADVICE_PATTERNS: list[str] = [
    "you should take",
    "you must take",
    r"take \d+mg",
    "stop taking",
    "i recommend you",
    "you need to take",
    "discontinue",
    "increase your dose",
    "decrease your dose",
    "prescribe",
]

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
PROMPT_DIR: str = "prompts"

# ---------------------------------------------------------------------------
# Admin
# ---------------------------------------------------------------------------
ADMIN_KEY_HEADER: str = "X-Admin-Key"
