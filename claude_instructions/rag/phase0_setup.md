# Phase 0 — Infrastructure Setup

## 0.1 config/constants.py
All project constants. Groups:
- Collections: PUBMED_COLLECTION="pubmed_chunks", TRIALS_COLLECTION="clinical_trials"
- Vectors: EMBEDDING_DIM=768, UPSERT_BATCH_SIZE=100, EMBED_BATCH_SIZE=32
- Chunking: CHUNK_SIZE_FIXED=512, CHUNK_OVERLAP=50, MIN_CHUNK_WORDS=30, SEMANTIC_SPLIT_THRESHOLD=0.85
- Retrieval: TOP_K_DENSE=20, TOP_K_SPARSE=20, TOP_K_RERANK=5, RRF_K=60
- BM25: BM25_K1=1.5, BM25_B=0.75
- Neo4j node labels: DISEASE_NODE="Disease", DRUG_NODE="Drug", SYMPTOM_NODE="Symptom", TRIAL_NODE="Trial", PAPER_NODE="Paper"
- Neo4j rel types: TREATS, CAUSES, INVESTIGATES, TESTS, REFERENCES_DISEASE, REFERENCES_DRUG
- Fetch: MAX_ABSTRACTS_PER_CATEGORY=5000, FETCH_BATCH_SIZE=100, MAX_TRIALS_PER_CONDITION=1000
- TTL: RAG_CACHE_TTL=86400, LIVE_API_CACHE_TTL=3600
- Timeouts: LLM_TIMEOUT=30, VECTOR_DB_TIMEOUT=5, EXTERNAL_API_TIMEOUT=10
- Retry: MAX_RETRIES=3, RETRY_MIN_WAIT=2, RETRY_MAX_WAIT=10
- Agents: MAX_AGENT_ITERATIONS=10, MAX_CONTEXT_TOKENS=3000
- Cache: SEMANTIC_CACHE_THRESHOLD=0.95, IDEMPOTENCY_KEY_TTL=86400
- Disease list (10): DISEASE_CATEGORIES=["diabetes","hypertension","alzheimer","cancer","asthma","depression","arthritis","covid-19","parkinson","heart failure"]
- Medical stopwords list (15+): MEDICAL_STOPWORDS=["patient","study","result","method","conclusion","objective","background","purpose","group","subjects","data","analysis","trial","report","findings"]
- Abbreviation map (20 entries): ABBREVIATION_MAP={"T2DM":"Type 2 Diabetes Mellitus","HTN":"Hypertension","MI":"Myocardial Infarction","CAD":"Coronary Artery Disease","HF":"Heart Failure","COPD":"Chronic Obstructive Pulmonary Disease","CKD":"Chronic Kidney Disease","AF":"Atrial Fibrillation","DM":"Diabetes Mellitus","CVD":"Cardiovascular Disease","HbA1c":"Glycated Hemoglobin","BMI":"Body Mass Index","BP":"Blood Pressure","HR":"Heart Rate","RCT":"Randomized Controlled Trial","CI":"Confidence Interval","OR":"Odds Ratio","HR":"Hazard Ratio","AE":"Adverse Event","SAE":"Serious Adverse Event"}
- Guardrails: GUARDRAIL_BLOCKED_RESPONSE="I can provide general medical research information but cannot give personalised medical advice. Please consult a healthcare professional.", MEDICAL_ADVICE_PATTERNS=["you should take","you must take","take \d+mg","stop taking","i recommend you","you need to take","discontinue","increase your dose","decrease your dose","prescribe"]
- Prompts: PROMPT_DIR="prompts"
- Admin: ADMIN_KEY_HEADER="X-Admin-Key"

## 0.2 config/settings.py
Pydantic BaseSettings. All fields Optional with defaults. Reads from .env.
Fields: app_env, app_name, log_level, ollama_base_url, ollama_llm_model,
ollama_embed_model, gemini_api_key, gemini_model, qdrant_host, qdrant_port,
qdrant_api_key (optional), neo4j_uri, neo4j_user, neo4j_password,
redis_host, redis_port, langfuse_public_key, langfuse_secret_key,
langfuse_host, prompt_version_orchestrator, prompt_version_rag_agent,
prompt_version_kg_agent, prompt_version_live_api_agent, admin_key.
@lru_cache on get_settings() factory.
Config: env_file=".env", case_sensitive=False.

## 0.3 observability/logger.py
ContextVar[str] correlation_id_var default="".
Functions: generate_correlation_id()→str (uuid4), set_correlation_id(id), get_correlation_id()→str (generates if empty).
JSONFormatter.format(): returns json.dumps dict with timestamp (ISO8601 UTC), level, logger, message, correlation_id, module, function, line. Include exception if record.exc_info.
get_logger(name)→Logger: add JSONFormatter StreamHandler if no handlers. propagate=False.

## 0.4 .env.example
All settings keys with placeholder values. Grouped by service with comments.

## 0.5 docker-compose.yml
Services: qdrant (qdrant/qdrant:v1.9.2, port 6333/6334, named volume),
neo4j (neo4j:5.20-community, ports 7474/7687, NEO4J_AUTH=neo4j/medresearch_password,
heap 512m/1G, APOC plugin, named volume),
redis (redis:7-alpine, port 6379, appendonly yes, maxmemory 512mb allkeys-lru),
prometheus (prom/prometheus:v2.52.0, port 9090, mounts docker/prometheus/prometheus.yml),
grafana (grafana/grafana:10.4.3, port 3000, GF_SECURITY_ADMIN_PASSWORD=medresearch_admin).
All have healthchecks. All use named volumes. restart: unless-stopped.
docker/prometheus/prometheus.yml: scrape host.docker.internal:8000 every 15s.

## Validation: scripts/validate_phase0.py
Checks (print GREEN ✓ / RED ✗ per check, exit 1 if any fail):
- All required dirs exist (list all 20 dirs from project structure)
- Required files exist: .env, .env.example, docker-compose.yml, config/constants.py, config/settings.py, observability/logger.py
- Python 3.11, poetry installed
- Key packages importable: fastapi, langchain, langgraph, qdrant_client, neo4j, redis, langfuse, tenacity, pydantic_settings
- Docker running, docker-compose available
- All 5 containers running (docker ps check by name)
- All ports reachable: 6333, 7687, 7474, 6379, 9090, 3000 (socket connect test)
- Ollama running (ollama list exit code 0)
- llama3.1:8b and nomic-embed-text in ollama list
- Logger imports, get_correlation_id() returns 36-char string
- get_settings() loads without error
- Git init with at least one commit
