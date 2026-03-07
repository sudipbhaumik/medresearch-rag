# medresearch-rag — Master Index

## What This Service Does
Ingestion + retrieval service. Owns Qdrant, Neo4j, embeddings.
Exposes internal API on port 8001. Called by medresearch-agent — not by end users.

## Stack
Python 3.11, Poetry, FastAPI (port 8001), Qdrant, Neo4j,
Ollama (llama3.1:8b + nomic-embed-text 768-dim), Prometheus

## Production Rules (Every Phase)
- No hardcoded values — config via config/settings.py (pydantic-settings, .env)
- All constants in config/constants.py
- Structured JSON logs via observability/logger.py — correlation_id every line
- Full type hints + docstrings. Async throughout. Pydantic v2. No bare except:
- All paths via pathlib.Path

## How to Use
One sub-phase at a time. Run validation before next sub-phase.
Tell Claude Code: "Implement [sub-phase] using claude_instructions/rag/phaseN_name.md"

## Phase Index
- phase0_setup.md       → constants, settings, logger, docker-compose
- phase1_ingestion.md   → PubMed + ClinicalTrials fetchers
- phase2_processing.md  → clean, PII, NLP, metadata tagging
- phase3_vectordb.md    → Qdrant collections + index config
- phase4_chunking.md    → 4 chunking strategies + benchmarker
- phase5_sparse.md      → BM25 encoder + sparse indexing
- phase6_dense.md       → Ollama embedder + dense indexing
- phase7_kg.md          → Neo4j schema + KG builder + Cypher templates
- phase8_hybrid.md      → RRF fusion + metadata filters
- phase9_reranking.md   → cross-encoder reranker + retrieval pipeline
- phase10_query.md      → query transformation + RAG service API (port 8001)

## Internal API Endpoints (built in Phase 10.3)
POST /retrieve   → hybrid retrieval + reranking → list[RetrievalResult]
POST /kg/query   → natural language → graph result text
GET  /health     → Qdrant + Neo4j + Ollama status
