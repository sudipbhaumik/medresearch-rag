# Phase 10 — Query Transformation

## 10.1 pipeline/retrieval/query_transformer.py
Enums:
  TransformationStrategy(str, Enum): DIRECT, HYDE, MULTI_QUERY, EXPAND.

TransformedQuery (Pydantic v2):
  original: str, strategy: TransformationStrategy,
  transformed_queries: list[str], hyde_document: Optional[str]=None.

QueryRouter class. Stateless. No LLM calls.
Method route(query: str) → TransformationStrategy:
  word_count = len(query.split()).
  if word_count <= 3 → EXPAND.
  if any(q in query.lower() for q in ["what is","how does","define","explain","describe"]) → HYDE.
  if word_count >= 8 and any(c in query for c in [" and "," with "," versus "," vs "]) → MULTI_QUERY.
  else → DIRECT.

QueryTransformer class. Constructor: settings, llm_client (OllamaLLMClient from agents — create stub if not yet built).
All methods async.
expand_query(query: str) → list[str]:
  Prompt (inline f-string — Phase 11 will replace with versioned prompt):
  "Generate 2 medical synonym queries for: '{query}'. Return JSON array of 2 strings only. No explanation."
  Parse JSON response. Prepend original. Return [original] + 2 variants.
  On JSON parse error → return [original] (graceful fallback).
generate_hyde(query: str) → str:
  Prompt: "Write one sentence that would appear in a medical research paper answering: '{query}'. Be factual."
  Return response string.
decompose_query(query: str) → list[str]:
  Prompt: "Rephrase this medical query 3 different ways for search. Return JSON array of 3 strings only: '{query}'"
  Parse JSON. Return 3 variants. Fallback: return [query].
stepback_query(query: str) → str:
  Prompt: "Make this medical query more general for broader retrieval: '{query}'. Return only the general query."
  Return response string.

## 10.2 pipeline/retrieval/enhanced_retrieval_pipeline.py
EnhancedRetrievalPipeline class. Constructor: settings, retrieval_pipeline (RetrievalPipeline), query_transformer (QueryTransformer).
Method retrieve(query: str, top_k_final: int=TOP_K_RERANK, filters: Optional[dict]=None, alpha: float=0.5) → list[RetrievalResult]:
  Step 1: QueryRouter.route(query) → strategy.
  Step 2: Transform query based on strategy:
    DIRECT → queries = [query].
    HYDE → embed hyde_document for dense search, use original for sparse.
      Modified: pass hyde_document to DenseRetriever directly (add optional param).
    MULTI_QUERY → queries = decompose_query(query) → 3 variants.
    EXPAND → queries = expand_query(query) → [original + 2 variants].
  Step 3: For MULTI_QUERY and EXPAND:
    Run retrieval_pipeline.retrieve() for each query variant.
    Merge all results: dict[chunk_id, RetrievalResult] keeping highest score per chunk_id.
    Re-sort merged results by score. Take top_k_final*2 for reranking.
    Run reranker one final time on merged set → top_k_final.
  Step 4: For HYDE: run as single query (dense uses hyde embed, sparse uses original).
  Step 5: For DIRECT: delegate to retrieval_pipeline.retrieve() unchanged.
  Log: query_hash, strategy_used, transform_latency_ms, retrieval_latency_ms, total_results_before_merge.

## 10.3 — RAG Service API layer
	POST /retrieve → accepts query + filters + strategy → returns list of RetrievalResult
	POST /kg/query → accepts natural language question → returns graph result text
	GET /health → checks Qdrant + Neo4j + Ollama
	FastAPI app, Pydantic schemas, no auth needed (internal service)
	Runs on port 8001
## Validation: scripts/validate_phase10.py
QueryRouter tests (no LLM):
  route("T2DM") → EXPAND.
  route("what is insulin resistance") → HYDE.
  route("diabetes treatment options for elderly patients with kidney disease") → MULTI_QUERY.
  route("metformin side effects") → DIRECT.
Transformation tests (real LLM calls):
  expand_query("T2DM") → list of 3 strings, all non-empty, all different.
  generate_hyde("what causes insulin resistance") → non-empty string > 10 words.
  decompose_query("diabetes drug interactions with blood pressure medication") → 3 strings.
Retrieval tests:
  HYDE vs DIRECT on same factual query: assert result sets differ (not identical chunk_ids in top-5).
  MULTI_QUERY: run with 3 variants, assert merged result has more unique chunk_ids than any single query.
  Deduplication: assert no duplicate chunk_ids in final output.
  End-to-end latency: full enhanced pipeline < 10 seconds per query.
