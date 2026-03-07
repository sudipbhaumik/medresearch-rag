# Phase 8 — Hybrid Retrieval

## 8.1 pipeline/retrieval/models.py
Shared retrieval models (import from here across all retrieval files).
RetrievalResult (Pydantic v2):
  chunk_id: str, text: str, score: float, metadata: dict,
  source: str (literal "dense"|"sparse"|"hybrid"),
  rank: Optional[int]=None, rerank_score: Optional[float]=None,
  pre_rerank_score: Optional[float]=None.

FilterSpec (Pydantic v2): field: str, operator: str (eq|gte|lte|in), value: Any.
Validate field against allowed list on construction — raise ValueError if invalid.
Allowed fields: disease_category, publication_year, has_drug_mention,
  is_recruiting, phase_numeric, intervention_types.

## 8.2 pipeline/retrieval/filter_builder.py
FilterBuilder class. Stateless, all static/class methods.
build(filters: Optional[dict]) → Optional[Filter]:
  If None → return None.
  Parse dict: {"disease_category": "diabetes", "publication_year": {"gte": 2020}}.
  Map to qdrant_client.models.Filter with FieldCondition objects.
  Support: MatchValue (eq), Range (gte/lte/gt/lt), MatchAny (in — pass list).
  Multiple conditions → Filter(must=[...]).
validate_filters(filters: dict) → None: raise ValueError with field name if invalid key.

## 8.3 pipeline/retrieval/dense_retriever.py
DenseRetriever class. Constructor: settings, qdrant_client, embedder (OllamaEmbedder).
Method search(query: str, top_k: int=TOP_K_DENSE, filters: Optional[dict]=None) → list[RetrievalResult]:
  Step 1: embedder.embed(query) → query_vector.
  Step 2: FilterBuilder.build(filters) → qdrant_filter.
  Step 3: qdrant_client.search(collection=PUBMED_COLLECTION, query_vector=("dense", query_vector), limit=top_k, query_filter=qdrant_filter, with_payload=True).
  Step 4: Map ScoredPoint → RetrievalResult(source="dense").
  Set rank = position in results (0-indexed).
  Log: query_hash (SHA256 of query[:50]), top_score, bottom_score, latency_ms.

## 8.4 pipeline/retrieval/sparse_retriever.py
SparseRetriever class. Constructor: settings, qdrant_client, bm25_encoder (BM25Encoder loaded from pkl).
Method search(query: str, top_k: int=TOP_K_SPARSE, filters: Optional[dict]=None) → list[RetrievalResult]:
  Step 1: bm25_encoder.encode(query) → sparse_dict.
  Step 2: Convert to SparseVector(indices=list(term_indices), values=list(scores)).
  Step 3: qdrant_client.search(collection, query_vector=NamedSparseVector("sparse", sparse_vec), limit=top_k*2, with_payload=True).
    Fetch more than top_k because post-filtering will reduce count.
  Step 4: Apply metadata filters manually (post-filter) if filters provided.
    Filter results where payload matches FilterSpec.
  Step 5: Return top_k results as RetrievalResult(source="sparse").
  Log: query_hash, top_score, matched_term_count, latency_ms.

## 8.5 pipeline/retrieval/hybrid_retriever.py
HybridRetriever class. Constructor: settings, dense_retriever, sparse_retriever.
_rrf_score(rank: int) → float: return 1.0 / (RRF_K + rank + 1).
Method fuse(dense_results: list[RetrievalResult], sparse_results: list[RetrievalResult]) → list[RetrievalResult]:
  Build score_map: dict[chunk_id, float].
  For each dense result at rank i: score_map[chunk_id] += _rrf_score(i).
  For each sparse result at rank i: score_map[chunk_id] += _rrf_score(i).
  Merge payloads: for chunk_ids in both lists use dense text/metadata.
  Sort by combined score descending. Set source="hybrid".
Method search(query: str, top_k: int=TOP_K_DENSE, filters: Optional[dict]=None, alpha: float=0.5) → list[RetrievalResult]:
  Run dense_retriever.search() and sparse_retriever.search() concurrently (asyncio.gather).
  fuse() results. Return top_k.
  Log: query_hash, dense_count, sparse_count, fused_count, alpha, latency_ms.
Method search_with_breakdown(query, top_k, filters, alpha) → dict:
  Returns {dense: list, sparse: list, fused: list} for debugging.

## Validation: scripts/validate_phase8.py
BENCHMARK_QUERIES (20 hardcoded queries covering keyword + semantic types):
  Keyword: "HbA1c metformin", "systolic diastolic blood pressure", "amyloid beta plaques"
  Semantic: "treatments for memory loss in elderly", "reducing inflammation in joints"
  (add 15 more across disease categories).
For each query: run dense, sparse, hybrid. Record top-5 chunk_ids.
precision_at_5: manually label relevance for 5 queries (hardcode expected keywords).
Assert hybrid precision >= dense precision on >= 12/20 queries.
Assert hybrid precision >= sparse precision on >= 12/20 queries.
Filter test: search with filters={"disease_category": "diabetes"} → assert ALL results have metadata.disease_category == "diabetes".
Assert RRF scores are floats, sorted strictly descending.
Save data/processed/retrieval_benchmark.json.
