# Phase 9 — Reranking

## 9.1 pipeline/retrieval/reranker.py
CrossEncoderReranker class.
Model: cross-encoder/ms-marco-MiniLM-L-6-v2 (sentence-transformers, local, free ~80MB).
Load model once: class-level via @classmethod _get_model() with lru_cache.
  from sentence_transformers import CrossEncoder; CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2").
Method rerank(query: str, results: list[RetrievalResult], top_k: int=TOP_K_RERANK) → list[RetrievalResult]:
  If results empty → return [].
  Build pairs: [(query, result.text) for result in results].
  scores = model.predict(pairs) → numpy array of floats.
  For each result: set rerank_score=float(score), pre_rerank_score=result.score.
  Sort by rerank_score descending. Return top_k.
  Log: query_hash, input_count, output_count, latency_ms,
    score_range (min/max rerank_score),
    position_changes (count of results whose rank changed vs input order).

## 9.2 pipeline/retrieval/retrieval_pipeline.py
RetrievalPipeline class. Constructor: settings, hybrid_retriever, reranker.
Method retrieve(query: str, top_k_final: int=TOP_K_RERANK, filters: Optional[dict]=None, alpha: float=0.5) → list[RetrievalResult]:
  Step 1: hybrid_retriever.search(query, top_k=TOP_K_DENSE, filters=filters, alpha=alpha) → candidates.
  Step 2: reranker.rerank(query, candidates, top_k=top_k_final) → final.
  Step 3: Return final results with all scores populated.
  Log: query_hash, hybrid_count, final_count, top_result_score, total_latency_ms.

## Validation: scripts/validate_phase9.py
- CrossEncoderReranker instantiates without error. Model loads (may take 30s first time).
- Reranker test with controlled data:
  Create 5 RetrievalResult objects. First result: text totally unrelated to query.
  Relevant result buried at position 3-4.
  After reranking: relevant result must be at position 0 or 1.
- Assert rerank_score and pre_rerank_score both populated on all returned results.
- Assert position_changes > 0 (reranker actually changed something).
- Assert output count == top_k_final unless fewer results exist.
- Assert top_k_final=3 returns exactly 3 results.
- Latency test: rerank 20 results → must complete < 2 seconds on local CPU.
- Full pipeline test: retrieve("diabetes treatment in elderly") → list[RetrievalResult] length == TOP_K_RERANK.
- Save data/processed/reranking_benchmark.json:
  {query, pre_rerank_top5_chunk_ids, post_rerank_top5_chunk_ids, position_changes}.
Unit tests in tests/unit/test_reranker.py:
  test_rerank_changes_order: inject known-relevant result at last position, assert moves to top-2 after rerank.
  test_rerank_empty_input: returns [].
  test_rerank_respects_top_k: top_k=2, 10 inputs → 2 outputs.
