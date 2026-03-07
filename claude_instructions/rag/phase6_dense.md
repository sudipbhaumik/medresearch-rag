# Phase 6 — Dense Vector Indexing

## 6.1 pipeline/ingestion/dense_encoder.py
OllamaEmbedder class. Constructor: settings.
base_url: settings.ollama_base_url, model: settings.ollama_embed_model.
Method embed(text: str) → list[float]:
  POST {base_url}/api/embeddings JSON: {"model": model, "prompt": text}.
  Extract response["embedding"]. Assert len == EMBEDDING_DIM (768).
  Async with httpx.AsyncClient. Timeout: EXTERNAL_API_TIMEOUT.
  Retry: llm_retry decorator (tenacity, 3 attempts, exponential backoff).
Method embed_batch(texts: list[str]) → list[list[float]]:
  Semaphore(4) to limit concurrent Ollama calls.
  asyncio.gather all embed() calls within semaphore.
  Batch size EMBED_BATCH_SIZE (32) — process in batches.
Method verify_dimensions(embedding: list[float]) → bool: return len(embedding) == EMBEDDING_DIM.
Log per batch: batch_index, batch_size, latency_ms, avg_latency_per_text.

## 6.2 pipeline/ingestion/dense_indexer.py
Class DenseIndexer. Constructor: settings, qdrant_client, embedder.
Checkpoint file: data/processed/embedding_checkpoint.json
  Format: {"last_chunk_id": str, "indexed_count": int, "timestamp": str}
Method _load_checkpoint() → Optional[str]: returns last_chunk_id or None.
Method _save_checkpoint(chunk_id: str, count: int) → None.
Method _get_all_chunks() → list[ChunkModel]:
  Load all processed pubmed + trials data.
  Apply chosen chunking strategy (RecursiveChunker — best balance).
  Return flat list of all ChunkModel objects.
Method run() → None:
  Step 1: Load all chunks. Load checkpoint.
  Step 2: Filter out already-indexed chunks (chunk_id > last_chunk_id — sorted by chunk_id).
  Step 3: Process in UPSERT_BATCH_SIZE batches:
    embed_batch(texts) → embeddings.
    Build PointStruct list: id=chunk_id, vector={"dense": embedding}, payload=chunk.metadata + {text: chunk.text, source_id: chunk.source_id, strategy: chunk.strategy}.
    client.upsert(collection, points).
    Save checkpoint after each batch.
  Step 4: Final report: total_indexed, total_failed, duration_ms, avg_latency_ms.
  tqdm progress bar.

## Validation: scripts/validate_phase6.py
- OllamaEmbedder: embed("test medical text") returns list of 768 floats.
- Assert all floats in [-1, 1] range (normalized embeddings).
- Count Qdrant dense vectors in both collections — assert matches processed chunk count.
- Semantic test 1: query "insulin resistance in older adults" — top 5 results must all have disease_category "diabetes" or contain "insulin" in text.
- Semantic test 2: query "blood pressure medication" — top 5 must relate to hypertension.
- Paraphrase test: embed "Type 2 Diabetes treatment" and "T2DM therapy" — cosine similarity > 0.85.
- Checkpoint test: create dummy checkpoint with known chunk_id, run indexer, assert it starts from checkpoint (no duplicates).
- Assert data/processed/embedding_checkpoint.json exists and valid JSON.
Unit tests in tests/unit/test_dense_encoder.py:
  test_embed_dimensions: output len == 768.
  test_embed_batch_consistency: embed_batch(["text"]) same as [embed("text")] within tolerance 1e-6.
