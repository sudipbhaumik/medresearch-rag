# Phase 5 — Sparse Vector Indexing

## 5.1 pipeline/ingestion/sparse_encoder.py
BM25Encoder class.
Constructor: k1=BM25_K1, b=BM25_B (from constants).
_tokenize(text: str) → list[str]:
  lowercase → remove punctuation (re.sub) → split → remove MEDICAL_STOPWORDS + spaCy stopwords → lemmatize (spaCy).
  Same tokenization as corpus — critical for retrieval consistency.
fit(corpus: list[str]) → None:
  Tokenize all texts. Fit rank_bm25.BM25Okapi(tokenized_corpus, k1=k1, b=b).
  Store vocab: set of all unique terms.
encode(text: str) → dict[str, float]:
  Tokenize text. Get BM25 scores for each query term against corpus.
  Return {term: score} dict — only non-zero scores.
  This is the sparse vector representation.
encode_batch(texts: list[str]) → list[dict[str, float]]: map encode over list.
save(path: str) → None: pickle.dump({model, vocab, k1, b}) to path.
load(path: str) → None: classmethod, unpickle and restore state.
Model saved to: data/processed/bm25_model.pkl

TFIDFKeywordExtractor class (separate):
  sklearn TfidfVectorizer. fit_transform(corpus: list[str]).
  extract_keywords(text: str, top_n: int=10) → list[str]: transform single text, get top_n terms by score.

## 5.2 pipeline/ingestion/sparse_indexer.py
Class SparseIndexer. Constructor: settings, qdrant_client.
Method run() → None:
  Step 1: Load all processed pubmed chunks from data/processed/pubmed/ (all categories).
  Step 2: Fit BM25Encoder on all chunk texts. Save model.
  Step 3: For each chunk batch (UPSERT_BATCH_SIZE):
    Generate sparse vectors via encode_batch().
    Convert dict to Qdrant NamedSparseVector: SparseVector(indices=list(term_indices), values=list(scores)).
    Need term→index mapping: build vocab index from BM25 vocab dict.
    Upsert to Qdrant using named vector "sparse" alongside existing or placeholder dense vector.
  Step 4: Also index trials documents (same process).
  Idempotent check: count points in collection first, skip if count matches processed records.
  Progress log every 1000 records: count, elapsed_ms.
  Final log: total_indexed, total_failed, duration_ms.

## Validation: scripts/validate_phase5.py
- data/processed/bm25_model.pkl exists, loads without error.
- BM25Encoder.encode("diabetes insulin resistance") returns dict with non-zero scores.
- Assert "insulin" and "diabetes" have scores in result dict.
- Qdrant sparse collection: point count > 0.
- Sparse search test: query "HbA1c metformin treatment" → top 3 results all contain "metformin" or "HbA1c" in text.
- Assert sparse search outperforms on exact term: query "glycated hemoglobin" exact phrase → top result contains those exact words.
- Assert total sparse-indexed count matches total processed pubmed + trials chunk count.
Unit tests in tests/unit/test_sparse_encoder.py:
  test_encode_returns_dict: output is dict[str, float].
  test_tokenize_removes_stopwords: "the patient had" → "patient" or "had" (not "the").
  test_save_load_roundtrip: fit, save, load, encode same text → identical output.
