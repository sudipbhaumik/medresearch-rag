# Phase 4 — Chunking Strategies

## 4.1 pipeline/ingestion/chunkers.py
ChunkModel (Pydantic v2):
  chunk_id: str (uuid4), text: str, word_count: int, char_count: int,
  chunk_index: int, total_chunks: int, strategy: str, metadata: dict,
  parent_id: Optional[str]=None, source_id: str (pmid or nct_id).

BaseChunker(ABC): abstract chunk(text: str, metadata: dict, source_id: str) → list[ChunkModel].

FixedChunker(BaseChunker):
  Use tiktoken (cl100k_base encoding). Split by CHUNK_SIZE_FIXED tokens with CHUNK_OVERLAP token overlap.
  Decode each token window back to text.

RecursiveChunker(BaseChunker):
  Use LangChain RecursiveCharacterTextSplitter.
  Separators=["\n\n", "\n", ". ", " "]. chunk_size=CHUNK_SIZE_FIXED, chunk_overlap=CHUNK_OVERLAP.
  Convert to ChunkModel list.

SemanticChunker(BaseChunker):
  Split text into sentences (use spaCy sentencizer or simple ". " split).
  Embed each sentence via OllamaEmbedder (import — if not yet built, create stub returning random 768-dim list).
  Compute cosine similarity between adjacent sentences.
  Start new chunk where similarity < SEMANTIC_SPLIT_THRESHOLD.
  Group sentences into chunks, rejoin as text.

HierarchicalChunker(BaseChunker):
  parent = full text → one ChunkModel (parent_id=None, chunk_index=0).
  children = sentence-level splits → ChunkModel each with parent_id=parent.chunk_id.
  Returns parent + all children as flat list.

TrialsDocumentBuilder: NOT a chunker. Converts one trials record → one ChunkModel.
  text = f"{brief_title}. Conditions: {', '.join(conditions)}. Interventions: {', '.join(intervention names)}. Eligibility: {eligibility_criteria[:500]}"
  metadata = all structured fields from metadata tagger.
  chunk_index=0, total_chunks=1, strategy="trials_full_document".

ChunkerFactory: get_chunker(strategy: str) → BaseChunker.
  strategy: "fixed"|"recursive"|"semantic"|"hierarchical".
  Raise ValueError for unknown strategy.

## 4.2 pipeline/ingestion/chunking_benchmarker.py
Sample 100 random pubmed records from processed files.
Run all 4 strategies on same records.
Compute per strategy:
  avg_chunk_size_words: mean word_count across all chunks.
  min_chunk_words, max_chunk_words.
  total_chunks_produced: int.
  size_std_dev: float (lower = more consistent sizing).
  avg_coherence_score: for adjacent sentence pairs within each chunk,
    compute cosine similarity — mean across all chunks.
    Use OllamaEmbedder stub if embedder not yet available.
Print ASCII comparison table to stdout.
Save to data/processed/chunking_benchmark.json.

## Validation: scripts/validate_phase4.py
- ChunkerFactory returns correct type for each strategy string.
- ChunkerFactory raises ValueError for "invalid_strategy".
- FixedChunker: all chunks word_count between MIN_CHUNK_WORDS and CHUNK_SIZE_FIXED*1.5.
- RecursiveChunker: no chunk exceeds CHUNK_SIZE_FIXED characters.
- HierarchicalChunker: all children have parent_id matching parent chunk_id.
- All strategies: chunk_id is valid UUID4 (uuid.UUID(chunk_id) parses).
- All strategies: source_id matches input source_id.
- TrialsDocumentBuilder: one trials record → exactly 1 ChunkModel.
- Determinism: chunk same text 3 times with FixedChunker → identical chunk_ids and text.
- chunking_benchmark.json exists with all 4 strategy keys.
Unit tests in tests/unit/test_chunkers.py:
  test_fixed_overlap: consecutive chunks share ~CHUNK_OVERLAP tokens.
  test_hierarchical_parent_child: parent chunk_id == child parent_id.
  test_chunk_model_fields: all required fields present and correct types.
