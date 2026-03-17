"""Chunking benchmarker — compare all 4 strategies on 100 sampled PubMed records.

Output:
  - ASCII comparison table to stdout
  - data/processed/chunking_benchmark.json

Usage:
    python -m pipeline.ingestion.chunking_benchmarker
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

# Ensure project root is on sys.path when run as a script
_ROOT_INIT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT_INIT) not in sys.path:
    sys.path.insert(0, str(_ROOT_INIT))
from pathlib import Path
from typing import Any

import numpy as np

from config.constants import DISEASE_CATEGORIES
from pipeline.ingestion.chunkers import (
    BaseChunker,
    ChunkModel,
    ChunkerFactory,
    _cosine_similarity,
    _get_embedder,
)

_ROOT = Path(__file__).resolve().parent.parent.parent
_PROC_PUBMED = _ROOT / "data" / "processed" / "pubmed"
_BENCHMARK_PATH = _ROOT / "data" / "processed" / "chunking_benchmark.json"
_SAMPLE_SIZE = 100
_STRATEGIES = ["fixed", "recursive", "semantic", "hierarchical"]


def _load_sample_records(n: int = _SAMPLE_SIZE) -> list[dict[str, Any]]:
    """Load *n* random PubMed records from all processed category files."""
    all_records: list[dict[str, Any]] = []
    for cat in DISEASE_CATEGORIES:
        path = _PROC_PUBMED / f"{cat}.json"
        if path.exists():
            try:
                records = json.loads(path.read_text())
                all_records.extend(records)
            except Exception:
                pass
    random.seed(42)
    return random.sample(all_records, min(n, len(all_records)))


def _coherence_score(chunks: list[ChunkModel], embedder: Any) -> float:
    """Mean cosine similarity between adjacent sentence pairs within each chunk."""
    similarities: list[float] = []
    for chunk in chunks:
        sentences = [s.strip() for s in chunk.text.split(". ") if s.strip()]
        if len(sentences) < 2:
            continue
        embeddings = embedder.embed(sentences)
        for i in range(len(sentences) - 1):
            similarities.append(_cosine_similarity(embeddings[i], embeddings[i + 1]))
    return float(np.mean(similarities)) if similarities else 0.0


def _benchmark_strategy(
    strategy: str,
    records: list[dict[str, Any]],
    embedder: Any,
) -> dict[str, Any]:
    """Run one strategy over all records and return metric dict."""
    chunker: BaseChunker = ChunkerFactory.get_chunker(strategy)
    all_chunks: list[ChunkModel] = []
    for rec in records:
        text = rec.get("abstract") or rec.get("title") or ""
        if not text:
            continue
        source_id = rec.get("pmid", "")
        metadata = {k: rec.get(k) for k in ("disease_category", "publication_year")}
        all_chunks.extend(chunker.chunk(text, metadata, source_id))

    if not all_chunks:
        return {
            "avg_chunk_size_words": 0.0,
            "min_chunk_words": 0,
            "max_chunk_words": 0,
            "total_chunks_produced": 0,
            "size_std_dev": 0.0,
            "avg_coherence_score": 0.0,
        }

    word_counts = [c.word_count for c in all_chunks]
    avg_words = float(np.mean(word_counts))
    std_dev = float(np.std(word_counts))
    coherence = _coherence_score(all_chunks, embedder)

    return {
        "avg_chunk_size_words": round(avg_words, 2),
        "min_chunk_words": int(min(word_counts)),
        "max_chunk_words": int(max(word_counts)),
        "total_chunks_produced": len(all_chunks),
        "size_std_dev": round(std_dev, 2),
        "avg_coherence_score": round(coherence, 4),
    }


def _print_table(results: dict[str, dict[str, Any]]) -> None:
    """Print an ASCII comparison table of strategy metrics."""
    metrics = [
        "avg_chunk_size_words",
        "min_chunk_words",
        "max_chunk_words",
        "total_chunks_produced",
        "size_std_dev",
        "avg_coherence_score",
    ]
    col_w = 22
    strat_w = 20

    header = f"{'Strategy':<{strat_w}}" + "".join(f"{m:<{col_w}}" for m in metrics)
    sep = "-" * len(header)
    print(f"\n{sep}")
    print("  CHUNKING STRATEGY BENCHMARK")
    print(sep)
    print(header)
    print(sep)
    for strategy in _STRATEGIES:
        row = results.get(strategy, {})
        vals = "".join(f"{str(row.get(m, 'N/A')):<{col_w}}" for m in metrics)
        print(f"{strategy:<{strat_w}}{vals}")
    print(sep + "\n")


def run_benchmark() -> dict[str, Any]:
    """Run the full benchmark and return the results dict."""
    records = _load_sample_records()
    embedder = _get_embedder()

    results: dict[str, Any] = {}
    for strategy in _STRATEGIES:
        print(f"  Benchmarking strategy: {strategy} ...")
        results[strategy] = _benchmark_strategy(strategy, records, embedder)

    _print_table(results)

    _BENCHMARK_PATH.parent.mkdir(parents=True, exist_ok=True)
    _BENCHMARK_PATH.write_text(json.dumps(results, indent=2))
    print(f"Benchmark saved to {_BENCHMARK_PATH}")
    return results


if __name__ == "__main__":
    run_benchmark()
