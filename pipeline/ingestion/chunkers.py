"""Chunking strategies for medical research documents.

Four strategies + a trials document builder + a factory.

All chunkers return list[ChunkModel] — pure functions with no side effects.
"""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from typing import Any, Optional

import numpy as np
import tiktoken
from langchain.text_splitter import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

from config.constants import (
    CHUNK_OVERLAP,
    CHUNK_SIZE_FIXED,
    MIN_CHUNK_WORDS,
    SEMANTIC_SPLIT_THRESHOLD,
)


# ---------------------------------------------------------------------------
# ChunkModel
# ---------------------------------------------------------------------------


class ChunkModel(BaseModel):
    """A single chunk produced by any chunking strategy."""

    chunk_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    text: str
    word_count: int
    char_count: int
    chunk_index: int
    total_chunks: int
    strategy: str
    metadata: dict[str, Any]
    parent_id: Optional[str] = None
    source_id: str


_CHUNK_NS = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")  # UUID namespace for chunks


def _deterministic_id(source_id: str, strategy: str, chunk_index: int, text: str) -> str:
    """Return a stable UUID5 derived from the chunk's content.

    Using UUID5 (name-based SHA-1) ensures the same input always produces
    the same chunk_id, enabling idempotent upserts into Qdrant.
    """
    name = f"{source_id}:{strategy}:{chunk_index}:{text[:200]}"
    return str(uuid.uuid5(_CHUNK_NS, name))


def _make_chunk(
    text: str,
    chunk_index: int,
    total_chunks: int,
    strategy: str,
    metadata: dict[str, Any],
    source_id: str,
    parent_id: Optional[str] = None,
    chunk_id: Optional[str] = None,
) -> ChunkModel:
    """Convenience constructor for ChunkModel."""
    return ChunkModel(
        chunk_id=chunk_id or _deterministic_id(source_id, strategy, chunk_index, text),
        text=text,
        word_count=len(text.split()),
        char_count=len(text),
        chunk_index=chunk_index,
        total_chunks=total_chunks,
        strategy=strategy,
        metadata=metadata,
        parent_id=parent_id,
        source_id=source_id,
    )


# ---------------------------------------------------------------------------
# Base
# ---------------------------------------------------------------------------


class BaseChunker(ABC):
    """Abstract base class for all chunking strategies."""

    @abstractmethod
    def chunk(
        self,
        text: str,
        metadata: dict[str, Any],
        source_id: str,
    ) -> list[ChunkModel]:
        """Split *text* into chunks and return them as a list of ChunkModel."""


# ---------------------------------------------------------------------------
# FixedChunker
# ---------------------------------------------------------------------------

_TIKTOKEN_ENCODING = tiktoken.get_encoding("cl100k_base")


class FixedChunker(BaseChunker):
    """Token-based fixed-size chunking via tiktoken (cl100k_base).

    Splits the token sequence into windows of CHUNK_SIZE_FIXED tokens
    with CHUNK_OVERLAP token overlap, then decodes each window back to text.
    """

    def chunk(
        self,
        text: str,
        metadata: dict[str, Any],
        source_id: str,
    ) -> list[ChunkModel]:
        tokens = _TIKTOKEN_ENCODING.encode(text)
        if not tokens:
            return []

        windows: list[list[int]] = []
        start = 0
        while start < len(tokens):
            end = start + CHUNK_SIZE_FIXED
            windows.append(tokens[start:end])
            if end >= len(tokens):
                break
            start += CHUNK_SIZE_FIXED - CHUNK_OVERLAP

        total = len(windows)
        chunks: list[ChunkModel] = []
        for i, window in enumerate(windows):
            chunk_text = _TIKTOKEN_ENCODING.decode(window)
            chunks.append(
                _make_chunk(
                    text=chunk_text,
                    chunk_index=i,
                    total_chunks=total,
                    strategy="fixed",
                    metadata=metadata,
                    source_id=source_id,
                )
            )
        return chunks


# ---------------------------------------------------------------------------
# RecursiveChunker
# ---------------------------------------------------------------------------


class RecursiveChunker(BaseChunker):
    """Character-based recursive chunking via LangChain RecursiveCharacterTextSplitter."""

    _splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", " "],
        chunk_size=CHUNK_SIZE_FIXED,
        chunk_overlap=CHUNK_OVERLAP,
    )

    def chunk(
        self,
        text: str,
        metadata: dict[str, Any],
        source_id: str,
    ) -> list[ChunkModel]:
        splits = self._splitter.split_text(text)
        if not splits:
            return []
        total = len(splits)
        return [
            _make_chunk(
                text=t,
                chunk_index=i,
                total_chunks=total,
                strategy="recursive",
                metadata=metadata,
                source_id=source_id,
            )
            for i, t in enumerate(splits)
        ]


# ---------------------------------------------------------------------------
# OllamaEmbedder stub (used by SemanticChunker + benchmarker until Phase 6)
# ---------------------------------------------------------------------------


class _OllamaEmbedderStub:
    """Lightweight stub that returns deterministic random 768-dim embeddings.

    Replaced by the real OllamaEmbedder in Phase 6.
    """

    def embed(self, texts: list[str]) -> list[list[float]]:
        results: list[list[float]] = []
        for text in texts:
            rng = np.random.default_rng(hash(text) % (2**32))
            vec = rng.random(768).tolist()
            results.append(vec)
        return results


def _get_embedder() -> _OllamaEmbedderStub:
    """Return the embedder instance (stub until Phase 6 builds the real one)."""
    try:
        from pipeline.ingestion.ollama_embedder import OllamaEmbedder  # type: ignore
        from config.settings import get_settings
        return OllamaEmbedder(settings=get_settings())
    except ImportError:
        return _OllamaEmbedderStub()


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    va = np.array(a, dtype=np.float32)
    vb = np.array(b, dtype=np.float32)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    if denom == 0:
        return 0.0
    return float(np.dot(va, vb) / denom)


# ---------------------------------------------------------------------------
# SemanticChunker
# ---------------------------------------------------------------------------


class SemanticChunker(BaseChunker):
    """Sentence-boundary chunking driven by embedding similarity.

    Starts a new chunk where cosine similarity between adjacent
    sentence embeddings drops below SEMANTIC_SPLIT_THRESHOLD.
    """

    def __init__(self) -> None:
        self._embedder = _get_embedder()

    def chunk(
        self,
        text: str,
        metadata: dict[str, Any],
        source_id: str,
    ) -> list[ChunkModel]:
        # Split into sentences
        sentences = [s.strip() for s in text.split(". ") if s.strip()]
        if not sentences:
            return []

        if len(sentences) == 1:
            return [
                _make_chunk(
                    text=sentences[0],
                    chunk_index=0,
                    total_chunks=1,
                    strategy="semantic",
                    metadata=metadata,
                    source_id=source_id,
                )
            ]

        embeddings = self._embedder.embed(sentences)

        # Group sentences into chunks based on similarity threshold
        groups: list[list[str]] = [[sentences[0]]]
        for i in range(1, len(sentences)):
            sim = _cosine_similarity(embeddings[i - 1], embeddings[i])
            if sim < SEMANTIC_SPLIT_THRESHOLD:
                groups.append([sentences[i]])
            else:
                groups[-1].append(sentences[i])

        total = len(groups)
        return [
            _make_chunk(
                text=". ".join(group),
                chunk_index=i,
                total_chunks=total,
                strategy="semantic",
                metadata=metadata,
                source_id=source_id,
            )
            for i, group in enumerate(groups)
        ]


# ---------------------------------------------------------------------------
# HierarchicalChunker
# ---------------------------------------------------------------------------


class HierarchicalChunker(BaseChunker):
    """Parent (full text) + children (sentence-level) flat list.

    All children have parent_id == parent.chunk_id.
    """

    def chunk(
        self,
        text: str,
        metadata: dict[str, Any],
        source_id: str,
    ) -> list[ChunkModel]:
        # Sentence splits for children
        sentences = [s.strip() for s in text.split(". ") if s.strip()]
        total_children = len(sentences)

        # Parent — single chunk covering full text
        parent = _make_chunk(
            text=text,
            chunk_index=0,
            total_chunks=1 + total_children,
            strategy="hierarchical",
            metadata=metadata,
            source_id=source_id,
        )

        children = [
            _make_chunk(
                text=sent,
                chunk_index=i + 1,
                total_chunks=1 + total_children,
                strategy="hierarchical",
                metadata=metadata,
                source_id=source_id,
                parent_id=parent.chunk_id,
            )
            for i, sent in enumerate(sentences)
        ]

        return [parent] + children


# ---------------------------------------------------------------------------
# TrialsDocumentBuilder
# ---------------------------------------------------------------------------


class TrialsDocumentBuilder:
    """Converts a single ClinicalTrials record into exactly one ChunkModel.

    Not a chunker — does not inherit from BaseChunker.
    """

    def build(self, record: dict[str, Any]) -> ChunkModel:
        """Return a single ChunkModel representing the full trials document."""
        conditions = record.get("conditions") or []
        interventions = record.get("interventions") or []
        # Extract intervention names (handle both str and dict)
        intervention_names: list[str] = []
        for item in interventions:
            if isinstance(item, dict):
                name = item.get("name") or item.get("intervention_name") or str(item)
                intervention_names.append(name)
            else:
                intervention_names.append(str(item))

        eligibility = record.get("eligibility_criteria") or ""
        text = (
            f"{record.get('brief_title', '')}. "
            f"Conditions: {', '.join(conditions)}. "
            f"Interventions: {', '.join(intervention_names)}. "
            f"Eligibility: {eligibility[:500]}"
        )

        # Metadata: all structured fields from the metadata tagger
        meta_fields = (
            "nct_id", "phase", "phase_numeric", "status", "is_recruiting",
            "has_results", "duration_days", "country_count", "intervention_types",
            "disease_category", "start_date", "completion_date", "enrollment",
        )
        metadata: dict[str, Any] = {k: record.get(k) for k in meta_fields}

        source_id = record.get("nct_id", "")
        return _make_chunk(
            text=text,
            chunk_index=0,
            total_chunks=1,
            strategy="trials_full_document",
            metadata=metadata,
            source_id=source_id,
        )


# ---------------------------------------------------------------------------
# ChunkerFactory
# ---------------------------------------------------------------------------

_STRATEGY_MAP: dict[str, type[BaseChunker]] = {
    "fixed": FixedChunker,
    "recursive": RecursiveChunker,
    "semantic": SemanticChunker,
    "hierarchical": HierarchicalChunker,
}


class ChunkerFactory:
    """Returns the correct BaseChunker subclass for a given strategy string."""

    @staticmethod
    def get_chunker(strategy: str) -> BaseChunker:
        """Return an instance of the chunker for *strategy*.

        Raises:
            ValueError: if *strategy* is not one of fixed/recursive/semantic/hierarchical.
        """
        cls = _STRATEGY_MAP.get(strategy)
        if cls is None:
            raise ValueError(
                f"Unknown chunking strategy {strategy!r}. "
                f"Valid strategies: {sorted(_STRATEGY_MAP)}"
            )
        return cls()
