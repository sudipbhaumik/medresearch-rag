"""Unit tests for pipeline/ingestion/chunkers.py.

Run with:
    pytest tests/unit/test_chunkers.py -v
"""

from __future__ import annotations

import uuid

import pytest

from pipeline.ingestion.chunkers import (
    ChunkModel,
    ChunkerFactory,
    FixedChunker,
    HierarchicalChunker,
    RecursiveChunker,
    TrialsDocumentBuilder,
)
from config.constants import CHUNK_OVERLAP, CHUNK_SIZE_FIXED
from pipeline.ingestion.chunkers import _TIKTOKEN_ENCODING

_SAMPLE_TEXT = (
    "Diabetes mellitus is a chronic metabolic disorder characterized by elevated blood glucose. "
    "It affects millions worldwide and leads to serious complications including cardiovascular disease. "
    "Type 2 diabetes is associated with insulin resistance and relative insulin deficiency. "
    "Lifestyle interventions such as diet and exercise can reduce the risk of progression. "
    "Pharmacological treatments include metformin, sulfonylureas, and GLP-1 receptor agonists. "
    "Regular monitoring of HbA1c levels is essential for long-term management."
)

_META = {"disease_category": "diabetes", "publication_year": 2022}
_SOURCE_ID = "pmid_test_001"


# ---------------------------------------------------------------------------
# test_fixed_overlap
# ---------------------------------------------------------------------------


def test_fixed_overlap() -> None:
    """Consecutive FixedChunker chunks share approximately CHUNK_OVERLAP tokens."""
    chunker = FixedChunker()
    # Use a longer text to guarantee ≥ 2 chunks
    long_text = (_SAMPLE_TEXT + " ") * 20
    chunks = chunker.chunk(long_text, _META, _SOURCE_ID)

    if len(chunks) < 2:
        pytest.skip("Text too short to produce 2 chunks at this CHUNK_SIZE_FIXED")

    tokens_0 = _TIKTOKEN_ENCODING.encode(chunks[0].text)
    tokens_1 = _TIKTOKEN_ENCODING.encode(chunks[1].text)

    # The last CHUNK_OVERLAP tokens of chunk 0 should appear at the start of chunk 1
    overlap_tokens = tokens_0[-CHUNK_OVERLAP:]
    start_tokens = tokens_1[: len(overlap_tokens)]
    assert overlap_tokens == start_tokens, (
        f"Expected overlap of ~{CHUNK_OVERLAP} tokens between consecutive chunks"
    )


# ---------------------------------------------------------------------------
# test_hierarchical_parent_child
# ---------------------------------------------------------------------------


def test_hierarchical_parent_child() -> None:
    """HierarchicalChunker: all children have parent_id == parent.chunk_id."""
    chunker = HierarchicalChunker()
    results = chunker.chunk(_SAMPLE_TEXT, _META, _SOURCE_ID)

    assert len(results) >= 2, "Expected at least a parent and one child"

    parent = results[0]
    assert parent.parent_id is None, "Parent chunk must have parent_id=None"

    children = results[1:]
    for child in children:
        assert child.parent_id == parent.chunk_id, (
            f"Child parent_id {child.parent_id!r} != parent chunk_id {parent.chunk_id!r}"
        )


# ---------------------------------------------------------------------------
# test_chunk_model_fields
# ---------------------------------------------------------------------------


def test_chunk_model_fields() -> None:
    """All required ChunkModel fields are present with correct types."""
    chunker = RecursiveChunker()
    chunks = chunker.chunk(_SAMPLE_TEXT, _META, _SOURCE_ID)

    assert chunks, "Expected at least one chunk"
    for chunk in chunks:
        assert isinstance(chunk.chunk_id, str)
        assert isinstance(chunk.text, str)
        assert isinstance(chunk.word_count, int)
        assert isinstance(chunk.char_count, int)
        assert isinstance(chunk.chunk_index, int)
        assert isinstance(chunk.total_chunks, int)
        assert isinstance(chunk.strategy, str)
        assert isinstance(chunk.metadata, dict)
        assert isinstance(chunk.source_id, str)
        assert chunk.word_count == len(chunk.text.split())
        assert chunk.char_count == len(chunk.text)
        assert chunk.source_id == _SOURCE_ID
