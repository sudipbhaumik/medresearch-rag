"""Unit tests for pipeline/ingestion/sparse_encoder.py.

Run with:
    pytest tests/unit/test_sparse_encoder.py -v
"""

from __future__ import annotations

import os
import tempfile

import pytest

from pipeline.ingestion.sparse_encoder import BM25Encoder


_CORPUS = [
    "diabetes mellitus insulin resistance type 2",
    "hypertension blood pressure cardiovascular disease",
    "metformin glycated hemoglobin HbA1c treatment",
    "cancer tumor malignant chemotherapy radiation",
    "alzheimer dementia cognitive impairment neuron",
]


@pytest.fixture
def fitted_encoder() -> BM25Encoder:
    enc = BM25Encoder()
    enc.fit(_CORPUS)
    return enc


def test_encode_returns_dict(fitted_encoder: BM25Encoder) -> None:
    """encode() output is dict[str, float] with non-negative scores."""
    result = fitted_encoder.encode("diabetes insulin resistance")
    assert isinstance(result, dict), "encode() must return a dict"
    for term, score in result.items():
        assert isinstance(term, str)
        assert isinstance(score, float)
        assert score >= 0.0


def test_tokenize_removes_stopwords() -> None:
    """'the patient had' should not produce 'the' as a token."""
    enc = BM25Encoder()
    tokens = enc._tokenize("the patient had")
    assert "the" not in tokens, "'the' is a stopword and must be removed"


def test_save_load_roundtrip(fitted_encoder: BM25Encoder) -> None:
    """fit → save → load → encode produces identical output."""
    text = "diabetes insulin treatment"
    original_result = fitted_encoder.encode(text)

    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
        path = f.name

    try:
        fitted_encoder.save(path)
        loaded = BM25Encoder.load(path)
        loaded_result = loaded.encode(text)
    finally:
        os.unlink(path)

    assert original_result == loaded_result, (
        "encode() output must be identical after save/load roundtrip"
    )
