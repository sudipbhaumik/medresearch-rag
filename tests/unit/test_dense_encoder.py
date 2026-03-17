"""Unit tests for pipeline/ingestion/dense_encoder.py.

Run with:
    pytest tests/unit/test_dense_encoder.py -v
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from config.constants import EMBEDDING_DIM
from pipeline.ingestion.dense_encoder import OllamaEmbedder


def _make_settings(base_url: str = "http://localhost:11434") -> MagicMock:
    settings = MagicMock()
    settings.ollama_base_url = base_url
    settings.ollama_embed_model = "nomic-embed-text"
    return settings


def _fake_embedding(text: str) -> list[float]:
    """Return a deterministic fake 768-dim embedding."""
    seed = sum(ord(c) for c in text)
    return [float((seed + i) % 1000) / 1000.0 for i in range(EMBEDDING_DIM)]


@pytest.fixture
def embedder() -> OllamaEmbedder:
    return OllamaEmbedder(settings=_make_settings())


def test_embed_dimensions(embedder: OllamaEmbedder) -> None:
    """embed() output must have length == EMBEDDING_DIM (768)."""

    async def _run() -> list[float]:
        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_response = MagicMock()
            mock_response.raise_for_status = MagicMock()
            mock_response.json.return_value = {
                "embedding": _fake_embedding("test medical text")
            }
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_cls.return_value = mock_client

            return await embedder.embed("test medical text")

    result = asyncio.run(_run())
    assert len(result) == EMBEDDING_DIM, (
        f"Expected {EMBEDDING_DIM}-dim embedding, got {len(result)}"
    )
    assert all(isinstance(v, float) for v in result), "All values must be float"


def test_embed_batch_consistency(embedder: OllamaEmbedder) -> None:
    """embed_batch(['text']) must match [embed('text')] within tolerance 1e-6."""
    text = "medical research text"
    fake_vec = _fake_embedding(text)

    async def _run() -> tuple[list[float], list[list[float]]]:
        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_response = MagicMock()
            mock_response.raise_for_status = MagicMock()
            mock_response.json.return_value = {"embedding": fake_vec}
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_cls.return_value = mock_client

            single = await embedder.embed(text)
            batch = await embedder.embed_batch([text])
        return single, batch

    single, batch = asyncio.run(_run())
    assert len(batch) == 1, "embed_batch(['text']) must return list of length 1"
    for a, b in zip(single, batch[0]):
        assert abs(a - b) < 1e-6, (
            f"Mismatch: single={a}, batch={b}, diff={abs(a-b)}"
        )
