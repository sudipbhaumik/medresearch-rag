"""Ollama dense embedder — async HTTP calls to nomic-embed-text (768-dim).

Uses httpx.AsyncClient with llm_retry for resilience.
embed_batch() limits concurrency via asyncio.Semaphore(4).
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx

from config.constants import EMBED_BATCH_SIZE, EMBEDDING_DIM, EXTERNAL_API_TIMEOUT
from config.settings import Settings
from observability.logger import get_correlation_id, get_logger
from utils.retry import llm_retry

logger = get_logger(__name__)


class OllamaEmbedder:
    """Async embedder that calls Ollama's /api/embeddings endpoint."""

    def __init__(self, settings: Settings) -> None:
        self._base_url: str = settings.ollama_base_url
        self._model: str = settings.ollama_embed_model

    # ------------------------------------------------------------------
    # Single embed
    # ------------------------------------------------------------------

    @llm_retry
    async def embed(self, text: str) -> list[float]:
        """Embed *text* and return a 768-dim float vector.

        Raises:
            ValueError: if the returned embedding length != EMBEDDING_DIM.
        """
        url = f"{self._base_url}/api/embeddings"
        payload: dict[str, Any] = {"model": self._model, "prompt": text}

        async with httpx.AsyncClient(timeout=EXTERNAL_API_TIMEOUT) as client:
            response = await client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()

        embedding: list[float] = data["embedding"]
        if len(embedding) != EMBEDDING_DIM:
            raise ValueError(
                f"Expected embedding dim {EMBEDDING_DIM}, got {len(embedding)}"
            )
        return embedding

    # ------------------------------------------------------------------
    # Batch embed
    # ------------------------------------------------------------------

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts in batches of EMBED_BATCH_SIZE.

        Limits concurrency to 4 simultaneous Ollama calls via Semaphore.
        Logs per-batch timing.
        """
        semaphore = asyncio.Semaphore(4)
        all_embeddings: list[list[float]] = []

        for batch_idx, batch_start in enumerate(range(0, len(texts), EMBED_BATCH_SIZE)):
            batch = texts[batch_start: batch_start + EMBED_BATCH_SIZE]
            t0 = time.monotonic()

            async def _embed_with_sem(t: str) -> list[float]:
                async with semaphore:
                    return await self.embed(t)

            embeddings = await asyncio.gather(*[_embed_with_sem(t) for t in batch])
            all_embeddings.extend(embeddings)

            latency_ms = int((time.monotonic() - t0) * 1000)
            avg_latency = latency_ms / len(batch) if batch else 0
            logger.info(
                f'{{"event":"embed_batch","batch_index":{batch_idx},'
                f'"batch_size":{len(batch)},"latency_ms":{latency_ms},'
                f'"avg_latency_per_text":{avg_latency:.1f},'
                f'"correlation_id":"{get_correlation_id()}"}}'
            )

        return list(all_embeddings)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def verify_dimensions(self, embedding: list[float]) -> bool:
        """Return True if embedding has the expected EMBEDDING_DIM length."""
        return len(embedding) == EMBEDDING_DIM
