"""Query transformation strategies for enhanced retrieval.

QueryRouter — stateless routing (no LLM).
QueryTransformer — LLM-based transformations (expand, HyDE, decompose, stepback).
"""

from __future__ import annotations

import json
import re
from enum import Enum
from typing import Any, Optional

import httpx

from config.constants import LLM_TIMEOUT
from config.settings import Settings
from observability.logger import get_correlation_id, get_logger
from pydantic import BaseModel
from utils.retry import llm_retry

logger = get_logger(__name__)

# LLM calls can take longer than the default on a local Mac CPU
_LLM_CALL_TIMEOUT = max(LLM_TIMEOUT, 90)


# ---------------------------------------------------------------------------
# Enums + models
# ---------------------------------------------------------------------------


class TransformationStrategy(str, Enum):
    DIRECT = "direct"
    HYDE = "hyde"
    MULTI_QUERY = "multi_query"
    EXPAND = "expand"


class TransformedQuery(BaseModel):
    original: str
    strategy: TransformationStrategy
    transformed_queries: list[str]
    hyde_document: Optional[str] = None


# ---------------------------------------------------------------------------
# QueryRouter — no LLM, pure heuristics
# ---------------------------------------------------------------------------


class QueryRouter:
    """Routes a query to the best transformation strategy."""

    _EXPLAIN_TRIGGERS: tuple[str, ...] = (
        "what is",
        "how does",
        "define",
        "explain",
        "describe",
    )
    _MULTI_QUERY_CONNECTORS: tuple[str, ...] = (
        " and ",
        " with ",
        " versus ",
        " vs ",
    )

    @classmethod
    def route(cls, query: str) -> TransformationStrategy:
        """Return the best TransformationStrategy for *query*."""
        word_count = len(query.split())
        q_lower = query.lower()

        if word_count <= 3:
            return TransformationStrategy.EXPAND

        if any(trigger in q_lower for trigger in cls._EXPLAIN_TRIGGERS):
            return TransformationStrategy.HYDE

        if word_count >= 8 and any(c in query for c in cls._MULTI_QUERY_CONNECTORS):
            return TransformationStrategy.MULTI_QUERY

        return TransformationStrategy.DIRECT


# ---------------------------------------------------------------------------
# Minimal inline LLM client (stub — Phase 11 replaces with full agent client)
# ---------------------------------------------------------------------------


class _OllamaLLMClient:
    """Minimal async Ollama /api/generate client for query transformation."""

    def __init__(self, settings: Settings) -> None:
        self._base_url: str = settings.ollama_base_url
        self._model: str = settings.ollama_llm_model

    @llm_retry
    async def generate(self, prompt: str) -> str:
        url = f"{self._base_url}/api/generate"
        payload: dict[str, Any] = {
            "model": self._model,
            "prompt": prompt,
            "stream": False,
        }
        async with httpx.AsyncClient(timeout=_LLM_CALL_TIMEOUT) as client:
            response = await client.post(url, json=payload)
            response.raise_for_status()
            return response.json().get("response", "").strip()


def _parse_json_array(text: str) -> list[str]:
    """Extract the first JSON array from *text*, return [] on failure."""
    # Find the first [ ... ] block
    match = re.search(r"\[.*?\]", text, re.DOTALL)
    if not match:
        return []
    try:
        parsed = json.loads(match.group())
        if isinstance(parsed, list):
            return [str(s).strip() for s in parsed if str(s).strip()]
    except json.JSONDecodeError:
        pass
    return []


# ---------------------------------------------------------------------------
# QueryTransformer
# ---------------------------------------------------------------------------


class QueryTransformer:
    """Transforms medical queries using LLM-backed strategies."""

    def __init__(self, settings: Settings, llm_client: Optional[Any] = None) -> None:
        self._settings = settings
        self._llm: _OllamaLLMClient = llm_client or _OllamaLLMClient(settings)

    async def expand_query(self, query: str) -> list[str]:
        """Return [original] + 2 synonym variants.

        Falls back to [original] on JSON parse error.
        """
        prompt = (
            f"Generate 2 medical synonym queries for: '{query}'. "
            "Return JSON array of 2 strings only. No explanation."
        )
        try:
            response = await self._llm.generate(prompt)
            variants = _parse_json_array(response)
            # Take at most 2 variants
            variants = [v for v in variants if v and v.lower() != query.lower()][:2]
        except Exception as exc:
            logger.warning(
                f'{{"event":"expand_query_fallback","error":"{exc}",'
                f'"correlation_id":"{get_correlation_id()}"}}'
            )
            variants = []

        return [query] + variants

    async def generate_hyde(self, query: str) -> str:
        """Generate a hypothetical document sentence for HyDE retrieval."""
        prompt = (
            f"Write one sentence that would appear in a medical research paper "
            f"answering: '{query}'. Be factual."
        )
        try:
            return await self._llm.generate(prompt)
        except Exception as exc:
            logger.warning(
                f'{{"event":"hyde_fallback","error":"{exc}",'
                f'"correlation_id":"{get_correlation_id()}"}}'
            )
            return query

    async def decompose_query(self, query: str) -> list[str]:
        """Return 3 rephrasings of *query* for multi-query retrieval."""
        prompt = (
            f"Rephrase this medical query 3 different ways for search. "
            f"Return JSON array of 3 strings only: '{query}'"
        )
        try:
            response = await self._llm.generate(prompt)
            variants = _parse_json_array(response)
            variants = [v for v in variants if v][:3]
            if len(variants) < 3:
                variants += [query] * (3 - len(variants))
            return variants
        except Exception as exc:
            logger.warning(
                f'{{"event":"decompose_fallback","error":"{exc}",'
                f'"correlation_id":"{get_correlation_id()}"}}'
            )
            return [query]

    async def stepback_query(self, query: str) -> str:
        """Return a broader, more general version of *query*."""
        prompt = (
            f"Make this medical query more general for broader retrieval: '{query}'. "
            "Return only the general query."
        )
        try:
            return await self._llm.generate(prompt)
        except Exception as exc:
            logger.warning(
                f'{{"event":"stepback_fallback","error":"{exc}",'
                f'"correlation_id":"{get_correlation_id()}"}}'
            )
            return query
