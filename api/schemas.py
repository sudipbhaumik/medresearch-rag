"""Pydantic v2 request/response schemas for the RAG service API."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field

from pipeline.retrieval.models import RetrievalResult


# ---------------------------------------------------------------------------
# POST /retrieve
# ---------------------------------------------------------------------------


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Natural language search query")
    top_k: int = Field(default=5, ge=1, le=50, description="Number of results to return")
    filters: Optional[dict[str, Any]] = Field(default=None, description="Metadata filters")
    strategy: Optional[str] = Field(
        default=None,
        description="Force a transformation strategy: direct | hyde | multi_query | expand",
    )
    alpha: float = Field(default=0.5, ge=0.0, le=1.0, description="Dense/sparse fusion weight")


class RetrieveResponse(BaseModel):
    query: str
    results: list[RetrievalResult]
    strategy_used: Optional[str] = None
    result_count: int


# ---------------------------------------------------------------------------
# POST /kg/query
# ---------------------------------------------------------------------------


class KGQueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Natural language graph question")


class KGQueryResponse(BaseModel):
    question: str
    result_text: str
    records: list[dict[str, Any]]


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------


class HealthComponent(BaseModel):
    status: str  # "ok" | "error"
    detail: Optional[str] = None


class HealthResponse(BaseModel):
    status: str  # "ok" | "degraded" | "error"
    qdrant: HealthComponent
    neo4j: HealthComponent
    ollama: HealthComponent
