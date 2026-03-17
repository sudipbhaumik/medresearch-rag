"""Shared retrieval models for medresearch-rag.

Import these from here across all retrieval files — single source of truth.
"""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, field_validator

# ---------------------------------------------------------------------------
# Allowed filter fields
# ---------------------------------------------------------------------------
_ALLOWED_FILTER_FIELDS: frozenset[str] = frozenset(
    {
        "disease_category",
        "publication_year",
        "has_drug_mention",
        "is_recruiting",
        "phase_numeric",
        "intervention_types",
    }
)


class RetrievalResult(BaseModel):
    """A single retrieved chunk with scoring metadata."""

    chunk_id: str
    text: str
    score: float
    metadata: dict[str, Any]
    source: Literal["dense", "sparse", "hybrid"]
    rank: Optional[int] = None
    rerank_score: Optional[float] = None
    pre_rerank_score: Optional[float] = None


class FilterSpec(BaseModel):
    """A single metadata filter condition."""

    field: str
    operator: Literal["eq", "gte", "lte", "in"]
    value: Any

    @field_validator("field")
    @classmethod
    def _validate_field(cls, v: str) -> str:
        if v not in _ALLOWED_FILTER_FIELDS:
            raise ValueError(
                f"Filter field '{v}' is not allowed. "
                f"Allowed: {sorted(_ALLOWED_FILTER_FIELDS)}"
            )
        return v
