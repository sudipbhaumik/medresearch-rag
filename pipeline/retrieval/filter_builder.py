"""FilterBuilder — converts plain dicts into Qdrant Filter objects.

Supports eq (MatchValue), gte/lte/gt/lt (Range), in (MatchAny).

Usage::

    filt = FilterBuilder.build({"disease_category": "diabetes",
                                "publication_year": {"gte": 2020}})
    results = client.search(..., query_filter=filt)
"""

from __future__ import annotations

from typing import Any, Optional

from qdrant_client.models import (
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    Range,
)

_ALLOWED_FIELDS: frozenset[str] = frozenset(
    {
        "disease_category",
        "publication_year",
        "has_drug_mention",
        "is_recruiting",
        "phase_numeric",
        "intervention_types",
    }
)

_RANGE_OPS: frozenset[str] = frozenset({"gte", "lte", "gt", "lt"})


class FilterBuilder:
    """Stateless builder — all methods are class methods."""

    @classmethod
    def validate_filters(cls, filters: dict[str, Any]) -> None:
        """Raise ValueError if any key is not in the allowed list."""
        for key in filters:
            if key not in _ALLOWED_FIELDS:
                raise ValueError(
                    f"Invalid filter field: '{key}'. "
                    f"Allowed: {sorted(_ALLOWED_FIELDS)}"
                )

    @classmethod
    def build(cls, filters: Optional[dict[str, Any]]) -> Optional[Filter]:
        """Convert a plain dict into a Qdrant Filter.

        Supported formats::

            {"disease_category": "diabetes"}                   # eq
            {"publication_year": {"gte": 2020}}                # range
            {"has_drug_mention": ["True", "False"]}            # in (MatchAny)
        """
        if not filters:
            return None

        cls.validate_filters(filters)
        conditions: list[FieldCondition] = []

        for field, spec in filters.items():
            condition = cls._build_condition(field, spec)
            if condition is not None:
                conditions.append(condition)

        if not conditions:
            return None
        return Filter(must=conditions)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @classmethod
    def _build_condition(
        cls, field: str, spec: Any
    ) -> Optional[FieldCondition]:
        if isinstance(spec, list):
            # MatchAny — list of values
            return FieldCondition(key=field, match=MatchAny(any=spec))

        if isinstance(spec, dict):
            # Range — {"gte": v, "lte": v, ...}
            range_kwargs: dict[str, Any] = {}
            for op, val in spec.items():
                if op in _RANGE_OPS:
                    range_kwargs[op] = val
            return FieldCondition(key=field, range=Range(**range_kwargs))

        # Scalar — MatchValue (eq)
        return FieldCondition(key=field, match=MatchValue(value=spec))
