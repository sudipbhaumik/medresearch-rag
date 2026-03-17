"""Qdrant collection and index configuration — dataclasses, no raw dicts.

All collection configs live here so every phase can import a single source of truth.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from qdrant_client.models import (
    Distance,
    PayloadSchemaType,
    SparseIndexParams,
    SparseVectorParams,
    VectorParams,
)

from config.constants import (
    EMBEDDING_DIM,
    PUBMED_COLLECTION,
    TRIALS_COLLECTION,
)


# ---------------------------------------------------------------------------
# Collection config
# ---------------------------------------------------------------------------


@dataclass
class CollectionConfig:
    """Qdrant collection creation parameters."""

    name: str
    vector_size: int
    distance: Distance
    on_disk: bool = False
    hnsw_m: int = 16
    hnsw_ef_construct: int = 100

    def dense_vectors_config(self) -> dict[str, VectorParams]:
        """Return vectors_config dict (dense named vector only).

        Used as the ``vectors_config`` argument to ``client.create_collection()``.
        """
        return {
            "dense": VectorParams(
                size=self.vector_size,
                distance=self.distance,
                on_disk=self.on_disk,
            )
        }

    def sparse_vectors_config(self) -> dict[str, SparseVectorParams]:
        """Return sparse_vectors_config dict (sparse named vector only).

        Used as the ``sparse_vectors_config`` argument to ``client.create_collection()``.
        """
        return {
            "sparse": SparseVectorParams(
                index=SparseIndexParams(full_scan_threshold=10000),
            )
        }

    def vectors_config(self) -> dict[str, VectorParams | SparseVectorParams]:
        """Return a combined dict with both 'dense' and 'sparse' entries for inspection."""
        return {**self.dense_vectors_config(), **self.sparse_vectors_config()}


PUBMED_COLLECTION_CONFIG = CollectionConfig(
    name=PUBMED_COLLECTION,
    vector_size=EMBEDDING_DIM,
    distance=Distance.COSINE,
)

TRIALS_COLLECTION_CONFIG = CollectionConfig(
    name=TRIALS_COLLECTION,
    vector_size=EMBEDDING_DIM,
    distance=Distance.COSINE,
)

ALL_COLLECTION_CONFIGS: list[CollectionConfig] = [
    PUBMED_COLLECTION_CONFIG,
    TRIALS_COLLECTION_CONFIG,
]


# ---------------------------------------------------------------------------
# Payload indexes
# ---------------------------------------------------------------------------


@dataclass
class PayloadIndex:
    """Payload field index configuration for a Qdrant collection."""

    field_name: str
    field_type: PayloadSchemaType


PUBMED_INDEXES: list[PayloadIndex] = [
    PayloadIndex("disease_category", PayloadSchemaType.KEYWORD),
    PayloadIndex("publication_year", PayloadSchemaType.INTEGER),
    PayloadIndex("has_drug_mention", PayloadSchemaType.BOOL),
]

TRIALS_INDEXES: list[PayloadIndex] = [
    PayloadIndex("is_recruiting", PayloadSchemaType.BOOL),
    PayloadIndex("phase_numeric", PayloadSchemaType.INTEGER),
    PayloadIndex("intervention_types", PayloadSchemaType.KEYWORD),
]

COLLECTION_INDEXES: dict[str, list[PayloadIndex]] = {
    PUBMED_COLLECTION: PUBMED_INDEXES,
    TRIALS_COLLECTION: TRIALS_INDEXES,
}
