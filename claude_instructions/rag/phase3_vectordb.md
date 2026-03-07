# Phase 3 — Vector DB Setup

## 3.1 config/qdrant_schema.py
Dataclasses (not dicts) for collection configs.
Use qdrant_client.models for all objects — no raw dicts.

CollectionConfig dataclass:
  name: str, vector_size: int, distance: Distance, on_disk: bool=False
  hnsw_m: int=16, hnsw_ef_construct: int=100

PUBMED_COLLECTION_CONFIG = CollectionConfig(name=PUBMED_COLLECTION, vector_size=768, distance=Distance.COSINE)
TRIALS_COLLECTION_CONFIG = CollectionConfig(name=TRIALS_COLLECTION, vector_size=768, distance=Distance.COSINE)

PayloadIndex dataclass: field_name: str, field_type: PayloadSchemaType
PUBMED_INDEXES = [
  PayloadIndex("disease_category", PayloadSchemaType.KEYWORD),
  PayloadIndex("publication_year", PayloadSchemaType.INTEGER),
  PayloadIndex("has_drug_mention", PayloadSchemaType.BOOL),
]
TRIALS_INDEXES = [
  PayloadIndex("is_recruiting", PayloadSchemaType.BOOL),
  PayloadIndex("phase_numeric", PayloadSchemaType.INTEGER),
  PayloadIndex("intervention_types", PayloadSchemaType.KEYWORD),
]

SparseVectorConfig: name="sparse", index=SparseIndexParams(full_scan_threshold=10000).
Note: each Qdrant collection stores BOTH dense (named "dense") and sparse (named "sparse") vectors.

## 3.2 pipeline/ingestion/qdrant_initialiser.py
Class QdrantInitialiser. Constructor: settings (injected).
Client: QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port, timeout=VECTOR_DB_TIMEOUT).
Methods:
  create_collections() → None:
    For each CollectionConfig: check if exists first (idempotent).
    If not exists: client.create_collection() with VectorsConfig containing
    both "dense" (VectorParams) and "sparse" (SparseVectorParams) named vectors.
    HNSW config from CollectionConfig fields.
  create_payload_indexes() → None:
    For each PayloadIndex per collection: client.create_payload_index() (idempotent).
  verify_setup() → dict:
    Return {collection_name: {exists, vector_config, point_count, indexes}} for both collections.
  drop_and_recreate() → None:
    Guard: assert settings.app_env == "development" else raise RuntimeError.
    Delete both collections then call create_collections() + create_payload_indexes().
  initialise() → None: create_collections() then create_payload_indexes(). Log verify_setup() result.

## Validation: scripts/validate_phase3.py
- QdrantInitialiser.initialise() runs without error.
- verify_setup() returns both collections exist=True.
- Assert vector config: dense size=768 distance=COSINE, sparse index exists.
- Assert all payload indexes exist per PUBMED_INDEXES and TRIALS_INDEXES.
- Insert 10 test PointStruct with random 768-dim vectors + metadata payload.
- Assert retrieval by ID returns correct payload.
- Assert filtered search: disease_category="diabetes" returns only matching points.
- Assert HNSW config m=16 on collection info.
- Delete test points after all assertions (client.delete()).
