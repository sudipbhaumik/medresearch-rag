"""medresearch-rag FastAPI service — port 8001.

Internal service: called by medresearch-agent, not by end users.
Endpoints:
  POST /retrieve   — hybrid retrieval + reranking
  POST /kg/query   — natural language → graph result
  GET  /health     — Qdrant + Neo4j + Ollama liveness
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from qdrant_client import QdrantClient

from api.routes.health import router as health_router
from api.routes.retrieve import router as retrieve_router
from config.constants import VECTOR_DB_TIMEOUT
from config.settings import get_settings
from observability.logger import get_logger
from pipeline.ingestion.dense_encoder import OllamaEmbedder
from pipeline.ingestion.neo4j_client import Neo4jClient
from pipeline.ingestion.sparse_encoder import BM25Encoder
from pipeline.retrieval.dense_retriever import DenseRetriever
from pipeline.retrieval.enhanced_retrieval_pipeline import EnhancedRetrievalPipeline
from pipeline.retrieval.hybrid_retriever import HybridRetriever
from pipeline.retrieval.query_transformer import QueryTransformer
from pipeline.retrieval.reranker import CrossEncoderReranker
from pipeline.retrieval.retrieval_pipeline import RetrievalPipeline
from pipeline.retrieval.sparse_retriever import SparseRetriever

logger = get_logger(__name__)
settings = get_settings()

_BM25_PATH = Path("data/processed/bm25_model.pkl")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise all shared resources on startup; release on shutdown."""
    logger.info('{"event":"api_startup","service":"medresearch-rag","port":8001}')

    # Clients
    qdrant = QdrantClient(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
        timeout=VECTOR_DB_TIMEOUT,
    )
    neo4j = Neo4jClient(settings)
    await neo4j.__aenter__()

    # Encoders
    embedder = OllamaEmbedder(settings=settings)
    bm25 = BM25Encoder.load(_BM25_PATH)

    # Retrieval stack
    dense_ret = DenseRetriever(settings=settings, qdrant_client=qdrant, embedder=embedder)
    sparse_ret = SparseRetriever(settings=settings, qdrant_client=qdrant, bm25_encoder=bm25)
    hybrid_ret = HybridRetriever(
        settings=settings, dense_retriever=dense_ret, sparse_retriever=sparse_ret
    )
    reranker = CrossEncoderReranker()
    pipeline = RetrievalPipeline(
        settings=settings, hybrid_retriever=hybrid_ret, reranker=reranker
    )
    transformer = QueryTransformer(settings=settings)
    enhanced = EnhancedRetrievalPipeline(
        settings=settings, retrieval_pipeline=pipeline, query_transformer=transformer
    )

    # Attach to app state
    app.state.settings = settings
    app.state.qdrant_client = qdrant
    app.state.neo4j_client = neo4j
    app.state.enhanced_pipeline = enhanced

    logger.info('{"event":"api_ready","service":"medresearch-rag"}')
    yield

    # Shutdown
    await neo4j.__aexit__(None, None, None)
    logger.info('{"event":"api_shutdown","service":"medresearch-rag"}')


app = FastAPI(
    title="medresearch-rag",
    description="Internal RAG retrieval service for medresearch-agent.",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(retrieve_router)
app.include_router(health_router)


if __name__ == "__main__":
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8001,
        reload=False,
        log_level="info",
    )
