"""GET /health route handler."""

from __future__ import annotations

import httpx
from fastapi import APIRouter, Request

from api.schemas import HealthComponent, HealthResponse
from observability.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health(request: Request):
    """Check liveness of Qdrant, Neo4j, and Ollama."""
    settings = request.app.state.settings
    qdrant_client = request.app.state.qdrant_client
    neo4j_client = request.app.state.neo4j_client

    # --- Qdrant ---
    try:
        qdrant_client.get_collections()
        qdrant_status = HealthComponent(status="ok")
    except Exception as exc:
        qdrant_status = HealthComponent(status="error", detail=str(exc))

    # --- Neo4j ---
    try:
        neo4j_ok = await neo4j_client.health_check()
        neo4j_status = HealthComponent(status="ok" if neo4j_ok else "error")
    except Exception as exc:
        neo4j_status = HealthComponent(status="error", detail=str(exc))

    # --- Ollama ---
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(f"{settings.ollama_base_url}/api/tags")
            resp.raise_for_status()
        ollama_status = HealthComponent(status="ok")
    except Exception as exc:
        ollama_status = HealthComponent(status="error", detail=str(exc))

    all_ok = all(
        c.status == "ok" for c in [qdrant_status, neo4j_status, ollama_status]
    )
    overall = "ok" if all_ok else "degraded"

    return HealthResponse(
        status=overall,
        qdrant=qdrant_status,
        neo4j=neo4j_status,
        ollama=ollama_status,
    )
