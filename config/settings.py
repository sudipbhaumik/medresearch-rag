"""Application settings via pydantic-settings.

All fields are Optional with defaults. Values are loaded from the .env file.
Use get_settings() (cached) to obtain the singleton instance.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Central configuration object for medresearch-rag."""

    # Application
    app_env: str = "development"
    app_name: str = "medresearch-rag"
    log_level: str = "INFO"

    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_llm_model: str = "llama3.1:8b"
    ollama_embed_model: str = "nomic-embed-text"

    # Gemini (optional fallback LLM)
    gemini_api_key: Optional[str] = None
    gemini_model: str = "gemini-1.5-pro"

    # Qdrant
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_api_key: Optional[str] = None

    # Neo4j
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "medresearch_password"

    # Redis
    redis_host: str = "localhost"
    redis_port: int = 6379

    # Langfuse observability
    langfuse_public_key: Optional[str] = None
    langfuse_secret_key: Optional[str] = None
    langfuse_host: str = "https://cloud.langfuse.com"

    # Prompt versions
    prompt_version_orchestrator: str = "1"
    prompt_version_rag_agent: str = "1"
    prompt_version_kg_agent: str = "1"
    prompt_version_live_api_agent: str = "1"

    # External API base URLs
    pubmed_base_url: str = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
    clinicaltrials_base_url: str = "https://clinicaltrials.gov/api/v2/studies"

    # Admin
    admin_key: Optional[str] = None

    model_config = {
        "env_file": ".env",
        "case_sensitive": False,
    }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached Settings singleton."""
    return Settings()
