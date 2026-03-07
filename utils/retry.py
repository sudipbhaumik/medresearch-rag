"""
utils/retry.py
--------------
Centralised tenacity retry decorators.
Import these in all agents, tools, and pipeline components
instead of defining retry logic inline.

Usage:
    from utils.retry import llm_retry, external_api_retry, vector_db_retry

    @llm_retry
    async def call_ollama(...):
        ...
"""

import logging

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    wait_fixed,
    wait_none,
    before_sleep_log,
)

from config.constants import (
    MAX_RETRIES,
    RETRY_MIN_WAIT,
    RETRY_MAX_WAIT,
)
from observability.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# LLM retry — exponential backoff
# Use for: Ollama API calls, any LLM inference calls
# Retries on: HTTP errors and timeouts (rate limits, temporary unavailability)
# ---------------------------------------------------------------------------
llm_retry = retry(
    stop=stop_after_attempt(MAX_RETRIES),
    wait=wait_exponential(
        multiplier=1,
        min=RETRY_MIN_WAIT,
        max=RETRY_MAX_WAIT,
    ),
    retry=retry_if_exception_type(
        (httpx.HTTPError, httpx.TimeoutException)
    ),
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True,
)

# ---------------------------------------------------------------------------
# External API retry — fixed wait
# Use for: PubMed, ClinicalTrials, OpenFDA, RAG service HTTP calls
# Retries on: HTTP errors (transient network issues, 5xx responses)
# ---------------------------------------------------------------------------
external_api_retry = retry(
    stop=stop_after_attempt(MAX_RETRIES),
    wait=wait_fixed(RETRY_MIN_WAIT),
    retry=retry_if_exception_type(httpx.HTTPError),
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True,
)

# ---------------------------------------------------------------------------
# Vector DB retry — immediate single retry
# Use for: Qdrant operations
# Retries on: any exception — Qdrant errors are usually transient
# One immediate retry only — if it fails twice something is genuinely wrong
# ---------------------------------------------------------------------------
vector_db_retry = retry(
    stop=stop_after_attempt(2),
    wait=wait_none(),
    retry=retry_if_exception_type(Exception),
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True,
)
