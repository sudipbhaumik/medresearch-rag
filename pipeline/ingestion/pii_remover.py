"""PII detection and removal — replaces sensitive data with [REDACTED].

All patterns are compiled once at module load time for performance.
PII values are never logged — only counts are recorded.
"""

from __future__ import annotations

import json
import re

from observability.logger import get_logger, get_correlation_id

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Compiled regex patterns (module-level — compile once)
# ---------------------------------------------------------------------------

EMAIL_PATTERN: re.Pattern[str] = re.compile(
    r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+"
)

PHONE_PATTERN: re.Pattern[str] = re.compile(
    r"""
    (?:
        \+?1[\s\-\.]?          # optional US country code
    )?
    (?:
        \(?\d{3}\)?[\s\-\.]?   # area code
        \d{3}[\s\-\.]?         # exchange
        \d{4}                  # number
    )
    |                          # --- international ---
    \+\d{1,3}[\s\-]?          # country code with +
    (?:\d[\s\-]?){7,12}       # 7-12 digits
    """,
    re.VERBOSE,
)

SSN_PATTERN: re.Pattern[str] = re.compile(
    r"\b\d{3}-\d{2}-\d{4}\b"
)

PATIENT_ID_PATTERN: re.Pattern[str] = re.compile(
    r"[Pp]atient\s*#?\s*\d+"
)

_ALL_PATTERNS: dict[str, re.Pattern[str]] = {
    "EMAIL": EMAIL_PATTERN,
    "PHONE": PHONE_PATTERN,
    "SSN": SSN_PATTERN,
    "PATIENT_ID": PATIENT_ID_PATTERN,
}

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def detect_pii(text: str) -> list[tuple[str, str]]:
    """Return a list of (pattern_name, matched_text) tuples for all PII found.

    The matched text is returned for downstream use only; it must never be
    persisted or logged.
    """
    results: list[tuple[str, str]] = []
    for name, pattern in _ALL_PATTERNS.items():
        for match in pattern.finditer(text):
            results.append((name, match.group()))
    return results


def remove_pii(text: str) -> str:
    """Replace all PII occurrences with the literal string ``[REDACTED]``.

    Logs the count of redactions per pattern type but never the values.
    """
    counts: dict[str, int] = {}
    result = text

    for name, pattern in _ALL_PATTERNS.items():
        new_result, n = pattern.subn("[REDACTED]", result)
        if n:
            counts[name] = n
            result = new_result

    total = sum(counts.values())
    if total:
        logger.info(
            json.dumps(
                {
                    "event": "pii_removed",
                    "total_redactions": total,
                    "by_pattern": counts,
                    "correlation_id": get_correlation_id(),
                }
            )
        )

    return result
