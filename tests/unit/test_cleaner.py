"""Unit tests for pipeline/ingestion/cleaner.py and pii_remover.py.

Run with:
    pytest tests/unit/test_cleaner.py -v
"""

from __future__ import annotations

import pytest

from pipeline.ingestion.cleaner import (
    clean_html,
    clean_record,
    normalize_unicode,
    normalize_whitespace,
    remove_special_chars,
    remove_urls,
)
from pipeline.ingestion.pii_remover import detect_pii, remove_pii


# ---------------------------------------------------------------------------
# cleaner.py — individual functions
# ---------------------------------------------------------------------------


def test_clean_html_basic() -> None:
    assert clean_html("<b>hello</b>") == "hello"


def test_clean_html_nested() -> None:
    assert clean_html("<p><b>bold</b> text</p>") == "bold text"


def test_clean_html_no_tags() -> None:
    assert clean_html("plain text") == "plain text"


def test_remove_url_http() -> None:
    assert remove_urls("visit http://test.com today") == "visit  today"


def test_remove_url_https() -> None:
    result = remove_urls("see https://example.org/path?q=1 for details")
    assert "https://" not in result


def test_remove_url_www() -> None:
    result = remove_urls("go to www.example.com for more")
    assert "www." not in result


def test_normalize_whitespace_collapses_spaces() -> None:
    assert normalize_whitespace("  hello   world  ") == "hello world"


def test_normalize_whitespace_collapses_newlines() -> None:
    assert normalize_whitespace("line1\n\n  line2") == "line1 line2"


def test_normalize_unicode() -> None:
    # ＡＢＣ (full-width) → ABC (ASCII)
    result = normalize_unicode("\uff21\uff22\uff23")
    assert result == "ABC"


def test_remove_special_chars_keeps_alphanumeric() -> None:
    result = remove_special_chars("Hello, World! 123")
    assert "Hello" in result
    assert "123" in result


def test_remove_special_chars_removes_symbols() -> None:
    result = remove_special_chars("hello @#$ world")
    assert "@" not in result
    assert "#" not in result


def test_clean_record_pubmed_does_not_mutate() -> None:
    original = {"title": "<b>Title</b>", "abstract": "http://url.com text", "pmid": "123"}
    cleaned = clean_record(original, "pubmed")
    assert original["title"] == "<b>Title</b>"
    assert cleaned["title"] == "Title"
    assert "http://" not in cleaned["abstract"]


def test_clean_record_clinicaltrials_fields() -> None:
    record = {
        "brief_title": "<em>Study</em>",
        "official_title": "Official Study Title",
        "eligibility_criteria": "Age 18+\nhttp://criteria.org",
    }
    cleaned = clean_record(record, "clinicaltrials")
    assert cleaned["brief_title"] == "Study"
    assert "http://" not in cleaned["eligibility_criteria"]


# ---------------------------------------------------------------------------
# pii_remover.py
# ---------------------------------------------------------------------------


def test_pii_email_redacted() -> None:
    result = remove_pii("email me at test@test.com for info")
    assert "[REDACTED]" in result
    assert "test@test.com" not in result


def test_pii_ssn_redacted() -> None:
    result = remove_pii("patient SSN is 123-45-6789")
    assert "[REDACTED]" in result
    assert "123-45-6789" not in result


def test_pii_patient_id_redacted() -> None:
    result = remove_pii("Patient #4567 was enrolled")
    assert "[REDACTED]" in result


def test_pii_detect_returns_list() -> None:
    hits = detect_pii("call 555-123-4567 or email a@b.com")
    assert isinstance(hits, list)
    assert len(hits) > 0
    assert all(isinstance(name, str) and isinstance(text, str) for name, text in hits)


def test_pii_no_pii_unchanged() -> None:
    text = "No sensitive data here at all."
    assert remove_pii(text) == text


# ---------------------------------------------------------------------------
# abbreviation expansion (from nlp_processor)
# ---------------------------------------------------------------------------


def test_abbreviation_t2dm() -> None:
    """T2DM patients → Type 2 Diabetes Mellitus patients (Layer 1 seed map)."""
    from pipeline.ingestion.nlp_processor import expand_abbreviations

    result = expand_abbreviations("T2DM patients", use_nlp=False)
    assert "Type 2 Diabetes Mellitus" in result
