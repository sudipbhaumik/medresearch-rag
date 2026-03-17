"""Text cleaning utilities — pure functions, no side effects.

All functions are independently testable and stateless.
"""

from __future__ import annotations

import re
import unicodedata

# ---------------------------------------------------------------------------
# Individual cleaning functions
# ---------------------------------------------------------------------------

_HTML_TAG_RE = re.compile(r"<[^>]+>") # Matches HTML/XML tags like <tag>, </tag>, <div class="x">
_WHITESPACE_RE = re.compile(r"\s+") # Matches runs of whitespace characters (space, tab, newline, etc.)
_URL_RE = re.compile(r"https?://\S+|www\.\S+") # Matches URLs starting with http://, https://, or www., followed by non-whitespace characters
_SAFE_CHARS_RE = re.compile(r"[^a-zA-Z0-9\s\.\,\;\:\!\?\-\(\)]") # Matches characters that are not in the allowed set (alphanumerics, whitespace, and common punctuation)


def clean_html(text: str) -> str:
    """Remove HTML tags from text.

    Example:
        >>> clean_html("<b>hello</b>")
        'hello'
    """
    return _HTML_TAG_RE.sub("", text)


def normalize_whitespace(text: str) -> str:
    """Collapse runs of whitespace to a single space and strip edges.

    Example:
        >>> normalize_whitespace("  hello   world  ")
        'hello world'
    """
    return _WHITESPACE_RE.sub(" ", text).strip()


def remove_urls(text: str) -> str:
    """Remove HTTP/HTTPS URLs and bare www. URLs.

    Example:
        >>> remove_urls("visit http://test.com today")
        'visit  today'
    """
    return _URL_RE.sub("", text)


def normalize_unicode(text: str) -> str:
    """Apply NFKC Unicode normalization.

    Converts compatibility characters (e.g. ligatures, full-width) to their
    canonical forms and decomposes combined characters.
    """
    return unicodedata.normalize("NFKC", text)


def remove_special_chars(text: str) -> str:
    """Keep only alphanumerics and common punctuation.

    Retained: a-z A-Z 0-9 space . , ; : ! ? - ( )
    """
    return _SAFE_CHARS_RE.sub("", text)


# ---------------------------------------------------------------------------
# Composite cleaner
# ---------------------------------------------------------------------------

def clean_record(record: dict, record_type: str) -> dict:
    """Return a cleaned copy of *record* without mutating the original.

    For ``record_type="pubmed"``, cleans the ``title`` and ``abstract`` fields.
    For ``record_type="clinicaltrials"``, cleans ``brief_title``,
    ``official_title``, and ``eligibility_criteria``.

    All other fields are copied verbatim.
    """
    cleaned = dict(record)

    def _clean(text: str) -> str:
        text = clean_html(text)
        text = normalize_unicode(text)
        text = remove_urls(text)
        text = normalize_whitespace(text)
        return text

    if record_type == "pubmed":
        cleaned["title"] = _clean(record.get("title", ""))
        cleaned["abstract"] = _clean(record.get("abstract", ""))

    elif record_type == "clinicaltrials":
        cleaned["brief_title"] = _clean(record.get("brief_title", ""))
        cleaned["official_title"] = _clean(record.get("official_title", ""))
        cleaned["eligibility_criteria"] = _clean(record.get("eligibility_criteria", ""))

    return cleaned
