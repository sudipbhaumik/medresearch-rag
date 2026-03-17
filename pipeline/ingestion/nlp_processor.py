"""NLP processing via scispaCy — entity extraction, lemmatization, abbreviation expansion.

The scispaCy model is loaded once at module level (not per record).

Install the model with:
    pip install scispacy
    pip install https://s3-us-west-2.amazonaws.com/ai2-s3-scispacy/releases/v0.5.3/en_core_sci_sm-0.5.3.tar.gz

Note: ``en_core_sci_sm`` tags all biomedical entities with the single label
``ENTITY``. A lightweight keyword classifier maps entities to the five
canonical types: DISEASE, CHEMICAL, GENE, SPECIES, PROCEDURE.
"""

from __future__ import annotations

import re
import warnings
from typing import Any

import spacy

# Import registers the abbreviation_detector factory with spaCy
from scispacy.abbreviation import AbbreviationDetector  # noqa: F401

from config.constants import ABBREVIATION_MAP

# ---------------------------------------------------------------------------
# Models — loaded once at module level
# ---------------------------------------------------------------------------
# Full model: includes parser + AbbreviationDetector — used for single-record
# processing and unit tests where abbreviation Layer 2 is required.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", FutureWarning)
    nlp = spacy.load("en_core_sci_sm")

nlp.add_pipe("abbreviation_detector")

# Fast model: parser/senter disabled — used for high-volume batch processing
# (nlp.pipe over thousands of records). ~3x faster than the full model.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", FutureWarning)
    _nlp_fast = spacy.load("en_core_sci_sm", disable=["parser", "senter"])

# Max chars fed to NLP per record (keeps batch throughput high)
_NLP_MAX_CHARS: int = 800

# Stop words loaded dynamically from the scispaCy model (not from constants.py)
_STOP_WORDS: set[str] = nlp.Defaults.stop_words

# ---------------------------------------------------------------------------
# Entity type classifier
# ---------------------------------------------------------------------------

_DISEASE_HINTS = re.compile(
    r"disease|syndrome|disorder|cancer|failure|infection|itis|emia|osis|pathy|tumor|"
    r"carcinoma|lymphoma|leukaemia|leukemia|diabetes|hypertension|alzheimer|parkinson|"
    r"asthma|arthritis|depression|stroke|sepsis|fibrosis",
    re.IGNORECASE,
)
_CHEMICAL_HINTS = re.compile(
    # Pharmaceutical suffix patterns — require specific multi-char endings to avoid
    # matching common English words like "evaluate" (ate$), "baseline" (ine$),
    # "control" (ol$). Each pattern requires enough prefix chars to be selective.
    r"\b\w{5,}(?:phine|azine|idine|icine|amine|rapine|drine|oxine)\b"  # -ine drugs
    r"|\b\w{5,}(?:xate|pate|nate|onate|ulate|phate|citrate|tartrate)\b"  # -ate drugs
    r"|\b\w{5,}(?:lol|azol|dazol|tinol|sterol|glycol)\b"              # -ol drugs
    r"|\b\w{5,}(?:stone|trone|sterone|lactone|quinone)\b"              # -one drugs
    r"|\b\w{5,}(?:mide|cide|nide|zide|chloride|fluoride|bromide)\b"   # -ide drugs
    r"|\b\w{4,}(?:lium|nium|sium|trium|calcium)\b"                    # -ium elements
    # Explicit keywords safe to match anywhere
    r"|acid|amine|drug|compound|inhibitor|agonist|antagonist|receptor|kinase|"
    r"enzyme|protein|antibody|vaccine|steroid|"
    r"metformin|insulin|aspirin|statin|warfarin|heparin",
    re.IGNORECASE,
)
_GENE_HINTS = re.compile(
    r"gene|allele|mutation|polymorphism|snp|mrna|dna|rna|chromosome|locus|"
    r"[A-Z]{2,6}\d*$|^[A-Z]{3,6}$",  # short all-caps names like BRCA1, TP53
)
_SPECIES_HINTS = re.compile(
    r"virus|bacteria|bacterium|fungus|parasite|pathogen|organism|species|"
    r"escherichia|salmonella|staphylococcus|streptococcus|influenza|coronavirus|"
    r"hiv|sars|mers",
    re.IGNORECASE,
)
_PROCEDURE_HINTS = re.compile(
    r"surgery|procedure|therapy|treatment|test|scan|imaging|biopsy|resection|"
    r"transplant|dialysis|chemotherapy|radiotherapy|vaccination|screening|"
    r"endoscopy|catheterization|angioplasty",
    re.IGNORECASE,
)

_ENTITY_TYPES = (
    ("DISEASE", _DISEASE_HINTS),
    ("CHEMICAL", _CHEMICAL_HINTS),
    ("GENE", _GENE_HINTS),
    ("SPECIES", _SPECIES_HINTS),
    ("PROCEDURE", _PROCEDURE_HINTS),
)


def _classify_entity(text: str) -> str:
    """Map entity text to one of DISEASE/CHEMICAL/GENE/SPECIES/PROCEDURE/OTHER."""
    for etype, pattern in _ENTITY_TYPES:
        if pattern.search(text):
            return etype
    return "OTHER"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_entities(text: str) -> dict[str, list[str]]:
    """Run scispaCy NER and return entities grouped by classified type.

    Returns a dict with keys DISEASE, CHEMICAL, GENE, SPECIES, PROCEDURE, OTHER.
    Each value is a deduplicated list of entity strings.
    """
    doc = nlp(text)
    buckets: dict[str, list[str]] = {
        "DISEASE": [], "CHEMICAL": [], "GENE": [],
        "SPECIES": [], "PROCEDURE": [], "OTHER": [],
    }
    seen: set[str] = set()
    for ent in doc.ents:
        lower = ent.text.lower()
        if lower in seen:
            continue
        seen.add(lower)
        etype = _classify_entity(ent.text)
        buckets[etype].append(ent.text)
    return buckets


def lemmatize(text: str) -> str:
    """Return the lemmatized form of *text*, rejoining tokens with spaces."""
    doc = nlp(text)
    return " ".join(token.lemma_ for token in doc if not token.is_space)


def remove_stopwords(text: str) -> str:
    """Remove spaCy stop words (loaded from scispaCy model) from text."""
    doc = nlp(text)
    return " ".join(
        token.text for token in doc
        if token.text.lower() not in _STOP_WORDS and not token.is_space
    )


def expand_abbreviations(text: str, *, use_nlp: bool = True) -> str:
    """Expand abbreviations in *text* using a two-layer strategy.

    Layer 1 — Seed map: apply ABBREVIATION_MAP from constants.py using
    whole-word boundary replacement. Handles universal abbreviations
    (T2DM, HTN, MI, etc.) not necessarily defined in the document.

    Layer 2 — Document-level detection (when ``use_nlp=True``): run the
    scispaCy AbbreviationDetector to find abbreviations defined in the
    document itself. Document-context expansions override Layer 1 when
    the same abbreviation appears in both.

    Returns the expanded text.
    """
    # Layer 1: global seed map
    result = text
    for abbr, expansion in ABBREVIATION_MAP.items():
        pattern = re.compile(r"\b" + re.escape(abbr) + r"\b")
        result = pattern.sub(expansion, result)

    if not use_nlp:
        return result

    # Layer 2: document-level abbreviation detection via scispaCy
    doc = nlp(result)
    local_map: dict[str, str] = {}
    for abrv in doc._.abbreviations:
        short = abrv.text
        long_form = abrv._.long_form.text if abrv._.long_form else None
        if long_form:
            local_map[short] = long_form  # overrides Layer 1 if same key

    for short, long_form in local_map.items():
        pattern = re.compile(r"\b" + re.escape(short) + r"\b")
        result = pattern.sub(long_form, result)

    return result


def process_records_batch(
    records: list[dict[str, Any]],
    record_type: str,
    batch_size: int = 64,
) -> list[dict[str, Any]]:
    """Apply NLP pipeline to a list of records using ``nlp.pipe()`` for speed.

    Uses the fast model (parser/senter disabled) and truncates each text to
    ``_NLP_MAX_CHARS`` characters before running NLP.  Layer 1 abbreviation
    expansion (seed map) is applied before NLP; Layer 2 (document-level
    detection) is skipped for bulk throughput.

    Returns a new list of enriched record dicts in the same order as input.
    """
    # 1. Extract and pre-process texts
    texts: list[str] = []
    for rec in records:
        if record_type == "pubmed":
            raw = rec.get("abstract", "") or rec.get("title", "")
        else:
            raw = rec.get("eligibility_criteria", "") or rec.get("brief_title", "")
        # Apply Layer 1 abbreviation expansion
        expanded = raw
        for abbr, expansion in ABBREVIATION_MAP.items():
            pat = re.compile(r"\b" + re.escape(abbr) + r"\b")
            expanded = pat.sub(expansion, expanded)
        texts.append(expanded[:_NLP_MAX_CHARS])

    # 2. Batch NLP — one pass over all texts
    enriched: list[dict[str, Any]] = []
    docs = _nlp_fast.pipe(texts, batch_size=batch_size)

    for rec, doc in zip(records, docs):
        result = dict(rec)

        # Entities
        buckets: dict[str, list[str]] = {
            "DISEASE": [], "CHEMICAL": [], "GENE": [],
            "SPECIES": [], "PROCEDURE": [], "OTHER": [],
        }
        seen: set[str] = set()
        for ent in doc.ents:
            lower_e = ent.text.lower()
            if lower_e in seen:
                continue
            seen.add(lower_e)
            etype = _classify_entity(ent.text)
            buckets[etype].append(ent.text)

        # Lemmatized text
        lemmatized = " ".join(
            token.lemma_ for token in doc if not token.is_space
        )

        all_entities = [e for ents in buckets.values() for e in ents]
        keywords = list(dict.fromkeys(all_entities))[:10]

        result["entities"] = buckets
        result["lemmatized_text"] = lemmatized
        result["keywords"] = keywords
        enriched.append(result)

    return enriched


def process_record(record: dict[str, Any], record_type: str) -> dict[str, Any]:
    """Apply full NLP pipeline to a single record.

    Steps (on the primary text field):
      1. expand_abbreviations (Layer 1 + Layer 2 via module-level nlp)
      2. lemmatize
      3. extract_entities

    Adds to the returned copy of *record*:
      - ``entities`` (dict[str, list[str]])
      - ``lemmatized_text`` (str)
      - ``keywords`` (list[str], top-10 placeholder — TF-IDF arrives in Phase 5)
    """
    result = dict(record)

    # Select primary text field
    if record_type == "pubmed":
        primary_text = record.get("abstract", "") or record.get("title", "")
    else:
        primary_text = (
            record.get("eligibility_criteria", "")
            or record.get("brief_title", "")
        )

    expanded = expand_abbreviations(primary_text)
    lemmatized = lemmatize(expanded)
    entities = extract_entities(expanded)

    # Top-10 keywords: placeholder — unique non-stop entity surface forms
    all_entities = [e for ents in entities.values() for e in ents]
    keywords = list(dict.fromkeys(all_entities))[:10]

    result["entities"] = entities
    result["lemmatized_text"] = lemmatized
    result["keywords"] = keywords

    return result
