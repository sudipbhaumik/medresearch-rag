# Phase 2 — Data Processing

## 2.1 pipeline/ingestion/cleaner.py
Pure functions — no side effects, all testable in isolation.
clean_html(text: str) → str: regex remove <[^>]+> tags.
normalize_whitespace(text: str) → str: collapse \s+ to single space, strip.
remove_urls(text: str) → str: regex remove http[s]?://\S+ and www\.\S+.
normalize_unicode(text: str) → str: unicodedata.normalize("NFKC", text).
remove_special_chars(text: str) → str: keep [a-zA-Z0-9\s\.\,\;\:\!\?\-\(\)].
clean_record(record: dict, record_type: str) → dict:
  record_type "pubmed" → clean title + abstract fields.
  record_type "clinicaltrials" → clean brief_title, official_title, eligibility_criteria.
  Returns new dict (do not mutate input).

## 2.2 pipeline/ingestion/pii_remover.py
Module-level compiled regex constants (compile once):
EMAIL_PATTERN, PHONE_PATTERN (US + international), SSN_PATTERN (\d{3}-\d{2}-\d{4}), PATIENT_ID_PATTERN ([Pp]atient\s*#?\s*\d+).
detect_pii(text: str) → list[tuple[str, str]]: returns [(pattern_name, matched_text)].
remove_pii(text: str) → str: replace all matches with [REDACTED].
Log count of PII instances removed — never log actual PII values.

## 2.3 pipeline/ingestion/nlp_processor.py
Load scispaCy model once at module level: spacy.load("en_core_sci_sm").
Add docstring: install with: pip install scispacy && pip install https://s3-us-west-2.amazonaws.com/ai2-s3-scispacy/releases/v0.5.3/en_core_sci_sm-0.5.3.tar.gz
extract_entities(text: str) → dict[str, list[str]]:
  entity types from scispaCy: map to DISEASE/CHEMICAL/GENE/SPECIES/PROCEDURE.
  Deduplicate entity text per type.
lemmatize(text: str) → str: spaCy lemmatization, rejoin tokens.
remove_stopwords(text: str) → str: remove spaCy stopwords + MEDICAL_STOPWORDS from constants.
expand_abbreviations(text: str) → str: iterate ABBREVIATION_MAP, replace whole-word matches (use \b word boundary regex).
process_record(record: dict, record_type: str) → dict:
  Apply expand_abbreviations → lemmatize → extract_entities.
  Add to record: entities (dict), lemmatized_text (str), keywords (list[str] top-10 — placeholder for now, TF-IDF in Phase 5).

## 2.4 pipeline/ingestion/metadata_tagger.py
tag_pubmed(record: dict) → dict: add metadata sub-dict:
  disease_category (str — from which file it came, pass as arg),
  publication_year (int — parse from pub_year),
  entity_count (int — len of all entities combined),
  has_drug_mention (bool — "CHEMICAL" in entities),
  has_trial_mention (bool — "trial" or "study" in text lowercase),
  word_count (int).
tag_clinicaltrials(record: dict) → dict: add metadata sub-dict:
  phase_numeric (Optional[int] — parse "Phase 1"→1, "Phase 2/3"→2, null if unparseable),
  is_recruiting (bool — status == "RECRUITING"),
  has_results (bool — check results field exists and non-null),
  duration_days (Optional[int] — (completion_date - start_date).days if both parseable),
  country_count (int — len(unique countries)),
  intervention_types (list[str] — unique type values from interventions list).

## 2.5 pipeline/ingestion/processing_runner.py
Orchestrates: load raw → clean → remove_pii → nlp_process → tag_metadata → save.
Input: data/raw/{pubmed|clinicaltrials}/{category}.json
Output: data/processed/{pubmed|clinicaltrials}/{category}.json
Idempotent: skip if processed file exists and is newer than raw file.
Async, process all categories concurrently with Semaphore(3).
Save data/processed/processing_report.json:
  {timestamp, records_processed, records_failed, pii_removed_count,
   avg_entities_per_pubmed_record, duration_ms}.

## Validation: scripts/validate_phase2.py
- Processed files exist for all 20 categories.
- Sample 10 records: no HTML tags (re.search(<[^>]+>, text) is None).
- Sample 10 records: no URLs in abstract.
- PII test: inject known email into test record, run pipeline, assert [REDACTED] in output.
- Assert entities field populated on pubmed records (len > 0 on sample).
- Assert all metadata fields present and correct types.
- Assert phase_numeric is int or None (not string) on trials.
- Assert processing_report.json records_failed == 0.
Unit tests in tests/unit/test_cleaner.py:
  test_clean_html: "<b>hello</b>" → "hello"
  test_remove_url: "visit http://test.com today" → "visit  today"
  test_pii_email: "email me at test@test.com" → "email me at [REDACTED]"
  test_abbreviation: "T2DM patients" → "Type 2 Diabetes Mellitus patients"
