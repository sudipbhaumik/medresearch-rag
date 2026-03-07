# Phase 1 — Data Ingestion

## 1.1 pipeline/ingestion/pubmed_fetcher.py
Class PubMedFetcher. Constructor: settings (injected).
Base URL: https://eutils.ncbi.nlm.nih.gov/entrez/eutils/
Method fetch_category(category: str) → list[dict]:
  Step 1: esearch.fcgi?db=pubmed&term={category}[MeSH]&retmax=MAX_ABSTRACTS_PER_CATEGORY&retmode=json → list of PMIDs.
  Step 2: Split PMIDs into FETCH_BATCH_SIZE batches.
  Step 3: efetch.fcgi?db=pubmed&id={comma_pmids}&retmode=xml&rettype=abstract → parse XML.
  Step 4: Parse each article: pmid, title, abstract, authors (list), journal, pub_year (int), mesh_terms (list), keywords (list).
  Step 5: Filter records where abstract empty or word count < MIN_CHUNK_WORDS.
  Rate limit: asyncio.sleep(0.34) between each batch request.
  Return list of record dicts.
Method fetch_all() → dict[category, list[dict]]:
  For each DISEASE_CATEGORIES: check if data/raw/pubmed/{category}.json exists → skip (idempotent).
  Else fetch_category() → save to file.
  Log per category: fetched_count, skipped_count, duration_ms.
  Use asyncio.Semaphore(3) to limit concurrency.
Save: data/raw/pubmed/{category}.json (json.dumps, indent=2).
Async httpx.AsyncClient with EXTERNAL_API_TIMEOUT.
Retry: external_api_retry decorator from utils/retry.py (create stub if not yet built — simple tenacity decorator).

## 1.2 pipeline/ingestion/clinicaltrials_fetcher.py
Class ClinicalTrialsFetcher. Constructor: settings.
Base URL: https://clinicaltrials.gov/api/v2/studies
Method fetch_condition(condition: str) → list[dict]:
  Params: query.cond={condition}, pageSize=100, format=json.
  Paginate via nextPageToken until exhausted or MAX_TRIALS_PER_CONDITION reached.
  Parse per record: nct_id, brief_title, official_title, status, phase,
    conditions (list), interventions (list of {name, type}),
    eligibility_criteria, enrollment (int), start_date, completion_date,
    locations (list of country strings), primary_outcomes (list).
  Idempotent: skip if data/raw/clinicaltrials/{condition}.json exists.
  Save to file. Log: condition, fetched_count, duration_ms.

## 1.3 pipeline/ingestion/ingestion_runner.py
Async main function. Runs PubMedFetcher + ClinicalTrialsFetcher for all categories.
asyncio.gather both fetchers concurrently.
Produces data/raw/ingestion_report.json:
  {timestamp, pubmed: {category: count}, trials: {condition: count},
   total_pubmed, total_trials, failed_categories: [{category, error}]}.
Entry point: if __name__ == "__main__": asyncio.run(main()).

## Validation: scripts/validate_phase1.py
- Assert data/raw/pubmed/ has exactly 10 files (one per DISEASE_CATEGORIES).
- Assert data/raw/clinicaltrials/ has exactly 10 files.
- Assert each pubmed file: valid JSON, len > 100 records.
- Assert each trials file: valid JSON, len > 10 records.
- Spot check 5 random records per file: required fields present, no empty abstract.
- Assert ingestion_report.json exists, failed_categories is empty list.
- Idempotency test: record file mtimes, run fetcher again, assert mtimes unchanged.
