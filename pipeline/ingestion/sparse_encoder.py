"""BM25 sparse encoder and TF-IDF keyword extractor.

BM25Encoder wraps rank_bm25.BM25Okapi with the same tokenization pipeline
used for both fitting and encoding — critical for retrieval consistency.

Model persistence: data/processed/bm25_model.pkl
"""

from __future__ import annotations

import pickle
import re
from collections import Counter
from pathlib import Path
from typing import Any

import spacy
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

from config.constants import BM25_B, BM25_K1, MEDICAL_STOPWORDS

# ---------------------------------------------------------------------------
# spaCy model for lemmatization (reuse if already loaded; fast model only)
# ---------------------------------------------------------------------------
try:
    # Disable tok2vec (neural component) — the lookup lemmatizer works without it
    # and is ~10× faster for bulk BM25 corpus fitting.
    _spacy_nlp = spacy.load("en_core_sci_sm", disable=["parser", "senter", "ner", "tok2vec"])
except OSError:
    _spacy_nlp = spacy.load("en_core_web_sm", disable=["parser", "senter", "ner", "tok2vec"])

# Maximum chars fed to spaCy per text during batch fitting
_SPACY_MAX_CHARS: int = 500

_SPACY_STOPWORDS: frozenset[str] = frozenset(_spacy_nlp.Defaults.stop_words)
_ALL_STOPWORDS: frozenset[str] = frozenset(MEDICAL_STOPWORDS) | _SPACY_STOPWORDS
_PUNCT_RE = re.compile(r"[^a-z0-9\s]")


# ---------------------------------------------------------------------------
# BM25Encoder
# ---------------------------------------------------------------------------


class BM25Encoder:
    """BM25-based sparse vector encoder.

    fit() must be called before encode() / encode_batch().
    """

    def __init__(self, k1: float = BM25_K1, b: float = BM25_B) -> None:
        self.k1 = k1
        self.b = b
        self._model: BM25Okapi | None = None
        self._vocab: set[str] = set()
        self._vocab_index: dict[str, int] = {}

    # ------------------------------------------------------------------
    # Tokenization
    # ------------------------------------------------------------------

    @staticmethod
    def _pre_filter(text: str) -> list[str]:
        """Lowercase, strip punctuation, split, remove stopwords — no spaCy."""
        lowered = text.lower()
        cleaned = _PUNCT_RE.sub(" ", lowered)
        return [t for t in cleaned.split() if t not in _ALL_STOPWORDS and len(t) > 1]

    def _tokenize(self, text: str) -> list[str]:
        """Lowercase → strip punctuation → split → remove stopwords → lemmatize."""
        filtered = self._pre_filter(text)
        if not filtered:
            return []
        # Lemmatize via spaCy on the pre-filtered token string
        doc = _spacy_nlp(" ".join(filtered))
        return [
            token.lemma_
            for token in doc
            if token.lemma_ not in _ALL_STOPWORDS and len(token.lemma_) > 1
        ]

    def _tokenize_batch(self, texts: list[str], batch_size: int = 512) -> list[list[str]]:
        """Batch-tokenize *texts* using nlp.pipe() — ~10× faster than per-text calls."""
        # Pre-filter each text and truncate to _SPACY_MAX_CHARS to cap spaCy work
        pre_filtered = [" ".join(self._pre_filter(t))[:_SPACY_MAX_CHARS] for t in texts]
        results: list[list[str]] = []
        for doc in _spacy_nlp.pipe(pre_filtered, batch_size=batch_size):
            results.append([
                token.lemma_
                for token in doc
                if token.lemma_ not in _ALL_STOPWORDS and len(token.lemma_) > 1
            ])
        return results

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(self, corpus: list[str]) -> None:
        """Tokenize all texts with nlp.pipe() and fit BM25Okapi on the corpus."""
        tokenized_corpus = self._tokenize_batch(corpus)
        self._model = BM25Okapi(tokenized_corpus, k1=self.k1, b=self.b)
        # Build vocabulary index from all unique terms
        all_terms: set[str] = set()
        for tokens in tokenized_corpus:
            all_terms.update(tokens)
        self._vocab = all_terms
        self._vocab_index = {term: idx for idx, term in enumerate(sorted(all_terms))}

    # ------------------------------------------------------------------
    # Encode
    # ------------------------------------------------------------------

    def encode(self, text: str) -> dict[str, float]:
        """Tokenize text and return BM25 term weights {term: weight} (non-zero only).

        Uses document-centric BM25 term weights — O(unique_terms_in_doc), not
        O(corpus_size).  Correct for both sparse indexing and query encoding.

        Formula per term t in document d:
            weight = IDF(t) × (freq × (k1+1)) / (freq + k1×(1−b + b×|d|/avgdl))

        Raises:
            RuntimeError: if fit() has not been called yet.
        """
        if self._model is None:
            raise RuntimeError("BM25Encoder must be fit() before calling encode().")
        tokens = self._tokenize(text)
        if not tokens:
            return {}

        tf: dict[str, int] = Counter(tokens)
        doc_len = len(tokens)
        avgdl: float = self._model.avgdl

        result: dict[str, float] = {}
        for term, freq in tf.items():
            if term not in self._model.idf:
                continue  # unseen term: skip
            idf_score: float = self._model.idf[term]
            tf_norm = (freq * (self.k1 + 1)) / (
                freq + self.k1 * (1 - self.b + self.b * doc_len / avgdl)
            )
            weight = idf_score * tf_norm
            if weight > 0.0:
                result[term] = weight
        return result

    def encode_batch(self, texts: list[str]) -> list[dict[str, float]]:
        """Encode a list of texts using nlp.pipe() batch tokenization for speed."""
        if self._model is None:
            raise RuntimeError("BM25Encoder must be fit() before calling encode_batch().")
        token_lists = self._tokenize_batch(texts)
        avgdl: float = self._model.avgdl
        results: list[dict[str, float]] = []
        for tokens in token_lists:
            if not tokens:
                results.append({})
                continue
            tf: dict[str, int] = Counter(tokens)
            doc_len = len(tokens)
            result: dict[str, float] = {}
            for term, freq in tf.items():
                if term not in self._model.idf:
                    continue
                idf_score: float = self._model.idf[term]
                tf_norm = (freq * (self.k1 + 1)) / (
                    freq + self.k1 * (1 - self.b + self.b * doc_len / avgdl)
                )
                weight = idf_score * tf_norm
                if weight > 0.0:
                    result[term] = weight
            results.append(result)
        return results

    # ------------------------------------------------------------------
    # Sparse vector conversion helpers
    # ------------------------------------------------------------------

    def to_sparse_indices_values(
        self, sparse_dict: dict[str, float]
    ) -> tuple[list[int], list[float]]:
        """Convert a {term: score} dict to (indices, values) for Qdrant SparseVector."""
        pairs = sorted(
            ((self._vocab_index[term], score) for term, score in sparse_dict.items()
             if term in self._vocab_index),
            key=lambda x: x[0],
        )
        if not pairs:
            return [], []
        indices, values = zip(*pairs)
        return list(indices), list(values)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Pickle encoder state to *path*."""
        state = {
            "model": self._model,
            "vocab": self._vocab,
            "vocab_index": self._vocab_index,
            "k1": self.k1,
            "b": self.b,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(state, fh)

    @classmethod
    def load(cls, path: str) -> "BM25Encoder":
        """Unpickle and restore a previously saved BM25Encoder."""
        with open(path, "rb") as fh:
            state = pickle.load(fh)
        encoder = cls(k1=state["k1"], b=state["b"])
        encoder._model = state["model"]
        encoder._vocab = state["vocab"]
        encoder._vocab_index = state["vocab_index"]
        return encoder


# ---------------------------------------------------------------------------
# TFIDFKeywordExtractor
# ---------------------------------------------------------------------------


class TFIDFKeywordExtractor:
    """TF-IDF based keyword extractor using sklearn TfidfVectorizer."""

    def __init__(self) -> None:
        self._vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            max_features=50_000,
        )
        self._fitted = False
        self._feature_names: list[str] = []

    def fit_transform(self, corpus: list[str]) -> Any:
        """Fit the vectorizer on *corpus* and return the document-term matrix."""
        matrix = self._vectorizer.fit_transform(corpus)
        self._feature_names = self._vectorizer.get_feature_names_out().tolist()
        self._fitted = True
        return matrix

    def extract_keywords(self, text: str, top_n: int = 10) -> list[str]:
        """Return the top *top_n* terms by TF-IDF score for *text*.

        Raises:
            RuntimeError: if fit_transform() has not been called.
        """
        if not self._fitted:
            raise RuntimeError("TFIDFKeywordExtractor must be fit_transform() before extract_keywords().")
        vec = self._vectorizer.transform([text])
        scores = vec.toarray()[0]
        top_indices = scores.argsort()[::-1][:top_n]
        return [self._feature_names[i] for i in top_indices if scores[i] > 0]
