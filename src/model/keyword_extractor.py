"""
keyword_extractor.py
====================
Keyword extraction using two complementary methods:
  1. RAKE  — Rapid Automatic Keyword Extraction (phrase-level)
  2. TF-IDF — Term Frequency-Inverse Document Frequency (word-level)

Author: AI Customer Sentiment Intelligence System
"""

import logging
import re
from collections import Counter
from typing import Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────
# KeywordExtractor Class
# ──────────────────────────────────────────────────────────────
class KeywordExtractor:
    """
    Extracts keywords and key phrases from text using RAKE and TF-IDF.

    Attributes:
        top_n       (int): Number of keywords to return
        min_length  (int): Minimum character length for a keyword to qualify
    """

    def __init__(self, top_n: int = 10, min_length: int = 3):
        self.top_n      = top_n
        self.min_length = min_length

    # ──────────────────────────────────────────────────────────
    # Method 1: RAKE (single text)
    # ──────────────────────────────────────────────────────────
    def extract_rake(self, text: str) -> list[tuple[str, float]]:
        """
        Extract key phrases using RAKE algorithm.

        Args:
            text: Raw or cleaned text string

        Returns:
            List of (phrase, score) tuples sorted by score (descending)
        """
        try:
            from rake_nltk import Rake
            rake = Rake(min_length=self.min_length, max_length=4)
            rake.extract_keywords_from_text(text)
            ranked = rake.get_ranked_phrases_with_scores()
            # Filter short keywords and return top_n
            results = [
                (phrase, round(score, 3))
                for score, phrase in ranked
                if len(phrase) >= self.min_length
            ]
            return results[: self.top_n]
        except ImportError:
            logger.warning("rake_nltk not installed. Falling back to TF-IDF.")
            return self._fallback_keywords(text)
        except Exception as e:
            logger.warning(f"RAKE failed: {e}. Falling back to TF-IDF.")
            return self._fallback_keywords(text)

    # ──────────────────────────────────────────────────────────
    # Method 2: TF-IDF (corpus-aware)
    # ──────────────────────────────────────────────────────────
    def extract_tfidf(
        self,
        texts: list[str],
        target_idx: Optional[int] = None,
    ) -> list[tuple[str, float]]:
        """
        Extract keywords using TF-IDF scores over a corpus of documents.

        Args:
            texts:      List of documents (strings)
            target_idx: Index of the document to extract keywords from.
                        If None, extracts from the entire corpus.

        Returns:
            List of (keyword, tfidf_score) tuples sorted descending
        """
        if not texts:
            return []

        vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            stop_words="english",
            min_df=1,
            sublinear_tf=True,
        )

        tfidf_matrix = vectorizer.fit_transform(texts)
        feature_names = np.array(vectorizer.get_feature_names_out())

        if target_idx is not None and target_idx < len(texts):
            # Keywords for one specific document
            row    = tfidf_matrix[target_idx].toarray().flatten()
            top_idx = row.argsort()[::-1][: self.top_n * 3]
            results = [
                (feature_names[i], round(float(row[i]), 4))
                for i in top_idx
                if row[i] > 0 and len(feature_names[i]) >= self.min_length
            ]
        else:
            # Keywords across the full corpus (mean TF-IDF)
            mean_scores = np.asarray(tfidf_matrix.mean(axis=0)).flatten()
            top_idx     = mean_scores.argsort()[::-1][: self.top_n * 3]
            results = [
                (feature_names[i], round(float(mean_scores[i]), 4))
                for i in top_idx
                if len(feature_names[i]) >= self.min_length
            ]

        return results[: self.top_n]

    # ──────────────────────────────────────────────────────────
    # Method 3: Word Frequency (fast, no ML)
    # ──────────────────────────────────────────────────────────
    def extract_frequency(self, text: str) -> list[tuple[str, int]]:
        """
        Extract top words by raw frequency count.

        Args:
            text: Preprocessed text string (stopwords already removed)

        Returns:
            List of (word, count) tuples sorted by count (descending)
        """
        words   = text.lower().split()
        # Filter by min length
        words   = [w for w in words if len(w) >= self.min_length]
        counter = Counter(words)
        return counter.most_common(self.top_n)

    # ──────────────────────────────────────────────────────────
    # Unified Interface
    # ──────────────────────────────────────────────────────────
    def extract(
        self,
        text: str,
        method: str = "rake",
        corpus: Optional[list[str]] = None,
    ) -> list[tuple[str, float]]:
        """
        Unified keyword extraction entry point.

        Args:
            text:   Raw or preprocessed text
            method: 'rake' | 'tfidf' | 'frequency'
            corpus: Required list of documents if method='tfidf'

        Returns:
            List of (keyword/phrase, score) tuples
        """
        method = method.lower()

        if method == "rake":
            return self.extract_rake(text)

        elif method == "tfidf":
            docs = corpus if corpus else [text]
            idx  = docs.index(text) if text in docs else 0
            return self.extract_tfidf(docs, target_idx=idx)

        elif method == "frequency":
            results = self.extract_frequency(text)
            return [(w, float(c)) for w, c in results]

        else:
            raise ValueError(f"Unknown method '{method}'. Choose: rake | tfidf | frequency")

    # ──────────────────────────────────────────────────────────
    # Corpus-level: Most Common Words Across Many Texts
    # ──────────────────────────────────────────────────────────
    def top_words_from_corpus(
        self,
        texts: list[str],
        top_n: Optional[int] = None,
    ) -> list[tuple[str, int]]:
        """
        Aggregate word frequency across a corpus.

        Args:
            texts:  List of preprocessed text strings
            top_n:  Number of results (defaults to self.top_n)

        Returns:
            List of (word, total_count) tuples
        """
        combined = " ".join(texts)
        words    = [
            w for w in combined.lower().split()
            if len(w) >= self.min_length
        ]
        counter = Counter(words)
        n = top_n or self.top_n
        return counter.most_common(n)

    # ──────────────────────────────────────────────────────────
    # Fallback (when RAKE unavailable)
    # ──────────────────────────────────────────────────────────
    def _fallback_keywords(self, text: str) -> list[tuple[str, float]]:
        """Simple word-frequency fallback when RAKE is unavailable."""
        results = self.extract_frequency(text)
        return [(w, float(c)) for w, c in results]


# ──────────────────────────────────────────────────────────────
# Quick Test
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    extractor = KeywordExtractor(top_n=5)

    text = (
        "The product quality is excellent and the customer service "
        "was amazing. Fast delivery and great packaging. "
        "Highly recommend this brand to everyone."
    )

    print("=== RAKE Keywords ===")
    for kw, score in extractor.extract(text, method="rake"):
        print(f"  {kw!r:35s} score={score}")

    print("\n=== Frequency Keywords ===")
    for kw, count in extractor.extract(text, method="frequency"):
        print(f"  {kw!r:20s} count={count}")
