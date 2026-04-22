"""
predict_pipeline.py
===================
Real-time prediction pipeline that loads trained models and
returns combined sentiment + emotion + keyword analysis.

Supports three model backends:
    lr   — Logistic Regression + TF-IDF (fast, default)
    lstm — Bidirectional LSTM (PyTorch, sequence-aware)
    bert — DistilBERT (HuggingFace, highest accuracy)

Usage:
    pipeline = PredictPipeline()                        # LR (default)
    pipeline = PredictPipeline(model_type="lstm")       # LSTM
    pipeline = PredictPipeline(model_type="bert")       # BERT

    result = pipeline.analyze("I love this product!")
    batch  = pipeline.analyze_batch(df)  # df must have 'text' column

Author: AI Customer Sentiment Intelligence System
"""

import os
import sys
import logging
import pandas as pd
from typing import Optional

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.data.preprocessor import preprocess, preprocess_tokens
from src.model.sentiment_model import SentimentModel
from src.model.emotion_model import EmotionModel
from src.model.keyword_extractor import KeywordExtractor
from src.model.lstm_model import LSTMModel
from src.model.bert_model import BERTModel
from src.model.ensemble_engine import EnsembleEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────
# PredictPipeline Class
# ──────────────────────────────────────────────────────────────
class PredictPipeline:
    """
    Unified inference pipeline — supports LR, LSTM, BERT, and ENSEMBLE backends.
    """

    def __init__(
        self,
        config_path: str = "config/config.yaml",
        model_type:  str = "lr",
        auto_load:   bool = True,
    ):
        if model_type not in ("lr", "lstm", "bert", "ensemble"):
            raise ValueError("model_type must be 'lr', 'lstm', 'bert', or 'ensemble'")

        self.config_path       = config_path
        self.model_type        = model_type
        self.keyword_extractor = KeywordExtractor(top_n=10, min_length=3)
        self.models_loaded     = False

        # Instantiate models based on backend
        if model_type == "lr":
            self.sentiment_model = SentimentModel(config_path)
            self.emotion_model   = EmotionModel(config_path)

        elif model_type == "lstm":
            self.sentiment_model = LSTMModel(task="sentiment")
            self.emotion_model   = LSTMModel(task="emotion")

        elif model_type == "bert":
            self.sentiment_model = BERTModel(task="sentiment")
            self.emotion_model   = BERTModel(task="emotion")
            
        elif model_type == "ensemble":
            self.sentiment_model = EnsembleEngine(task="sentiment", config_path=config_path)
            self.emotion_model   = EnsembleEngine(task="emotion",   config_path=config_path)

        if auto_load:
            self.load_models()

    # ──────────────────────────────────────────────────
    # Model Loading
    # ──────────────────────────────────────────────────
    def load_models(self) -> bool:
        """Load pre-trained models from disk/Hub."""
        try:
            if self.model_type == "ensemble":
                self.sentiment_model.load()
                self.emotion_model.load()
                self.models_loaded = True
                logger.info("🔥 Enterprise Ensemble loaded successfully.")
            elif self.model_type == "bert":
                s_ok = self.sentiment_model.load()
                e_ok = self.emotion_model.load()
                self.models_loaded = s_ok and e_ok
            elif self.model_type == "lstm":
                self.sentiment_model.load("models/lstm_sentiment.pt")
                self.emotion_model.load("models/lstm_emotion.pt")
                self.models_loaded = True
            else:  # lr
                self.sentiment_model.load()
                self.emotion_model.load()
                self.models_loaded = True
            return self.models_loaded
        except Exception as e:
            logger.error(f"❌ Model load error: {e}")
            self.models_loaded = False
            return False

    # ──────────────────────────────────────────────────
    # Single Text Analysis
    # ──────────────────────────────────────────────────
    def analyze(self, text: str) -> dict:
        """
        Full analysis of a single text input.

        Args:
            text: Raw input string (tweet, review, comment)

        Returns:
            dict:
                raw_text      (str)  — original text
                clean_text    (str)  — preprocessed text
                sentiment     (dict) — label, confidence, scores, color, emoji
                emotion       (dict) — label, confidence, scores, color, emoji
                keywords      (list) — list of (keyword, score) tuples
                word_count    (int)  — word count of raw text
                char_count    (int)  — character count of raw text
        """
        if not self.models_loaded:
            raise RuntimeError(
                "Models not loaded. Call load_models() or run train_pipeline first."
            )

        if not text or not text.strip():
            return self._empty_result(text)

        # Preprocess
        clean  = preprocess(text)
        tokens = preprocess_tokens(text)

        # Predict using the active backend
        sentiment = self.sentiment_model.predict(clean)
        emotion   = self.emotion_model.predict(clean)

        # Extract keywords (RAKE on original text for better phrases)
        keywords = self.keyword_extractor.extract_rake(text)
        if not keywords:
            keywords = self.keyword_extractor.extract_frequency(" ".join(tokens))
            keywords = [(w, float(c)) for w, c in keywords]

        return {
            "raw_text":   text,
            "clean_text": clean,
            "sentiment":  sentiment,
            "emotion":    emotion,
            "keywords":   keywords,
            "word_count": len(text.split()),
            "char_count": len(text),
            "model_used": self.model_type,
        }

    # ──────────────────────────────────────────────────
    # Batch Analysis
    # ──────────────────────────────────────────────────
    def analyze_batch(
        self,
        df: pd.DataFrame,
        text_col: str = "text",
        show_progress: bool = True,
    ) -> pd.DataFrame:
        """
        Run full analysis on an entire DataFrame.

        Args:
            df:            DataFrame containing a text column
            text_col:      Name of the column with raw text
            show_progress: Show tqdm progress bar

        Returns:
            Original DataFrame with added columns:
                clean_text, sentiment_label, sentiment_confidence,
                emotion_label, emotion_confidence, keywords
        """
        if text_col not in df.columns:
            raise ValueError(f"DataFrame must have a '{text_col}' column.")

        results = []

        try:
            from tqdm import tqdm
            iterator = tqdm(df[text_col], desc="Analyzing", disable=not show_progress)
        except ImportError:
            iterator = df[text_col]

        for text in iterator:
            r = self.analyze(str(text))
            results.append({
                "clean_text":            r["clean_text"],
                "sentiment_label":       r["sentiment"]["label"],
                "sentiment_confidence":  r["sentiment"]["confidence"],
                "sentiment_emoji":       r["sentiment"]["emoji"],
                "emotion_label":         r["emotion"]["label"],
                "emotion_confidence":    r["emotion"]["confidence"],
                "emotion_emoji":         r["emotion"]["emoji"],
                "keywords":              ", ".join([kw for kw, _ in r["keywords"][:5]]),
                "word_count":            r["word_count"],
            })

        result_df = df.copy().reset_index(drop=True)
        result_df = pd.concat(
            [result_df, pd.DataFrame(results)], axis=1
        )
        return result_df

    # ──────────────────────────────────────────────────
    # Analytics Summary
    # ──────────────────────────────────────────────────
    def get_analytics(self, result_df: pd.DataFrame) -> dict:
        """
        Compute aggregate analytics from a batch results DataFrame.

        Args:
            result_df: Output from analyze_batch()

        Returns:
            dict:
                sentiment_counts   (dict)  — count per sentiment label
                sentiment_pct      (dict)  — percentage per label
                emotion_counts     (dict)  — count per emotion label
                emotion_pct        (dict)  — percentage per label
                top_keywords       (list)  — most common keywords
                total_samples      (int)
        """
        total = len(result_df)
        if total == 0:
            return {}

        sentiment_counts = result_df["sentiment_label"].value_counts().to_dict()
        emotion_counts   = result_df["emotion_label"].value_counts().to_dict()

        sentiment_pct = {
            k: round(v / total * 100, 2)
            for k, v in sentiment_counts.items()
        }
        emotion_pct = {
            k: round(v / total * 100, 2)
            for k, v in emotion_counts.items()
        }

        # Aggregate keywords from the keywords column
        all_keywords = []
        for kw_str in result_df["keywords"].dropna():
            all_keywords.extend([k.strip() for k in kw_str.split(",") if k.strip()])

        from collections import Counter
        top_keywords = Counter(all_keywords).most_common(15)

        return {
            "total_samples":   total,
            "sentiment_counts": sentiment_counts,
            "sentiment_pct":    sentiment_pct,
            "emotion_counts":   emotion_counts,
            "emotion_pct":      emotion_pct,
            "top_keywords":     top_keywords,
        }

    # ──────────────────────────────────────────────────
    # Helper
    # ──────────────────────────────────────────────────
    @staticmethod
    def _empty_result(text: str) -> dict:
        """Return a safe empty result for blank input."""
        return {
            "raw_text":   text or "",
            "clean_text": "",
            "sentiment":  {"label": "Neutral", "confidence": 0.0, "scores": {}, "color": "#95A5A6", "emoji": "😐"},
            "emotion":    {"label": "Neutral", "confidence": 0.0, "scores": {}, "color": "#95A5A6", "emoji": "😐"},
            "keywords":   [],
            "word_count": 0,
            "char_count": 0,
        }


# ──────────────────────────────────────────────────────────────
# Quick Smoke Test
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    pipeline = PredictPipeline()

    if not pipeline.models_loaded:
        print("⚠  No models found. Please run train_pipeline first.")
        sys.exit(1)

    test_texts = [
        "I absolutely love this product! Best purchase ever!",
        "This is terrible. Worst experience I have ever had. Completely furious!",
        "The package arrived on Monday. Nothing special.",
        "I am so scared about the upcoming changes, very anxious.",
        "Feeling so sad and disappointed with the service.",
    ]

    print("\n" + "═" * 65)
    print("               PREDICTION PIPELINE — SMOKE TEST")
    print("═" * 65)

    for text in test_texts:
        result = pipeline.analyze(text)
        s = result["sentiment"]
        e = result["emotion"]
        kw = [k for k, _ in result["keywords"][:3]]
        print(f"\n📝 {text[:60]}...")
        print(f"   Sentiment : {s['emoji']} {s['label']} ({s['confidence']:.2%})")
        print(f"   Emotion   : {e['emoji']} {e['label']} ({e['confidence']:.2%})")
        print(f"   Keywords  : {', '.join(kw)}")
