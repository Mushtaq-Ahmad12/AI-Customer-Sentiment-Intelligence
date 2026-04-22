"""
sentiment_model.py
==================
TF-IDF + Logistic Regression sentiment classifier.

Labels: Positive | Negative | Neutral

Usage:
    model = SentimentModel()
    model.train(X_train, y_train)
    result = model.predict("I love this product!")
    model.save("models/sentiment_model.pkl")

Author: AI Customer Sentiment Intelligence System
"""

import os
import logging
import numpy as np
import joblib
import yaml

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import cross_val_score
from sklearn.calibration import CalibratedClassifierCV

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────
# SentimentModel Class
# ──────────────────────────────────────────────────────────────
class SentimentModel:
    """
    Sentiment classification model using TF-IDF + Logistic Regression.

    Attributes:
        labels    (list): Class labels — ['Negative', 'Neutral', 'Positive']
        pipeline  (Pipeline): Sklearn Pipeline (vectorizer + classifier)
        is_trained (bool): Whether the model has been fitted
    """

    LABELS = ["Negative", "Neutral", "Positive"]

    LABEL_COLORS = {
        "Positive": "#2ECC71",   # green
        "Negative": "#E74C3C",   # red
        "Neutral":  "#95A5A6",   # grey
    }

    LABEL_EMOJI = {
        "Positive": "😊",
        "Negative": "😠",
        "Neutral":  "😐",
    }

    def __init__(self, config_path: str = "config/config.yaml"):
        self.config     = self._load_config(config_path)
        self.is_trained = False
        self.pipeline   = self._build_pipeline()

    # ── Config ──────────────────────────────────────────
    @staticmethod
    def _load_config(config_path: str) -> dict:
        try:
            with open(config_path, "r") as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            logger.warning(f"Config not found at {config_path}. Using defaults.")
            return {
                "training": {
                    "max_features": 15000,
                    "ngram_range": [1, 2],
                    "max_iter": 1000,
                    "C": 1.0,
                }
            }

    # ── Pipeline Builder ─────────────────────────────────
    def _build_pipeline(self) -> Pipeline:
        """Construct the sklearn TF-IDF + Calibrated Logistic Regression pipeline."""
        cfg = self.config.get("training", {})
        vectorizer = TfidfVectorizer(
            max_features=cfg.get("max_features", 40000), # Optimized for corpus diversity
            ngram_range=tuple(cfg.get("ngram_range", [1, 2])), # Bigrams for context
            sublinear_tf=True,  # Scales frequency logarithmicly
            analyzer="word",
            min_df=3,           # Ignore rare noise
            max_df=0.85,        # Ignore corpus-wide stopword noise
        )
        base_classifier = LogisticRegression(
            max_iter=cfg.get("max_iter", 2000),
            C=cfg.get("C", 1.5), # Tuned for better generalization
            solver="lbfgs",
            class_weight="balanced", # Direct handling of class imbalance
            random_state=42,
        )
        
        # ── Industry Calibration ──
        # Ensures that "80% confidence" actually means 8 out of 10 samples are correct.
        classifier = CalibratedClassifierCV(estimator=base_classifier, method="sigmoid", cv=3)
        
        return Pipeline([("vectorizer", vectorizer), ("classifier", classifier)])

    # ── Training ─────────────────────────────────────────
    def train(self, X: list, y: list) -> dict:
        """
        Train the TF-IDF + Logistic Regression pipeline.

        Args:
            X: List of raw strings
            y: List of labels

        Returns:
            dict: Training metrics (accuracy, etc.)
        """
        logger.info(f"Training SentimentModel on {len(X)} samples...")
        self.pipeline.fit(X, y)
        self.is_trained = True

        # Quick evaluation on training set
        y_pred = self.pipeline.predict(X)
        acc = accuracy_score(y, y_pred)
        logger.info(f"Training complete. Accuracy: {acc:.4f}")

        return {"train_accuracy": acc, "samples": len(X)}

    def evaluate(self, X: list, y: list) -> dict:
        """Evaluate the model on a test set."""
        self._check_trained()
        y_pred = self.pipeline.predict(X)
        report = classification_report(y, y_pred, target_names=self.LABELS, output_dict=True)
        acc = accuracy_score(y, y_pred)
        return {"accuracy": acc, "report": report}

    # ── Explanation Logic ────────────────────────────────
    def _explain_prediction(self, text: str, label: str) -> list:
        """Extract keywords that contributed to the prediction."""
        try:
            vec = self.pipeline.named_steps["vectorizer"]
            # CalibratedClassifierCV wraps the actual fitted estimator
            clf = self.pipeline.named_steps["classifier"].calibrated_classifiers_[0].estimator
            
            words = text.split()
            features = vec.get_feature_names_out()
            label_idx = list(clf.classes_).index(label)
            coefs = clf.coef_[label_idx]
            
            importance = []
            for word in set(words):
                if word in vec.vocabulary_:
                    f_idx = vec.vocabulary_[word]
                    importance.append((word, coefs[f_idx]))
            
            return sorted(importance, key=lambda x: x[1], reverse=True)[:3]
        except Exception as e:
            logger.debug(f"Explanation error: {e}")
            return []

    # ── Inference ───────────────────────────────────────
    def predict(self, text: str, threshold: float = 0.40) -> dict:
        """Predict sentiment with Explainable AI (XAI) features."""
        self._check_trained()
        proba  = self.pipeline.predict_proba([text])[0]
        labels = self.pipeline.classes_
        idx    = int(np.argmax(proba))
        
        label      = labels[idx]
        confidence = round(float(proba[idx]), 4)

        # ── REJECTION STRATEGY ──
        is_uncertain = False
        if confidence < threshold:
            label = "Neutral" # Baseline fallback
            is_uncertain = True

        explanation = self._explain_prediction(text, label)

        return {
            "label":      label,
            "confidence": confidence,
            "is_uncertain": is_uncertain, # Rejection flag
            "scores":     {lbl: round(float(p), 4) for lbl, p in zip(labels, proba)},
            "explanation": [w[0] for w in explanation],
            "color":      self.LABEL_COLORS.get(label, "#95A5A6"),
            "emoji":      self.LABEL_EMOJI.get(label, "😐"),
            "version":    "classical_v1.4_calibrated",
            "model":      "logistic_regression"
        }

    def predict_batch(self, texts: list) -> list[dict]:
        """Run predict() on a list of texts."""
        return [self.predict(t) for t in texts]

    # ── Save / Load ──────────────────────────────────────
    def save(self, path: str = None) -> str:
        """Persist the trained pipeline to disk using joblib."""
        self._check_trained()
        if path is None:
            path = self.config.get("sentiment", {}).get(
                "model_file", "models/sentiment_model.pkl"
            )
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.pipeline, path)
        logger.info(f"SentimentModel saved → {path}")
        return path

    def load(self, path: str = None) -> None:
        """Load a trained pipeline from disk."""
        if path is None:
            path = self.config.get("sentiment", {}).get(
                "model_file", "models/sentiment_model.pkl"
            )
        if not os.path.exists(path):
            raise FileNotFoundError(f"No saved model found at '{path}'. Run train_pipeline first.")
        self.pipeline   = joblib.load(path)
        self.is_trained = True
        logger.info(f"SentimentModel loaded ← {path}")

    # ── Helper ───────────────────────────────────────────
    def _check_trained(self):
        if not self.is_trained:
            raise RuntimeError("Model is not trained. Call train() or load() first.")


# ──────────────────────────────────────────────────────────────
# Quick Test (Calibrated)
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    # Add project root to path for standalone execution
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

    model = SentimentModel()
    
    X = [
        "i love this product it is amazing", "i love the quality of this product", "amazing product experience",
        "this is terrible worst experience ever", "terrible quality and worst service", "terrible worst experience",
        "the item arrived on tuesday nothing special", "nothing special about this item", "it was okay and special",
        "absolutely fantastic would buy again", "fantastic quality absolutely great", "absolutely fantastic would buy",
        "very disappointed never coming back", "disappointed service very and never", "very disappointed never coming",
        "random gibberish for testing threshold", "random testing result", "random for testing",
        "so great so good", "so great experience", "so good quality",
        "waste of money and time", "waste experience time", "waste of money",
        "okay but could be better", "it is okay but could", "better and okay results"
    ]
    y = [
        "Positive", "Positive", "Positive",
        "Negative", "Negative", "Negative",
        "Neutral", "Neutral", "Neutral",
        "Positive", "Positive", "Positive",
        "Negative", "Negative", "Negative",
        "Neutral", "Neutral", "Neutral",
        "Positive", "Positive", "Positive",
        "Negative", "Negative", "Negative",
        "Neutral", "Neutral", "Neutral"
    ]

    model.train(X, y)
    print("\n=== SentimentModel: Calibrated Test ===")
    for text in X:
        result = model.predict(text)
        print(f"Text: {text[:40]:40} → {result['emoji']} {result['label']:10} ({result['confidence']:.2%})")
