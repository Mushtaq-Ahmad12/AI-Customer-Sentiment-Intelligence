"""
emotion_model.py
================
TF-IDF + Logistic Regression multi-class emotion classifier.

Labels: Happy | Sad | Angry | Fearful | Neutral

Mirrors SentimentModel interface for consistency.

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
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.calibration import CalibratedClassifierCV

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────
# EmotionModel Class
# ──────────────────────────────────────────────────────────────
class EmotionModel:
    """
    Emotion classification model using TF-IDF + Logistic Regression.

    Attributes:
        labels    (list): ['Happy', 'Sad', 'Angry', 'Fearful', 'Neutral']
        pipeline  (Pipeline): Sklearn Pipeline
        is_trained (bool): Whether the model has been fitted
    """

    LABELS = ["Happy", "Sad", "Angry", "Fearful", "Neutral"]

    LABEL_COLORS = {
        "Happy":   "#F1C40F",   # yellow/gold
        "Sad":     "#3498DB",   # blue
        "Angry":   "#E74C3C",   # red
        "Fearful": "#9B59B6",   # purple
        "Neutral": "#95A5A6",   # grey
    }

    LABEL_EMOJI = {
        "Happy":   "😊",
        "Sad":     "😢",
        "Angry":   "😡",
        "Fearful": "😨",
        "Neutral": "😐",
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
            return {
                "training": {
                    "max_features": 15000,
                    "ngram_range":  [1, 2],
                    "max_iter":     1000,
                    "C":            1.0,
                }
            }

    # ── Pipeline Builder ─────────────────────────────────
    def _build_pipeline(self) -> Pipeline:
        """Construct the TF-IDF + Calibrated Logistic Regression pipeline."""
        cfg = self.config.get("training", {})
        vectorizer = TfidfVectorizer(
            max_features=cfg.get("max_features", 40000), # Industry standard for complex emotion vocab
            ngram_range=tuple(cfg.get("ngram_range", [1, 2])),
            sublinear_tf=True,
            analyzer="word",
            min_df=3,
            max_df=0.85,
        )
        base_classifier = LogisticRegression(
            max_iter=cfg.get("max_iter", 2000),
            C=cfg.get("C", 1.2), # Stronger regularization for overfitting fix
            solver="lbfgs",
            class_weight="balanced",
            random_state=42,
        )
        
        # ── Senior Calibration Upgrade ──
        # Isotonic is non-parametric and better at squashing overconfident tails
        # than Sigmoid (Platt Scaling) when enough data is available.
        classifier = CalibratedClassifierCV(estimator=base_classifier, method="isotonic", cv=3)
        
        return Pipeline([("vectorizer", vectorizer), ("classifier", classifier)])

    # ── Training ─────────────────────────────────────────
    def train(self, X: list, y: list) -> dict:
        """Train the TF-IDF + Logistic Regression pipeline."""
        logger.info(f"Training EmotionModel on {len(X)} samples...")
        self.pipeline.fit(X, y)
        self.is_trained = True
        
        y_pred = self.pipeline.predict(X)
        acc = accuracy_score(y, y_pred)
        return {"train_accuracy": acc, "samples": len(X)}

    def evaluate(self, X: list, y: list) -> dict:
        """Evaluate the model on a test set."""
        self._check_trained()
        y_pred = self.pipeline.predict(X)
        report = classification_report(y, y_pred, output_dict=True)
        return {"accuracy": accuracy_score(y, y_pred), "report": report}

    # ── Explanation Logic ────────────────────────────────
    def _explain_prediction(self, text: str, label: str) -> list:
        """Extract emotion-driving keywords for transparency."""
        try:
            vec = self.pipeline.named_steps["vectorizer"]
            clf = self.pipeline.named_steps["classifier"].calibrated_classifiers_[0].estimator
            
            words = text.split()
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

    # ── Prediction ───────────────────────────────────────
    def predict(self, text: str, threshold: float = 0.40) -> dict:
        """Predict emotion with calibration and importance mapping."""
        self._check_trained()
        proba  = self.pipeline.predict_proba([text])[0]
        labels = self.pipeline.classes_
        idx    = int(np.argmax(proba))
        
        label      = labels[idx]
        confidence = round(float(proba[idx]), 4)

        # ── REJECTION STRATEGY ──
        is_uncertain = False
        if confidence < threshold:
            label = "Neutral"
            is_uncertain = True

        explanation = self._explain_prediction(text, label)

        return {
            "label":      label,
            "confidence": confidence,
            "is_uncertain": is_uncertain,
            "scores":     {lbl: round(float(p), 4) for lbl, p in zip(labels, proba)},
            "explanation": [w[0] for w in explanation],
            "color":      self.LABEL_COLORS.get(label, "#95A5A6"),
            "emoji":      self.LABEL_EMOJI.get(label, "😐"),
            "version":    "classical_v1.4_calibrated",
            "model":      "logistic_regression"
        }

    def predict_batch(self, texts: list[str]) -> list[dict]:
        """Run predict() on a list of texts."""
        return [self.predict(t) for t in texts]

    # ── Save / Load ──────────────────────────────────────
    def save(self, path: str = None) -> str:
        """Save the trained pipeline to disk."""
        self._check_trained()
        if path is None:
            path = self.config.get("emotion", {}).get(
                "model_file", "models/emotion_model.pkl"
            )
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.pipeline, path)
        logger.info(f"EmotionModel saved → {path}")
        return path

    def load(self, path: str = None) -> None:
        """Load a trained pipeline from disk."""
        if path is None:
            path = self.config.get("emotion", {}).get(
                "model_file", "models/emotion_model.pkl"
            )
        if not os.path.exists(path):
            raise FileNotFoundError(f"No saved model found at '{path}'. Run train_pipeline first.")
        self.pipeline   = joblib.load(path)
        self.is_trained = True
        logger.info(f"EmotionModel loaded ← {path}")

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
    
    model = EmotionModel()
    
    X = [
        "i am so happy and joyful today", "joyful feeling and happy vibes", "so happy happy now",
        "i feel so sad and heartbroken", "sad story and heartbroken feeling", "feeling sad sad today",
        "i am absolutely furious and angry", "angry madness and furious rage", "so angry angry man",
        "i am terrified and scared", "scared of dark and terrified", "so scared scared now",
        "the package was delivered on monday", "monday delivery was standard", "standard monday nothing",
        "random gibberish for testing threshold", "testing random zero", "random testing now",
        "joyful day happy vibes", "happy results joyful", "so happy joyful",
        "broken hearted feeling blue", "blue feeling sad", "sad and blue",
        "outraged and madness", "madness angry rage", "so angry rage",
        "scared of the dark", "darkness scary fearful", "fearful of dark",
        "standard delivery time", "time was standard okay", "standard result time",
        "testing neutral zero", "neutral testing zero", "zero neutral now"
    ]
    y = [
        "Happy", "Happy", "Happy",
        "Sad", "Sad", "Sad",
        "Angry", "Angry", "Angry",
        "Fearful", "Fearful", "Fearful",
        "Neutral", "Neutral", "Neutral",
        "Neutral", "Neutral", "Neutral",
        "Happy", "Happy", "Happy",
        "Sad", "Sad", "Sad",
        "Angry", "Angry", "Angry",
        "Fearful", "Fearful", "Fearful",
        "Neutral", "Neutral", "Neutral",
        "Neutral", "Neutral", "Neutral"
    ]

    model.train(X, y)
    print("\n=== EmotionModel: Calibrated Test ===")
    for text in X:
        result = model.predict(text)
        print(f"Text: {text[:40]:40} → {result['emoji']} {result['label']:10} ({result['confidence']:.2%})")
