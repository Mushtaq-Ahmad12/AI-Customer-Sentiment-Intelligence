"""
hybrid_model.py
===============
A production-grade ensemble classifier that combines:
  1. DistilBERT (Context-aware, Deep Learning)
  2. Logistic Regression (Keyword-aware, Statistical)

Goal: Reduce BERT's overconfidence on neutral/factual text by cross-referencing
with a classical ML model.

Author: AI Customer Sentiment Intelligence System
"""

import os
import sys
import logging
import numpy as np

# Ensure project root is on the path for standalone execution
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.model.bert_model import BERTModel
from src.model.sentiment_model import SentimentModel
from src.model.emotion_model import EmotionModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

class HybridSentimentEngine:
    """
    Ensembles BERT with Classical ML models.
    
    Logic:
      - For short texts (< 4 words), trust the Keyword-based model more.
      - For long texts, trust BERT more but apply calibration.
      - If both models disagree significantly, default toward 'Neutral' or lower confidence.
    """
    
    def __init__(self, task: str = "sentiment", bert_weight: float = 0.6, config_path: str = "config/config.yaml"):
        self.task = task
        self.bert_weight = bert_weight
        
        # Initialize sub-models with unified config path
        self.bert = BERTModel(task=task, config_path=config_path)
        if task == "sentiment":
            self.classical = SentimentModel(config_path=config_path)
        else:
            self.classical = EmotionModel(config_path=config_path)
            
        self.is_loaded = False

    def load(self):
        """Load weights for all sub-models."""
        logger.info(f"[Hybrid] Loading {self.task} ensemble...")
        self.bert.load()
        self.classical.load() # Assuming .load() exists and loads pickle
        self.is_loaded = True

    def predict(self, text: str) -> dict:
        """
        Run ensemble prediction.
        """
        if not self.is_loaded:
            self.load()

        # 1. Get raw predictions
        # Using higher temperature for BERT to reduce bias
        b_res = self.bert.predict(text, temperature=2.5, neutral_threshold=0.8)
        c_res = self.classical.predict(text)

        tokens = text.split()
        
        # 2. Heuristic: Very short factual texts are often misclassified by BERT
        # If text is extremely short and BERT is giving a high-emotion label, 
        # we check the classical model's opinion.
        if len(tokens) <= 3:
            return c_res

        # 3. Weighted Score Aggregation
        combined_scores = {}
        all_labels = set(b_res['scores'].keys()) | set(c_res['scores'].keys())
        
        for label in all_labels:
            s_bert = b_res['scores'].get(label, 0.0)
            s_class = c_res['scores'].get(label, 0.0)
            
            # Weighted average
            combined_scores[label] = (self.bert_weight * s_bert) + ((1 - self.bert_weight) * s_class)

        best_label = max(combined_scores, key=combined_scores.get)
        confidence = round(combined_scores[best_label], 4)

        # 4. Conflict Resolution
        # If BERT says 'Happy' but Classical says 'Sad', they cancel out -> Neutral
        if b_res['label'] != c_res['label'] and b_res['label'] != "Neutral" and c_res['label'] != "Neutral":
            if confidence < 0.85: # Only if neither is extremely dominant
                best_label = "Neutral"

        return {
            "label": best_label,
            "confidence": confidence,
            "scores": combined_scores,
            "color": b_res.get('color', '#95A5A6'),
            "emoji": b_res.get('emoji', '😐'),
            "model": "hybrid_ensemble",
            "meta": {
                "bert_opinion": b_res['label'],
                "classical_opinion": c_res['label']
            }
        }

if __name__ == "__main__":
    engine = HybridSentimentEngine(task="sentiment")
    
    # Proactive training for test compatibility
    try:
        engine.load()
    except FileNotFoundError:
        logger.warning("No saved model found. Training a baseline for testing...")
        # Need enough data to satisfy min_df=3
        X_dummy = [
            "Great product experience!", "Great product, I love it.", "Best product ever.",
            "Terrible service experience.", "Worst service and terrible quality.", "Terrible poor service.",
            "It is okay service.", "Mediocre product, okay experience.", "Standard okay result.",
            "Fabulous product!", "Wonderful experience.", "Absolutely fabulous service.",
            "Awful service.", "Totally awful experience.", "Awful poor product."
        ]
        y_dummy = [
            "Positive", "Positive", "Positive",
            "Negative", "Negative", "Negative",
            "Neutral", "Neutral", "Neutral",
            "Positive", "Positive", "Positive",
            "Negative", "Negative", "Negative"
        ]
        engine.classical.train(X_dummy, y_dummy)
        engine.is_loaded = True

    test_cases = [
        "The package arrived on Thursday.",
        "I love this product!",
        "This is the worst experience ever."
    ]
    
    print(f"\n=== Hybrid {engine.task.upper()} Engine Test ===")
    for text in test_cases:
        res = engine.predict(text)
        print(f"\nText: {text}")
        print(f"Prediction: {res['emoji']} {res['label']} ({res['confidence']:.2%})")
        print(f"Reasoning : BERT thought {res['meta']['bert_opinion']}, Classical thought {res['meta']['classical_opinion']}")
