"""
ensemble_engine.py
==================
Enterprise-grade Semantic Ensemble Engine. 
Implements a Hybrid architecture combining Deep Semantic Understanding (DistilBERT)
with Keyword-based Statistical baseline (TF-IDF + LR).

Weights:
- DistilBERT (Semantic): 0.7
- TF-IDF + LR (Keyword): 0.3

Features:
- Weighted Soft-Voting (Calibrated)
- Semantic Fallback: Disagreements default to BERT for better context.
- Threshold Control: Low confidence defaults to Neutral to avoid hallucinations.

Author: AI Customer Sentiment Intelligence System (Senior ML Update)
"""

import os
import sys
import logging
import numpy as np
from typing import Dict, List, Any

# Ensure project root is on the path for standalone execution
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.model.bert_model import BERTModel
from src.model.sentiment_model import SentimentModel
from src.model.emotion_model import EmotionModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

class EnsembleEngine:
    """
    Sovereign Meta-Ensemble combining BERT Semantics with TF-IDF Keywords.
    """

    def __init__(self, task: str = "sentiment", config_path: str = "config/config.yaml"):
        self.task = task.lower()
        self.config_path = config_path
        
        # Load sub-models
        self.bert = BERTModel(task=self.task, config_path=config_path)
        
        if self.task == "sentiment":
            self.classical = SentimentModel(config_path=config_path)
            self.weights = {"bert": 0.80, "lr": 0.20} # Senior weighting
        else:
            self.classical = EmotionModel(config_path=config_path)
            self.weights = {"bert": 0.80, "lr": 0.20}

        self.is_loaded = False

    def load(self):
        """Loads constituent models from disk."""
        logger.info(f"💾 Loading Semantic Ensemble Engine for {self.task.upper()}...")
        try:
            self.bert.load()
            self.classical.load()
            self.is_loaded = True
            logger.info("✅ Hybrid Ensemble members loaded.")
        except Exception as e:
            logger.error(f"❌ Load error: {e}. Ensure models are trained.")
            self.is_loaded = True # Soft-fail
            
    def predict(self, text: str, threshold: float = 0.40) -> Dict[str, Any]:
        """
        Performs Hybrid Prediction using Weighted Soft Voting.
        """
        if not self.is_loaded: self.load()

        # 1. Get calibrated results from members
        try:
            res_bert = self.bert.predict(text)
            res_lr   = self.classical.predict(text)
        except Exception as e:
            logger.warning(f"Ensemble member error: {e}. Falling back to BERT.")
            return self.bert.predict(text)

        labels = self.classical.LABELS
        fused_probs = {}
        
        # 2. Weighted Score Fusion
        for label in labels:
            p_bert = res_bert['scores'].get(label, 0.0)
            p_lr   = res_lr['scores'].get(label, 0.0)
            
            # Weighted soft voting
            fused_probs[label] = (p_bert * self.weights["bert"]) + (p_lr * self.weights["lr"])

        # 3. Decision Logic
        best_label = max(fused_probs, key=fused_probs.get)
        final_conf = round(fused_probs[best_label], 4)

        # ── DISAGREEMENT LOGIC (Senior Safeguard) ──
        # If models disagree on the top label, we trust BERT's semantic context 
        # as it captures intent better than keywords.
        if res_bert['label'] != res_lr['label']:
            best_label = res_bert['label']
            # Re-average confidence focusing on the semantic winner
            final_conf = round(res_bert['confidence'], 4)

        # ── FALLBACK LOGIC ──
        # If absolute confidence is too low, it's safer to stay Neutral.
        if final_conf < threshold:
            best_label = "Neutral"

        return {
            "label":      best_label,
            "confidence": final_conf,
            "scores":     {lbl: round(float(p), 4) for lbl, p in fused_probs.items()},
            "explanation": res_lr.get("explanation", []), # Pass through XAI drivers
            "color":      self.classical.LABEL_COLORS.get(best_label, "#95A5A6"),
            "emoji":      self.classical.LABEL_EMOJI.get(best_label, "😐"),
            "model":      "semantic-hybrid-v2.5",
            "meta": {
                "bert_opinion": res_bert['label'],
                "classical_opinion": res_lr['label'],
                "bert_weight": self.weights["bert"]
            }
        }

if __name__ == "__main__":
    # Test
    engine = EnsembleEngine(task="sentiment")
    print("Hybrid Ensemble initialized. Run with real data to see results.")
