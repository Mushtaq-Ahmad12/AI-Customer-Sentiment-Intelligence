"""
stacking_ensemble.py
====================
Senior-level Stacking Ensemble. 
Uses a Meta-Learner (Logistic Regression) to learn how to combine BERT 
and Classical ML probabilities based on their historical performance.

Author: Senior NLP Research Engineer
"""

import os
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from typing import List, Dict, Any

class StackingEnsemble:
    def __init__(self, task="sentiment"):
        self.task = task
        self.meta_learner = LogisticRegression(class_weight='balanced', C=0.1) # Strong regularization
        self.is_trained = False

    def _get_features(self, bert_probs: np.ndarray, classical_probs: np.ndarray) -> np.ndarray:
        """Concatenate probabilities from both models as features for the meta-learner."""
        return np.hstack([bert_probs, classical_probs])

    def train_meta_learner(self, X_val: List[str], y_val: List[str], bert_model, classical_model):
        """
        Train the meta-learner on a hold-out validation set.
        """
        print(f"🚀 Training Meta-Learner for {self.task}...")
        
        # Get probabilities from base models
        bert_preds = bert_model.predict_batch(X_val)
        class_preds = classical_model.predict_batch(X_val)
        
        # Extract probability arrays
        labels = classical_model.LABELS
        bert_probs = np.array([[res['scores'].get(l, 0.0) for l in labels] for res in bert_preds])
        class_probs = np.array([[res['scores'].get(l, 0.0) for l in labels] for res in class_preds])
        
        features = self._get_features(bert_probs, class_probs)
        self.meta_learner.fit(features, y_val)
        self.is_trained = True
        print("✅ Meta-Learner training complete.")

    def predict(self, text: str, bert_model, classical_model) -> Dict[str, Any]:
        """Final prediction via the meta-learner."""
        if not self.is_trained:
            raise RuntimeError("Meta-learner not trained.")
            
        b_res = bert_model.predict(text)
        c_res = classical_model.predict(text)
        
        labels = classical_model.LABELS
        b_p = np.array([[b_res['scores'].get(l, 0.0) for l in labels]])
        c_p = np.array([[c_res['scores'].get(l, 0.0) for l in labels]])
        
        features = self._get_features(b_p, c_p)
        fused_probs = self.meta_learner.predict_proba(features)[0]
        
        best_idx = np.argmax(fused_probs)
        best_label = self.meta_learner.classes_[best_idx]
        confidence = round(float(fused_probs[best_idx]), 4)
        
        return {
            "label": best_label,
            "confidence": confidence,
            "scores": {lbl: round(float(p), 4) for lbl, p in zip(self.meta_learner.classes_, fused_probs)},
            "meta": {
                "bert_opinion": b_res['label'],
                "classical_opinion": c_res['label']
            }
        }
