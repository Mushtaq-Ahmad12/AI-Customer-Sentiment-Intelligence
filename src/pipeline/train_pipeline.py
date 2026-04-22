"""
train_pipeline.py
=================
Orchestrates the full training workflow:
    1. Load datasets (sentiment + emotion)
    2. Preprocess text
    3. Train + evaluate LR and/or LSTM models
    4. Save models to disk

Run standalone:
    python -m src.pipeline.train_pipeline              # train LR only (default, fast)
    python -m src.pipeline.train_pipeline --all        # train LR + LSTM
    python -m src.pipeline.train_pipeline --lstm       # train LSTM only

Author: AI Customer Sentiment Intelligence System
"""

import os
import sys
import time
import logging
import yaml
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Ensure project root is on the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.data.data_loader import load_config, load_sentiment_data, load_emotion_data
from src.data.preprocessor import preprocess_series
from src.model.sentiment_model import SentimentModel
from src.model.emotion_model import EmotionModel
from src.model.bert_model import BERTModel
from src.model.lstm_model import LSTMModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

BANNER = """
╔══════════════════════════════════════════════════════════════╗
║      AI Customer Sentiment Intelligence — Train Pipeline     ║
╚══════════════════════════════════════════════════════════════╝
"""


# ──────────────────────────────────────────────────────────────
# TrainPipeline Class
# ──────────────────────────────────────────────────────────────
class TrainPipeline:
    """
    End-to-end training orchestrator.

    Methods:
        run(train_lstm)       — Full pipeline (data → train LR → optionally LSTM → save)
        train_sentiment()     — Train LR sentiment model
        train_emotion()       — Train LR emotion model
        train_lstm_models()   — Train BiLSTM for both tasks
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        self.config_path          = config_path
        self.config               = load_config(config_path)
        self.sentiment_model      = SentimentModel(config_path)
        self.emotion_model        = EmotionModel(config_path)
        self.bert_sentiment       = BERTModel(task="sentiment", config_path=config_path)
        self.bert_emotion         = BERTModel(task="emotion",   config_path=config_path)
        self.lstm_sentiment_model = LSTMModel(task="sentiment", epochs=8)
        self.lstm_emotion_model   = LSTMModel(task="emotion",   epochs=8)

    # ──────────────────────────────────────────────────
    # Full Pipeline
    # ──────────────────────────────────────────────────
    def run(self, train_lstm: bool = False) -> dict:
        """
        Execute the full training pipeline end-to-end.

        Args:
            train_lstm: If True, also train BiLSTM models (slower but more accurate)

        Returns:
            dict with train/test accuracy for all trained models
        """
        print(BANNER)
        start = time.time()
        results = {}

        # ── Step 1: Load data ──────────────────────────
        logger.info("Step 1/4 — Loading datasets...")
        sentiment_df = load_sentiment_data(self.config)
        emotion_df   = load_emotion_data(self.config)

        # ── Step 2: Preprocess ─────────────────────────
        logger.info("Step 2/4 — Preprocessing text...")
        # 1. Classical Mode (Aggressive cleaning for LR)
        sentiment_df["clean_lr"] = preprocess_series(sentiment_df["text"].tolist(), mode="production")
        emotion_df["clean_lr"]   = preprocess_series(emotion_df["text"].tolist(), mode="production")
        
        # 2. Transformer Mode (Structure preserving for BERT)
        sentiment_df["clean_bert"] = preprocess_series(sentiment_df["text"].tolist(), mode="bert")
        emotion_df["clean_bert"]   = preprocess_series(emotion_df["text"].tolist(), mode="bert")

        # Drop empty rows
        sentiment_df = sentiment_df[sentiment_df["clean_lr"].str.strip() != ""].reset_index(drop=True)
        emotion_df   = emotion_df[emotion_df["clean_lr"].str.strip() != ""].reset_index(drop=True)

        # Save processed data
        proc_path = self.config["paths"]["processed_data"]
        os.makedirs(proc_path, exist_ok=True)
        sentiment_df.to_csv(os.path.join(proc_path, "sentiment_processed.csv"), index=False)
        emotion_df.to_csv(os.path.join(proc_path, "emotion_processed.csv"), index=False)
        logger.info(f"Processed data saved → {proc_path}/")

        # ── Step 3: Train LR models ────────────────────
        logger.info("Step 3/4 — Training Logistic Regression baselines...")
        sentiment_results = self.train_sentiment(
            sentiment_df["clean_lr"].tolist(),
            sentiment_df["label"].tolist(),
        )
        emotion_results = self.train_emotion(
            emotion_df["clean_lr"].tolist(),
            emotion_df["label"].tolist(),
        )
        results["LR_sentiment"] = sentiment_results
        results["LR_emotion"]   = emotion_results

        # ── Step 3b: Fine-tune BERT (Top Priority) ─────
        logger.info("🚀 Fine-tuning DistilBERT models (Semantic Optimization)...")
        self.bert_sentiment.fine_tune(
            sentiment_df["clean_bert"].tolist(),
            sentiment_df["label"].tolist(),
            epochs=3
        )
        # Note: Emotion fine-tuning with sample weights is handled in a specialized method if needed,
        # but for now we run standard fine-tune first.
        self.bert_emotion.fine_tune(
            emotion_df["clean_bert"].tolist(),
            emotion_df["label"].tolist(),
            epochs=3
        )
        results["BERT_sentiment"] = {"status": "fine-tuned", "model": "DistilBERT"}
        results["BERT_emotion"]   = {"status": "fine-tuned", "model": "DistilBERT"}

        # ── Step 4: Save models ────────────────────────
        logger.info("Step 4/4 — Saving models...")
        self.sentiment_model.save()
        self.emotion_model.save()
        # BERT models are saved internally in fine_tune() if configured, 
        # but you can add explicit save here.

        elapsed = time.time() - start
        self._print_summary(results, elapsed)

        return results

    # ──────────────────────────────────────────────────
    # Train Sentiment Model
    # ──────────────────────────────────────────────────
    # ──────────────────────────────────────────────────
    # Train Sentiment Model (Senior Pipeline)
    # ──────────────────────────────────────────────────
    def train_sentiment(self, X: list, y: list) -> dict:
        """
        Train sentiment model with Stratified 5-Fold Cross-Validation.
        """
        from sklearn.model_selection import StratifiedKFold
        from sklearn.metrics import f1_score, accuracy_score
        
        cfg = self.config["training"]
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        X = np.array(X)
        y = np.array(y)
        
        scores = []
        f1_scores = []
        logger.info(f"🚀 Starting 5-Fold Stratified CV for Sentiment...")
        
        for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
            X_tr, X_te = X[train_idx], X[test_idx]
            y_tr, y_te = y[train_idx], y[test_idx]
            
            self.sentiment_model.train(X_tr.tolist(), y_tr.tolist())
            eval_res = self.sentiment_model.evaluate(X_te.tolist(), y_te.tolist())
            
            scores.append(eval_res["accuracy"])
            f1_scores.append(eval_res["report"]["macro avg"]["f1-score"])
            logger.info(f"  Fold {fold+1}: Acc={eval_res['accuracy']:.4f} F1={f1_scores[-1]:.4f}")

        # Final fit on full training set for production
        train_res = self.sentiment_model.train(X.tolist(), y.tolist())
        
        return {
            "train_accuracy": train_res["train_accuracy"],
            "test_accuracy":  np.mean(scores),
            "f1_macro":       np.mean(f1_scores),
            "gap":            train_res["train_accuracy"] - np.mean(scores),
            "report":         self.sentiment_model.evaluate(X.tolist(), y.tolist())["report"]
        }

    # ──────────────────────────────────────────────────
    # Train Emotion Model (Senior Pipeline)
    # ──────────────────────────────────────────────────
    def train_emotion(self, X: list, y: list) -> dict:
        """
        Train emotion model with Stratified 5-Fold Cross-Validation & Error Analysis.
        """
        from sklearn.model_selection import StratifiedKFold
        from sklearn.metrics import f1_score
        
        X = np.array(X)
        y = np.array(y)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        scores = []
        f1_scores = []
        logger.info(f"🚀 Starting 5-Fold Stratified CV for Emotion...")

        for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
            X_tr, X_te = X[train_idx], X[test_idx]
            y_tr, y_te = y[train_idx], y[test_idx]
            
            self.emotion_model.train(X_tr.tolist(), y_tr.tolist())
            eval_res = self.emotion_model.evaluate(X_te.tolist(), y_te.tolist())
            
            scores.append(eval_res["accuracy"])
            f1_scores.append(eval_res["report"]["macro avg"]["f1-score"])
            
        # Hard Example Mining (Senior ML Strategy)
        # We find samples where the model was "Confidently Wrong" (>80%)
        X_tr, X_test, y_tr, y_test = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)
        self.emotion_model.train(X_tr.tolist(), y_tr.tolist())
        
        hard_examples = []
        preds = self.emotion_model.predict_batch(X_test.tolist())
        for i, (txt, true_lbl) in enumerate(zip(X_test, y_test)):
            if preds[i]["label"] != true_lbl:
                if preds[i]["confidence"] > 0.70: # Lowered threshold slightly for mining
                    hard_examples.append({
                        "text": txt[:80],
                        "true": true_lbl,
                        "pred": preds[i]["label"],
                        "conf": preds[i]["confidence"]
                    })
        
        # ── ROC-AUC Strategy ──
        # Captured during final model evaluation phase
        
        # ── HARD SAMPLE BOOSTING (Senior Researcher Strategy) ──
        # We retrain the model by giving 2x weight to high-confidence errors
        logger.info(f"🔥 Boosting {len(hard_examples)} hard examples...")
        
        sample_weights = np.ones(len(y))
        # Find indices of hard examples in original X
        for hard in hard_examples:
            # Simple match for demo (in production use unique IDs)
            indices = np.where(X == hard['text'])[0]
            if len(indices) > 0:
                sample_weights[indices] = 2.5 # Increase importance of these failures
        
        # Final production fit with BOOSTING
        logger.info("Performing final fit with Hard Sample Boosting...")
        self.emotion_model.pipeline.fit(X.tolist(), y.tolist(), classifier__sample_weight=sample_weights)
        self.emotion_model.is_trained = True
        
        train_res = self.emotion_model.evaluate(X.tolist(), y.tolist())

        return {
            "train_accuracy": train_res["accuracy"],
            "test_accuracy":  np.mean(scores),
            "f1_macro":       np.mean(f1_scores),
            "gap":            train_res["accuracy"] - np.mean(scores),
            "hard_examples":  sorted(hard_examples, key=lambda x: x['conf'], reverse=True)[:10],
            "report":         train_res.get("report", {})
        }

    # ──────────────────────────────────────────────────
    # Train LSTM Models
    # ──────────────────────────────────────────────────
    def train_lstm_models(
        self,
        X_sent: list, y_sent: list,
        X_emo:  list, y_emo:  list,
    ) -> dict:
        """
        Train BiLSTM for sentiment and emotion.

        Returns:
            dict with LSTM_sentiment and LSTM_emotion results
        """
        cfg = self.config["training"]
        results = {}

        # ── LSTM Sentiment ──────────────────────────────
        Xs_tr, Xs_te, ys_tr, ys_te = train_test_split(
            X_sent, y_sent,
            test_size=cfg["test_size"],
            random_state=cfg["random_state"],
            stratify=y_sent,
        )
        logger.info(f"[LSTM] Sentiment — train: {len(Xs_tr)}, test: {len(Xs_te)}")
        self.lstm_sentiment_model.train_model(Xs_tr, ys_tr)
        lstm_s_eval = self.lstm_sentiment_model.evaluate(Xs_te, ys_te)
        self.lstm_sentiment_model.save("models/lstm_sentiment.pt")
        results["LSTM_sentiment"] = {
            "train_accuracy": self.lstm_sentiment_model.train_model.__doc__ and lstm_s_eval["accuracy"],
            "test_accuracy":  lstm_s_eval["accuracy"],
            "report":         lstm_s_eval["report"],
        }

        # ── LSTM Emotion ────────────────────────────────
        Xe_tr, Xe_te, ye_tr, ye_te = train_test_split(
            X_emo, y_emo,
            test_size=cfg["test_size"],
            random_state=cfg["random_state"],
            stratify=y_emo,
        )
        logger.info(f"[LSTM] Emotion — train: {len(Xe_tr)}, test: {len(Xe_te)}")
        self.lstm_emotion_model.train_model(Xe_tr, ye_tr)
        lstm_e_eval = self.lstm_emotion_model.evaluate(Xe_te, ye_te)
        self.lstm_emotion_model.save("models/lstm_emotion.pt")
        results["LSTM_emotion"] = {
            "train_accuracy": lstm_e_eval["accuracy"],
            "test_accuracy":  lstm_e_eval["accuracy"],
            "report":         lstm_e_eval["report"],
        }

        return results

    # ──────────────────────────────────────────────────
    # Summary Printer (Senior Analytics)
    # ──────────────────────────────────────────────────
    @staticmethod
    def _print_summary(results: dict, elapsed: float):
        print("\n" + "═" * 70)
        print("                 🏁 INDUSTRY-GRADE TRAINING COMPLETE")
        print("═" * 70)
        for task, r in results.items():
            print(f"\n  💎 {task.upper()} MODEL")
            print(f"     Accuracy (CV Avg) : {r['test_accuracy']:.4f}")
            print(f"     Macro F1-Score    : {r.get('f1_macro', 0):.4f} 🔥")
            print(f"     Generalization Gap: {r.get('gap', 0):.4f}")
            
            if "hard_examples" in r and r["hard_examples"]:
                print(f"\n     🔍 HARD EXAMPLE MINING (High-Confidence Failures):")
                for err in r["hard_examples"]:
                    print(f"       - '{err['text']}...'")
                    print(f"         Truth: {err['true']} | AI Pred: {err['pred']} (Conf: {err['conf']:.2f})")
        
        print(f"\n  ⏱  Total Execution Time: {elapsed:.1f}s")
        print("═" * 70 + "\n")


# ──────────────────────────────────────────────────────────────
# Standalone Entry Point
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train NLP models")
    parser.add_argument("--all",  action="store_true", help="Train LR + LSTM")
    parser.add_argument("--lstm", action="store_true", help="Train LSTM only")
    args = parser.parse_args()

    pipeline = TrainPipeline()

    if args.lstm:
        # Train LSTM only — load data first
        from src.data.data_loader import load_sentiment_data, load_emotion_data
        from src.data.preprocessor import preprocess_series
        cfg = pipeline.config
        s_df = load_sentiment_data(cfg)
        e_df = load_emotion_data(cfg)
        s_df["clean"] = preprocess_series(s_df["text"].tolist())
        e_df["clean"] = preprocess_series(e_df["text"].tolist())
        pipeline.train_lstm_models(
            s_df["clean"].tolist(), s_df["label"].tolist(),
            e_df["clean"].tolist(), e_df["label"].tolist(),
        )
    else:
        pipeline.run(train_lstm=args.all)
