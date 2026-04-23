"""
bert_model.py
=============
DistilBERT-based sentiment & emotion classifier using HuggingFace Transformers.

Uses pre-trained DistilBERT models fine-tuned for:
  - Sentiment: distilbert-base-uncased-finetuned-sst-2-english
  - Emotion:   bhadresh-savani/distilbert-base-uncased-emotion

No fine-tuning required — these models are production-ready out of the box.
Results are re-mapped to our unified label schema.

Usage:
    bert = BERTModel(task='sentiment')
    result = bert.predict("This product is amazing!")
    print(result)

Author: AI Customer Sentiment Intelligence System
"""

import os
import logging
import numpy as np
from typing import Optional, List, Dict, Any

# Disable HF Hub symlink warnings on Windows
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# Label Mapping  (HuggingFace → our schema)
# ─────────────────────────────────────────────────────────────

# SST-2 fine-tuned model outputs two labels
_SENTIMENT_MAP = {
    "POSITIVE": "Positive",
    "NEGATIVE": "Negative",
    "LABEL_0":  "Negative",
    "LABEL_1":  "Positive",
    "neutral":  "Neutral",
}

# bhadresh-savani/distilbert-base-uncased-emotion outputs 6 labels
_EMOTION_MAP = {
    "joy":      "Happy",
    "sadness":  "Sad",
    "anger":    "Angry",
    "fear":     "Fearful",
    "surprise": "Neutral",
    "love":     "Happy",
}

# UI metadata
_SENTIMENT_COLORS = {"Positive": "#2ECC71", "Negative": "#E74C3C", "Neutral": "#95A5A6"}
_EMOTION_COLORS   = {"Happy": "#F1C40F",    "Sad": "#3498DB",      "Angry": "#E74C3C",
                     "Fearful": "#9B59B6",  "Neutral": "#95A5A6"}
_SENTIMENT_EMOJI  = {"Positive": "😊", "Negative": "😠", "Neutral": "😐"}
_EMOTION_EMOJI    = {"Happy": "😊", "Sad": "😢", "Angry": "😡", "Fearful": "😨", "Neutral": "😐"}

# Model identifiers on HuggingFace Hub
_HF_SENTIMENT_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"
_HF_EMOTION_MODEL   = "bhadresh-savani/distilbert-base-uncased-emotion"


# ─────────────────────────────────────────────────────────────
# BERTModel Class
# ─────────────────────────────────────────────────────────────
class BERTModel:
    """
    DistilBERT-powered text classifier (sentiment or emotion).

    Loads a pre-trained HuggingFace model and wraps it in a
    consistent predict() interface identical to SentimentModel and LSTMModel.

    Attributes:
        task       (str):   'sentiment' or 'emotion'
        _pipeline  :        HuggingFace transformers pipeline (lazy-loaded)
        is_loaded  (bool):  True once the HF model is downloaded & cached
    """

    def __init__(self, task: str = "sentiment", config_path: str = "config/config.yaml"):
        if task not in ("sentiment", "emotion"):
            raise ValueError("task must be 'sentiment' or 'emotion'")

        self.task      = task
        self._pipeline = None
        self.is_loaded = False
        self.config_path = config_path

        # Senior Label Mapping (Strict)
        if task == "sentiment":
            self.label_map = _SENTIMENT_MAP
            self._hf_model = _HF_SENTIMENT_MODEL
        else:
            self.label_map = _EMOTION_MAP
            self._hf_model = _HF_EMOTION_MODEL

        self.label_colors = _SENTIMENT_COLORS if task == "sentiment" else _EMOTION_COLORS
        self.label_emojis = _SENTIMENT_EMOJI  if task == "sentiment" else _EMOTION_EMOJI

    # ── Lazy model loading ───────────────────────────────
    def load(self) -> bool:
        """Load fine-tuned model from disk or fallback to HuggingFace."""
        path = f"models/bert_{self.task}"
        if os.path.exists(path):
            from transformers import pipeline as hf_pipeline
            logger.info(f"[BERT] Loading local fine-tuned model from {path}...")
            self._pipeline = hf_pipeline(
                "text-classification", model=path, tokenizer=path, top_k=None
            )
            self.is_loaded = True
            return True
        return self._load_from_hf()

    def _load_from_hf(self) -> bool:
        """Original HF loading logic."""
        if self.is_loaded: return True
        try:
            from transformers import pipeline as hf_pipeline
            logger.info(f"[BERT] Loading base '{self._hf_model}' from HuggingFace...")
            self._pipeline = hf_pipeline(
                task="text-classification", model=self._hf_model, top_k=None, truncation=True, max_length=512
            )
            self.is_loaded = True
            return True
        except Exception as e:
            logger.error(f"[BERT] Load error: {e}")
            return False

    # ── Fine-tuning (Enterprise Optimization) ───────────
    def fine_tune(self, X: list, y: list, epochs: int = 4, lr: float = 2e-5, batch_size: int = 16, sample_weights: Optional[np.ndarray] = None):
        """
        Production-ready fine-tuning with Gradient Clipping, Class Weighting, and Validation.
        """
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, Dataset
        from torch.optim import AdamW
        from transformers import get_linear_schedule_with_warmup, DistilBertForSequenceClassification, DistilBertTokenizer
        from sklearn.utils.class_weight import compute_class_weight
        from sklearn.metrics import f1_score, confusion_matrix, accuracy_score
        from sklearn.model_selection import train_test_split

        # 1. Setup Labels & Model
        id2label = self.label_map
        label2id = {v: k for k, v in id2label.items()}
        num_labels = len(id2label)

        tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
        model = DistilBertForSequenceClassification.from_pretrained(
            "distilbert-base-uncased", 
            num_labels=num_labels,
            id2label=id2label,
            label2id=label2id
        )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)

        # 2. Split for Validation
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)

        # 3. Handle Imbalance (Class Weighting)
        weights = compute_class_weight(class_weight="balanced", classes=np.unique(y_train), y=y_train)
        class_weights = torch.tensor(weights, dtype=torch.float).to(device)

        # 4. Prepare Datasets
        class TextDataset(Dataset):
            def __init__(self, texts, labels):
                self.encodings = tokenizer(texts, truncation=True, padding=True, max_length=128)
                self.labels = [label2id[l] for l in labels]
            def __getitem__(self, idx):
                item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
                item['labels'] = torch.tensor(self.labels[idx])
                return item
            def __len__(self): return len(self.labels)

        train_loader = DataLoader(TextDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
        val_loader   = DataLoader(TextDataset(X_val, y_val), batch_size=batch_size)

        # 5. Optimizer & Loss
        optimizer = AdamW(model.parameters(), lr=lr)
        total_steps = len(train_loader) * epochs
        scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)
        
        # Loss with Class Weights
        criterion = nn.CrossEntropyLoss(weight=class_weights)

        # 6. Training Loop
        logger.info(f"🚀 Fine-tuning {self.task} on {device} (Epochs: {epochs}, LR: {lr})")
        for epoch in range(epochs):
            model.train()
            total_loss = 0
            for batch in train_loader:
                optimizer.zero_grad()
                input_ids = batch['input_ids'].to(device)
                mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)

                outputs = model(input_ids, attention_mask=mask)
                loss = criterion(outputs.logits, labels)
                
                loss.backward()
                # Gradient Clipping (1.0)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
                optimizer.step()
                scheduler.step()
                total_loss += loss.item()

            # 7. Validation Step
            model.eval()
            val_preds = []
            val_true  = []
            with torch.no_grad():
                for batch in val_loader:
                    input_ids = batch['input_ids'].to(device)
                    mask = batch['attention_mask'].to(device)
                    labels = batch['labels'].to(device)
                    
                    outputs = model(input_ids, attention_mask=mask)
                    preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()
                    val_preds.extend(preds)
                    val_true.extend(labels.cpu().numpy())

            f1 = f1_score(val_true, val_preds, average='macro')
            logger.info(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(train_loader):.4f} | Val F1: {f1:.4f}")
            if epoch == epochs - 1:
                logger.info(f"Final Confusion Matrix:\n{confusion_matrix(val_true, val_preds)}")

        # Update pipeline for inference
        from transformers import pipeline as hf_pipeline
        self._pipeline = hf_pipeline("text-classification", model=model, tokenizer=tokenizer, device=device, top_k=None)
        self.is_loaded = True
        logger.info(f"✅ {self.task} fine-tuning complete.")
        
        return {
            "test_accuracy": accuracy_score(val_true, val_preds),
            "f1_macro": f1,
            "status": "fine-tuned"
        }

    # ── Prediction (Calibrated) ─────────────────────────
    def predict(self, text: str, temperature: float = 1.5, threshold: float = 0.45) -> dict:
        """
        Classify text with Temperature Scaling and Uncertainty Rejection.
        """
        if not self.is_loaded: self.load()
        if not text or not text.strip(): return self._empty_result()

        try:
            result = self._pipeline(text[:1024])[0]
            
            # Map probabilities
            raw_scores = {item['label']: item['score'] for item in result}
            
            # 1. Temperature Scaling
            # Flatten logits equivalent via power-normalization on scores
            calibrated = {k: v**(1/temperature) for k, v in raw_scores.items()}
            total = sum(calibrated.values())
            calibrated = {k: round(v / total, 4) for k, v in calibrated.items()}

            # ── Senior Label Remapping ──
            # Map HF labels (e.g., LABEL_1, POSITIVE) to our schema (Positive)
            remapped_calibrated = {}
            for raw_lbl, score in calibrated.items():
                target_lbl = self.label_map.get(raw_lbl, raw_lbl)
                remapped_calibrated[target_lbl] = remapped_calibrated.get(target_lbl, 0) + score
            
            calibrated = remapped_calibrated
            best_label = max(calibrated, key=calibrated.get)
            confidence = calibrated[best_label]

            # 2. Confidence Threshold (Safeguard)
            if confidence < threshold:
                best_label = "Neutral"

            return {
                "label":      best_label,
                "confidence": confidence,
                "scores":     calibrated,
                "color":      self.label_colors.get(best_label, "#95A5A6"),
                "emoji":      self.label_emojis.get(best_label, "😐"),
                "model":      f"bert-{self.task}-v2",
            }
        except Exception as e:
            logger.warning(f"Prediction error: {e}")
            return self._fallback_result(text)

        except Exception as e:
            logger.warning(f"[BERT] Prediction error: {e}. Using fallback.")
            return self._fallback_result(text)

    def predict_batch(self, texts: list[str]) -> list[dict]:
        """Run predict() on each text in a list."""
        return [self.predict(t) for t in texts]

    # ── Save / Load ──────────────────────────────────────
    def save(self, path: str = None):
        """Persist the fine-tuned model to disk."""
        if not self.is_loaded: return
        if path is None:
            path = f"models/bert_{self.task}"
        
        logger.info(f"[BERT] Saving fine-tuned model to {path}...")
        self._pipeline.model.save_pretrained(path)
        self._pipeline.tokenizer.save_pretrained(path)
        logger.info("✅ BERT model saved.")

    def load(self, path: str = None):
        """Load a fine-tuned model from disk or fallback to HF."""
        if path is None:
            path = f"models/bert_{self.task}"
        
        if os.path.isdir(path):
            from transformers import pipeline as hf_pipeline
            logger.info(f"[BERT] Loading local fine-tuned model from {path}...")
            self._pipeline = hf_pipeline(
                "text-classification", model=path, tokenizer=path, top_k=None
            )
            self.is_loaded = True
            return True
        
        # Fallback to standard HF loading (already implemented in load() but we call it here)
        return self._load_from_hf()

    def _load_from_hf(self) -> bool:
        """Original HF loading logic."""
        if self.is_loaded: return True
        try:
            from transformers import pipeline as hf_pipeline
            logger.info(f"[BERT] Loading base '{self._hf_model}' from HuggingFace...")
            self._pipeline = hf_pipeline(
                task="text-classification", model=self._hf_model, top_k=None, truncation=True, max_length=512
            )
            self.is_loaded = True
            return True
        except Exception as e:
            logger.error(f"[BERT] Load error: {e}")
            return False
    def _empty_result(self) -> dict:
        label = "Neutral"
        return {
            "label":      label,
            "confidence": 0.0,
            "scores":     {label: 0.0},
            "color":      self.label_colors.get(label, "#95A5A6"),
            "emoji":      self.label_emojis.get(label, "😐"),
            "model":      "bert",
        }

    def _fallback_result(self, text: str) -> dict:
        """Simple keyword fallback when BERT is unavailable."""
        text_lower = text.lower()
        if self.task == "sentiment":
            if any(w in text_lower for w in ["love", "great", "amazing", "excellent", "happy"]):
                label = "Positive"
            elif any(w in text_lower for w in ["hate", "terrible", "awful", "bad", "angry"]):
                label = "Negative"
            else:
                label = "Neutral"
        else:
            if any(w in text_lower for w in ["happy", "joy", "love", "great"]):
                label = "Happy"
            elif any(w in text_lower for w in ["sad", "disappoint", "cry"]):
                label = "Sad"
            elif any(w in text_lower for w in ["angry", "furious", "outraged"]):
                label = "Angry"
            elif any(w in text_lower for w in ["scared", "fear", "terrified"]):
                label = "Fearful"
            else:
                label = "Neutral"

        return {
            "label":      label,
            "confidence": 0.6,
            "scores":     {label: 0.6},
            "color":      self.label_colors.get(label, "#FFFFFF"),
            "emoji":      self.label_emojis.get(label, "😐"),
            "model":      "bert-fallback",
        }

    @property
    def model_name(self) -> str:
        return self._hf_model


# ─────────────────────────────────────────────────────────────
# Quick Test
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import os
    import sys
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
    
    print("=== BERT Sentiment ===")
    sent_model = BERTModel(task="sentiment")
    sent_model.load()

    tests = [
        "I absolutely love this product! Best purchase ever!",
        "Terrible experience. Completely furious. Never again!",
        "The package arrived on Thursday. Nothing special.",
    ]
    for t in tests:
        r = sent_model.predict(t)
        print(f"  {r['emoji']} {r['label']:10s} ({r['confidence']:.2%})  — {t[:50]}")

    print("\n=== BERT Emotion ===")
    emo_model = BERTModel(task="emotion")
    emo_model.load()

    for t in tests:
        r = emo_model.predict(t)
        print(f"  {r['emoji']} {r['label']:10s} ({r['confidence']:.2%})  — {t[:50]}")
