"""
lstm_model.py
=============
PyTorch Bidirectional LSTM sentiment & emotion classifier.

Architecture:
    Input Tokens
        ↓
    Embedding Layer  (vocab_size × embed_dim)
        ↓
    Bidirectional LSTM  (hidden_dim × 2)
        ↓
    Dropout (0.5)
        ↓
    Fully Connected Layer
        ↓
    Softmax Output

Usage:
    model = LSTMModel(task='sentiment')
    model.train_model(X_train, y_train)
    result = model.predict("I love this product!")
    model.save("models/lstm_sentiment.pt")

Author: AI Customer Sentiment Intelligence System
"""

import os
import sys
import json
import logging
import pickle
import numpy as np
from collections import Counter
from typing import Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"LSTM running on: {DEVICE}")


# ─────────────────────────────────────────────────────────────
# Vocabulary Builder
# ─────────────────────────────────────────────────────────────
class Vocabulary:
    """Maps tokens to integer indices."""

    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"

    def __init__(self, max_size: int = 20000, min_freq: int = 2):
        self.max_size   = max_size
        self.min_freq   = min_freq
        self.token2idx  = {self.PAD_TOKEN: 0, self.UNK_TOKEN: 1}
        self.idx2token  = {0: self.PAD_TOKEN, 1: self.UNK_TOKEN}
        self._built     = False

    def build(self, texts: list[str]) -> None:
        """Build vocabulary from a list of text strings."""
        counter = Counter()
        for text in texts:
            counter.update(text.lower().split())

        vocab_words = [
            word for word, freq in counter.most_common(self.max_size)
            if freq >= self.min_freq
        ]
        for word in vocab_words:
            idx = len(self.token2idx)
            self.token2idx[word] = idx
            self.idx2token[idx]  = word

        self._built = True
        logger.info(f"Vocabulary built: {len(self.token2idx)} tokens")

    def encode(self, text: str, max_len: int = 100) -> list[int]:
        """Convert text to padded integer sequence."""
        tokens  = text.lower().split()[:max_len]
        indices = [self.token2idx.get(t, 1) for t in tokens]  # 1 = UNK
        # Pad to max_len
        indices += [0] * (max_len - len(indices))
        return indices

    def __len__(self):
        return len(self.token2idx)


# ─────────────────────────────────────────────────────────────
# PyTorch Dataset
# ─────────────────────────────────────────────────────────────
class TextDataset(Dataset):
    """PyTorch Dataset for text classification."""

    def __init__(
        self,
        texts:    list[str],
        labels:   list[int],
        vocab:    Vocabulary,
        max_len:  int = 100,
    ):
        self.sequences = [vocab.encode(t, max_len) for t in texts]
        self.labels    = labels
        self.max_len   = max_len

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.sequences[idx], dtype=torch.long),
            torch.tensor(self.labels[idx],    dtype=torch.long),
        )


# ─────────────────────────────────────────────────────────────
# BiLSTM Architecture
# ─────────────────────────────────────────────────────────────
class BiLSTMClassifier(nn.Module):
    """
    Bidirectional LSTM text classifier.

    Args:
        vocab_size:  Total vocabulary size
        embed_dim:   Embedding dimensions
        hidden_dim:  LSTM hidden state size
        num_layers:  Number of stacked LSTM layers
        num_classes: Output classes
        dropout:     Dropout probability
    """

    def __init__(
        self,
        vocab_size:  int,
        embed_dim:   int   = 128,
        hidden_dim:  int   = 256,
        num_layers:  int   = 2,
        num_classes: int   = 3,
        dropout:     float = 0.5,
        pad_idx:     int   = 0,
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size, embed_dim, padding_idx=pad_idx
        )
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(hidden_dim * 2, num_classes)  # ×2 for BiLSTM

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch, seq_len)
        embedded = self.dropout(self.embedding(x))          # (batch, seq, embed)
        output, (hidden, _) = self.lstm(embedded)           # output: (batch, seq, hidden*2)

        # Use mean pooling over time steps for stability
        pooled  = output.mean(dim=1)                        # (batch, hidden*2)
        dropped = self.dropout(pooled)
        return self.fc(dropped)                             # (batch, num_classes)


# ─────────────────────────────────────────────────────────────
# LSTMModel — High-Level Wrapper
# ─────────────────────────────────────────────────────────────
class LSTMModel:
    """
    High-level BiLSTM classifier wrapping training, evaluation, and inference.

    Attributes:
        task       (str):            'sentiment' or 'emotion'
        vocab      (Vocabulary):     Token-to-index mapping
        encoder    (LabelEncoder):   Label string ↔ int mapping
        model      (BiLSTMClassifier): PyTorch model
        is_trained (bool)
    """

    SENTIMENT_LABELS = ["Negative", "Neutral", "Positive"]
    EMOTION_LABELS   = ["Happy", "Sad", "Angry", "Fearful", "Neutral"]

    SENTIMENT_COLORS = {"Positive": "#2ECC71", "Negative": "#E74C3C", "Neutral": "#95A5A6"}
    EMOTION_COLORS   = {"Happy": "#F1C40F", "Sad": "#3498DB", "Angry": "#E74C3C",
                        "Fearful": "#9B59B6", "Neutral": "#95A5A6"}

    SENTIMENT_EMOJI  = {"Positive": "😊", "Negative": "😠", "Neutral": "😐"}
    EMOTION_EMOJI    = {"Happy": "😊", "Sad": "😢", "Angry": "😡",
                        "Fearful": "😨", "Neutral": "😐"}

    def __init__(
        self,
        task:       str = "sentiment",
        embed_dim:  int = 128,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout:    float = 0.5,
        max_len:    int = 100,
        batch_size: int = 64,
        epochs:     int = 8,
        lr:         float = 1e-3,
        config_path: str = "config/config.yaml",
    ):
        self.task       = task
        self.embed_dim  = embed_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout    = dropout
        self.max_len    = max_len
        self.batch_size = batch_size
        self.epochs     = epochs
        self.lr         = lr

        self.vocab      = Vocabulary()
        self.encoder    = LabelEncoder()
        self.model: Optional[BiLSTMClassifier] = None
        self.is_trained = False

        label_colors = self.SENTIMENT_COLORS if task == "sentiment" else self.EMOTION_COLORS
        label_emojis = self.SENTIMENT_EMOJI  if task == "sentiment" else self.EMOTION_EMOJI
        self.label_colors = label_colors
        self.label_emojis = label_emojis

    # ── Training ─────────────────────────────────────────
    def train_model(self, X_train: list, y_train: list) -> dict:
        """
        Train the BiLSTM model with Class-Weighted loss to handle imbalance.
        """
        logger.info(f"[LSTM] Training {self.task} model on {len(X_train)} samples...")

        self.vocab.build(X_train)
        y_enc = self.encoder.fit_transform(y_train)
        num_classes = len(self.encoder.classes_)

        # ── Industry Fix: Handle Class Imbalance with Weights ──
        class_counts = Counter(y_enc)
        total = sum(class_counts.values())
        weights = torch.tensor([total / class_counts[i] for i in range(num_classes)], dtype=torch.float).to(DEVICE)
        
        self.model = BiLSTMClassifier(
            vocab_size  = len(self.vocab),
            num_classes = num_classes,
        ).to(DEVICE)

        dataset = TextDataset(X_train, y_enc.tolist(), self.vocab, self.max_len)
        loader  = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        optimizer  = optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-5)
        scheduler  = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=2)
        criterion  = nn.CrossEntropyLoss(weight=weights)

        best_acc = 0.0
        for epoch in range(self.epochs):
            self.model.train()
            total_loss = 0.0
            all_preds, all_targets = [], []

            for batch_x, batch_y in loader:
                batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
                optimizer.zero_grad()
                logits = self.model(batch_x)
                loss   = criterion(logits, batch_y)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                
                total_loss += loss.item()
                all_preds.extend(logits.argmax(dim=1).cpu().numpy())
                all_targets.extend(batch_y.cpu().numpy())

            acc = accuracy_score(all_targets, all_preds)
            scheduler.step(acc)
            
            logger.info(f"Epoch {epoch+1}/{self.epochs} | Loss: {total_loss/len(loader):.4f} | Acc: {acc:.4f}")
            if acc > best_acc: best_acc = acc

        self.is_trained = True
        return {"train_accuracy": best_acc}

    # ── Inference with Calibration ───────────────────────
    def predict(self, text: str, temperature: float = 2.0) -> dict:
        """
        Predict label with Temperature Scaling calibration.
        Higher temperature = softer, more calibrated probabilities.
        """
        self._check_trained()
        self.model.eval()

        with torch.no_grad():
            seq    = torch.tensor([self.vocab.encode(text)], dtype=torch.long).to(DEVICE)
            logits = self.model(seq)
            
            # Apply Temperature Scaling
            # Calibrates overconfidence in Softmax
            calibrated_logits = logits / temperature
            probs = torch.softmax(calibrated_logits, dim=1)[0].cpu().numpy()

        classes = self.encoder.classes_
        idx     = int(np.argmax(probs))
        label   = classes[idx]
        
        return {
            "label":      label,
            "confidence": round(float(probs[idx]), 4),
            "scores":     {c: round(float(p), 4) for c, p in zip(classes, probs)},
            "color":      self.label_colors.get(label, "#FFFFFF"),
            "emoji":      self.label_emojis.get(label, ""),
            "version":    "lstm_v2.1_calibrated"
        }

    def _check_trained(self):
        if not self.is_trained or self.model is None:
            raise RuntimeError("Model not trained or loaded.")


# ─────────────────────────────────────────────────────────────
# Quick Test
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import os
    import sys
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
    
    model = LSTMModel(task="sentiment", epochs=3)
    X = [
        "i love this product it is amazing and wonderful",
        "this is terrible the worst experience i have ever had",
        "the item arrived on tuesday nothing much to say",
        "absolutely fantastic would buy again great quality",
        "very disappointed never using this service again",
        "mediocre experience nothing special whatsoever",
    ] * 20  # repeat for training stability

    y = ["Positive", "Negative", "Neutral",
         "Positive", "Negative", "Neutral"] * 20

    model.train_model(X, y)

    tests = [
        "wow this is so good I love it",
        "absolutely terrible waste of money",
        "it was delivered this morning",
    ]
    for t in tests:
        r = model.predict(t)
        print(f"  {t[:45]!r:48s} → {r['label']} ({r['confidence']:.2%})")
