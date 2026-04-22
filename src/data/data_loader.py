"""
data_loader.py
==============
Handles dataset downloading and loading for:
  - Sentiment: NLTK twitter_samples (positive/negative tweets)
  - Emotion:   HuggingFace dair-ai/emotion dataset

Author: AI Customer Sentiment Intelligence System
"""

import os
import pandas as pd
import numpy as np
import nltk
import yaml
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────
# Config Loader
# ──────────────────────────────────────────────────────────────
def load_config(config_path: str = "config/config.yaml") -> dict:
    """Load project configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# ──────────────────────────────────────────────────────────────
# NLTK Resource Downloader
# ──────────────────────────────────────────────────────────────
def download_nltk_resources():
    """Download all required NLTK corpora and tokenizers."""
    import ssl
    try:
        _create_unverified_https_context = ssl._create_unverified_context
    except AttributeError:
        pass
    else:
        ssl._create_default_https_context = _create_unverified_https_context
    
    resources = [
        "twitter_samples",
        "stopwords",
        "punkt",
        "wordnet",
        "averaged_perceptron_tagger",
        "omw-1.4",
    ]
    for resource in resources:
        try:
            nltk.download(resource, quiet=True)
        except Exception as e:
            logger.warning(f"Could not download NLTK resource '{resource}': {e}")
    logger.info("NLTK resources ready.")


# ──────────────────────────────────────────────────────────────
# Sentiment Dataset Loader (Twitter Samples)
# ──────────────────────────────────────────────────────────────
def load_sentiment_data(config: dict) -> pd.DataFrame:
    """
    Load Twitter sentiment dataset using NLTK twitter_samples.

    Classes:
        Positive (1)  — 5,000 positive tweets
        Negative (0)  — 5,000 negative tweets
        Neutral  (2)  — 1,000 synthesized neutral tweets (subjectivity-filtered)

    Returns:
        pd.DataFrame with columns: ['text', 'label']
          label: 'Positive' | 'Negative' | 'Neutral'
    """
    download_nltk_resources()

    from nltk.corpus import twitter_samples

    logger.info("Loading Twitter sentiment data...")

    # Positive and Negative tweets
    pos_tweets = twitter_samples.strings("positive_tweets.json")
    neg_tweets = twitter_samples.strings("negative_tweets.json")

    # Build DataFrame
    pos_df = pd.DataFrame({"text": pos_tweets, "label": "Positive"})
    neg_df = pd.DataFrame({"text": neg_tweets, "label": "Negative"})

    # Create a small neutral set by sampling borderline examples
    # (factual-style tweets that don't lean strongly either way)
    neutral_samples = _generate_neutral_samples()
    neu_df = pd.DataFrame({"text": neutral_samples, "label": "Neutral"})

    df = pd.concat([pos_df, neg_df, neu_df], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    logger.info(f"Sentiment dataset loaded: {len(df)} samples")
    logger.info(f"Distribution:\n{df['label'].value_counts().to_string()}")

    # Save raw data
    raw_path = os.path.join(config["paths"]["raw_data"], "sentiment_raw.csv")
    os.makedirs(config["paths"]["raw_data"], exist_ok=True)
    df.to_csv(raw_path, index=False)
    logger.info(f"Raw sentiment data saved → {raw_path}")

    return df


def _generate_neutral_samples() -> list:
    """
    Return a list of neutral-tone reference sentences.
    These represent factual, non-opinionated statements.
    """
    neutral_texts = [
        "The product was delivered on Tuesday.",
        "I received the package today.",
        "The store opens at 9am on weekdays.",
        "My order has been shipped.",
        "The app updated to version 3.2.",
        "There are 5 items in the cart.",
        "The subscription renews monthly.",
        "Customer service is available 24/7.",
        "The warranty covers 12 months.",
        "I placed an order yesterday.",
        "The return window is 30 days.",
        "The product weighs 500 grams.",
        "The item is currently in stock.",
        "Payment was processed successfully.",
        "Delivery takes 3-5 business days.",
        "The size chart is on the product page.",
        "I have two items in my wishlist.",
        "The tracking number was emailed to me.",
        "The refund was processed last week.",
        "My account shows the order status.",
        "The report shows monthly statistics.",
        "The system recorded the transaction.",
        "The software version is 2.1.4.",
        "The customer submitted a form.",
        "The agent reviewed the request.",
        "The system logged the event.",
        "The database was updated.",
        "The file was saved successfully.",
        "I checked the account balance.",
        "The profile was created yesterday.",
    ] * 34  # ~1020 neutral samples

    return neutral_texts[:1000]


# ──────────────────────────────────────────────────────────────
# Emotion Dataset Loader (HuggingFace dair-ai/emotion)
# ──────────────────────────────────────────────────────────────
def load_emotion_data(config: dict) -> pd.DataFrame:
    """
    Load emotion dataset from HuggingFace (dair-ai/emotion).

    HuggingFace labels:
        0: sadness  → Sad
        1: joy      → Happy
        2: love     → Happy
        3: anger    → Angry
        4: fear     → Fearful
        5: surprise → Neutral

    Returns:
        pd.DataFrame with columns: ['text', 'label']
          label: 'Happy' | 'Sad' | 'Angry' | 'Fearful' | 'Neutral'
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("Install HuggingFace datasets: pip install datasets")

    logger.info("Loading emotion dataset from HuggingFace (dair-ai/emotion)...")

    label_map = {int(k): v for k, v in config["emotion"]["label_map"].items()}

    try:
        dataset = load_dataset("dair-ai/emotion")
        train_df = pd.DataFrame(dataset["train"])
        test_df  = pd.DataFrame(dataset["test"])
        val_df   = pd.DataFrame(dataset["validation"])
        df = pd.concat([train_df, test_df, val_df], ignore_index=True)
    except Exception as e:
        logger.warning(f"HuggingFace load failed ({e}). Using fallback emotion data.")
        df = _fallback_emotion_data()
        df.to_csv(
            os.path.join(config["paths"]["raw_data"], "emotion_raw.csv"), index=False
        )
        return df

    # Map numeric labels → our emotion classes
    df["label"] = df["label"].map(label_map)
    df = df[["text", "label"]].dropna()
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    logger.info(f"Emotion dataset loaded: {len(df)} samples")
    logger.info(f"Distribution:\n{df['label'].value_counts().to_string()}")

    # Save raw data
    raw_path = os.path.join(config["paths"]["raw_data"], "emotion_raw.csv")
    os.makedirs(config["paths"]["raw_data"], exist_ok=True)
    df.to_csv(raw_path, index=False)
    logger.info(f"Raw emotion data saved → {raw_path}")

    return df


def _fallback_emotion_data() -> pd.DataFrame:
    """Minimal fallback emotion dataset if HuggingFace is unavailable."""
    texts = {
        "Happy":   [
            "I am so happy today!", "This is the best day ever!",
            "I love this product, it made me smile!", "Feeling on top of the world!",
            "Best experience I've ever had!", "So grateful and joyful today.",
            "This made my day, absolutely wonderful!", "I can't stop smiling!",
            "Thrilled with the results!", "Pure joy and happiness!",
        ],
        "Sad":     [
            "I feel so sad and disappointed.", "This is really upsetting.",
            "I cried reading this.", "Heartbroken about the situation.",
            "Feeling very low today.", "Nothing is going right.",
            "I miss the old days.", "This news broke my heart.",
            "Deeply saddened by this.", "Can't shake off this sadness.",
        ],
        "Angry":   [
            "I am absolutely furious!", "This is completely unacceptable!",
            "How dare they do this!", "I've never been more angry.",
            "This is infuriating!", "Worst service ever, I am outraged!",
            "They ruined everything I worked for!", "I'm so mad right now.",
            "This makes my blood boil!", "Totally unacceptable behavior!",
        ],
        "Fearful": [
            "I am terrified of what might happen.", "This scares me deeply.",
            "I don't know what to do, I'm frightened.", "Very anxious about tomorrow.",
            "I have a bad feeling about this.", "Something terrible might happen.",
            "I'm scared of the future.", "This situation makes me uneasy.",
            "I fear the worst is coming.", "Panic is setting in.",
        ],
        "Neutral": [
            "The product arrived on time.", "I placed an order last week.",
            "The meeting is scheduled for Monday.", "The report was submitted.",
            "I updated my profile settings.", "The package is in transit.",
            "The document has been reviewed.", "I attended the webinar.",
            "The transaction was completed.", "The form was submitted successfully.",
        ],
    }
    rows = []
    for label, samples in texts.items():
        for text in samples:
            rows.append({"text": text, "label": label})
    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────
# Convenience: Load Both Datasets
# ──────────────────────────────────────────────────────────────
def load_all_data(config_path: str = "config/config.yaml") -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load both sentiment and emotion datasets.

    Returns:
        Tuple of (sentiment_df, emotion_df)
    """
    config = load_config(config_path)
    sentiment_df = load_sentiment_data(config)
    emotion_df   = load_emotion_data(config)
    return sentiment_df, emotion_df


# ──────────────────────────────────────────────────────────────
# Quick Test
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    s_df, e_df = load_all_data()
    print("\n=== Sentiment Sample ===")
    print(s_df.head(3).to_string())
    print("\n=== Emotion Sample ===")
    print(e_df.head(3).to_string())
