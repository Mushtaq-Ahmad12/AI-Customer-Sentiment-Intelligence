"""
preprocessor.py
===============
Industry-level, Production NLP Preprocessing Pipeline.
Focuses on structural normalization while preserving strict semantic and grammatical integrity.

Key Features:
- Contraction Expansion (can't -> cannot)
- Slang Normalization (ngl -> not gonna lie)
- Compact Emoji Mapping (😊 -> EMOJI_POS)
- Grammar-Preserving Lemmatization (Prevents "is" -> "be")
- Multi-Model Support (TF-IDF, BiLSTM, BERT)

Author: AI Customer Sentiment Intelligence System
"""

import re
import string
import logging
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import emoji

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ── Configuration & Assets ────────────────────────────────────

_CONTRACTIONS = {
    "can't": "cannot", "won't": "will not", "n't": " not", "i'm": "i am",
    "it's": "it is", "they're": "they are", "you're": "you are", "we're": "we are",
    "i've": "i have", "you've": "you have", "he's": "he is", "she's": "she is",
    "shouldn't": "should not", "couldn't": "could not", "wouldn't": "would not",
    "don't": "do not", "doesn't": "does not", "didn't": "did not",
}

_SLANG_MAP = {
    "idk": "i do not know",
    "ngl": "not gonna lie",
    "lol": "laugh out loud",
    "asap": "as soon as possible",
    "btw": "by the way",
    "fyi": "for your information",
    "omg": "oh my god",
}

# Compact Emoji Sentiment Mapping
_EMOJI_SENTIMENT = {
    # Positive
    "😊": "EMOJI_POS", "🙂": "EMOJI_POS", "😄": "EMOJI_POS", "😁": "EMOJI_POS", "🥰": "EMOJI_POS",
    "😍": "EMOJI_POS", "😘": "EMOJI_POS", "😎": "EMOJI_POS", "👍": "EMOJI_POS", "❤️": "EMOJI_POS",
    # Negative
    "😡": "EMOJI_NEG", "😡": "EMOJI_NEG", "🤬": "EMOJI_NEG", "😞": "EMOJI_NEG", "😔": "EMOJI_NEG",
    "😒": "EMOJI_NEG", "👎": "EMOJI_NEG", "💔": "EMOJI_NEG", "😢": "EMOJI_NEG", "😭": "EMOJI_NEG",
    # Laugh
    "😂": "EMOJI_LAUGH", "🤣": "EMOJI_LAUGH", "😆": "EMOJI_LAUGH", "😅": "EMOJI_LAUGH",
}

# Words that should NEVER be lemmatized or removed (Preserve grammar/negation)
_PRESERVED_GRAMMAR = {"is", "was", "were", "been", "am", "are", "be", "it", "this", "that"}
_NEGATIONS = {"not", "no", "never", "neither", "nor", "none", "nothing", "barely", "hardly", "fail", "cannot"}
_STRUCTURAL_MODALS = {"could", "should", "would", "might", "must", "can", "will"}

# Refined Stopwords (Exclude negations and structural modals)
_STOP_WORDS = set(stopwords.words("english")) - (_NEGATIONS | _STRUCTURAL_MODALS | _PRESERVED_GRAMMAR)

_LEMMATIZER = WordNetLemmatizer()

# ──────────────────────────────────────────────────────────────
# Production Preprocessor Class
# ──────────────────────────────────────────────────────────────
class Preprocessor:
    def __init__(self, mode="production"):
        """
        :param mode: 'production' (balanced), 'bert' (minimal distortion), 'clean' (basic cleaning)
        """
        self.mode = mode
        self._ensure_resources()

    def _ensure_resources(self):
        import ssl
        try:
            _create_unverified_https_context = ssl._create_unverified_context
        except AttributeError:
            pass
        else:
            ssl._create_default_https_context = _create_unverified_https_context

        required = ["stopwords", "punkt", "wordnet", "omw-1.4", "averaged_perceptron_tagger_eng", "punkt_tab"]
        for res in required:
            try: nltk.download(res, quiet=True)
            except: pass

    def handle_emojis(self, text: str) -> str:
        """Map emojis to compact sentiment tokens."""
        for emj, token in _EMOJI_SENTIMENT.items():
            text = text.replace(emj, f" {token} ")
        
        # Remove remaining emojis to keep text clean
        text = emoji.replace_emoji(text, replace="")
        return text

    def clean_text(self, text: str) -> str:
        """Deep cleaning while preserving natural flow."""
        if not text: return ""
        
        # 1. Emoji Handling
        text = self.handle_emojis(text)
        
        # 2. Lowercase (optional for BERT, but standard for TF-IDF/LSTM)
        text = text.lower()

        # 3. Contraction Expansion
        for short, long in _CONTRACTIONS.items():
            text = re.sub(rf"\b{re.escape(short)}\b", long, text)

        # 4. Slang Normalization
        words = text.split()
        text = " ".join([_SLANG_MAP.get(w, w) for w in words])

        # 5. Noise Removal (Preserving alphanum and punctuation markers)
        text = re.sub(r"https?://\S+|www\.\S+", " ", text) # URLs
        text = re.sub(r"@\w+", " ", text) # Mentions
        text = re.sub(r"<.*?>", " ", text) # HTML
        
        # Selective Punctuation removal (keep sequence readable)
        text = re.sub(r"[^\w\s]", " ", text)
        
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def preprocess(self, text: str) -> str:
        """Deep level preprocessing and tokenization."""
        if not text: return ""
        
        # ── BERT Optimized Flow ──
        # Preserve structure, punctuation, and connectors for deep semantic context.
        if self.mode == "bert":
            text = self.handle_emojis(text)
            # Minimal cleaning: only normalize whitespace
            text = re.sub(r"\s+", " ", text).strip()
            return text

        cleaned = self.clean_text(text)
            
        tokens = word_tokenize(cleaned)
        pos_tags = nltk.pos_tag(tokens)
        
        res = []
        for word, tag in pos_tags:
            # 1. Preserve Negations & Structural Grammar
            if word in _NEGATIONS or word in _PRESERVED_GRAMMAR or word in _STRUCTURAL_MODALS:
                res.append(word)
                continue
                
            # 2. Selective Stopword Removal (if word is not special)
            if word in _STOP_WORDS:
                continue
            
            # 3. POS-Aware Lemmatization (Skip Verbs to preserve "is", "was", etc.)
            if tag.startswith('V'): # Verbs: Keep original tense/person
                res.append(word)
            elif tag in ['JJR', 'JJS', 'RBR', 'RBS']: # Comparatives: Keep intensity
                res.append(word)
            else:
                # Lemmatize Nouns and Adjectives
                wn_pos = self._get_wordnet_pos(tag)
                if wn_pos:
                    lemma = _LEMMATIZER.lemmatize(word, wn_pos)
                    res.append(lemma)
                else:
                    res.append(word)
                
        return " ".join(res)

    def _get_wordnet_pos(self, tag):
        if tag.startswith('J'): return wordnet.ADJ
        if tag.startswith('N'): return wordnet.NOUN
        if tag.startswith('R'): return wordnet.ADV
        return None

# ──────────────────────────────────────────────────────────────
# Public Interface
# ──────────────────────────────────────────────────────────────
_INSTANCE = Preprocessor()

def preprocess(text: str, mode="production") -> str:
    _INSTANCE.mode = mode
    return _INSTANCE.preprocess(text)

def preprocess_series(texts, mode="production"):
    return [preprocess(t, mode) for t in texts]

if __name__ == "__main__":
    samples = [
        "I can't wait to try this! 😊",
        "It's not bad, but could be better. 😂",
        "idk what to do ngl lol 😡",
        "The food was good, but the service is terrible.",
    ]
    
    print("=== Industry-Level Preprocessor Test ===\n")
    for s in samples:
        print(f"BEFORE: {s}")
        print(f"AFTER (Prod): {preprocess(s, mode='production')}")
        print(f"AFTER (BERT): {preprocess(s, mode='bert')}\n")
