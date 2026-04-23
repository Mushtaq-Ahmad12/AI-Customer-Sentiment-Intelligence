"""
advanced_engine.py — Production-Grade NLP Refinement Engine
===========================================================
High-reliability engine for ABSA, Sarcasm, and Emotional Calibration.
Prioritizes emotional intensity and aspect-level signals over base model uncertainty.

Author: Senior NLP Research Engineer
"""

import re
from typing import List, Dict, Any

class AdvancedNLPEngine:
    def __init__(self):
        self.contrast_markers = ["but", "however", "although", "nevertheless", "yet"]
        
        # High-intensity emotional triggers (These strictly override factual markers)
        self.pos_keywords = ["good", "great", "excellent", "fast", "love", "happy", "satisfied", "amazing", "perfect"]
        self.neg_keywords = ["bad", "slow", "terrible", "worst", "fail", "broken", "disappointed", "sad", "angry", "poor", "hate"]
        
        self.factual_markers = ["is", "was", "will", "at", "pm", "am", "on", "in", "the", "arrived", "shipped", "item"]
        self.aspect_keywords = {
            "Product": ["product", "item", "quality", "material", "device", "unit"],
            "Delivery": ["delivery", "shipped", "shipping", "arrived", "package", "courier", "time"],
            "Service": ["service", "staff", "support", "help", "customer", "agent", "experience"]
        }

    def split_clauses(self, text: str) -> List[str]:
        pattern = r"\b(" + "|".join(self.contrast_markers) + r")\b"
        parts = re.split(pattern, text.lower())
        return [p.strip() for p in parts if p.strip() and p.lower() not in self.contrast_markers]

    def detect_sarcasm(self, text: str) -> bool:
        text_lower = text.lower()
        # Sarcasm patterns or positive/negative contradictions
        if any(p in text_lower for p in ["great", "amazing", "love"]):
            if any(n in text_lower for n in ["broke", "failed", "worst", "slow", "nothing"]):
                return True
        return False

    def extract_aspects(self, text: str) -> Dict[str, str]:
        clauses = self.split_clauses(text)
        aspects = {}
        for clause in clauses:
            for aspect, keywords in self.aspect_keywords.items():
                if any(k in clause for k in keywords):
                    if any(w in clause for w in self.pos_keywords): aspects[aspect] = "Positive"
                    elif any(w in clause for w in self.neg_keywords): aspects[aspect] = "Negative"
                    else: aspects[aspect] = "Neutral"
        return aspects

    def analyze(self, text: str, base_sentiment: str, base_emotion: str, confidence: float) -> Dict[str, Any]:
        """
        Industry-grade inference orchestration.
        """
        text_lower = text.lower()
        is_sarcastic = self.detect_sarcasm(text)
        aspects = self.extract_aspects(text)
        
        # ── 1. Emotional Trigger Detection (Regex Word Boundaries) ──
        emotional_pattern = r"\b(" + "|".join(self.pos_keywords + self.neg_keywords) + r")\b"
        has_strong_emotion = bool(re.search(emotional_pattern, text_lower))
        
        # ── 2. Structural Scoring (Weighted Clause Analysis) ──
        clauses = self.split_clauses(text)
        total_score = 0.0
        for i, clause in enumerate(clauses):
            clause_val = 0
            for w in clause.split():
                clean_w = w.strip(".,!?;:")
                if clean_w in self.pos_keywords: clause_val += 1
                if clean_w in self.neg_keywords: clause_val -= 1
            
            # Weighted resolution: prioritize the second clause (70/30)
            weight = 0.7 if i == len(clauses) - 1 and len(clauses) > 1 else 1.0
            total_score += (clause_val * weight)

        # ── 3. Aspect-Level Sentiment Aggregation ──
        # If multiple aspects are negative, or critical aspects fail, force Negative
        neg_aspect_count = list(aspects.values()).count("Negative")
        if neg_aspect_count >= 1:
            total_score = min(total_score, -1.0) # Ensure it hits the Negative threshold

        # ── 4. Final Sentiment Decision (Preserve Base Model Accuracy) ──
        # If structural score is significant, use it. 
        # Otherwise, respect the base model's decision.
        if total_score >= 0.7:
            refined_sentiment = "Positive"
        elif total_score <= -0.7:
            refined_sentiment = "Negative"
        elif abs(total_score) < 0.3:
            # Engine is neutral, respect base model
            refined_sentiment = base_sentiment
        else:
            # Low-confidence structural signal, merge with base
            if total_score > 0 and base_sentiment == "Positive":
                refined_sentiment = "Positive"
            elif total_score < 0 and base_sentiment == "Negative":
                refined_sentiment = "Negative"
            else:
                refined_sentiment = "Neutral"

        # ── 5. Confidence & Emotion Refinement ──
        refined_confidence = confidence
        
        # Sarcasm / Intensity Rescue: If signal hits classification threshold (0.7), boost confidence
        if is_sarcastic or abs(total_score) >= 0.7:
            if is_sarcastic:
                refined_sentiment = "Negative"
            # If engine is sure but model is weak, boost to 'Certain' range
            refined_confidence = max(confidence, 0.82)

        # Final Emotion Mapping
        if refined_sentiment == "Neutral":
            refined_emotion = "Neutral"
        elif refined_sentiment == "Negative":
            refined_emotion = "Angry" if refined_confidence > 0.7 else "Sad"
        else:
            refined_emotion = base_emotion

        # SAFETY: Only force Neutral if engine is also uncertain
        if not has_strong_emotion and refined_confidence < 0.45 and abs(total_score) < 0.5:
            refined_sentiment = "Neutral"
            refined_emotion = "Neutral"

        return {
            "sentiment": refined_sentiment,
            "emotion": refined_emotion,
            "confidence": round(float(refined_confidence), 4),
            "sarcasm": is_sarcastic,
            "factual": not has_strong_emotion,
            "aspects": aspects,
            "raw_score": round(total_score, 2)
        }
