import streamlit as st
import os
import sys
import time
import torch
import numpy as np
import pandas as pd

# Ensure project root is on the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), ".")))

from src.model.sentiment_model import SentimentModel
from src.model.emotion_model import EmotionModel
from src.model.bert_model import BERTModel

# ── Page Configuration ────────────────────────────────────────
st.set_page_config(
    page_title="AI Customer Sentiment Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium Look
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
    }
    .prediction-card {
        padding: 20px;
        border-radius: 10px;
        background-color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        margin-bottom: 20px;
    }
    .metric-label {
        font-size: 14px;
        color: #6c757d;
        font-weight: 500;
    }
    .metric-value {
        font-size: 24px;
        font-weight: bold;
        color: #212529;
    }
    </style>
""", unsafe_allow_html=True)

# ── Model Loading (Cached) ───────────────────────────────────
@st.cache_resource
def load_models(version="2.1.1"): # Incremented version for cache refresh
    """Load both Classical (LR) and Transformer (BERT) models."""
    with st.spinner("🚀 Initializing AI Engine..."):
        # 1. Classical Models (Fast)
        sent_lr = SentimentModel()
        emo_lr = EmotionModel()
        sent_lr.load("models/sentiment_model.pkl")
        emo_lr.load("models/emotion_model.pkl")
        
        # 2. Transformer Models (Accurate)
        sent_bert = BERTModel(task="sentiment")
        emo_bert = BERTModel(task="emotion")
        
        # Load local fine-tuned weights (Fallbacks to HF if not found)
        sent_bert.load("models/bert_sentiment")
        emo_bert.load("models/bert_emotion")

        # 3. Advanced NLP Engine (Sarcasm, ABSA, Neutrality)
        from src.nlp.advanced_engine import AdvancedNLPEngine
        advanced_engine = AdvancedNLPEngine()
        
        return {
            "LR": {"sentiment": sent_lr, "emotion": emo_lr},
            "BERT": {"sentiment": sent_bert, "emotion": emo_bert},
            "Advanced": advanced_engine
        }

models = load_models()

# ── Sidebar Configuration ────────────────────────────────────
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/2103/2103633.png", width=100)
st.sidebar.title("System Settings")

inference_mode = st.sidebar.radio(
    "Inference Engine",
    ["Fast (Logistic Regression)", "Accurate (DistilBERT)"],
    index=1,
    help="Fast mode uses statistical keywords. Accurate mode uses deep semantic context."
)

st.sidebar.markdown("---")
st.sidebar.info(
    "**Hardware Status:**\n"
    f"Running on: `{'GPU' if torch.cuda.is_available() else 'CPU'}`"
)

# ── Main UI ──────────────────────────────────────────────────
st.title("🧠 AI Customer Sentiment Intelligence")
st.markdown("#### Industry-Grade Emotion Analytics & Aspect-Based Sentiment (ABSA)")

input_text = st.text_area(
    "Enter Customer Feedback / Message:",
    placeholder="Type something here (e.g., 'The product is great but the delivery was late...')",
    height=120
)

col1, col2, col3 = st.columns([1, 1, 1])
with col2:
    analyze_btn = st.button("🔍 Run Advanced Analysis")

if analyze_btn or input_text:
    if not input_text.strip():
        st.warning("Please enter some text to analyze.")
    else:
        # Determine engine
        engine_key = "LR" if "Fast" in inference_mode else "BERT"
        
        with st.spinner(f"Running Multi-Stage Analysis..."):
            start_time = time.time()
            
            # ── Phase 1: Multi-Model Base Classification ──────────
            base_sent = models[engine_key]["sentiment"].predict(input_text)
            base_emo  = models[engine_key]["emotion"].predict(input_text)
            
            # ── Phase 2: Advanced Refinement & Context Logic ─────
            # Detect sarcasm, factual style, and aspect-level conflicts
            adv_res = models["Advanced"].analyze(
                text=input_text, 
                base_sentiment=base_sent["label"], 
                base_emotion=base_emo["label"],
                confidence=base_sent["confidence"]
            )
            
            # ── Phase 3: Senior Safety Layer (Decision Merging) ──
            # Initialize with base results
            sent_res = base_sent.copy()
            emo_res  = base_emo.copy()

            # Rule 1: Factual sentences are Neutral ONLY if the structural score is weak
            if adv_res["factual"] and abs(adv_res.get("raw_score", 0)) < 0.7:
                sent_res.update({
                    "label": "Neutral",
                    "confidence": min(base_sent["confidence"], 0.85),
                    "color": "#95A5A6", "emoji": "😐",
                    "scores": {"Positive": 0.05, "Negative": 0.05, "Neutral": 0.90}
                })
                emo_res.update({
                    "label": "Neutral", "confidence": 0.90,
                    "color": "#95A5A6", "emoji": "😐",
                    "scores": {k: 0.0 for k in emo_res["scores"]}
                })
                emo_res["scores"]["Neutral"] = 1.0
            
            elif len(set(adv_res["aspects"].values())) > 1:
                sent_res.update({
                    "label": "Neutral", "confidence": 0.92,
                    "color": "#95A5A6", "emoji": "😐",
                    "scores": {"Positive": 0.1, "Negative": 0.1, "Neutral": 0.8}
                })
            
            # Rule 3: Sarcasm Override
            elif adv_res["sarcasm"]:
                sent_res.update({
                    "label": adv_res["sentiment"], 
                    "confidence": adv_res["confidence"],
                    "color": "#E74C3C" if adv_res["sentiment"] == "Negative" else "#2ECC71",
                    "emoji": "😠" if adv_res["sentiment"] == "Negative" else "😊",
                    "scores": {adv_res["sentiment"]: 0.95, "Neutral": 0.05}
                })
            
            else:
                # Standard Refinement: Trust engine if base confidence is low
                if base_sent["confidence"] < 0.65 or adv_res["sentiment"] == "Neutral":
                    sent_res["label"] = adv_res["sentiment"]
                    sent_res["confidence"] = adv_res["confidence"]
                
                emo_res["label"] = adv_res["emotion"]

            # ── Phase 4: Robust Metadata Mapping ───────────────
            # Safe fallbacks for colors and emojis to prevent crashes
            emo_model = models[engine_key]["emotion"]
            sent_model = models[engine_key]["sentiment"]
            
            # Update Emotion UI Attributes
            emo_label = emo_res["label"]
            emo_res["emoji"] = (
                getattr(emo_model, "label_emojis", {}).get(emo_label) or 
                getattr(emo_model, "LABEL_EMOJI", {}).get(emo_label, "😐")
            )
            emo_res["color"] = (
                getattr(emo_model, "label_colors", {}).get(emo_label) or 
                getattr(emo_model, "LABEL_COLORS", {}).get(emo_label, "#95A5A6")
            )
            
            # Update Sentiment UI Attributes (Critical for Label/Emoji sync)
            sent_label = sent_res["label"]
            sent_res["emoji"] = (
                getattr(sent_model, "label_emojis", {}).get(sent_label) or 
                getattr(sent_model, "LABEL_EMOJI", {}).get(sent_label) or
                ("😊" if sent_label == "Positive" else "😠" if sent_label == "Negative" else "😐")
            )
            sent_res["color"] = (
                getattr(sent_model, "label_colors", {}).get(sent_label) or 
                getattr(sent_model, "LABEL_COLORS", {}).get(sent_label) or
                ("#2ECC71" if sent_label == "Positive" else "#E74C3C" if sent_label == "Negative" else "#95A5A6")
            )
            
            # Ensure scores exist (fallback to empty dict if somehow missing)
            if "scores" not in sent_res: sent_res["scores"] = {"Neutral": 1.0}
            if "scores" not in emo_res:  emo_res["scores"] = {"Neutral": 1.0}
            
            latency = time.time() - start_time

        # ── Advanced Insights (Sarcasm/Factual) ──
        insight_cols = st.columns(3)
        with insight_cols[0]:
            if adv_res["sarcasm"]:
                st.error("😏 Sarcasm Detected")
            else:
                st.success("📝 Literal/Neutral Style")
        with insight_cols[1]:
            if adv_res["factual"]:
                st.info("📊 Factual/Informational")
            else:
                st.warning("🗣️ Opinionated/Emotional")
        with insight_cols[2]:
            st.metric("Latency", f"{latency:.3f}s")

        # ── Results Display ──
        st.markdown("---")
        res_col1, res_col2 = st.columns(2)

        with res_col1:
            st.markdown(f"""
                <div class="prediction-card">
                    <div class="metric-label">REFINED SENTIMENT</div>
                    <div class="metric-value" style="color: {sent_res['color']}">{sent_res['emoji']} {sent_res['label']}</div>
                    <div style="margin-top:10px;">
                        <small>Calibrated Confidence: {sent_res['confidence']:.2%}</small>
                    </div>
                </div>
            """, unsafe_allow_html=True)

        with res_col2:
            st.markdown(f"""
                <div class="prediction-card">
                    <div class="metric-label">PRIMARY EMOTION</div>
                    <div class="metric-value" style="color: {emo_res['color']}">{emo_res['emoji']} {emo_res['label']}</div>
                    <div style="margin-top:10px;">
                        <small>Refinement Confidence: {emo_res['confidence']:.2%}</small>
                    </div>
                </div>
            """, unsafe_allow_html=True)

        # ── Senior Diagnostics Expanders ──
        with st.expander("🔍 Engine Diagnostics & Integrity Report"):
            diag_col1, diag_col2 = st.columns(2)
            with diag_col1:
                st.write("**NLP Engine Internals**")
                st.write(f"- Raw Structural Score: `{adv_res.get('raw_score', 0):.2f}`")
                st.write(f"- Factual Marker Detected: `{'✅ Yes' if adv_res['factual'] else '❌ No'}`")
                st.write(f"- Sarcasm Flag: `{'⚠️ Yes' if adv_res['sarcasm'] else '✅ Clean'}`")
            with diag_col2:
                st.write("**Detected Aspects (ABSA)**")
                if adv_res["aspects"]:
                    for asp, sent in adv_res["aspects"].items():
                        st.write(f"- {asp}: `{sent}`")
                else:
                    st.write("*No clear business aspects detected.*")
            
            st.markdown("---")
            st.write("**Refined Probability Distribution (Emotion)**")
            emo_order = ["Happy", "Sad", "Angry", "Fearful", "Neutral"]
            st.bar_chart(pd.Series(emo_res['scores']).reindex(emo_order).fillna(0))

        # ── Sidebar Version Info (Forces Cache Clear) ──
        st.sidebar.markdown("---")
        st.sidebar.caption("System Version: 2.1.0-RESCUE-ENABLED")

        # ── ABSA Section (New) ──
        if adv_res["aspects"]:
            st.markdown("#### 🧩 Aspect-Based Sentiment Analysis (ABSA)")
            aspect_cols = st.columns(len(adv_res["aspects"]))
            for i, (aspect, sentiment) in enumerate(adv_res["aspects"].items()):
                with aspect_cols[i]:
                    color = "#2ECC71" if sentiment == "Positive" else "#E74C3C" if sentiment == "Negative" else "#95A5A6"
                    st.markdown(f"""
                        <div style="padding:15px; border-radius:5px; border-left: 5px solid {color}; background-color: #fcfcfc;">
                            <b>{aspect}</b><br/>
                            <span style="color: {color}">{sentiment}</span>
                        </div>
                    """, unsafe_allow_html=True)

        # Detailed Probability Distribution
        with st.expander("📊 View Detailed Probability Distribution"):
            tab1, tab2 = st.tabs(["Sentiment Scores", "Emotion Scores"])
            with tab1:
                s_order = ["Negative", "Neutral", "Positive"]
                st.bar_chart(pd.Series(sent_res['scores']).reindex(s_order).fillna(0))
            with tab2:
                e_order = ["Happy", "Sad", "Angry", "Fearful", "Neutral"]
                st.bar_chart(pd.Series(emo_res['scores']).reindex(e_order).fillna(0))

        st.caption(f"🚀 Inference completed in {latency:.4f}s using {engine_key} architecture.")

# ── Footer ───────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<center><small>Built by Senior NLP Research Engineer | Powered by PyTorch & DistilBERT</small></center>",
    unsafe_allow_html=True
)
