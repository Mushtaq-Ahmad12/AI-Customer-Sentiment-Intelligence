"""
dashboard.py
============
Streamlit-based real-time analytics dashboard.

Tabs:
    1. 🔍 Single Analysis  — Analyze one text input instantly
    2. 📂 Batch Upload     — Upload CSV and analyze all rows
    3. 📊 Analytics        — Visual charts from batch results

Run via:
    streamlit run run_app.py

Author: AI Customer Sentiment Intelligence System
"""

import os
import sys
import io
import time
import logging

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.pipeline.predict_pipeline import PredictPipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# Page Config (must be first Streamlit call)
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Sentiment Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
# Custom CSS — Premium Dark Design
# ─────────────────────────────────────────────────────────────
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── Root Variables ───────────────────────────────────────── */
:root {
    --primary:     #6C63FF;
    --primary-dark:#5A52D5;
    --success:     #2ECC71;
    --danger:      #E74C3C;
    --warning:     #F39C12;
    --info:        #3498DB;
    --text:        #E8EAF0;
    --muted:       #8892A4;
    --bg-card:     rgba(255,255,255,0.04);
    --border:      rgba(255,255,255,0.08);
    --radius:      16px;
    --shadow:      0 8px 32px rgba(0,0,0,0.3);
}

/* ── Global ───────────────────────────────────────────────── */
* { font-family: 'Inter', sans-serif !important; }

/* ── Main Background ─────────────────────────────────────── */
/* ── Main Background ─────────────────────────────────────── */
.stApp {
    background: #1a0f2e !important; /* Rich Dark Plum */
}

/* ── Sidebar ─────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: #110920 !important;
    border-right: 1px solid rgba(255,255,255,0.1) !important;
}

/* ── Model Selection (Radio) Coloring ────────────────────── */
div[data-testid="stRadio"] label {
    color: #a78bfa !important;  /* High-visibility Lilac */
    font-weight: 700 !important;
    font-size: 1.1rem !important;
}
div[data-testid="stRadio"] div[role="radiogroup"] > div {
    background: rgba(167, 139, 250, 0.08); /* Subtle highlight */
    border-radius: 12px;
    padding: 2px 8px;
    margin-bottom: 6px;
}

/* ── Header Banner ───────────────────────────────────────── */
.header-banner {
    background: linear-gradient(135deg, #6C63FF 0%, #A855F7 50%, #EC4899 100%);
    border-radius: var(--radius);
    padding: 2.5rem 2rem;
    margin-bottom: 2rem;
    text-align: center;
    box-shadow: var(--shadow);
}
.header-banner h1 {
    color: white !important;
    font-size: 2.4rem !important;
    font-weight: 800 !important;
    margin: 0 !important;
    letter-spacing: -0.5px;
}
.header-banner p {
    color: rgba(255,255,255,0.85) !important;
    font-size: 1.05rem;
    margin-top: 0.5rem !important;
}

/* ── Cards ───────────────────────────────────────────────── */
.metric-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.5rem;
    text-align: center;
    backdrop-filter: blur(10px);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.metric-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 12px 40px rgba(108,99,255,0.2);
}
.metric-card .value {
    font-size: 2.2rem;
    font-weight: 800;
    line-height: 1.1;
}
.metric-card .label {
    color: var(--muted);
    font-size: 0.85rem;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    margin-top: 0.3rem;
}

/* ── Result Card ─────────────────────────────────────────── */
.result-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 2rem;
    margin-top: 1rem;
    backdrop-filter: blur(10px);
}
.result-label {
    font-size: 2.8rem;
    font-weight: 800;
    line-height: 1;
}
.result-sub {
    color: var(--muted);
    font-size: 0.9rem;
    margin-top: 0.2rem;
}

/* ── Confidence Bar ──────────────────────────────────────── */
.conf-bar-container {
    background: rgba(255,255,255,0.06);
    border-radius: 50px;
    height: 8px;
    margin-top: 0.6rem;
    overflow: hidden;
}
.conf-bar-fill {
    height: 100%;
    border-radius: 50px;
    transition: width 0.6s ease;
}

/* ── Keyword Tags ────────────────────────────────────────── */
.keyword-tag {
    display: inline-block;
    background: rgba(108,99,255,0.15);
    border: 1px solid rgba(108,99,255,0.35);
    color: #A5A0FF;
    border-radius: 50px;
    padding: 4px 14px;
    font-size: 0.82rem;
    font-weight: 500;
    margin: 3px;
}

/* ── Status Pills ─────────────────────────────────────────── */
.pill-positive { background: rgba(46,204,113,0.15); color: #2ECC71; border: 1px solid rgba(46,204,113,0.3); border-radius: 50px; padding: 3px 12px; font-size: 0.82rem; font-weight: 600; }
.pill-negative { background: rgba(231,76,60,0.15);  color: #E74C3C; border: 1px solid rgba(231,76,60,0.3);  border-radius: 50px; padding: 3px 12px; font-size: 0.82rem; font-weight: 600; }
.pill-neutral  { background: rgba(149,165,166,0.15);color: #95A5A6; border: 1px solid rgba(149,165,166,0.3);border-radius: 50px; padding: 3px 12px; font-size: 0.82rem; font-weight: 600; }

/* ── Section Title ───────────────────────────────────────── */
.section-title {
    font-size: 1.2rem;
    font-weight: 700;
    color: var(--text);
    margin-bottom: 1rem;
    padding-bottom: 0.5rem;
    border-bottom: 2px solid var(--primary);
    display: inline-block;
}

/* ── Streamlit overrides ─────────────────────────────────── */
.stTextArea textarea {
    background: rgba(0, 0, 0, 0.4) !important;
    border: 1px solid rgba(255, 255, 255, 0.2) !important;
    border-radius: 12px !important;
    color: #FFFFFF !important;  /* Pure white for maximum visibility */
    font-size: 1.1rem !important; /* Slightly larger text */
    font-weight: 500 !important;
}
.stTextArea textarea:focus {
    border-color: #818cf8 !important;
    background: rgba(0, 0, 0, 0.6) !important;
    box-shadow: 0 0 0 2px rgba(129, 140, 248, 0.3) !important;
}
.stButton > button {
    background: linear-gradient(135deg, #6C63FF, #A855F7) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    padding: 0.65rem 2rem !important;
    width: 100% !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    box-shadow: 0 4px 20px rgba(108,99,255,0.5) !important;
    transform: translateY(-1px) !important;
}
div[data-testid="stTab"] button {
    font-weight: 600 !important;
    font-size: 0.95rem !important;
}
.stDataFrame { border-radius: 12px !important; overflow: hidden !important; }
hr { border-color: var(--border) !important; }
</style>
"""

# ─────────────────────────────────────────────────────────────
# Plotly Chart Theme
# ─────────────────────────────────────────────────────────────
CHART_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter", color="#E8EAF0"),
    showlegend=True,
    margin=dict(l=20, r=20, t=40, b=20),
)

SENTIMENT_COLORS = {
    "Positive": "#2ECC71",
    "Negative": "#E74C3C",
    "Neutral":  "#95A5A6",
}
EMOTION_COLORS = {
    "Happy":   "#F1C40F",
    "Sad":     "#3498DB",
    "Angry":   "#E74C3C",
    "Fearful": "#9B59B6",
    "Neutral": "#95A5A6",
}


# ─────────────────────────────────────────────────────────────
# Session State & Pipeline Loading
# ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_pipeline(model_type: str = "lr") -> PredictPipeline:
    """Load prediction pipeline once per model_type and cache it."""
    return PredictPipeline(model_type=model_type, auto_load=True)


def get_batch_results() -> pd.DataFrame | None:
    return st.session_state.get("batch_results", None)


# ─────────────────────────────────────────────────────────────
# UI Components
# ─────────────────────────────────────────────────────────────
def render_header():
    st.markdown("""
    <div class="header-banner">
        <h1>🧠 AI Customer Sentiment Intelligence</h1>
        <p>Real-Time NLP Analytics — Sentiment · Emotion · Keywords</p>
    </div>
    """, unsafe_allow_html=True)


def render_sidebar(pipeline: PredictPipeline):
    with st.sidebar:
        st.markdown("### 🤖 Model Selection")
        model_choice = st.radio(
            "Choose inference model:",
            options=["lr", "lstm", "bert", "ensemble"],
            format_func=lambda x: {
                "lr":       "⚡ Logistic Regression (Fast)",
                "lstm":     "🔁 BiLSTM (Sequence-Aware)",
                "bert":     "🤖 DistilBERT (Contextual)",
                "ensemble": "🔥 Enterprise Ensemble (Sovereign)",
            }[x],
            key="model_choice",
            index=3,  # Default to Ensemble
        )
        st.session_state["active_model"] = model_choice

        model_info = {
            "lr":       ("~88% accuracy", "Instant", "#2ECC71"),
            "lstm":     ("~91% accuracy", "Fast",    "#3498DB"),
            "bert":     ("~94% accuracy", "Moderate","#9B59B6"),
            "ensemble": ("~96% accuracy", "Optimized","#A78BFA"),
        }
        acc, speed, color = model_info[model_choice]
        st.markdown(
            f'<div style="background:rgba(167,139,250,0.1);border-radius:10px;padding:12px;margin-top:5px;border:1px solid rgba(167,139,250,0.2)">'
            f'<span style="color:{color};font-weight:800;font-size:1.1rem">{acc}</span><br>'
            f'<span style="color:#A5A0FF;font-size:0.85rem">Speed: <b>{speed}</b></span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.divider()
        st.markdown("### 🧠 System Status")
        status = "🟢 Models Loaded" if pipeline.models_loaded else "🔴 Not Loaded"
        st.markdown(f"**{status}**")
        st.markdown(f"**Active:** `{pipeline.model_type.upper()}`")

        st.divider()
        st.markdown("### 🏷️ Sentiment Labels")
        for label, color in [("😊 Positive","#2ECC71"),("😠 Negative","#E74C3C"),("😐 Neutral","#95A5A6")]:
            st.markdown(f'<span style="color:{color};font-weight:600">{label}</span>', unsafe_allow_html=True)

        st.divider()
        st.markdown("### 💡 Emotion Labels")
        for label, color in [("😊 Happy","#F1C40F"),("😢 Sad","#3498DB"),("😡 Angry","#E74C3C"),
                              ("😨 Fearful","#9B59B6"),("😐 Neutral","#95A5A6")]:
            st.markdown(f'<span style="color:{color};font-weight:600">{label}</span>', unsafe_allow_html=True)

        st.divider()
        st.markdown("### ℹ️ Architecture")
        st.code("Frontend (Streamlit)\n      ↓\nFlask API Backend\n      ↓\nModel Layer\n  ├── LR (TF-IDF)\n  ├── BiLSTM\n  └── DistilBERT\n      ↓\nNLP Processing", language=None)



def render_result_card(result: dict):
    """Render the full analysis result as a beautiful card."""
    s = result["sentiment"]
    e = result["emotion"]
    kws = result["keywords"]

    col1, col2 = st.columns(2)

    # ── Sentiment ──────────────────────────────────────────
    with col1:
        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-sub">SENTIMENT ANALYSIS</div>
                <div class="result-label" style="color:{s['color']}">{s['emoji']} {s['label']}</div>
                <div class="result-sub" style="margin-top:0.5rem">Confidence: <b>{s['confidence']:.1%}</b></div>
                <div class="conf-bar-container">
                    <div class="conf-bar-fill" style="width:{s['confidence']*100:.1f}%; background:{s['color']}"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**Score Breakdown**")
        for label, score in s["scores"].items():
            color = SENTIMENT_COLORS.get(label, "#ccc")
            col_a, col_b = st.columns([3, 1])
            with col_a:
                st.markdown(f'<span style="color:{color}">{label}</span>', unsafe_allow_html=True)
                st.progress(float(score))
            with col_b:
                st.markdown(f"<br><b>{score:.2%}</b>", unsafe_allow_html=True)

    # ── Emotion ────────────────────────────────────────────
    with col2:
        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-sub">EMOTION DETECTION</div>
                <div class="result-label" style="color:{e['color']}">{e['emoji']} {e['label']}</div>
                <div class="result-sub" style="margin-top:0.5rem">Confidence: <b>{e['confidence']:.1%}</b></div>
                <div class="conf-bar-container">
                    <div class="conf-bar-fill" style="width:{e['confidence']*100:.1f}%; background:{e['color']}"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**Score Breakdown**")
        for label, score in e["scores"].items():
            color = EMOTION_COLORS.get(label, "#ccc")
            col_a, col_b = st.columns([3, 1])
            with col_a:
                st.markdown(f'<span style="color:{color}">{label}</span>', unsafe_allow_html=True)
                st.progress(float(score))
            with col_b:
                st.markdown(f"<br><b>{score:.2%}</b>", unsafe_allow_html=True)

    # ── Keywords ──────────────────────────────────────────
    st.divider()
    tc1, tc2 = st.columns([2, 1])
    
    with tc1:
        st.markdown('<p class="section-title">🔑 Analysis Keywords</p>', unsafe_allow_html=True)
        if kws:
            tags_html = "".join(
                f'<span class="keyword-tag">{kw}</span>'
                for kw, _ in kws[:10]
            )
            st.markdown(tags_html, unsafe_allow_html=True)
        else:
            st.markdown("*No significant keywords extracted.*")

    with tc2:
        st.markdown('<p class="section-title">💡 Confidence Drivers</p>', unsafe_allow_html=True)
        # Show explanation keywords from the models if available
        expl = set(s.get("explanation", []) + e.get("explanation", []))
        if expl:
            expl_html = "".join(
                f'<div style="color:#A78BFA; font-weight:600; font-size:0.9rem">✦ {w}</div>'
                for w in expl
            )
            st.markdown(expl_html, unsafe_allow_html=True)
        else:
            st.markdown("*Contextual signals*")

    # ── Metadata ──────────────────────────────────────────
    st.divider()
    mc1, mc2, mc3 = st.columns(3)
    mc1.metric("📝 Word Count", result["word_count"])
    mc2.metric("🔤 Char Count", result["char_count"])
    mc3.metric("🔑 Keywords Found", len(kws))


# ─────────────────────────────────────────────────────────────
# Chart Builders
# ─────────────────────────────────────────────────────────────
def make_sentiment_pie(analytics: dict) -> go.Figure:
    counts = analytics.get("sentiment_counts", {})
    labels = list(counts.keys())
    values = list(counts.values())
    colors = [SENTIMENT_COLORS.get(l, "#aaa") for l in labels]

    fig = go.Figure(go.Pie(
        labels=labels,
        values=values,
        hole=0.55,
        marker=dict(colors=colors, line=dict(color="#1a1a2e", width=2)),
        textinfo="label+percent",
        textfont=dict(size=13, color="white"),
    ))
    fig.update_layout(
        title="Sentiment Distribution",
        **CHART_LAYOUT,
        legend=dict(orientation="h", yanchor="bottom", y=-0.2),
    )
    return fig


def make_emotion_bar(analytics: dict) -> go.Figure:
    counts = analytics.get("emotion_counts", {})
    labels = list(counts.keys())
    values = list(counts.values())
    colors = [EMOTION_COLORS.get(l, "#aaa") for l in labels]

    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation="h",
        marker=dict(color=colors, line=dict(color="rgba(0,0,0,0.3)", width=1)),
        text=[f"{v}" for v in values],
        textposition="outside",
        textfont=dict(color="white"),
    ))
    fig.update_layout(
        title="Emotion Distribution",
        xaxis_title="Count",
        yaxis=dict(autorange="reversed"),
        **CHART_LAYOUT,
    )
    return fig


def make_keyword_bar(analytics: dict) -> go.Figure:
    keywords = analytics.get("top_keywords", [])
    if not keywords:
        return go.Figure()

    kw_labels = [k for k, _ in keywords[:12]]
    kw_counts = [c for _, c in keywords[:12]]

    fig = go.Figure(go.Bar(
        x=kw_labels,
        y=kw_counts,
        marker=dict(
            color=kw_counts,
            colorscale="Purples",
            line=dict(color="rgba(0,0,0,0.3)", width=1),
        ),
        text=kw_counts,
        textposition="outside",
        textfont=dict(color="white"),
    ))
    fig.update_layout(
        title="Top Keywords Frequency",
        xaxis_title="Keyword",
        yaxis_title="Count",
        xaxis=dict(tickangle=-35),
        **CHART_LAYOUT,
    )
    return fig


def make_confidence_gauge(value: float, label: str, color: str) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value * 100,
        number=dict(suffix="%", font=dict(size=28, color="white")),
        gauge=dict(
            axis=dict(range=[0, 100], tickcolor="white"),
            bar=dict(color=color),
            bgcolor="rgba(255,255,255,0.05)",
            steps=[
                dict(range=[0, 40],  color="rgba(255,255,255,0.03)"),
                dict(range=[40, 70], color="rgba(255,255,255,0.06)"),
                dict(range=[70, 100],color="rgba(255,255,255,0.10)"),
            ],
        ),
        title=dict(text=label, font=dict(size=14, color="#8892A4")),
    ))
    # Merge global layout with gauge-specific overrides
    layout = CHART_LAYOUT.copy()
    layout.update(
        height=220,
        margin=dict(l=20, r=20, t=50, b=20)
    )
    fig.update_layout(**layout)
    return fig


# ─────────────────────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────────────────────
def tab_single_analysis(pipeline: PredictPipeline):
    """Tab 1 — Single text analysis."""
    st.markdown('<p class="section-title">🔍 Real-Time Text Analysis</p>', unsafe_allow_html=True)

    # Sample texts for quick testing
    sample_texts = {
        "Select a sample…": "",
        "😊 Positive Review": "I absolutely love this product! The quality is outstanding and delivery was super fast. Will definitely buy again!",
        "😠 Angry Complaint": "This is completely unacceptable! The product broke on day 1 and customer service was terrible. Total waste of money!",
        "😢 Sad Feedback":    "I'm really disappointed. I had high hopes but the experience was very underwhelming and left me feeling sad.",
        "😨 Anxious Message": "I'm very worried about my order. It's been 2 weeks and I'm scared it got lost. Very anxious about this.",
        "😐 Neutral Text":    "The package arrived on Thursday as scheduled. The product matches the description on the website.",
    }

    selected = st.selectbox("💡 Try a sample text:", list(sample_texts.keys()))
    prefill  = sample_texts[selected]

    user_input = st.text_area(
        "📝 Enter your text (tweet, review, comment):",
        value=prefill,
        height=140,
        placeholder="Type or paste customer feedback here…",
        key="single_input",
    )

    analyze_btn = st.button("⚡ Analyze Now", key="analyze_btn")

    if analyze_btn:
        if not user_input.strip():
            st.warning("⚠️ Please enter some text to analyze.")
        elif not pipeline.models_loaded:
            st.error(
                "❌ Models are not loaded. Please run the training pipeline first:\n\n"
                "```\npython -m src.pipeline.train_pipeline\n```"
            )
        else:
            with st.spinner("🔍 Analyzing…"):
                start  = time.time()
                result = pipeline.analyze(user_input)
                elapsed = time.time() - start

            st.success(f"✅ Analysis complete in **{elapsed:.3f}s**")
            render_result_card(result)

            # ── Confidence Gauges ──────────────────────────
            st.divider()
            st.markdown('<p class="section-title">📊 Confidence Gauges</p>', unsafe_allow_html=True)
            g1, g2 = st.columns(2)
            with g1:
                s = result["sentiment"]
                st.plotly_chart(
                    make_confidence_gauge(s["confidence"], f"Sentiment: {s['label']}", s["color"]),
                    use_container_width=True,
                )
            with g2:
                e = result["emotion"]
                st.plotly_chart(
                    make_confidence_gauge(e["confidence"], f"Emotion: {e['label']}", e["color"]),
                    use_container_width=True,
                )


def tab_batch_upload(pipeline: PredictPipeline):
    """Tab 2 — Batch CSV upload and analysis."""
    st.markdown('<p class="section-title">📂 Batch CSV Analysis</p>', unsafe_allow_html=True)

    st.info(
        "📋 **Upload a CSV file** with a `text` column containing customer feedback.\n\n"
        "The system will analyze every row and return enriched results.",
        icon="ℹ️",
    )

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        key="csv_uploader",
    )

    # ── Generate sample CSV ────────────────────────────────
    with st.expander("📥 Download Sample CSV Template"):
        sample_data = pd.DataFrame({
            "text": [
                "I love this product, it is absolutely amazing!",
                "Terrible experience, very disappointed and angry.",
                "The delivery was on time. Nothing special.",
                "Feeling so sad that this did not work as expected.",
                "Best customer service ever! Very happy!",
            ]
        })
        csv_bytes = sample_data.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download sample_reviews.csv",
            data=csv_bytes,
            file_name="sample_reviews.csv",
            mime="text/csv",
        )

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
        except Exception as e:
            st.error(f"❌ Failed to read CSV: {e}")
            return

        if "text" not in df.columns:
            st.error("❌ CSV must contain a `text` column.")
            return

        st.success(f"✅ Loaded **{len(df)}** rows from `{uploaded_file.name}`")
        st.dataframe(df.head(5), use_container_width=True)

        if not pipeline.models_loaded:
            st.error("❌ Models not loaded. Train models first.")
            return

        if st.button("🚀 Run Batch Analysis", key="batch_btn"):
            progress = st.progress(0, text="Starting batch analysis…")

            with st.spinner(f"Analyzing {len(df)} texts…"):
                result_df = pipeline.analyze_batch(df, show_progress=False)

            progress.progress(100, text="Done!")

            st.session_state["batch_results"] = result_df
            st.success(f"✅ Batch analysis complete — **{len(result_df)}** rows processed.")

            # Show results table
            display_cols = [
                "text", "sentiment_label", "sentiment_emoji",
                "emotion_label", "emotion_emoji", "keywords",
            ]
            available = [c for c in display_cols if c in result_df.columns]
            st.dataframe(result_df[available], use_container_width=True)

            # Download button
            csv_out = result_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download Results CSV",
                data=csv_out,
                file_name="sentiment_results.csv",
                mime="text/csv",
                key="download_results",
            )


def tab_analytics(pipeline: PredictPipeline):
    """Tab 3 — Visual analytics dashboard from batch results."""
    st.markdown('<p class="section-title">📊 Analytics Dashboard</p>', unsafe_allow_html=True)

    result_df = get_batch_results()

    if result_df is None:
        st.info(
            "📂 No batch data yet. Upload a CSV in the **Batch Upload** tab first.",
            icon="ℹ️",
        )

        # Demo mode with synthetic data
        st.divider()
        st.markdown("### 🎭 Demo Mode — Sample Analytics")
        demo_analytics = {
            "total_samples":   500,
            "sentiment_counts": {"Positive": 245, "Negative": 185, "Neutral": 70},
            "sentiment_pct":    {"Positive": 49.0, "Negative": 37.0, "Neutral": 14.0},
            "emotion_counts":   {"Happy": 210, "Angry": 145, "Sad": 80, "Fearful": 40, "Neutral": 25},
            "emotion_pct":      {"Happy": 42.0, "Angry": 29.0, "Sad": 16.0, "Fearful": 8.0, "Neutral": 5.0},
            "top_keywords": [
                ("product quality", 58), ("customer service", 47), ("fast delivery", 41),
                ("great experience", 38), ("terrible", 35), ("amazing", 33),
                ("support team", 28), ("return policy", 25), ("packaging", 22), ("price", 20),
            ],
        }
        _render_analytics_charts(demo_analytics)
        return

    analytics = pipeline.get_analytics(result_df)
    _render_analytics_charts(analytics)


def _render_analytics_charts(analytics: dict):
    """Render all analytics charts from an analytics dict."""
    total = analytics.get("total_samples", 0)

    # ── Summary KPI Cards ─────────────────────────────────
    st.markdown("#### 📌 Summary")
    sentiment_pct = analytics.get("sentiment_pct", {})
    emotion_counts = analytics.get("emotion_counts", {})

    k1, k2, k3, k4 = st.columns(4)
    cards = [
        (k1, "📝 Total Texts",     str(total),                                 "#6C63FF"),
        (k2, "😊 Positive Rate",   f"{sentiment_pct.get('Positive', 0):.1f}%", "#2ECC71"),
        (k3, "😠 Negative Rate",   f"{sentiment_pct.get('Negative', 0):.1f}%", "#E74C3C"),
        (k4, "😊 Top Emotion", max(emotion_counts, key=emotion_counts.get, default="N/A"), "#F1C40F"),
    ]
    for col, label, value, color in cards:
        col.markdown(
            f"""
            <div class="metric-card">
                <div class="value" style="color:{color}">{value}</div>
                <div class="label">{label}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Charts Row 1 ──────────────────────────────────────
    c1, c2 = st.columns(2)
    with c1:
        fig_pie = make_sentiment_pie(analytics)
        st.plotly_chart(fig_pie, use_container_width=True)
    with c2:
        fig_bar = make_emotion_bar(analytics)
        st.plotly_chart(fig_bar, use_container_width=True)

    st.divider()

    # ── Keyword Frequency ─────────────────────────────────
    st.markdown("#### 🔑 Top Keywords")
    fig_kw = make_keyword_bar(analytics)
    st.plotly_chart(fig_kw, use_container_width=True)

    # ── Percentage Table ──────────────────────────────────
    st.divider()
    st.markdown("#### 📋 Detailed Statistics")
    t1, t2 = st.columns(2)
    with t1:
        st.markdown("**Sentiment Breakdown**")
        sent_table = pd.DataFrame({
            "Label":      list(analytics.get("sentiment_counts", {}).keys()),
            "Count":      list(analytics.get("sentiment_counts", {}).values()),
            "Percentage": [f"{v:.2f}%" for v in analytics.get("sentiment_pct", {}).values()],
        })
        st.dataframe(sent_table, use_container_width=True, hide_index=True)
    with t2:
        st.markdown("**Emotion Breakdown**")
        emo_table = pd.DataFrame({
            "Label":      list(analytics.get("emotion_counts", {}).keys()),
            "Count":      list(analytics.get("emotion_counts", {}).values()),
            "Percentage": [f"{v:.2f}%" for v in analytics.get("emotion_pct", {}).values()],
        })
        st.dataframe(emo_table, use_container_width=True, hide_index=True)


# ─────────────────────────────────────────────────────────────
# Main App Entry
# ─────────────────────────────────────────────────────────────
def main():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    render_header()

    # Determine active model (sidebar radio sets this in session_state)
    active_model = st.session_state.get("active_model", "lr")

    # Load pipeline (cached per model_type)
    with st.spinner(f"🔄 Loading {active_model.upper()} model…"):
        pipeline = get_pipeline(active_model)

    render_sidebar(pipeline)

    # Navigation tabs
    tab1, tab2, tab3 = st.tabs([
        "🔍 Single Analysis",
        "📂 Batch Upload",
        "📊 Analytics Dashboard",
    ])

    with tab1:
        tab_single_analysis(pipeline)
    with tab2:
        tab_batch_upload(pipeline)
    with tab3:
        tab_analytics(pipeline)

    # Footer
    st.divider()
    st.markdown(
        "<center style='color:#8892A4; font-size:0.8rem'>"
        "🧠 AI Customer Sentiment Intelligence &nbsp;|&nbsp; "
        "Built with Streamlit · NLTK · Scikit-learn · Plotly"
        "</center>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
