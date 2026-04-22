"""
app.py  —  Flask REST API
=========================
Exposes the full NLP pipeline over HTTP so any frontend
(Streamlit, React, mobile) can consume it.

Architecture:
    POST /api/analyze          → single text (model selectable)
    POST /api/analyze/batch    → JSON array of texts
    GET  /api/health           → health check
    GET  /api/models           → list available models + status

Run:
    python api/app.py                     # development
    gunicorn -w 4 "api.app:create_app()"  # production

Author: AI Customer Sentiment Intelligence System
"""

import os
import sys
import time
import logging

from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.pipeline.predict_pipeline import PredictPipeline
from src.model.bert_model import BERTModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# Application Factory
# ─────────────────────────────────────────────────────────────
def create_app(config_path: str = "config/config.yaml") -> Flask:
    """
    Flask applicatio    # ── Load pipelines once at startup ────────────────────
    logger.info("Initializing Enterprise NLP Pipelines...")
    lr_pipeline      = PredictPipeline(model_type="lr", auto_load=True)
    lstm_pipeline    = PredictPipeline(model_type="lstm", auto_load=True)
    ensemble_pipeline = PredictPipeline(model_type="ensemble", auto_load=True)

    # Map model_type → pipeline
    model_registry = {
        "lr":       lr_pipeline,
        "lstm":     lstm_pipeline,
        "ensemble": ensemble_pipeline
    }

    def _get_pipeline(model_type: str) -> PredictPipeline:
        return model_registry.get(model_type, ensemble_pipeline) # Default to Ensemble

    # ─────────────────────────────────────────────────────
    # Routes
    # ─────────────────────────────────────────────────────

    # ── Landing Page (Sandbox) ────────────────────────────
    @app.route("/", methods=["GET"])
    def home():
        """Render a premium landing page with interactive sandbox."""
        html_content = """
        <!DOCTYPE html>
        <html lang="en"><head><meta charset="UTF-8"><title>AI Sentiment Intelligence API</title>
        <script src="https://cdn.tailwindcss.com"></script>
        <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap" rel="stylesheet">
        <style>
            body { background: radial-gradient(circle at top right, #1e1b4b, #0f172a, #020617); min-height: 100vh; color: white; font-family: 'Outfit', sans-serif; }
            .glass { background: rgba(255, 255, 255, 0.03); backdrop-filter: blur(15px); border: 1px solid rgba(255, 255, 255, 0.1); }
            .accent-text { background: linear-gradient(to right, #818cf8, #c084fc, #fb7185); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
            code { color: #f472b6; }
        </style></head>
        <body class="p-4 md:p-12"><div class="max-w-6xl mx-auto"><header class="mb-12">
        <div class="inline-block px-4 py-1 rounded-full border border-indigo-500/30 bg-indigo-500/10 text-indigo-400 text-sm font-bold mb-4">v2.5 PRODUCTION READY</div>
        <h1 class="text-5xl md:text-7xl font-bold mb-6 tracking-tight">AI <span class="accent-text">Sovereign Intelligence</span></h1>
        <p class="text-slate-400 text-xl leading-relaxed">Enterprise-grade NLP API using Sovereign Ensembles & Calibrated Transformers.</p>
        </header>
        <div class="grid grid-cols-1 lg:grid-cols-12 gap-8">
        <div class="lg:col-span-5 space-y-6"><div class="glass p-8 rounded-[32px]"><h2 class="text-2xl font-bold mb-6 flex items-center">Endpoint Registry</h2>
        <div class="space-y-4">
        <div class="p-3 rounded-xl bg-white/5 border border-white/5 font-mono text-sm">POST /api/predict_sentiment</div>
        <div class="p-3 rounded-xl bg-white/5 border border-white/5 font-mono text-sm">POST /api/predict_emotion</div>
        <div class="p-3 rounded-xl bg-indigo-500/10 border border-indigo-500/20 font-mono text-sm">POST /api/analyze (Full)</div>
        </div></div></div>
        <div class="lg:col-span-7"><div class="glass p-8 rounded-[32px] h-full flex flex-col"><h2 class="text-2xl font-bold mb-6">Interactive Sandbox</h2>
        <textarea id="textInput" class="w-full bg-slate-950 border border-white/10 rounded-2xl p-4 mb-4 text-sm focus:border-indigo-500 outline-none" rows="3">Extremely satisfied with the results!</textarea>
        <div class="flex gap-4 mb-6"><select id="modelSelect" class="bg-black border border-white/10 rounded-xl px-4 text-sm"><option value="ensemble">Enterprise Ensemble</option><option value="bert">Transformer (DistilBERT)</option><option value="lr">Baseline (LR)</option></select>
        <button onclick="testApi()" class="flex-1 py-3 rounded-2xl font-bold text-white shadow-lg bg-indigo-600 hover:bg-indigo-500 transition-all">Analyze Text</button></div>
        <div class="flex-1 bg-black/60 rounded-2xl p-6 font-mono text-xs overflow-auto border border-white/5 min-h-[200px]"><pre id="output" class="text-indigo-300">Results will appear here...</pre></div>
        </div></div></div></div>
        <script>async function testApi() { const text = document.getElementById('textInput').value; const model = document.getElementById('modelSelect').value; const out = document.getElementById('output'); out.innerText = "Querying Sovereign Engine..."; 
        try { const resp = await fetch('/api/analyze', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text, model }) }); const data = await resp.json(); out.innerText = JSON.stringify(data, null, 2); } catch (e) { out.innerText = "Error: " + e.message; } }</script>
        </body></html>
        """
        return render_template_string(html_content)

    # ── Core Endpoints ────────────────────────────────────

    @app.route("/api/health", methods=["GET"])
    def health():
        return jsonify({"status": "healthy", "uptime": time.time(), "engine": "enterprise-ensemble-v2"})

    @app.route("/api/models", methods=["GET"])
    def list_models():
        return jsonify({"available_models": ["ensemble", "bert", "lstm", "lr"]})

    @app.route("/api/analyze", methods=["POST"])
    def analyze():
        data = request.get_json(silent=True)
        if not data or "text" not in data:
            return jsonify({"error": "Field 'text' is required"}), 400
        
        model_type = data.get("model", "ensemble").lower()
        start = time.perf_counter()
        
        try:
            pipeline = _get_pipeline(model_type)
            result = pipeline.analyze(data["text"])
            result["latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
            return jsonify(result)
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route("/api/predict_sentiment", methods=["POST"])
    def predict_sentiment():
        data = request.get_json(silent=True)
        if not data or "text" not in data: return jsonify({"error": "text required"}), 400
        res = ensemble_pipeline.sentiment_model.predict(data["text"])
        return jsonify(res)

    @app.route("/api/predict_emotion", methods=["POST"])
    def predict_emotion():
        data = request.get_json(silent=True)
        if not data or "text" not in data: return jsonify({"error": "text required"}), 400
        res = ensemble_pipeline.emotion_model.predict(data["text"])
        return jsonify(res)

    return app

if __name__ == "__main__":
    app = create_app()
    app.run(host="127.0.0.1", port=5000, debug=True)
[_bert_analyze(t, lr_pipeline) for t in texts]
            else:
                pipeline = _get_pipeline(model_type)
                if not pipeline.models_loaded:
                    return jsonify({"error": f"{model_type.upper()} models not loaded"}), 503
                results = [pipeline.analyze(t) for t in texts]
                for r in results:
                    r["model_used"] = model_type

        except Exception as e:
            logger.error(f"Batch error: {e}", exc_info=True)
            return jsonify({"error": str(e)}), 500

        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        return jsonify({
            "results":    results,
            "count":      len(results),
            "latency_ms": latency_ms,
        })

    @app.errorhandler(404)
    def not_found(e):
        return jsonify({"error": "Endpoint not found"}), 404

    @app.errorhandler(405)
    def method_not_allowed(e):
        return jsonify({"error": "Method not allowed"}), 405

    @app.errorhandler(500)
    def server_error(e):
        return jsonify({"error": "Internal server error"}), 500

    return app


# ─────────────────────────────────────────────────────────────
# Development Server Entry Point
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = create_app()
    logger.info("=" * 55)
    logger.info("  Flask API starting on http://127.0.0.1:5000")
    logger.info("  Endpoints:")
    logger.info("    GET  /api/health")
    logger.info("    GET  /api/models")
    logger.info("    POST /api/analyze")
    logger.info("    POST /api/analyze/batch")
    logger.info("=" * 55)
    app.run(host="0.0.0.0", port=5000, debug=True)
