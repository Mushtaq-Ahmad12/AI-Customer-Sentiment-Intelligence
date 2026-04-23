"""
app.py  —  Enterprise Flask REST API
====================================
High-performance, industry-grade NLP API with multi-stage inference.
Integrates Transformer calibration, Factual Filtering, and Sarcasm detection.

Author: Senior ML + Backend Engineer
"""

import os
import sys
import time
import logging
from typing import Dict, Any, List
from flask import Flask, request, jsonify
from flask_cors import CORS

# Ensure project root is on the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.pipeline.predict_pipeline import PredictPipeline
from src.nlp.advanced_engine import AdvancedNLPEngine

# ── Logging Configuration ─────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ── Application Factory ───────────────────────────────────────
def create_app() -> Flask:
    app = Flask(__name__)
    CORS(app)

    # ── 1. Pipeline & Engine Initialization ──────────────────
    # Loaded once at startup and shared via app context
    logger.info("🚀 Initializing Enterprise NLP Engines...")
    try:
        pipelines = {
            "ensemble": PredictPipeline(model_type="ensemble", auto_load=True),
            "bert":     PredictPipeline(model_type="bert", auto_load=True),
            "lr":       PredictPipeline(model_type="lr", auto_load=True)
        }
        adv_engine = AdvancedNLPEngine()
    except Exception as e:
        logger.error(f"❌ Failed to initialize pipelines: {e}")
        # In production, we might want to exit here, but for now we proceed
        pipelines = {}
        adv_engine = None

    # ── 2. Internal Inference Logic ───────────────────────────
    def _run_inference(text: str, model_type: str) -> Dict[str, Any]:
        """Orchestrate multi-stage inference: Base Model -> Advanced Refinement."""
        if not text or not text.strip():
            raise ValueError("Input text cannot be empty.")

        start_time = time.perf_counter()
        
        # Determine model
        pipe = pipelines.get(model_type, pipelines.get("ensemble"))
        if not pipe:
            raise RuntimeError("Inference pipeline not available.")

        # Stage 1: Base Model Prediction
        base_res = pipe.analyze(text)
        
        # Stage 2: Advanced Refinement (Sarcasm, Neutrality, ABSA)
        # We use the advanced engine to refine the base scores
        refined = adv_engine.analyze(
            text=text,
            base_sentiment=base_res["sentiment"],
            base_emotion=base_res["emotion"],
            confidence=base_res["confidence"]
        )

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

        return {
            "sentiment":   refined["sentiment"],
            "emotion":     refined["emotion"],
            "confidence":  round(refined["confidence"] * 100, 2), # Return 0-100 as requested
            "model_used":  f"{model_type}_refined",
            "latency_ms":  latency_ms,
            "metadata": {
                "sarcasm_detected": refined["sarcasm"],
                "factual_style":   refined["factual"],
                "aspects":         refined["aspects"]
            }
        }

    # ── 3. API Routes ─────────────────────────────────────────

    @app.route("/api/health", methods=["GET"])
    def health():
        return jsonify({
            "status": "healthy",
            "uptime": time.time(),
            "models_loaded": list(pipelines.keys())
        }), 200

    @app.route("/api/models", methods=["GET"])
    def list_models():
        return jsonify({"available_models": ["ensemble", "bert", "lr"]}), 200

    @app.route("/api/analyze", methods=["POST"])
    def analyze_single():
        """Analyze a single string of text."""
        data = request.get_json(silent=True)
        
        # Validation
        if not data or "text" not in data:
            return jsonify({"error": "Missing required field: 'text'"}), 400
        
        text = data.get("text", "").strip()
        if not text:
            return jsonify({"error": "Text cannot be empty"}), 400
            
        model_type = data.get("model", "ensemble").lower()

        try:
            result = _run_inference(text, model_type)
            return jsonify(result), 200
        except Exception as e:
            logger.error(f"Inference error: {e}", exc_info=True)
            return jsonify({"error": str(e)}), 500

    @app.route("/api/analyze/batch", methods=["POST"])
    def analyze_batch():
        """Analyze a list of strings."""
        data = request.get_json(silent=True)
        
        # Validation
        if not data or "texts" not in data or not isinstance(data["texts"], list):
            return jsonify({"error": "Missing required field: 'texts' (must be a list)"}), 400
        
        texts = data["texts"]
        model_type = data.get("model", "ensemble").lower()
        
        if len(texts) > 50: # Batch limit for stability
            return jsonify({"error": "Batch size too large. Limit: 50"}), 400

        start_total = time.perf_counter()
        results = []
        
        for text in texts:
            try:
                results.append(_run_inference(text, model_type))
            except Exception as e:
                results.append({"text": text, "error": str(e)})

        total_latency_ms = round((time.perf_counter() - start_total) * 1000, 2)

        return jsonify({
            "results": results,
            "count": len(results),
            "total_latency_ms": total_latency_ms
        }), 200

    # ── 4. Global Error Handlers ─────────────────────────────

    @app.errorhandler(404)
    def not_found(e):
        return jsonify({"error": "Endpoint not found"}), 404

    @app.errorhandler(405)
    def method_not_allowed(e):
        return jsonify({"error": "Method not allowed"}), 405

    @app.errorhandler(500)
    def internal_error(e):
        return jsonify({"error": "Internal server error"}), 500

    return app

# ── 5. Development Entry Point ───────────────────────────────
if __name__ == "__main__":
    app = create_app()
    logger.info("=" * 60)
    logger.info("  🚀 AI CUSTOMER SENTIMENT INTELLIGENCE API")
    logger.info("  Listening on: http://0.0.0.0:5000")
    logger.info("=" * 60)
    app.run(host="0.0.0.0", port=5000, debug=True)
