"""
run_api.py
==========
Entry point to launch the Flask REST API backend.

Usage:
    # Development server
    python run_api.py

    # Production (requires gunicorn)
    gunicorn -w 4 -b 0.0.0.0:5000 "run_api:create_app()"

API Endpoints:
    GET  http://localhost:5000/api/health
    GET  http://localhost:5000/api/models
    POST http://localhost:5000/api/analyze
    POST http://localhost:5000/api/analyze/batch

Author: AI Customer Sentiment Intelligence System
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from api.app import create_app

app = create_app()

if __name__ == "__main__":
    print("\n" + "═" * 55)
    print("  🚀 AI Sentiment Intelligence — Flask API")
    print("═" * 55)
    print("  Base URL : http://127.0.0.1:5000")
    print("  Endpoints:")
    print("    GET  /api/health")
    print("    GET  /api/models")
    print("    POST /api/analyze        { text, model }")
    print("    POST /api/analyze/batch  { texts[], model }")
    print("═" * 55 + "\n")
    app.run(host="0.0.0.0", port=5000, debug=True)
