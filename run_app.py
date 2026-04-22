"""
run_app.py
==========
Single entry-point for the AI Customer Sentiment Intelligence System.

Usage:
    # Step 1 — Train models (first time only)
    python -m src.pipeline.train_pipeline

    # Step 2 — Launch dashboard
    streamlit run run_app.py

Author: AI Customer Sentiment Intelligence System
"""

import os
import sys

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import and run the Streamlit dashboard
from app.dashboard import main

if __name__ == "__main__":
    main()
