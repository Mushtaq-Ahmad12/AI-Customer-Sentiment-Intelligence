"""
Flask API Package
=================
REST API backend for the AI Customer Sentiment Intelligence system.

Architecture:
    Streamlit / React UI
         ↓  HTTP
    Flask API  (api/app.py)
         ↓
    Model Layer  (LR | LSTM | BERT)
         ↓
    NLP Processing
         ↓
    Response {sentiment, emotion, keywords}
"""
