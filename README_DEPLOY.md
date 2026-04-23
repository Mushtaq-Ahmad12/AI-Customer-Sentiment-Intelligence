# 🚀 Deploying AI Customer Sentiment Intelligence

This guide explains how to run your premium NLP dashboard locally and deploy it to the cloud.

## 1. Local Development

### Prerequisites
- Python 3.9+
- Trained models in the `models/` folder:
  - `sentiment_model.pkl`
  - `emotion_model.pkl`
  - `bert_sentiment/` (directory)
  - `bert_emotion/` (directory)

### Steps
1. **Create Virtual Environment**:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run Streamlit App**:
   ```bash
   streamlit run app.py
   ```

---

## 2. Streamlit Cloud Deployment (Production)

Streamlit Cloud is the easiest way to share your app. It connects directly to your GitHub repository.

### Preparation
1. **Push Code to GitHub**:
   Ensure your `.gitignore` does **NOT** exclude the `models/` directory if you want them included in the deployment. 
   *Note: If models are > 100MB, use Git LFS.*

2. **File Structure Check**:
   Ensure `app.py`, `requirements.txt`, and `src/` are in the root of your repository.

### Deployment Steps
1. Go to [share.streamlit.io](https://share.streamlit.io).
2. Connect your GitHub account.
3. Select your Repository, Branch, and Main file path (`app.py`).
4. Click **Deploy**.

### Handling Large Models (Over 100MB)
If your BERT models are too large for GitHub:
1. Upload them to **Google Drive** or **AWS S3**.
2. Update `app.py` to download them on first run using `requests` or `gdown`.
3. Alternatively, use **HuggingFace Hub** to host your fine-tuned models and load them via `BERTModel(task="sentiment", path="your-username/your-model")`.

---

## 3. Features
- **Dual Inference Mode**: Toggle between Logistic Regression (Fast) and DistilBERT (Accurate).
- **GPU Acceleration**: Automatically detects and uses CUDA if available.
- **Calibrated Scores**: Shows realistic confidence percentages.
- **Rich Visualization**: Real-time bar charts for probability distributions.

---
Built by **Senior NLP Research Engineer**
