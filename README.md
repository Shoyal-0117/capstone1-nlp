# 🔍 Sentiment Analyzer — Amazon Review Classification

> ML Zoomcamp 2026 · Capstone 1

A production-ready binary sentiment classifier trained on 100,000 Amazon product reviews.  
Given any product review text, the model predicts whether the sentiment is **Positive** or **Negative** with a confidence score.

🌐 **Live Demo:** https://sentiment-analyzer-jlah.onrender.com

---

## 🎯 Problem Statement

E-commerce platforms receive thousands of product reviews daily — far too many for manual reading.  
This system automatically classifies review sentiment at scale, enabling businesses to:

- Monitor customer satisfaction in real-time
- Prioritize negative feedback for support teams
- Track sentiment trends before and after product updates
- Filter and flag suspicious or bot-generated reviews

**A human can read 10 reviews. This model reads 10,000 in seconds.**

---

## 📊 Dataset

| Property | Value |
|---|---|
| Source | [Amazon Reviews — Kaggle](https://www.kaggle.com/datasets/bittlingmayer/amazonreviews) |
| Format | FastText labeled text |
| Total size | ~3.6M reviews |
| Used for training | 100,000 reviews |
| Class balance | 50% Positive / 50% Negative |
| Labels | `__label__1` = Negative · `__label__2` = Positive |

---

## 🏗️ Project Structure

```
capstone1-nlp/
│
├── notebook.ipynb           # EDA + model training + evaluation
├── train.py                 # Production training script
├── predict.py               # Model loading + inference logic
├── app.py                   # FastAPI backend + HTML frontend
│
├── data/                    # Dataset (not committed — see below)
│   └── .gitkeep
│
├── models/                  # Saved model artifacts
│   ├── model.joblib
│   └── vectorizer.joblib
│
├── tests/
│   └── test_predict.py
│
├── docs/
│   └── Project Documentation.md
│
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
└── README.md
```

---

## 🤖 Model

**Pipeline:** Raw Text → Clean → TF-IDF Vectorizer → LinearSVC (Calibrated)

| Model | Accuracy | AUC-ROC | F1 |
|---|---|---|---|
| Logistic Regression | ~0.91 | ~0.97 | ~0.91 |
| **LinearSVC** ✅ | **0.9166** | **0.9722** | **0.9187** |
| LightGBM | ~0.90 | ~0.95 | ~0.90 |

**LinearSVC selected** — highest AUC-ROC, fastest inference, best text classification performance.

**TF-IDF config:**
- 50,000 features
- Unigrams + bigrams
- Sublinear TF scaling
- Min DF: 3 · Max DF: 95%

---

## 🚀 How to Run

### 1. Clone the repo

```bash
git clone https://github.com/Shoyal-0117/capstone1-nlp.git
cd capstone1-nlp
```

### 2. Download the dataset

```bash
kaggle datasets download -d bittlingmayer/amazonreviews -p data/ --unzip
```

Decompress:
```python
import bz2, shutil
for fname in ["train.ft.txt", "test.ft.txt"]:
    with bz2.open(f"data/{fname}.bz2", "rb") as src, open(f"data/{fname}", "wb") as dst:
        shutil.copyfileobj(src, dst)
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the model

```bash
python train.py
```

Saves `model.joblib` and `vectorizer.joblib` to `models/`.

### 5. Run locally

```bash
python app.py
```

Open: **http://localhost:9696**

---

## 🐳 Docker

### Build

```bash
docker build -t sentiment-analyzer .
```

### Run

```bash
docker run -it -p 9696:9696 sentiment-analyzer
```

Open: **http://localhost:9696**

---

## ☁️ Cloud Deployment

**Live URL:** https://sentiment-analyzer-jlah.onrender.com

Deployed on **Render** using Docker.

### Deploy your own instance

1. Fork this repo
2. Go to https://render.com → New → Web Service
3. Connect your forked repo
4. Set runtime to **Docker**
5. Click **Create Web Service**

Render auto-builds and deploys from the Dockerfile.

---

## 🌐 API Usage

### Health check

```bash
curl https://sentiment-analyzer-jlah.onrender.com/health
```

```json
{"status": "ok", "model": "LinearSVC + TF-IDF"}
```

### Predict sentiment

```bash
curl -X POST https://sentiment-analyzer-jlah.onrender.com/predict \
     -H "Content-Type: application/json" \
     -d '{"text": "This product is absolutely amazing!"}'
```

```json
{
  "sentiment"  : "positive",
  "confidence" : 0.9982,
  "label"      : 1
}
```

### Interactive API docs

```
https://sentiment-analyzer-jlah.onrender.com/docs
```

---

## 📁 Dependencies

| Package | Purpose |
|---|---|
| scikit-learn | TF-IDF, LinearSVC, evaluation |
| lightgbm | LightGBM model |
| fastapi | REST API |
| uvicorn | ASGI server |
| joblib | Model serialization |
| pandas / numpy | Data processing |

Install:
```bash
pip install -r requirements.txt
```

---

## ⚠️ Known Limitations

- Trained on Amazon product reviews — may underperform on other domains
- Short or ambiguous reviews may produce low-confidence predictions
- No multilingual support — English only
- Free tier on Render sleeps after inactivity — first request may take ~30s to wake

---

## 👤 Author

**Shoyal Halder**  
B.Tech CSE (AI & ML) · ML Zoomcamp 2026  
GitHub: [@Shoyal-0117](https://github.com/Shoyal-0117)