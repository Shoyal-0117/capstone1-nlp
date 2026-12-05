# Project Documentation
## Sentiment Analyzer — Amazon Review Classification
**ML Zoomcamp 2026 · Capstone 1**

---

## 1. Project Summary

| Property | Detail |
|---|---|
| **Project Type** | Binary Text Classification |
| **Domain** | Natural Language Processing (NLP) |
| **Goal** | Classify Amazon product reviews as Positive or Negative |
| **Model** | LinearSVC with TF-IDF vectorization |
| **Deployment** | FastAPI web service + Docker container |
| **Interface** | Browser-based UI + REST API |

---

## 2. Problem Statement

E-commerce platforms receive thousands of product reviews daily.
Manual reading is impossible at scale.

**This system solves:**
- Automatic sentiment tagging at scale
- Real-time customer satisfaction monitoring
- Negative review prioritization for support teams
- Sentiment trend tracking across product versions

**Core principle:**
> A human reads 10 reviews. This model reads 10,000 in seconds.

---

## 3. Dataset

| Property | Value |
|---|---|
| Name | Amazon Reviews |
| Source | Kaggle — bittlingmayer/amazonreviews |
| Format | FastText labeled text (.ft.txt) |
| Total size | ~3.6 million reviews |
| Used | 100,000 (train) + 10,000 (test) |
| Balance | 50% Positive / 50% Negative |
| Label format | `__label__1` = Negative, `__label__2` = Positive |

**Why this dataset:**
- Large enough for strong generalization
- Pre-labeled, clean, balanced
- Real Amazon reviews — high domain relevance
- Publicly available, easy to reproduce

---

## 4. System Architecture

```
Raw Review Text
      │
      ▼
┌─────────────────┐
│  Text Cleaning  │  lowercase, remove HTML/URLs/special chars
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│TF-IDF Vectorizer│  50k features, unigrams+bigrams, sublinear TF
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ LinearSVC Model │  Calibrated for probability output
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Prediction     │  sentiment + confidence score + label
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  FastAPI App    │  POST /predict · GET /health · GET /
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Docker Container│  Portable, reproducible deployment
└─────────────────┘
```

---

## 5. Technology Stack

### Core ML

| Technology | Version | Purpose |
|---|---|---|
| scikit-learn | 1.5.1 | TF-IDF, LinearSVC, evaluation metrics |
| lightgbm | 4.4.0 | LightGBM model (trained, compared) |
| numpy | 1.26.4 | Numerical operations |
| pandas | 2.2.2 | Data loading and manipulation |
| joblib | 1.4.2 | Model serialization / deserialization |

### API & Serving

| Technology | Version | Purpose |
|---|---|---|
| FastAPI | 0.111.0 | REST API framework |
| uvicorn | 0.30.1 | ASGI server to run FastAPI |
| pydantic | 2.7.4 | Request/response validation |

### Visualization

| Technology | Version | Purpose |
|---|---|---|
| matplotlib | 3.9.0 | Plots, ROC curve, confusion matrix |
| seaborn | 0.13.2 | Statistical visualizations |

### Infrastructure

| Technology | Purpose |
|---|---|
| Docker | Containerization and portable deployment |
| pytest | Unit and integration testing |
| Jupyter | Interactive notebook for EDA and modeling |

---

## 6. Key Concepts & Modules

### TF-IDF (Term Frequency — Inverse Document Frequency)
Converts raw text into numerical feature vectors.
- **TF** — how often a word appears in a document
- **IDF** — penalizes words that appear in almost every document (e.g. "the", "a")
- **Sublinear TF** — applies log scaling to reduce impact of very frequent terms
- **Bigrams** — captures two-word phrases ("not good", "highly recommend")
- **Result** — sparse matrix of shape (n_samples, 50000)

### LinearSVC (Linear Support Vector Classifier)
Finds the optimal hyperplane that separates positive and negative reviews.
- Best classical model for high-dimensional sparse text data
- Fast training and inference
- Wrapped in `CalibratedClassifierCV` to enable probability output (`predict_proba`)

### CalibratedClassifierCV
LinearSVC natively has no `predict_proba`. This wrapper uses cross-validation
to calibrate the decision scores into proper probability values (0.0 → 1.0).

### AUC-ROC (Area Under ROC Curve)
Primary evaluation metric.
- Measures model's ability to distinguish between classes
- 0.5 = random, 1.0 = perfect
- Our model: **0.9722** — strong separation between positive and negative

### FastAPI
Modern Python web framework for building REST APIs.
- Auto-generates `/docs` (Swagger UI) at `http://localhost:9696/docs`
- Pydantic handles input validation automatically
- Async-ready, production-grade

### Docker
Packages the entire application (code + model + dependencies) into
a single portable container. Runs identically on any machine.

---

## 7. File Responsibilities

| File | Responsibility |
|---|---|
| `notebook.ipynb` | EDA, model training, comparison, evaluation |
| `train.py` | Standalone training script — runs end-to-end, saves artifacts |
| `predict.py` | Loads model + vectorizer, exposes `predict()` function |
| `app.py` | FastAPI app — API routes + HTML frontend |
| `models/model.joblib` | Saved LinearSVC model |
| `models/vectorizer.joblib` | Saved TF-IDF vectorizer |
| `Dockerfile` | Container build instructions |
| `requirements.txt` | Python dependency list |
| `tests/test_predict.py` | Unit tests for cleaning and prediction logic |

---

## 8. API Reference

### GET /health
Returns service status.
```json
{"status": "ok", "model": "LinearSVC + TF-IDF"}
```

### POST /predict
**Request:**
```json
{"text": "This product is amazing!"}
```
**Response:**
```json
{
  "sentiment"  : "positive",
  "confidence" : 0.9982,
  "label"      : 1
}
```

### GET /
Returns the browser UI (HTML page).

---

## 9. Model Performance

| Metric | Validation | Test |
|---|---|---|
| Accuracy | ~0.92 | 0.9166 |
| AUC-ROC | ~0.97 | 0.9718 |
| F1 Score | ~0.92 | 0.9187 |
| Precision (Neg) | — | 0.91 |
| Precision (Pos) | — | 0.92 |

---

## 10. Project Roadmap

Phase 1  — Data          ✅  Load, parse, subset Amazon Reviews dataset

Phase 2  — EDA           ✅  Class balance, text length, word frequency analysis

Phase 3  — Preprocessing ✅  Text cleaning, TF-IDF vectorization, train/val split

Phase 4  — Modeling      ✅  Train LR + LinearSVC + LightGBM, tune, compare

Phase 5  — Evaluation    ✅  AUC-ROC, accuracy, F1, confusion matrix, ROC curve

Phase 6  — Export        ✅  Save model.joblib + vectorizer.joblib

Phase 7  — Scripts       ✅  train.py + predict.py

Phase 8  — API           ✅  FastAPI backend + browser UI

Phase 9  — Testing       ✅  pytest unit tests

Phase 10 — Docker        ✅  Containerized deployment

Phase 11 — Cloud         ✅  Deployed on Render

Phase 12 — Docs          ✅  README + project documentation

Phase 13 — GitHub        ✅  https://github.com/Shoyal-0117/capstone1-nlp

---

## 11. Known Limitations

- Domain-specific — trained on Amazon reviews, may underperform on tweets or news
- English only — no multilingual support
- Short ambiguous reviews produce lower confidence scores
- No model retraining pipeline — static artifact

---

## 12. Possible Future Improvements

- Add DistilBERT for higher accuracy on complex reviews
- Build retraining pipeline triggered by new data
- Add batch prediction endpoint (`POST /predict/batch`)
- Deploy to cloud (AWS EC2 / Railway / Render)
- Add language detection and rejection for non-English input

---

## 13. Deployment

| Property | Value |
|---|---|
| Platform | Render |
| Runtime | Docker |
| Live URL | https://sentiment-analyzer-jlah.onrender.com |
| API Docs | https://sentiment-analyzer-jlah.onrender.com/docs |
| Auto-deploy | Yes — triggers on every push to main |
| Free tier | Yes — sleeps after inactivity, wakes in ~30s |