# train.py
# Trains LinearSVC sentiment classifier on Amazon Reviews
# Saves model + vectorizer to models/

import os
import re
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
import warnings
warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
TRAIN_PATH      = "data/train.ft.txt"
MODEL_PATH      = "models/model.joblib"
VECTORIZER_PATH = "models/vectorizer.joblib"
MAX_ROWS        = 100_000
SEED            = 42

os.makedirs("models", exist_ok=True)
np.random.seed(SEED)


# ── Helpers ───────────────────────────────────────────────────────────────────
def parse_fasttext(filepath, max_rows=None):
    labels, texts = [], []
    with open(filepath, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_rows and i >= max_rows:
                break
            line = line.strip()
            if not line:
                continue
            label_token, text = line.split(" ", 1)
            labels.append(0 if label_token == "__label__1" else 1)
            texts.append(text)
    return pd.DataFrame({"label": labels, "text": texts})


def clean_text(text):
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ── Main ──────────────────────────────────────────────────────────────────────
def train():
    print(f"Loading data ({MAX_ROWS:,} rows)...")
    df = parse_fasttext(TRAIN_PATH, max_rows=MAX_ROWS)
    df["clean_text"] = df["text"].apply(clean_text)
    print(f"Loaded: {df.shape}")

    X = df["clean_text"]
    y = df["label"]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    print("Fitting TF-IDF vectorizer...")
    tfidf = TfidfVectorizer(
        max_features=50_000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=3,
        max_df=0.95,
        strip_accents="unicode",
        analyzer="word"
    )
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_val_tfidf   = tfidf.transform(X_val)

    print("Training LinearSVC (C=0.1)...")
    svc = LinearSVC(C=0.1, max_iter=2000, random_state=SEED)
    model = CalibratedClassifierCV(svc, cv=3)
    model.fit(X_train_tfidf, y_train)

    preds = model.predict(X_val_tfidf)
    proba = model.predict_proba(X_val_tfidf)[:, 1]

    print("\n── Validation Results ──")
    print(f"Accuracy : {accuracy_score(y_val, preds):.4f}")
    print(f"AUC-ROC  : {roc_auc_score(y_val, proba):.4f}")
    print(f"F1 Score : {f1_score(y_val, preds):.4f}")

    joblib.dump(model, MODEL_PATH)
    joblib.dump(tfidf, VECTORIZER_PATH)
    print(f"\n✅ Model saved      → {MODEL_PATH}")
    print(f"✅ Vectorizer saved → {VECTORIZER_PATH}")


if __name__ == "__main__":
    train()