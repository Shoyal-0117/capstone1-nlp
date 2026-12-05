# predict.py
# Loads trained model + vectorizer
# Exposes predict() function used by app.py

import re
import joblib
import numpy as np

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_PATH      = "models/model.joblib"
VECTORIZER_PATH = "models/vectorizer.joblib"

# ── Load Artifacts ────────────────────────────────────────────────────────────
model = joblib.load(MODEL_PATH)
tfidf = joblib.load(VECTORIZER_PATH)


# ── Text Cleaning ─────────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ── Core Prediction ───────────────────────────────────────────────────────────
def predict(text: str) -> dict:
    """
    Takes raw review text.
    Returns sentiment label + confidence score.
    """
    cleaned   = clean_text(text)
    vectorized = tfidf.transform([cleaned])
    label     = model.predict(vectorized)[0]
    proba     = model.predict_proba(vectorized)[0]
    confidence = float(np.max(proba))

    return {
        "sentiment"  : "positive" if label == 1 else "negative",
        "confidence" : round(confidence, 4),
        "label"      : int(label)
    }


# ── Quick Test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    samples = [
        "This product is absolutely amazing, works perfectly!",
        "Terrible quality, broke after two days. Complete waste of money.",
        "It's okay, nothing special but gets the job done.",
    ]

    print("── Predict.py Verification ──\n")
    for text in samples:
        result = predict(text)
        emoji  = "✅" if result["sentiment"] == "positive" else "❌"
        print(f"{emoji} [{result['sentiment'].upper()}] ({result['confidence']:.4f})")
        print(f"   {text[:70]}")
        print()