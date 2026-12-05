# tests/test_predict.py

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from predict import predict, clean_text

# ── Text Cleaning Tests ───────────────────────────────────────────────────────
def test_clean_text_lowercase():
    assert clean_text("GREAT PRODUCT") == "great product"

def test_clean_text_removes_html():
    assert "<br>" not in clean_text("Good <br> product")

def test_clean_text_removes_url():
    assert "http" not in clean_text("Visit http://example.com for more")

def test_clean_text_removes_special_chars():
    result = clean_text("Amazing!!! 100% worth it $$$")
    assert "!" not in result
    assert "$" not in result

def test_clean_text_strips_whitespace():
    result = clean_text("  too   many   spaces  ")
    assert result == "too many spaces"


# ── Prediction Output Structure Tests ────────────────────────────────────────
def test_predict_returns_dict():
    result = predict("This is a great product")
    assert isinstance(result, dict)

def test_predict_has_required_keys():
    result = predict("This is a great product")
    assert "sentiment"   in result
    assert "confidence"  in result
    assert "label"       in result

def test_predict_sentiment_is_valid():
    result = predict("This is a great product")
    assert result["sentiment"] in ["positive", "negative"]

def test_predict_confidence_range():
    result = predict("This is a great product")
    assert 0.0 <= result["confidence"] <= 1.0

def test_predict_label_is_binary():
    result = predict("This is a great product")
    assert result["label"] in [0, 1]


# ── Sentiment Correctness Tests ───────────────────────────────────────────────
def test_clearly_positive_review():
    result = predict("Absolutely love this product! Works perfectly, exceeded all expectations.")
    assert result["sentiment"] == "positive"

def test_clearly_negative_review():
    result = predict("Terrible product. Broke after one day. Complete waste of money.")
    assert result["sentiment"] == "negative"

def test_positive_label_is_1():
    result = predict("Absolutely love this product! Works perfectly.")
    assert result["label"] == 1

def test_negative_label_is_0():
    result = predict("Terrible product. Broke after one day.")
    assert result["label"] == 0


# ── Edge Case Tests ───────────────────────────────────────────────────────────
def test_predict_handles_short_text():
    result = predict("good")
    assert result["sentiment"] in ["positive", "negative"]

def test_predict_handles_uppercase():
    result = predict("THIS PRODUCT IS AMAZING")
    assert result["sentiment"] == "positive"

def test_predict_handles_special_chars():
    result = predict("Great product!!! 100% worth it $$$ #love")
    assert result["sentiment"] in ["positive", "negative"]

def test_predict_handles_long_text():
    long_review = "great product " * 100
    result = predict(long_review)
    assert result["sentiment"] in ["positive", "negative"]