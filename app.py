# app.py
# FastAPI backend — exposes /predict and /health endpoints
# Also serves frontend UI from static HTML

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, validator
import uvicorn

from predict import predict

# ── App Setup ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Amazon Review Sentiment Analyzer",
    description="Binary sentiment classification — Positive / Negative",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Schemas ───────────────────────────────────────────────────────────────────
class ReviewRequest(BaseModel):
    text: str

    @validator("text")
    def text_must_not_be_empty(cls, v):
        if not v or not v.strip():
            raise ValueError("Review text cannot be empty")
        if len(v.strip()) < 3:
            raise ValueError("Review text too short")
        return v.strip()


class PredictionResponse(BaseModel):
    sentiment  : str
    confidence : float
    label      : int


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "model": "LinearSVC + TF-IDF"}


@app.post("/predict", response_model=PredictionResponse)
def predict_sentiment(request: ReviewRequest):
    try:
        result = predict(request.text)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Frontend UI ───────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
def frontend():
    return """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>SentimentAI</title>
  <style>
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

    :root {
      --bg-primary   : #080a0f;
      --bg-secondary : #0d1117;
      --bg-card      : #111318;
      --bg-input     : #0a0c10;
      --border       : #1e2229;
      --border-hover : #2a3040;
      --accent       : #2563eb;
      --accent-hover : #1d4ed8;
      --accent-dim   : rgba(37,99,235,0.08);
      --text-primary : #f1f5f9;
      --text-secondary: #64748b;
      --text-muted   : #374151;
      --positive     : #22c55e;
      --positive-dim : rgba(34,197,94,0.08);
      --negative     : #ef4444;
      --negative-dim : rgba(239,68,68,0.08);
      --radius       : 10px;
    }

    body {
      font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
      background : var(--bg-primary);
      color      : var(--text-primary);
      min-height : 100vh;
      display    : flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      padding    : 2rem 1rem;
    }

    /* ── Header ── */
    .header {
      text-align : center;
      margin-bottom: 2.5rem;
    }

    .logo {
      display        : inline-flex;
      align-items    : center;
      gap            : 0.5rem;
      font-size      : 0.75rem;
      font-weight    : 600;
      letter-spacing : 0.15em;
      text-transform : uppercase;
      color          : var(--accent);
      margin-bottom  : 1rem;
    }

    .logo-dot {
      width         : 6px;
      height        : 6px;
      border-radius : 50%;
      background    : var(--accent);
    }

    h1 {
      font-size  : 2rem;
      font-weight: 700;
      color      : var(--text-primary);
      letter-spacing: -0.02em;
      margin-bottom: 0.5rem;
    }

    .subtitle {
      font-size : 0.9rem;
      color     : var(--text-secondary);
    }

    /* ── Card ── */
    .card {
      width         : 100%;
      max-width     : 580px;
      background    : var(--bg-card);
      border        : 1px solid var(--border);
      border-radius : 16px;
      padding       : 2rem;
    }

    /* ── Input ── */
    .input-label {
      font-size      : 0.72rem;
      font-weight    : 600;
      letter-spacing : 0.1em;
      text-transform : uppercase;
      color          : var(--text-secondary);
      margin-bottom  : 0.6rem;
      display        : block;
    }

    textarea {
      width         : 100%;
      height        : 130px;
      background    : var(--bg-input);
      border        : 1px solid var(--border);
      border-radius : var(--radius);
      padding       : 0.9rem 1rem;
      color         : var(--text-primary);
      font-size     : 0.92rem;
      line-height   : 1.6;
      resize        : vertical;
      outline       : none;
      transition    : border-color 0.15s;
      font-family   : inherit;
    }

    textarea::placeholder { color: var(--text-muted); }
    textarea:focus { border-color: var(--accent); }

    /* ── Button ── */
    .btn-analyze {
      margin-top    : 1rem;
      width         : 100%;
      padding       : 0.8rem;
      background    : var(--accent);
      color         : #fff;
      border        : none;
      border-radius : var(--radius);
      font-size     : 0.9rem;
      font-weight   : 600;
      cursor        : pointer;
      transition    : background 0.15s, opacity 0.15s;
      letter-spacing: 0.01em;
    }

    .btn-analyze:hover    { background: var(--accent-hover); }
    .btn-analyze:disabled { opacity: 0.4; cursor: not-allowed; }

    /* ── Result ── */
    .result {
      margin-top    : 1.5rem;
      padding       : 1.4rem;
      border-radius : var(--radius);
      display       : none;
      animation     : fadeUp 0.25s ease;
    }

    .result.positive {
      background : var(--positive-dim);
      border     : 1px solid rgba(34,197,94,0.2);
    }

    .result.negative {
      background : var(--negative-dim);
      border     : 1px solid rgba(239,68,68,0.2);
    }

    .result-top {
      display        : flex;
      align-items    : center;
      justify-content: space-between;
      margin-bottom  : 1rem;
    }

    .result-sentiment {
      font-size  : 1.1rem;
      font-weight: 700;
    }

    .positive .result-sentiment { color: var(--positive); }
    .negative .result-sentiment { color: var(--negative); }

    .result-badge {
      font-size      : 0.72rem;
      font-weight    : 600;
      letter-spacing : 0.08em;
      text-transform : uppercase;
      padding        : 0.3rem 0.7rem;
      border-radius  : 999px;
    }

    .positive .result-badge {
      background : rgba(34,197,94,0.12);
      color      : var(--positive);
    }

    .negative .result-badge {
      background : rgba(239,68,68,0.12);
      color      : var(--negative);
    }

    .bar-label {
      font-size     : 0.75rem;
      color         : var(--text-secondary);
      margin-bottom : 0.4rem;
    }

    .bar-track {
      background    : var(--bg-input);
      border-radius : 999px;
      height        : 5px;
      overflow      : hidden;
    }

    .bar-fill {
      height        : 100%;
      border-radius : 999px;
      transition    : width 0.5s cubic-bezier(0.4,0,0.2,1);
    }

    .positive .bar-fill { background: var(--positive); }
    .negative .bar-fill { background: var(--negative); }

    /* ── Divider ── */
    .divider {
      height     : 1px;
      background : var(--border);
      margin     : 1.5rem 0;
    }

    /* ── Samples ── */
    .samples-label {
      font-size      : 0.72rem;
      font-weight    : 600;
      letter-spacing : 0.1em;
      text-transform : uppercase;
      color          : var(--text-secondary);
      margin-bottom  : 0.75rem;
    }

    .samples-row { display: flex; gap: 0.5rem; flex-wrap: wrap; }

    .sample-chip {
      background    : var(--bg-input);
      border        : 1px solid var(--border);
      color         : var(--text-secondary);
      padding       : 0.35rem 0.75rem;
      border-radius : 999px;
      font-size     : 0.78rem;
      cursor        : pointer;
      transition    : border-color 0.15s, color 0.15s;
      font-family   : inherit;
    }

    .sample-chip:hover {
      border-color : var(--accent);
      color        : var(--text-primary);
    }

    /* ── Error ── */
    .error {
      margin-top  : 0.8rem;
      font-size   : 0.83rem;
      color       : var(--negative);
      display     : none;
    }

    /* ── Footer ── */
    .footer {
      margin-top  : 2rem;
      font-size   : 0.75rem;
      color       : var(--text-muted);
      text-align  : center;
    }

    @keyframes fadeUp {
      from { opacity: 0; transform: translateY(8px); }
      to   { opacity: 1; transform: translateY(0); }
    }
  </style>
</head>
<body>

  <div class="header">
    <div class="logo">
      <div class="logo-dot"></div>
      SentimentAI
      <div class="logo-dot"></div>
    </div>
    <h1>Review Sentiment Analysis</h1>
    <p class="subtitle">Classify product reviews instantly using machine learning</p>
  </div>

  <div class="card">
    <label class="input-label" for="review">Product Review</label>
    <textarea
      id="review"
      placeholder="Paste a product review here..."
    ></textarea>

    <button class="btn-analyze" id="btn" onclick="analyze()">
      Analyze Sentiment
    </button>

    <div class="error" id="error"></div>

    <div class="result" id="result">
      <div class="result-top">
        <div class="result-sentiment" id="result-label"></div>
        <div class="result-badge"    id="result-badge"></div>
      </div>
      <div class="bar-label" id="result-conf"></div>
      <div class="bar-track">
        <div class="bar-fill" id="result-bar" style="width:0%"></div>
      </div>
    </div>

    <div class="divider"></div>

    <div class="samples-label">Try a sample</div>
    <div class="samples-row">
      <button class="sample-chip" onclick="loadSample(0)">Positive</button>
      <button class="sample-chip" onclick="loadSample(1)">Negative</button>
      <button class="sample-chip" onclick="loadSample(2)">Mixed</button>
    </div>
  </div>

  <div class="footer">
    ML Zoomcamp 2026 · Capstone 1 · LinearSVC + TF-IDF
  </div>

  <script>
    const samples = [
      "Absolutely love this product! Works exactly as described and arrived quickly. Would definitely buy again.",
      "Complete waste of money. Broke after one week and customer support was useless. Avoid at all costs.",
      "It's decent for the price. Nothing extraordinary but does the job. Shipping was slow though."
    ];

    function loadSample(i) {
      document.getElementById("review").value = samples[i];
      document.getElementById("result").style.display = "none";
      document.getElementById("error").style.display  = "none";
    }

    async function analyze() {
      const text   = document.getElementById("review").value.trim();
      const btn    = document.getElementById("btn");
      const result = document.getElementById("result");
      const error  = document.getElementById("error");

      error.style.display  = "none";
      result.style.display = "none";

      if (!text) {
        error.textContent   = "Please enter a review before analyzing.";
        error.style.display = "block";
        return;
      }

      btn.disabled    = true;
      btn.textContent = "Analyzing...";

      try {
        const res = await fetch("/predict", {
          method  : "POST",
          headers : { "Content-Type": "application/json" },
          body    : JSON.stringify({ text })
        });

        if (!res.ok) {
          const err = await res.json();
          throw new Error(err.detail || "Server error");
        }

        const data       = await res.json();
        const isPositive = data.sentiment === "positive";
        const pct        = Math.round(data.confidence * 100);

        result.className = "result " + data.sentiment;

        document.getElementById("result-label").textContent =
          isPositive ? "Positive Sentiment" : "Negative Sentiment";
        document.getElementById("result-badge").textContent =
          isPositive ? "Positive" : "Negative";
        document.getElementById("result-conf").textContent  =
          `Confidence score: ${pct}%`;
        document.getElementById("result-bar").style.width   =
          pct + "%";

        result.style.display = "block";

      } catch(e) {
        error.textContent   = "Error: " + e.message;
        error.style.display = "block";
      } finally {
        btn.disabled    = false;
        btn.textContent = "Analyze Sentiment";
      }
    }
  </script>
</body>
</html>
"""


# ── Entry Point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 9696))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)