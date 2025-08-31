# app.py
# Task 2 — Subject Classifier mini web app (Politics / Business / Health)
# Run: python app.py   → http://127.0.0.1:5000/

import os
from typing import Dict, List, Tuple
from flask import Flask, request, render_template_string, jsonify
from src.config import MODEL_PATH, ensure_dirs
from src.models.predict import load_model

# ------------------------------
# App + lazy model loader
# ------------------------------
app = Flask(__name__)
_model = None  # lazy-loaded on first request

def get_model():
    global _model
    if _model is None:
        ensure_dirs()
        _model = load_model(MODEL_PATH)  # raises FileNotFoundError if not trained
    return _model

# ------------------------------
# Utilities
# ------------------------------
def probs_from_model(pipeline, text: str) -> List[Tuple[str, float]]:
    """Return [(class, prob), ...] descending if model supports predict_proba.
       If not supported, returns [(pred, 1.0)]."""
    clf = pipeline.named_steps.get("clf")
    vec = pipeline.named_steps.get("vec")
    if hasattr(clf, "predict_proba"):
        pr = clf.predict_proba(vec.transform([text]))[0]
        classes = clf.classes_
        pairs = sorted(zip(classes, pr), key=lambda x: -x[1])
        return pairs
    # fallback: no probabilities
    pred = pipeline.predict([text])[0]
    return [(pred, 1.0)]

# ------------------------------
# Enhanced HTML Template
# ------------------------------
HTML = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Task 2 - Classifier Search Engine</title>
  <style>
    * {
      margin: 0;
      padding: 0;
      box-sizing: border-box;
    }
    
    body {
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
      background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
      min-height: 100vh;
      color: #1f2937;
      line-height: 1.6;
    }
    
    .container {
      max-width: 900px;
      margin: 0 auto;
      padding: 2rem 1rem;
    }
    
    .header {
      text-align: center;
      margin-bottom: 3rem;
    }
    
    .title {
      font-size: 2.5rem;
      font-weight: 800;
      color: white;
      margin-bottom: 0.5rem;
      text-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    .subtitle {
      color: rgba(255,255,255,0.9);
      font-size: 1.1rem;
      font-weight: 400;
    }
    
    .main-card {
      background: white;
      border-radius: 20px;
      box-shadow: 0 20px 40px rgba(0,0,0,0.1);
      overflow: hidden;
      backdrop-filter: blur(10px);
    }
    
    .form-section {
      padding: 2rem;
      background: linear-gradient(135deg, #f8fafc 0%, #e2e8f0 100%);
    }
    
    .form-label {
      display: block;
      font-weight: 600;
      color: #374151;
      margin-bottom: 0.5rem;
      font-size: 0.95rem;
    }
    
    textarea {
      width: 100%;
      min-height: 150px;
      padding: 1rem;
      border: 2px solid #e5e7eb;
      border-radius: 12px;
      font-family: inherit;
      font-size: 1rem;
      resize: vertical;
      transition: all 0.2s ease;
      background: white;
    }
    
    textarea:focus {
      outline: none;
      border-color: #667eea;
      box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
    }
    
    .btn-container {
      margin-top: 1rem;
    }
    
    .btn {
      background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
      color: white;
      border: none;
      padding: 0.75rem 2rem;
      border-radius: 10px;
      font-size: 1rem;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.2s ease;
      box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
    }
    
    .btn:hover {
      transform: translateY(-2px);
      box-shadow: 0 6px 20px rgba(102, 126, 234, 0.4);
    }
    
    .btn:active {
      transform: translateY(0);
    }
    
    .results-section {
      padding: 2rem;
    }
    
    .card {
      background: #f8fafc;
      border: 1px solid #e2e8f0;
      border-radius: 16px;
      padding: 1.5rem;
      margin-bottom: 1.5rem;
      transition: all 0.2s ease;
    }
    
    .card:hover {
      box-shadow: 0 8px 25px rgba(0,0,0,0.08);
      transform: translateY(-2px);
    }
    
    .card-title {
      font-weight: 700;
      color: #1f2937;
      margin-bottom: 0.75rem;
      font-size: 1.1rem;
    }
    
    .card-content {
      color: #4b5563;
      line-height: 1.6;
    }
    
    .prediction-result {
      background: linear-gradient(135deg, #10b981, #059669);
      color: white;
      border: none;
      font-size: 1.1rem;
      font-weight: 600;
    }
    
    .prediction-result .card-title {
      color: white;
      opacity: 0.9;
    }
    
    .prediction-result .card-content {
      color: white;
      font-weight: 500;
    }
    
    .confidence-bars {
      space-y: 1rem;
    }
    
    .confidence-row {
      display: flex;
      align-items: center;
      gap: 1rem;
      margin-bottom: 1rem;
    }
    
    .confidence-label {
      min-width: 100px;
      font-weight: 600;
      color: #374151;
    }
    
    .confidence-bar {
      flex: 1;
      height: 12px;
      background: #e5e7eb;
      border-radius: 10px;
      overflow: hidden;
      position: relative;
    }
    
    .confidence-fill {
      height: 100%;
      background: linear-gradient(90deg, #667eea, #764ba2);
      border-radius: 10px;
      transition: width 0.6s ease;
      position: relative;
    }
    
    .confidence-fill::after {
      content: '';
      position: absolute;
      top: 0;
      left: 0;
      right: 0;
      bottom: 0;
      background: linear-gradient(90deg, transparent, rgba(255,255,255,0.3), transparent);
      animation: shimmer 2s infinite;
    }
    
    @keyframes shimmer {
      0% { transform: translateX(-100%); }
      100% { transform: translateX(100%); }
    }
    
    .confidence-value {
      min-width: 50px;
      text-align: right;
      font-weight: 600;
      color: #374151;
    }
    
    .category-pills {
      display: flex;
      gap: 0.5rem;
      flex-wrap: wrap;
      margin-top: 0.5rem;
    }
    
    .pill {
      background: linear-gradient(135deg, #667eea, #764ba2);
      color: white;
      padding: 0.25rem 0.75rem;
      border-radius: 20px;
      font-size: 0.85rem;
      font-weight: 500;
    }
    
    .error-card {
      background: linear-gradient(135deg, #fef2f2, #fee2e2);
      border: 1px solid #fca5a5;
      color: #dc2626;
    }
    
    .error-card .card-title {
      color: #dc2626;
    }
    
    .tip-section {
      margin-top: 2rem;
      padding: 1.5rem;
      background: rgba(255, 255, 255, 0.1);
      border-radius: 12px;
      backdrop-filter: blur(10px);
      color: rgba(255, 255, 255, 0.9);
    }
    
    .tip-title {
      font-weight: 600;
      margin-bottom: 0.5rem;
      color: white;
    }
    
    code {
      background: rgba(0, 0, 0, 0.2);
      padding: 0.25rem 0.5rem;
      border-radius: 6px;
      font-family: 'Monaco', 'Menlo', 'Ubuntu Mono', monospace;
      color: #fbbf24;
    }
    
    @media (max-width: 768px) {
      .container {
        padding: 1rem;
      }
      
      .title {
        font-size: 2rem;
      }
      
      .form-section, .results-section {
        padding: 1.5rem;
      }
      
      .confidence-row {
        flex-direction: column;
        gap: 0.5rem;
        align-items: stretch;
      }
      
      .confidence-label {
        min-width: auto;
      }
    }
  </style>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
</head>
<body>
  <div class="container">
    <div class="header">
      <h1 class="title">Classifier Engine</h1>
      <p class="subtitle">AI-Powered Text Analysis</p>
      <div class="category-pills">
        <span class="pill">Politics</span>
        <span class="pill">Business</span>
        <span class="pill">Health</span>
      </div>
    </div>

    <div class="main-card">
      <div class="form-section">
        <form method="GET" action="/">
          <label class="form-label" for="text-input">Enter your text for classification:</label>
          <textarea 
            id="text-input"
            name="q" 
            placeholder="Paste any news snippet, article, or paragraph here..."
          >{{ q or '' }}</textarea>
          <div class="btn-container">
            <button type="submit" class="btn">Analyze Text</button>
          </div>
        </form>
      </div>

      {% if error %}
        <div class="results-section">
          <div class="card error-card">
            <div class="card-title">⚠️ Notice</div>
            <div class="card-content">{{ error }}</div>
          </div>
        </div>
      {% endif %}

      {% if q is not none and not error %}
        <div class="results-section">
          <div class="card">
            <div class="card-title">📄 Input Text</div>
            <div class="card-content">{{ q }}</div>
          </div>

          {% if result %}
            <div class="card prediction-result">
              <div class="card-title">🎯 Classification Result</div>
              <div class="card-content">{{ result }}</div>
            </div>

            {% if probs %}
              <div class="card">
                <div class="card-title">📊 Confidence Scores</div>
                <div class="confidence-bars">
                  {% for c, p in probs %}
                    <div class="confidence-row">
                      <div class="confidence-label">{{ c }}</div>
                      <div class="confidence-bar">
                        <div class="confidence-fill" style="width: {{ '%0.0f' | format(p*100) }}%"></div>
                      </div>
                      <div class="confidence-value">{{ '%0.1f'|format(p*100) }}%</div>
                    </div>
                  {% endfor %}
                </div>
              </div>
            {% endif %}
          {% endif %}
        </div>
      {% endif %}
    </div>

    <div class="tip-section">
      <div class="tip-title">💡 Getting Started</div>
      <p>First time? Train the model using: <code>python -m src.cli.main train</code></p>
      <p>This will create the required <code>models/task2_model.joblib</code> file.</p>
    </div>
  </div>
</body>
</html>
"""

# ------------------------------
# Routes (unchanged)
# ------------------------------
@app.route("/", methods=["GET"])
def home():
    q = request.args.get("q", default=None, type=str)
    error = ""
    result = ""
    probs = []
    if q is not None:
        q = (q or "").strip()
        if not q:
            error = "Please paste some text to classify."
        else:
            try:
                model = get_model()
                pairs = probs_from_model(model, q)
                probs = pairs
                top_c, top_p = pairs[0]
                # formatted line e.g., "Predicted: Health | Politics:0.12, Business:0.08, Health:0.80"
                prob_line = ", ".join(f"{c}: {p:.2f}" for c, p in pairs)
                result = f"Predicted: {top_c}  |  {prob_line}"
            except FileNotFoundError:
                error = "Model not found. Please run training first:  python -m src.cli.main train"
            except Exception as e:
                error = f"Classification error: {e}"
    return render_template_string(HTML, q=q, result=result, probs=probs, error=error)

@app.route("/predict", methods=["POST"])
def api_predict():
    try:
        data = request.get_json(silent=True) or {}
        txt = (data.get("text") or "").strip()
        if not txt:
            return jsonify({"error": "Missing 'text'"}), 400
        model = get_model()
        pairs = probs_from_model(model, txt)
        top_c, top_p = pairs[0]
        return jsonify({
            "result": f"Predicted: {top_c}",
            "probs": {c: float(p) for c, p in pairs}
        })
    except FileNotFoundError:
        return jsonify({"error": "Model not found. Train first (python -m src.cli.main train)."}), 503
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/reload", methods=["POST"])
def reload_model():
    """Reload model from disk without restarting the server (use after re-training)."""
    global _model
    _model = None
    try:
        get_model()
        return jsonify({"ok": True, "message": "Model reloaded."})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500

@app.route("/healthz", methods=["GET"])
def health():
    try:
        get_model()
        return jsonify({"ok": True})
    except FileNotFoundError:
        # App is up, but model not trained yet
        return jsonify({"ok": True, "model": "missing"}), 200

if __name__ == "__main__":
    # You can change host/port via env vars, e.g. PORT=5001 python app.py
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "5000"))
    app.run(host=host, port=port, debug=False)