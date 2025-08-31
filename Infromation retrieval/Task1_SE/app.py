# app.py
# Task 1 — Scholar-like Search (Flask UI with Task-2 styling)
# Run: python app.py  → http://127.0.0.1:5000/

import os
from typing import List, Dict, Any, Tuple
from flask import Flask, request, render_template_string, jsonify
from scholar_core import SearchIndex

INDEX_PATH = os.getenv("INDEX_PATH", "index.json")

app = Flask(__name__)
_idx: SearchIndex | None = None

def get_index() -> SearchIndex:
    global _idx
    if _idx is None:
        _idx = SearchIndex(INDEX_PATH)
    return _idx

HTML = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Task 1 - Search Engine</title>
  <style>
    * { margin:0; padding:0; box-sizing:border-box; }
    body {
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
      background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
      min-height: 100vh; color: #1f2937; line-height: 1.6;
    }
    .container { max-width: 900px; margin: 0 auto; padding: 2rem 1rem; }
    .header { text-align:center; margin-bottom: 3rem; }
    .title { font-size: 2.5rem; font-weight:800; color:#fff; margin-bottom:.5rem; text-shadow: 0 2px 4px rgba(0,0,0,.1); }
    .subtitle { color: rgba(255,255,255,.9); font-size:1.1rem; font-weight:400; }
    .category-pills { display:flex; gap:.5rem; flex-wrap:wrap; justify-content:center; margin-top:.5rem; }
    .pill { background: linear-gradient(135deg, #667eea, #764ba2); color:#fff; padding:.25rem .75rem; border-radius:20px; font-size:.85rem; font-weight:500; }

    .main-card { background:#fff; border-radius:20px; box-shadow:0 20px 40px rgba(0,0,0,.1); overflow:hidden; backdrop-filter: blur(10px); }

    .form-section { padding:2rem; background: linear-gradient(135deg, #f8fafc 0%, #e2e8f0 100%); }
    .form-label { display:block; font-weight:600; color:#374151; margin-bottom:.5rem; font-size:.95rem; }

    .text-input {
      width:100%; padding: .9rem 1rem; border:2px solid #e5e7eb; border-radius:12px; font-size:1rem;
      background:#fff; transition: all .2s ease;
    }
    .text-input:focus { outline:none; border-color:#667eea; box-shadow:0 0 0 3px rgba(102,126,234,.10); }

    .controls { display:flex; gap: .75rem; align-items:center; margin-top: .9rem; flex-wrap:wrap; }
    .btn {
      background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color:#fff; border:none; padding:.75rem 1.25rem;
      border-radius:10px; font-size:1rem; font-weight:700; cursor:pointer; transition: all .2s ease;
      box-shadow: 0 4px 15px rgba(102,126,234,.30);
    }
    .btn:hover { transform: translateY(-1px); box-shadow: 0 6px 20px rgba(102,126,234,.40); }

    .select, .number {
      padding:.6rem .7rem; border:2px solid #e5e7eb; border-radius:10px; background:#fff; font-weight:600;
    }

    .results-section { padding:2rem; }
    .card { background:#f8fafc; border:1px solid #e2e8f0; border-radius:16px; padding:1.25rem; margin-bottom:1.25rem; transition: all .2s ease; }
    .card:hover { box-shadow: 0 8px 25px rgba(0,0,0,.08); transform: translateY(-2px); }
    .card-title { font-weight:800; color:#1f2937; margin-bottom:.35rem; font-size:1.05rem; line-height:1.3; }
    .card-title a { text-decoration:none; color:#1f2937; }
    .card-author { color:#374151; font-style:italic; margin-bottom:.35rem; }
    .card-content { color:#4b5563; }
    .score-chip { display:inline-block; margin-top:.35rem; font-weight:700; font-size:.8rem; color:#374151; background:#eef2ff;
                  padding:.2rem .5rem; border-radius:8px; border:1px solid #e0e7ff; }
    mark { background: linear-gradient(135deg, #fde68a, #fbbf24); color:#1f2937; padding:0 .2rem; border-radius:3px; }

    .tip-section { margin-top:2rem; padding:1.5rem; background: rgba(255,255,255,.1); border-radius:12px; backdrop-filter: blur(10px); color: rgba(255,255,255,.95); }
    .tip-title { font-weight:700; margin-bottom:.5rem; color:#fff; }
    code { background: rgba(0,0,0,.20); padding:.25rem .5rem; border-radius:6px; font-family: 'Monaco','Menlo','Ubuntu Mono',monospace; color:#fbbf24; }
    @media (max-width:768px){ .controls{flex-direction:column; align-items:stretch;} }
  </style>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
</head>
<body>
  <div class="container">
    <div class="header">
      <h1 class="title">Search Engine</h1>
      <p class="subtitle">Search TF-IDF Cosine</p>
      <div class="category-pills">
        <span class="pill">Search</span>
        <span class="pill">TF-IDF</span>
        <span class="pill">Cosine</span>
      </div>
    </div>

    <div class="main-card">
      <div class="form-section">
        <form method="GET" action="/">
          <label class="form-label" for="q">Search query</label>
          <input id="q" class="text-input" name="q" type="text" value="{{ q or '' }}"
                 placeholder='e.g., "refugee finance" +crowdfunding author:hassan' />
          <div class="controls">
            <button type="submit" class="btn">🔎 Search</button>
            <label>Pages:
              <input class="number" type="number" min="5" max="50" step="5" name="k" value="{{ k }}" />
            </label>
            {% if has_year %}
            <label>Sort:
              <select class="select" name="sort">
                <option value="relevance" {{ 'selected' if sort!='date' else '' }}>Relevance</option>
                <option value="date" {{ 'selected' if sort=='date' else '' }}>Date (new→old)</option>
              </select>
            </label>
            {% endif %}
          </div>
        </form>
      </div>

      {% if error %}
        <div class="results-section">
          <div class="card" style="background:linear-gradient(135deg,#fef2f2,#fee2e2); border:1px solid #fca5a5; color:#dc2626;">
            <div class="card-title">⚠️ Notice</div>
            <div class="card-content">{{ error }}</div>
          </div>
        </div>
      {% endif %}

      {% if results is not none and not error %}
        <div class="results-section">
          {% if results|length == 0 %}
            <div class="card">
              <div class="card-title">No results</div>
              <div class="card-content">Try different keywords, add quotes for phrases, or remove exclusions.</div>
            </div>
          {% endif %}
          {% for r in results %}
            <div class="card">
              <div class="card-title"><a href="{{ r.url }}" target="_blank">{{ loop.index }}. {{ r.title }}{% if r.year %} ({{ r.year }}){% endif %}</a></div>
              {% if r.authors %}<div class="card-author">{{ r.authors }}</div>{% endif %}
              {% if r.snippet %}<div class="card-content">{{ r.snippet | safe }}</div>{% endif %}
              <div class="score-chip">score {{ "%.4f"|format(r.score) }}</div>
            </div>
          {% endfor %}
        </div>
      {% endif %}
    </div>

    <div class="tip-section">
      <div class="tip-title">💡 Tips</div>
      <p>Use quotes for phrases; <code>+word</code> requires, <code>-word</code> excludes; fielded tokens: <code>author:lis</code>, <code>title:inflation</code>.</p>
    </div>
  </div>
</body>
</html>
"""

@app.route("/", methods=["GET"])
def home():
    idx = get_index()
    q = request.args.get("q", default=None, type=str)
    k = request.args.get("k", default=20, type=int)
    sort = request.args.get("sort", default="relevance", type=str)
    error = ""
    results_view = None

    if q is not None:
        q = (q or "").strip()
        if not q:
            error = "Please type a search query."
        else:
            ranked: List[Tuple[int, float]] = idx.search(
                q,
                k=max(1, min(int(k), 50)),
                author_filter=(),  # keep minimal; can add ?author= params later
                sort_by=("date_desc" if (idx.has_year and sort == "date") else "relevance")
            )
            results_view = []
            for doc_id, score in ranked:
                d = idx.docs[doc_id]
                results_view.append({
                    "title": d.get("title",""),
                    "authors": "; ".join(d.get("authors") or []),
                    "year": d.get("year", ""),
                    "url": d.get("pub_url",""),
                    "snippet": idx.snippet(doc_id, q),
                    "score": float(score),
                })

    return render_template_string(
        HTML,
        q=q, k=k, sort=sort, error=error,
        results=results_view,
        has_year=get_index().has_year
    )

@app.route("/api/search", methods=["GET"])
def api_search():
    idx = get_index()
    q = (request.args.get("q") or "").strip()
    if not q:
        return jsonify({"error": "missing q"}), 400
    k = max(1, min(int(request.args.get("k", 20)), 50))
    sort = request.args.get("sort", "relevance")
    ranked = idx.search(q, k=k, sort_by=("date_desc" if (idx.has_year and sort == "date") else "relevance"))
    out = []
    for doc_id, score in ranked:
        d = idx.docs[doc_id]
        out.append({
            "title": d.get("title",""),
            "authors": d.get("authors") or [],
            "year": d.get("year", None),
            "url": d.get("pub_url",""),
            "score": float(score),
            "snippet": idx.snippet(doc_id, q)  # contains <mark> tags
        })
    return jsonify({"q": q, "results": out})

@app.route("/healthz", methods=["GET"])
def healthz():
    try:
        get_index()
        return jsonify({"ok": True})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500

if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "5001"))
    app.run(host=host, port=port, debug=False)
