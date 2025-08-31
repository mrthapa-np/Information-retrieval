#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json, re, math, time, unicodedata, argparse
from collections import defaultdict, Counter
from typing import List, Dict, Tuple, Iterable

# -------------------------
# CONFIG
# -------------------------
FIELD_WEIGHTS = {
    "title": 3.0,
    "authors": 2.0,   # authors is a list[str], will be joined with spaces
    "abstract": 1.0,
}

# Stop-list (minimal but effective; extend if desired)
STOP_WORDS = {
    "a","an","and","are","as","at","be","by","for","from","has","he","in","is","it",
    "its","of","on","that","the","to","was","were","will","with","this","these","those",
    "we","you","your","our","their","they","i","me","my","or","if","but","not","no",
}

# IDF formula aligned with your earlier function:
# idf(t) = log((N + 1) / (df[t] + 0.5)) + 1
def idf_from_df(N: int, df: int) -> float:
    return math.log((N + 1) / (df + 0.5)) + 1.0

# -------------------------
# TEXT NORMALISATION
# -------------------------
_norm_punct = re.compile(r"[^\w\s-]", flags=re.UNICODE)
_multi_ws   = re.compile(r"\s+")

def fold_unicode(s: str) -> str:
    # NFKD + ASCII fold (drop diacritics)
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))

def normalize(text: str) -> str:
    if not text:
        return ""
    text = fold_unicode(text.lower())
    text = _norm_punct.sub(" ", text)
    text = _multi_ws.sub(" ", text).strip()
    return text

def tokenize(text: str) -> List[str]:
    if not text:
        return []
    toks = normalize(text).split()
    return [t for t in toks if t not in STOP_WORDS]

# -------------------------
# TOKEN EXTRACTION PER DOC
# -------------------------
def tokens_for_doc(rec: Dict) -> List[str]:
    """
    Build a weighted bag-of-words from title, authors, abstract.
    Each token contributes its field weight to the term frequency.
    """
    buckets: Dict[str, float] = defaultdict(float)

    # Title
    title = rec.get("title", "") or ""
    for t in tokenize(title):
        buckets[t] += FIELD_WEIGHTS["title"]

    # Authors (list[str] -> join)
    auth_list = rec.get("authors") or []
    if isinstance(auth_list, list):
        auth_text = " ".join(auth_list)
    else:
        auth_text = str(auth_list)
    for t in tokenize(auth_text):
        buckets[t] += FIELD_WEIGHTS["authors"]

    # Abstract
    abstract = rec.get("abstract", "") or ""
    for t in tokenize(abstract):
        buckets[t] += FIELD_WEIGHTS["abstract"]

    # Convert weighted tf (float) to Counter-like int/float counts
    return list(buckets.items())  # list of (term, weighted_tf)

# -------------------------
# BUILD INVERTED INDEX
# -------------------------
def build_inverted_index(records: List[Dict]) -> Dict:
    """
    Returns a dict with:
      meta, docs, idf, doc_norms, postings
    """
    N = len(records)
    docs: List[Dict] = []
    df: Dict[str, int] = defaultdict(int)
    doc_tfs: List[Dict[str, float]] = []  # per-doc weighted term freqs

    # 1) Per-doc weighted TF + DF
    for doc_id, rec in enumerate(records):
        # minimal docstore entry
        docs.append({
            "id": doc_id,
            "title": rec.get("title", "") or "",
            "abstract": rec.get("abstract", "") or "",
            "authors": rec.get("authors") or [],
            "pub_url": rec.get("pub_url", "") or ""
        })

        weighted_pairs = tokens_for_doc(rec)  # list[(term, tf_weight)]
        tf_map: Dict[str, float] = defaultdict(float)

        for term, w in weighted_pairs:
            tf_map[term] += w

        # update DF with unique terms in this doc
        for term in tf_map.keys():
            df[term] += 1

        doc_tfs.append(dict(tf_map))

    # 2) IDF
    idf: Dict[str, float] = {t: idf_from_df(N, df_val) for t, df_val in df.items()}

    # 3) Build postings with TF-IDF weights and doc norms
    postings: Dict[str, List[Tuple[int, float]]] = defaultdict(list)
    doc_norms: Dict[str, float] = {}

    for doc_id, tf_map in enumerate(doc_tfs):
        # TF-IDF per term in this doc
        weights: Dict[str, float] = {}
        for t, tf in tf_map.items():
            w = tf * idf[t]
            weights[t] = w

        # L2 norm for cosine
        norm = math.sqrt(sum(w * w for w in weights.values())) or 1.0
        doc_norms[str(doc_id)] = norm

        # fill postings
        for t, w in weights.items():
            postings[t].append([doc_id, w])

    # Optional: sort postings by doc_id for determinism
    for t in postings:
        postings[t].sort(key=lambda x: x[0])

    index = {
        "meta": {
            "built_at": int(time.time()),
            "n_docs": N,
            "vocab_size": len(idf),
            "field_weights": FIELD_WEIGHTS,
            "tf_mode": "weighted_raw",
            "idf_mode": "log((N+1)/(df+0.5))+1",
            "stopwords": sorted(list(STOP_WORDS))
        },
        "docs": docs,
        "idf": idf,
        "doc_norms": doc_norms,
        "postings": postings
    }
    return index

# -------------------------
# SIMPLE SEARCH (cosine) for sanity-check
# -------------------------
def vectorize_query(q: str, idf: Dict[str, float]) -> Dict[str, float]:
    q_tf = Counter(tokenize(q))
    # sublinear tf in query is common; here raw tf is fine because fields already boosted in docs
    q_w = {t: tf * idf.get(t, 0.0) for t, tf in q_tf.items()}
    q_norm = math.sqrt(sum(w*w for w in q_w.values())) or 1.0
    return {t: w / q_norm for t, w in q_w.items()}  # normalised

def search(index: Dict, query: str, k: int = 10) -> List[Tuple[int, float]]:
    if not query.strip():
        return []
    idf = index["idf"]
    postings = index["postings"]
    doc_norms = index["doc_norms"]

    q_vec = vectorize_query(query, idf)

    scores: Dict[int, float] = defaultdict(float)
    # accumulate dot-products only on terms in query
    for t, qw in q_vec.items():
        for doc_id, w_td in postings.get(t, []):
            scores[doc_id] += qw * (w_td / (doc_norms[str(doc_id)] or 1.0))

    top = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]
    return top

# -------------------------
# CLI
# -------------------------
def main():
    parser = argparse.ArgumentParser(description="Build TF-IDF inverted index (title/authors/abstract).")
    parser.add_argument("--input", required=True, help="Path to publications JSON (list of records).")
    parser.add_argument("--output", default="index.json", help="Output index file.")
    parser.add_argument("--probe", default="", help="Optional query to probe after building.")
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        records = json.load(f)

    print(f"[index] loading {len(records)} records from {args.input} …")
    index = build_inverted_index(records)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(index, f)
    print(f"[index] saved → {args.output}  (docs={index['meta']['n_docs']}, vocab={index['meta']['vocab_size']})")

    if args.probe:
        print(f"[probe] query: {args.probe!r}")
        hits = search(index, args.probe, k=5)
        for rank, (doc_id, score) in enumerate(hits, start=1):
            d = index["docs"][doc_id]
            print(f"{rank:>2}. score={score:.4f}  title={d['title'][:90]}  url={d['pub_url']}")

if __name__ == "__main__":
    main()
