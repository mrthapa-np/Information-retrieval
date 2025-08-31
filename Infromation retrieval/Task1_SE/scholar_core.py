# scholar_core.py
import json, math, re, unicodedata
from collections import Counter, defaultdict
from typing import Dict, List, Tuple, Iterable

# --- keep stop-words & normalisation consistent with your index builder ---
STOP_WORDS = {
    "a","an","and","are","as","at","be","by","for","from","has","he","in","is","it",
    "its","of","on","that","the","to","was","were","will","with","this","these","those",
    "we","you","your","our","their","they","i","me","my","or","if","but","not","no",
}
_rx_punct = re.compile(r"[^\w\s-]", re.UNICODE)
_rx_ws    = re.compile(r"\s+")

def _fold(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))

def _norm(text: str) -> str:
    if not text: return ""
    text = _fold(text.lower())
    text = _rx_punct.sub(" ", text)
    text = _rx_ws.sub(" ", text).strip()
    return text

def _tok(text: str) -> List[str]:
    return [t for t in _norm(text).split() if t and t not in STOP_WORDS]

class SearchIndex:
    def __init__(self, index_path: str = "index.json"):
        with open(index_path, "r", encoding="utf-8") as f:
            idx = json.load(f)
        # required pieces from your build_index.py
        self.docs: List[dict] = idx["docs"]
        self.idf: Dict[str, float] = idx["idf"]
        self.postings: Dict[str, List[List]] = idx["postings"]   # term -> [[doc_id, tfidf], ...]
        self.doc_norms: Dict[str, float] = idx["doc_norms"]      # str(doc_id) -> norm
        # cached normalised text for fast matching/snippets
        self._title_norm   = [_norm(d.get("title","")) for d in self.docs]
        self._abs_norm     = [_norm(d.get("abstract","")) for d in self.docs]
        self._authors_norm = [_norm(" ".join(d.get("authors") or [])) for d in self.docs]
        # author set for UI filter
        self.author_set = set()
        for d in self.docs:
            for a in d.get("authors") or []:
                if a: self.author_set.add(a)
        self.has_year = any(("year" in d) for d in self.docs)

    # ----- minimal parser: phrases, +/- terms, field hints (author:, title:) -----
    def parse_query(self, q: str) -> dict:
        q = q.strip()
        if not q:
            return {"phrases":[], "inc":[], "exc":[], "auth":[], "tit":[]}
        # phrases
        phrases = [ _norm(m) for m in re.findall(r'"([^"]+)"', q) if m.strip() ]
        q2 = re.sub(r'"[^"]+"', " ", q)

        # fielded bits
        auth = []
        for m in re.finditer(r'\bauthor:(".*?"|[^\s]+)', q2, flags=re.I):
            val = m.group(1).strip('"')
            auth += _tok(val)
        q2 = re.sub(r'\bauthor:(".*?"|[^\s]+)', " ", q2, flags=re.I)

        tit = []
        for m in re.finditer(r'\btitle:(".*?"|[^\s]+)', q2, flags=re.I):
            val = m.group(1).strip('"')
            tit += _tok(val)
        q2 = re.sub(r'\btitle:(".*?"|[^\s]+)', " ", q2, flags=re.I)

        inc, exc = [], []
        for raw in q2.split():
            if raw.startswith("+"):
                inc += _tok(raw[1:])
            elif raw.startswith("-"):
                exc += _tok(raw[1:])
            else:
                inc += _tok(raw)
        return {"phrases":phrases, "inc":inc, "exc":exc, "auth":auth, "tit":tit}

    def _qvec(self, tokens: List[str]) -> Dict[str, float]:
        # raw tf * idf, L2-normalised
        tf = Counter(tokens)
        if not tf: return {}
        w = {t: tfv * self.idf.get(t, 0.0) for t, tfv in tf.items()}
        norm = math.sqrt(sum(v*v for v in w.values())) or 1.0
        return {t: v / norm for t, v in w.items()}

    def search(self,
               query: str,
               k: int = 20,
               author_filter: Iterable[str] = (),
               sort_by: str = "relevance"  # or "date_desc" if years exist
               ) -> List[Tuple[int, float]]:
        qp = self.parse_query(query)
        base_terms = qp["inc"] + qp["auth"] + qp["tit"]
        qvec = self._qvec(base_terms)
        if not qvec and not qp["phrases"]:
            return []

        scores = defaultdict(float)
        # cosine accumulation
        for t, qw in qvec.items():
            plist = self.postings.get(t)
            if not plist: continue
            for doc_id, w_td in plist:
                scores[doc_id] += qw * (w_td / (self.doc_norms.get(str(doc_id), 1.0)))

        # light boosts: title/auth tokens supplied explicitly
        if qp["tit"]:
            tset = set(qp["tit"])
            for doc_id in list(scores.keys()):
                overlap = len(tset & set(_tok(self.docs[doc_id].get("title",""))))
                if overlap: scores[doc_id] += 0.10 * overlap

        if qp["auth"]:
            aset = set(qp["auth"])
            for doc_id in list(scores.keys()):
                overlap = len(aset & set(_tok(" ".join(self.docs[doc_id].get("authors") or []))))
                if overlap: scores[doc_id] += 0.08 * overlap

        # phrase boosts (higher if found in title)
        for ph in qp["phrases"]:
            for doc_id in list(scores.keys()):
                tcount = self._title_norm[doc_id].count(ph)
                acount = self._abs_norm[doc_id].count(ph)
                if tcount or acount:
                    scores[doc_id] += 0.25 * tcount + 0.12 * acount

        # negative terms exclusion
        if qp["exc"]:
            ex = set(qp["exc"])
            for doc_id in [d for d in scores.keys()]:
                if any(tok in (self._title_norm[doc_id] + " " + self._abs_norm[doc_id]).split() for tok in ex):
                    del scores[doc_id]

        # hard author filter from UI
        if author_filter:
            a_norms = { _norm(a) for a in author_filter if a.strip() }
            for doc_id in [d for d in scores.keys()]:
                if not any(an in self._authors_norm[doc_id] for an in a_norms):
                    del scores[doc_id]

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        if self.has_year and sort_by == "date_desc":
            ranked = sorted(ranked, key=lambda x: self.docs[x[0]].get("year", -1), reverse=True)
        return ranked[:k]

    def snippet(self, doc_id: int, query: str, max_chars: int = 220) -> str:
        """Simple abstract snippet with light term highlighting."""
        abstract = self.docs[doc_id].get("abstract") or ""
        if not abstract: return ""
        norm_abs = self._abs_norm[doc_id]
        terms = _tok(query)
        # pick first hit window
        hit = None
        for t in terms:
            pos = norm_abs.find(t)
            if pos != -1:
                hit = pos; break
        if hit is None:
            return abstract[:max_chars] + ("…" if len(abstract) > max_chars else "")
        ratio = hit / max(len(norm_abs), 1)
        start = max(0, int(len(abstract) * ratio) - max_chars // 4)
        end = min(len(abstract), start + max_chars)
        snip = abstract[start:end]
        # highlight query terms
        for t in set(terms):
            if not t: continue
            snip = re.sub(rf"(?i)\b({re.escape(t)})\b", r"<mark>\1</mark>", snip)
        if start > 0: snip = "…" + snip
        if end < len(abstract): snip = snip + "…"
        return snip
