"""Simple API for SecFilings RAG with local Generative AI via Ollama.
Run with: python -m filings_rag.api --port 8000
"""
import argparse
import json
import os
import re
import time
import urllib.request
from pathlib import Path
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse

from .data import Question, load_questions
from .tokenize import tokenize
from .chunking import page_chunks, window_chunks
from .clean import clean_query
from .docfilter import DocFilter
from .retriever import Retriever
from .pdf_pages import load_pages, extract_pages
from .evaluate import detect_page_offset
from .data import gold_pages
from .metrics import dedupe_pages, hit_at_k
from .demo_data import _best_sentences

class _Upload:
    """Minimal uploaded-file wrapper (replaces cgi.FieldStorage item)."""
    def __init__(self, filename, payload):
        import io
        self.filename = filename
        self.file = io.BytesIO(payload)


OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")

CTX_CHUNKS = int(os.environ.get("CTX_CHUNKS", "8"))
RERANK_TOP = int(os.environ.get("RERANK_TOP", "30"))
CTX_CHARS = int(os.environ.get("CTX_CHARS", "500"))

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CHUNK_WORDS = 200


_NUM = r"(?:\(?\d[\d,]*(?:\.\d+)?\)?|\u2014)"


def _label_rows(text, max_rows=18, want_year=None):
    cols = None
    m = re.search(r"ended\s+((?:[A-Z][a-z]+\s+\d{1,2},\s*){2,4})[^0-9]{0,80}?((?:20\d{2}\s+){1,3}20\d{2})(?!\s*20\d{2})", text, re.I)
    if m:
        dates = re.findall(r"[A-Za-z]+\s+\d{1,2}", m.group(1))
        years = re.findall(r"20\d{2}", m.group(2))
        if len(dates) == len(years) and len(set(years)) == len(years):
            cols = [f"FY ended {d}, {y}" for d, y in zip(dates, years)]
    if cols is None:
        m = re.search(r"(?<![\d$,.-])((?:20\d{2}\s+){1,3}20\d{2})(?![\s,.-]*\d)", text)
        if not m:
            return ""
        ys = re.findall(r"20\d{2}", m.group(1))
        if len(set(ys)) != len(ys) or not (ys == sorted(ys, reverse=True) or ys == sorted(ys)):
            return ""
        cols = [f"column {y}" for y in ys]
    n = len(cols)
    one = r"(?:\$\s*)?(" + _NUM + r")"
    row = re.compile(r"([A-Za-z][^\d$\u2014]{2,70}?)\s*" + one + (r"\s+" + one) * (n - 1) + r"(?![\d,]|\.\d)(?:(?!\s*(?:\$\s*)?[\d(\u2014])|(?=\s*\(?\d[\d.]*\)?\s*%))")
    out = []
    for r in row.finditer(text, m.end()):
        label = re.sub(r"\s+", " ", r.group(1)).strip(" :-")
        vals = [r.group(k + 2) for k in range(n)]
        sel = list(range(n))
        if want_year:
            hit = [k for k, c in enumerate(cols) if c.endswith(str(want_year))]
            if hit:
                sel = hit[:1]
        out.append(label + ": " + "; ".join(f"{cols[k]} = {vals[k]}" for k in sel))
        if len(out) >= max_rows:
            break
    return "\n".join(out) if len(out) >= 2 else ""


_STOP = set("what which who whom whose when where why how is are was were be been the a an of in on at to for from by with and or as that this these those its it their his her our your do does did give response answer amount amounts usd million millions billion billions thousand year years fy fiscal based off please provide calculate defined definition roughly many times".split())


def _keywords(q):
    out = []
    for t in re.findall(r"[a-z]+|\d+", (q or "").lower()):
        if t in _STOP or len(t) < 3:
            continue
        if t.endswith("s") and len(t) > 4:
            t = t[:-1]
        if t not in out:
            out.append(t)
    return out


def _best_window(text, kws, width, weights=None):
    if len(text) <= width:
        return text
    low = text.lower()
    best, pos = -1.0, 0
    step = max(width // 3, 100)
    for st in range(0, len(text) - width + step, step):
        seg = low[st:st + width]
        sc = 0.0
        for k in kws:
            if k in seg:
                sc += (weights or {}).get(k, 1.0)
        if sc > best:
            best, pos = sc, st
    return text[pos:pos + width]


def _ollama_options():
    o = {"temperature": 0, "num_ctx": 4096, "num_predict": 120}
    nt = os.environ.get("OLLAMA_NUM_THREAD", "")
    if nt.isdigit():
        o["num_thread"] = int(nt)
    return o


def _date_rows(text, kws, weights, max_rows=4):
    m = re.search(r"((?:[A-Z][a-z]+\s+\d{1,2},\s+20\d{2}[\s,]*){2,4})", text)
    if not m:
        return ""
    dates = [re.sub(r"\s+", " ", d).strip() for d in re.findall(r"[A-Z][a-z]+\s+\d{1,2},\s+20\d{2}", m.group(1))]
    n = len(dates)
    one = r"(?:\$\s*)?(" + _NUM + r")"
    row = re.compile(r"([A-Za-z][^\d$\u2014]{2,70}?)\s*" + one + (r"\s+" + one) * (n - 1) + r"(?![\d,]|\.\d)(?:(?!\s*(?:\$\s*)?[\d(\u2014])|(?=\s*\(?\d[\d.]*\)?\s*%))")
    scored = []
    for r in row.finditer(text, m.end()):
        label = re.sub(r"\s+", " ", r.group(1)).strip(" :-")
        low = label.lower()
        sc = sum(weights.get(k, 1.0) for k in kws if k in low)
        if sc >= 0.5:
            scored.append((sc, r.start(), label, [r.group(k + 2) for k in range(n)]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    out = []
    for sc, _, label, vals in scored[:max_rows]:
        out.append(label + ": " + "; ".join(f"{d} = {v}" for d, v in zip(dates, vals)))
    return "\n".join(out)


_PRE_PATTERNS = [
    r"answer the following question(?: as if you are [^.?!]*)?[.:]?",
    r"(?:assume that )?you are (?:a|an) [a-z\- ]{0,40}?(?:analyst|expert|investor|associate|advisor|researcher)[^.?!]*[.?!]",
    r"we (?:want|need) to calculate[^.?!]*[.?!]",
    r"basing your judgm?ents? (?:off|on) (?:of )?",
]


def _strip_preamble(q):
    out = q or ""
    for pat in _PRE_PATTERNS:
        out = re.sub(pat, " ", out, flags=re.I)
    out = re.sub(r"\s+", " ", out).strip()
    return out if len(out) >= 20 else (q or "")


class RAGPipeline:
    def __init__(self, data_dir: Path = Path("data"), chunk_size: str = "page",
                 embed_model: str = "BAAI/bge-small-en-v1.5"):
        self.data_dir = Path(data_dir)
        self.chunk_size = chunk_size
        self.embed_model = embed_model
        self.conversations = []
        self.doc_company = {}
        self._load_data()
        self._build_indices()

    def _load_data(self):
        qs_path = self.data_dir / "financebench_open_source.jsonl"
        if not qs_path.exists():
            raise SystemExit(f"Missing {qs_path}. Run: python -m filings_rag.download")
        all_qs = load_questions(qs_path)
        qs = [q for q in all_qs if q.evidence]
        docs = sorted({q.doc_name for q in qs if q.doc_name})
        self.pages_by_doc = {}
        for d in docs:
            pages = self._load_pages(d)
            if pages:
                self.pages_by_doc[d] = pages
        self.qs = [q for q in qs if q.doc_name in self.pages_by_doc]
        for q in all_qs:
            if q.doc_name and q.company:
                self.doc_company.setdefault(q.doc_name, q.company)
        for d in self.pages_by_doc:
            self.doc_company.setdefault(d, d.split("_")[0].title())
        from .evaluate import detect_page_offset
        self.offset, _ = detect_page_offset(self.qs, self.pages_by_doc) if self.qs and self.pages_by_doc else (0, {})
        print(f"Loaded {len(self.qs)} questions, {len(self.pages_by_doc)} documents, offset={self.offset}")

    def _load_pages(self, doc_name):
        from .pdf_pages import load_pages
        pages = load_pages(doc_name, self.data_dir / "pdfs", self.data_dir / "pages")
        return pages or []

    def _build_indices(self):
        self.chunks = []
        if self.chunk_size == "page":
            for doc, pages in self.pages_by_doc.items():
                self.chunks.extend(page_chunks(doc, pages))
        else:
            size = int(self.chunk_size)
            for doc, pages in self.pages_by_doc.items():
                self.chunks.extend(window_chunks(doc, pages, size, size // 5))
        print(f"Built {len(self.chunks)} chunks")
        from .bm25 import BM25
        self.bm25 = BM25([tokenize(c.text) for c in self.chunks])
        self.embedder = None
        self.dense = None
        try:
            from .dense import SentenceEmbedder, DenseIndex, load_or_build
            self.embedder = SentenceEmbedder(self.embed_model)
            self.dense = DenseIndex(load_or_build(self.embedder,
                [c.text for c in self.chunks],
                self.data_dir / "cache",
                f"chunk{self.chunk_size}"))
            print("Dense index ready")
        except Exception as e:
            print(f"Dense index not available: {e}")
        self.reranker = None
        try:
            from .rerank import CrossEncoderReranker
            self.reranker = CrossEncoderReranker(os.environ.get("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"))
            print("Reranker ready")
        except Exception as e:
            print(f"Reranker not available: {e}")
        self.retriever = Retriever(self.chunks, self.bm25, self.embedder, self.dense, self.reranker)

    def _generate(self, question: str, context: str):
        prompt = (
            "You are a financial filings assistant. Answer using ONLY the context below.\n"
            "Rules:\n"
            "- Tables list several periods side by side. Use ONLY the figure for the exact period the question asks, and state that period in your answer.\n"
            "- If two figures could match, list both with their periods.\n"
            "- If the answer is not in the context, say exactly: 'I cannot find that information in the indexed filings.'\n"
            "- 'Fiscal year', 'fiscal 2022' and '52 weeks ended' mean the FULL YEAR; 'quarter', '13 weeks ended' and 'three months' mean one quarter. If the question does not mention a quarter, answer with the full fiscal year figure, never a quarterly figure. Prefer annual statements (10-K) over press-release headlines.\n"
            "- Column headers may show the calendar year in which a period ends. If a FISCAL YEAR NOTE is given, use the period it names. Always state the period end date next to the figure.\n"
            "- Always give the unit (thousand, million or billion) as shown in the table header or text.\n"
            "- Put the source like [Doc p.N] after every claim. No outside knowledge.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}\nAnswer (figure, period, source):"
        )
        body = json.dumps({
            "model": OLLAMA_MODEL, "prompt": prompt, "stream": False,
            "keep_alive": "30m",
            "options": _ollama_options(),
        }).encode("utf-8")
        req = urllib.request.Request("http://localhost:11434/api/generate",
                                     data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=400) as r:
                return (json.loads(r.read().decode("utf-8")).get("response") or "").strip() or None
        except Exception as e:
            print(f"Ollama error: {e}")
            return None

    def _kw_weights(self, kws):
        import math
        if getattr(self, "_low", None) is None:
            self._low = [c.text.lower() for c in self.chunks]
            self._dfc = {}
        n = len(self._low)
        w = {}
        for k in kws:
            if k not in self._dfc:
                self._dfc[k] = sum(1 for t in self._low if k in t)
            w[k] = math.log((n + 1) / (self._dfc[k] + 1)) + 0.1
        return w

    def _with_labeled_rows(self, text, want=None, question=""):
        kws = _keywords(question)
        try:
            lab = _label_rows(text, max_rows=80, want_year=want)
        except Exception:
            lab = ""
        if lab:
            rows = lab.split("\n")
            scored = []
            for idx, r in enumerate(rows):
                label = r.split(":", 1)[0].lower()
                sc = sum(1 for k in kws if k in label)
                if sc:
                    scored.append((sc, idx))
            if scored:
                top = sorted(scored, key=lambda t: (-t[0], t[1]))[:8]
                keep = [rows[i] for i in sorted(i for _, i in top)]
                u = re.search(r"in (thousands|millions|billions)", text, re.I)
                unit = f" (amounts in {u.group(1).lower()})" if u else ""
                return "Financial statement table" + unit + ":\n" + "\n".join(keep)
        _w = self._kw_weights(kws)
        _dr = _date_rows(text, kws, _w)
        if _dr:
            return "Financial statement table:\n" + _dr + "\n" + _best_window(text, kws, max(CTX_CHARS // 2, 250), _w)
        return _best_window(text, kws, CTX_CHARS, _w)

    def _fiscal_note(self, question, top_ids):
        # FISCAL NOTE v2
        import datetime
        m = re.search(r"fiscal(?:\s+year)?\s+(20\d{2})", question, re.I)
        if not m:
            return ""
        y = int(m.group(1))
        docs = {self.chunks[i].doc for i in top_ids[:8]}
        pat = re.compile(r"fiscal(?:\s+year)?\s+(20\d{2})\b(?:(?!fiscal(?:\s+year)?\s+20\d{2}).){0,450}?\bended\s+([A-Z][a-z]+)\s+(\d{1,2}),\s+(\d{4})", re.I | re.S)
        best = None
        for c in self.chunks:
            if c.doc not in docs:
                continue
            for mm in pat.finditer(c.text):
                f, yr, day = int(mm.group(1)), int(mm.group(4)), int(mm.group(3))
                try:
                    mon_n = datetime.datetime.strptime(mm.group(2)[:3].title(), "%b").month
                except ValueError:
                    continue
                if yr - f not in (0, 1):
                    continue
                key = (yr, mon_n, day)
                if best is None or key > best[0]:
                    best = (key, f, mm.group(2).title(), day, yr)
        if not best:
            return ""
        _, f, mon, day, yr = best
        end_year = y + (yr - f)
        exact = f" (exactly {mon} {day}, {yr})" if f == y else ""
        return (f"FISCAL YEAR NOTE (authoritative): in these filings, fiscal {y} is the fiscal year that ended in {mon} {end_year}{exact}. "
                f"Use the value for that period; if columns are labeled only by year, use the column labeled {end_year}.")

    def _cache_path(self):
        return Path(self.data_dir) / "answer_cache.json"

    def _cache_ver(self):
        if getattr(self, "_ver", None) is None:
            import hashlib
            try:
                self._ver = hashlib.md5(Path(__file__).read_bytes()).hexdigest()[:8]
            except Exception:
                self._ver = "x"
        return self._ver

    def _cache_key(self, question):
        norm = re.sub(r"\s+", " ", (question or "").strip().lower())
        return json.dumps([norm, OLLAMA_MODEL, CTX_CHUNKS, CTX_CHARS, RERANK_TOP, self.chunk_size, self._cache_ver()])

    def _cache_load(self):
        if getattr(self, "_cache", None) is None:
            try:
                self._cache = json.loads(self._cache_path().read_text(encoding="utf-8"))
            except Exception:
                self._cache = {}
        return self._cache

    def _cache_put(self, key, res):
        if res.get("generated_by") in (None, "", "extractive", "none"):
            return
        ans = (res.get("answer") or "").strip()
        if not ans or ans.lower().startswith("i cannot find"):
            return
        c = self._cache_load()
        c[key] = res
        try:
            self._cache_path().write_text(json.dumps(c), encoding="utf-8")
        except Exception:
            pass

    def answer_question(self, question: str) -> dict:
        key = self._cache_key(question)
        hit = self._cache_load().get(key)
        if hit is not None:
            conv = {"id": len(self.conversations) + 1, "title": question[:60], "kind": "answer"}
            self.conversations.insert(0, conv)
            hit = dict(hit)
            hit["conversation"] = conv
            hit["cached"] = True
            print("[timing] cache hit", flush=True)
            return hit
        res = self._answer_uncached(question)
        self._cache_put(key, res)
        return res

    def _answer_uncached(self, question: str) -> dict:
        cleaned = clean_query(_strip_preamble(question) if os.environ.get("STRIP_PRE", "1") == "1" else question)
        allowed = None
        filter_applied = None
        try:
            cands = DocFilter(self.doc_company).candidates(question)
            _toks = re.findall(r"[a-z0-9]+", question.lower())
            _grams = {"".join(_toks[i:i + n]) for n in (1, 2, 3) for i in range(len(_toks) - n + 1)}
            _alias = {"jnj": "johnsonjohnson", "amex": "americanexpress", "jpm": "jpmorgan", "coke": "cocacola", "msft": "microsoft", "wmt": "walmart", "bby": "bestbuy"}
            _hits = {_alias[g] for g in _grams if g in _alias}
            _extra = []
            for _d in self.pages_by_doc:
                _key = re.sub(r"_(?:19|20)\d{2}.*$", "", _d).replace("_", "").lower()
                if _key in _grams or _key in _hits:
                    _extra.append(_d)
            if _extra:
                cands = sorted(set(cands or []) | set(_extra))
            yrs = set(re.findall(r"20\d{2}", question))
            nar = [d for d in cands if any(y in d for y in yrs)] if (cands and yrs) else []
            if nar:
                cands = nar
            if cands:
                by_doc = {}
                for i, c in enumerate(self.chunks):
                    by_doc.setdefault(c.doc, set()).add(i)
                allowed_set = set()
                for d in cands:
                    allowed_set |= by_doc.get(d, set())
                allowed = allowed_set or None
                if allowed:
                    filter_applied = ", ".join(sorted({self.doc_company.get(d, d) for d in cands}))
        except Exception:
            allowed = None
        mode = "hybrid" if self.dense is not None else "bm25"
        if getattr(self, "reranker", None):
            mode += "+rerank"
        _t0 = time.perf_counter()
        order = self.retriever.retrieve(cleaned, mode, allowed, pool=100, rerank_top=RERANK_TOP)
        _t_ret = time.perf_counter() - _t0
        if not order:
            ans = {"question": question, "cleaned_query": cleaned,
                   "answer": "No relevant information found",
                   "results": [], "citations": [], "chunks_used": 0,
                   "mode": mode, "filter_applied": filter_applied,
                   "generated_by": "none"}
            return ans

        top_ids = order[:10]
        cited_pages = [(self.chunks[i].doc, self.chunks[i].page) for i in top_ids]
        _note0 = self._fiscal_note(question, top_ids)
        _wm = re.search(r"ended in [A-Z][a-z]+ (\d{4})", _note0 or "")
        _want = _wm.group(1) if _wm else None
        _ctx_ids = top_ids[:CTX_CHUNKS]
        context = "\n\n".join([f"[{self.chunks[i].doc} p.{self.chunks[i].page+1}]: {self._with_labeled_rows(self.chunks[i].text, _want, question)}" for i in _ctx_ids])
        if os.environ.get("DEBUG_CTX"):
            print("\n=== CONTEXT SENT TO MODEL ===\n" + context + "\n=== END ===\n")

        # 1. Generative answer via Ollama (None if offline)
        note = _note0
        if note:
            context = note + "\n\n" + context
        if os.environ.get("DEBUG_CTX"):
            print("FISCAL NOTE:", note or "(none)")
        q_llm = question
        mm = re.search(r"fiscal (20\d{2}) is the fiscal year that ended in ([A-Z][a-z]+ \d{4})", note or "")
        if mm:
            q_llm = f"{question} (Note: fiscal {mm.group(1)} is the fiscal year that ended in {mm.group(2)}.)"
        _tg = time.perf_counter()
        answer = self._generate(q_llm, context)
        print(f"[timing] retrieve={_t_ret:.1f}s generate={time.perf_counter() - _tg:.1f}s context_chars={len(context)}", flush=True)
        generated_by = OLLAMA_MODEL if answer else "extractive"

        # 2. Fallback to extractive summary if Ollama is offline
        if not answer:
            sentences = _best_sentences(cleaned, [self.chunks[i].text for i in top_ids[:5]], n=3)
            cit = "; ".join(f"{d} p.{p+1}" for d, p in cited_pages[:3])
            body = " ".join(sentences) if sentences else "Based on the retrieved documents:\n\n" + "\n\n".join(
                self.chunks[i].text.strip()[:300] for i in top_ids[:5] if self.chunks[i].text.strip())
            answer = f"Based on the indexed filings, the most relevant evidence is: {body}  [{cit}]" if sentences else body

        results = [
            {"rank": r + 1, "doc": self.chunks[i].doc,
             "company": self.doc_company.get(self.chunks[i].doc, ""),
             "page": self.chunks[i].page + 1,
             "snippet": re.sub(r"\s+", " ", self.chunks[i].text)[:400]}
            for r, i in enumerate(top_ids[:5])
        ]
        conv = {"id": len(self.conversations) + 1, "title": question[:60], "kind": "answer"}
        self.conversations.insert(0, conv)
        return {
            "question": question,
            "cleaned_query": cleaned,
            "answer": answer,
            "results": results,
            "citations": [{"doc": d, "page": p + 1} for d, p in cited_pages],
            "chunks_used": len(order),
            "mode": mode,
            "filter_applied": filter_applied,
            "generated_by": generated_by,
            "conversation": conv,
        }

    def evaluate(self) -> dict:
        import hashlib
        ordered = sorted(self.qs, key=lambda q: hashlib.md5(q.id.encode()).hexdigest())
        n_dev = round(len(ordered) * 2 / 3)
        dev_qs = ordered[:n_dev]
        test_qs = ordered[n_dev:]

        def eval_split(questions):
            if not questions:
                return 0.0
            correct = 0
            for q in questions:
                gold = gold_pages(q, self.offset)
                order = self.retriever.retrieve(q.question, "bm25" if self.dense is None else "hybrid", pool=100)
                ranked = dedupe_pages([(self.chunks[i].doc, self.chunks[i].page) for i in order])
                correct += hit_at_k(ranked, gold, 5)
            return round(correct / len(questions), 3)

        return {"dev": eval_split(dev_qs), "test": eval_split(test_qs),
                "n_questions": len(self.qs), "documents": len(self.pages_by_doc)}

    def documents_payload(self) -> dict:
        return {
            "documents": [
                {"name": d, "company": self.doc_company.get(d, d),
                 "pages": len(self.pages_by_doc[d]),
                 "chunks": sum(1 for c in self.chunks if c.doc == d)}
                for d in sorted(self.pages_by_doc)
            ],
            "companies": sorted(set(self.doc_company.values())),
            "demo": False,
        }

    def add_pdf(self, pdf_path: Path) -> dict:
        pages = extract_pages(pdf_path)
        if not pages:
            return {"ok": False, "error": "No text could be extracted from this PDF."}
        name = pdf_path.stem
        self.pages_by_doc[name] = pages
        self.doc_company.setdefault(name, name.split("_")[0].title())
        self.chunks.clear()
        for doc in sorted(self.pages_by_doc):
            if self.chunk_size == "page":
                self.chunks.extend(page_chunks(doc, self.pages_by_doc[doc]))
            else:
                size = int(self.chunk_size)
                self.chunks.extend(window_chunks(doc, self.pages_by_doc[doc], size, size // 5))
        from .bm25 import BM25
        self.bm25 = BM25([tokenize(c.text) for c in self.chunks])
        self.dense = None  # old embeddings no longer match chunk order; bm25-only until re-embed
        self.retriever = Retriever(self.chunks, self.bm25, self.embedder, self.dense, getattr(self, "reranker", None))
        return {"ok": True, "name": name, "pages": len(pages), "chunks": len(self.chunks)}


def make_handler(pipeline: RAGPipeline, frontend_dir: Path):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _send_json(self, data, code=200):
            body = json.dumps(data).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path: Path):
            if not path.is_file():
                return False
            data = path.read_bytes()
            ctype = "text/html; charset=utf-8" if path.suffix == ".html" else "application/octet-stream"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return True

        def _parse_multipart(self):
            from email.parser import BytesParser
            from email.policy import HTTP
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length) if length else b""
            ctype = self.headers.get("Content-Type", "")
            msg = BytesParser(policy=HTTP).parsebytes(
                b"Content-Type: " + ctype.encode() + b"\r\nMIME-Version: 1.0\r\n\r\n" + body)
            fields = {}
            if not msg.is_multipart():
                return fields
            for part in msg.iter_parts():
                name = part.get_param("name", header="content-disposition")
                payload = part.get_payload(decode=True) or b""
                fields.setdefault(name, []).append(_Upload(part.get_filename(), payload))
            return fields

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self):
            p = urlparse(self.path).path
            if p in ("/", ""):
                if self._send_file(frontend_dir / "index.html"):
                    return
                self._send_json({"error": "frontend/index.html not found"}, 404)
                return
            if p == "/health":
                return self._send_json({"status": "ok", "demo": False,
                                        "documents": len(pipeline.pages_by_doc),
                                        "pages": sum(len(x) for x in pipeline.pages_by_doc.values()),
                                        "chunks": len(pipeline.chunks)})
            if p == "/api/health":
                return self._send_json({"status": "ok", "demo": False,
                                        "documents": len(pipeline.pages_by_doc),
                                        "pages": sum(len(x) for x in pipeline.pages_by_doc.values()),
                                        "chunks": len(pipeline.chunks)})
            if p == "/eval":
                return self._send_json(pipeline.evaluate())
            if p == "/api/documents":
                return self._send_json(pipeline.documents_payload())
            if p == "/api/conversations":
                return self._send_json({"conversations": pipeline.conversations})
            if self._send_file(frontend_dir / p.lstrip("/")):
                return
            return self._send_json({"error": "not found", "path": p}, 404)

        def do_POST(self):
            p = urlparse(self.path).path
            if p in ("/ask", "/api/ask"):
                length = int(self.headers.get("Content-Length", 0))
                raw = self.rfile.read(length).decode() if length else "{}"
                try:
                    data = json.loads(raw)
                except Exception:
                    data = {}
                result = pipeline.answer_question(data.get("question", ""))
                return self._send_json(result)
            if p == "/api/upload-document":
                fields = self._parse_multipart()
                file_items = fields.get("file")
                if not file_items:
                    return self._send_json({"ok": False, "error": "No file uploaded"})
                file_item = file_items[0] if isinstance(file_items, list) else file_items
                filename = getattr(file_item, "filename", "upload.pdf")
                data = file_item.file.read() if hasattr(file_item, "file") else file_item
                name = Path(filename).stem or f"upload_{int(time.time())}"
                pdf_dir = DATA / "pdfs"
                pdf_dir.mkdir(parents=True, exist_ok=True)
                pdf_path = pdf_dir / f"{name}.pdf"
                pdf_path.write_bytes(data)
                result = pipeline.add_pdf(pdf_path)
                return self._send_json(result)
            return self._send_json({"error": "not found", "path": p}, 404)

    return Handler


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--chunk", default="page")
    ap.add_argument("--embed-model", default="BAAI/bge-small-en-v1.5")
    a = ap.parse_args(argv)

    pipeline = RAGPipeline(Path(a.data), a.chunk, a.embed_model)
    import threading
    threading.Thread(target=lambda: pipeline._generate("Say OK.", "Context: OK"), daemon=True).start()

    frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
    handler = make_handler(pipeline, frontend_dir)

    print(f"\nAPI server running at http://localhost:{a.port}")
    print("Endpoints:")
    print("  POST /ask - {'question': 'your question'}")
    print("  GET /eval - evaluate on loaded questions")
    print("  GET / - web UI")
    print("Server started. Press Ctrl+C to stop.")

    server = ThreadingHTTPServer((a.host, a.port), handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")


if __name__ == "__main__":
    main()
