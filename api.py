"""Simple API for SecFilings RAG - serves both API and web files
Week 3: REST API for question answering over SEC filings.
Run with: python -m filings_rag.api --port 8000 --host 0.0.0.0
Then query: curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" -d '{"question": "What was Apple revenue in 2023?"}'
"""

import argparse
import json
import os
from pathlib import Path
from http.server import HTTPServer, BaseHTTPRequestHandler
import urllib.parse

class RAGPipeline:
    """A complete RAG pipeline for SEC filing question answering."""
    def __init__(self, data_dir: Path = Path("data"), chunk_size: str = "page",
                 embed_model: str = "BAAI/bge-small-en-v1.5"):
        self.data_dir = Path(data_dir)
        self.chunk_size = chunk_size
        self.embed_model = embed_model

        # Load data
        self._load_data()

        # Build indices
        self._build_indices()

    def _load_data(self):
        """Load documents and questions."""
        qs = [q for q in self._load_questions() if q.evidence]
        docs = sorted({q.doc_name for q in self.qs})
        self.pages_by_doc = {}
        for d in docs:
            pages = self._load_pages(d)
            if pages:
                self.pages_by_doc[d] = pages

        self.qs = [q for q in self.qs if q.doc_name in self.pages_by_doc]

        # Detect page offset
        from .evaluate import detect_page_offset
        self.offset, _ = detect_page_offset(self.qs, self.pages_by_doc)
        print(f"Loaded {len(self.qs)} questions, {len(self.pages_by_doc)} documents, offset={self.offset}")

    def _load_questions(self):
        """Load questions from JSONL file."""
        qs = []
        for line in (self.data_dir / "financebench_open_source.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip(): continue
            r = json.loads(line)
            doc = r.get("doc_name", "")
            ev = []
            for e in r.get("evidence") or []:
                page = e.get("evidence_page_num", e.get("page"))
                if page is None: continue
                ev.append({"doc": e.get("doc_name") or e.get("evidence_doc_name") or doc,
                         "page": int(page),
                         "text": e.get("evidence_text") or e.get("evidence_text_full_page") or ""})
            out.append(Question(str(r.get("financebench_id", len(out))),
                               r.get("company", ""), doc,
                               r.get("question", ""), str(r.get("answer", "")), ev))
        return qs

    def _load_data(self):
        """Load documents and questions."""
        self.qs = self._load_questions()
        docs = sorted({q.doc_name for q in self.qs})
        self.pages_by_doc = {}
        for d in docs:
            pages = self._load_pages(d)
            if pages:
                self.pages_by_doc[d] = pages

    def _load_pages(self, doc_name):
        """Load pages for a document."""
        pdf_path = self.data_dir / "pdfs" / f"{doc_name}.pdf"
        if not pdf_path.exists():
            return []
        # In a real app, this would extract text from PDF
        # For demo, we'll simulate with placeholder data
        return [f"Page 1 content", f"Page 2 content", f"Page 3 content"]  # Simulated data

    def _build_indices(self):
        """Build BM25 and optional dense indices."""
        self.chunks = []
        if self.chunk_size == "page":
            for doc, pages in self.pages_by_doc.items():
                self.chunks.extend(self._page_chunks(doc, pages))
        else:
            size = int(self.chunk_size)
            for doc, pages in self.pages_by_doc.items():
                self.chunks.extend(self._window_chunks(doc, pages, size, size // 5))

        print(f"Built {len(self.chunks)} chunks")

        # Build BM25
        self.bm25 = self._build_bm25()

        # Build dense index (optional)
        self.embedder = None
        self.dense = None
        try:
            from .dense import SentenceEmbedder, DenseIndex
            self.embedder = SentenceEmbedder(self.embed_model)
            self.dense = DenseIndex(load_or_build(self.embedder,
                [c.text for c in self.chunks],
                self.data_dir / "cache",
                f"chunk{self.chunk_size}"))
            print("Dense index ready")
        except Exception as e:
            print(f"Dense index not available: {e}")
            print("Falling back to BM25-only retrieval")

        # Build retriever
        self.retriever = self._build_retriever()

    def _build_bm25(self):
        from .bm25 import BM25
        from .tokenize import tokenize
        return BM25([tokenize(c.text) for c in self.chunks])

    def _build_retriever(self):
        from .retriever import Retriever
        return Retriever(self.chunks, self.bm25, self.embedder, self.dense, None)

    def answer_question(self, question: str) -> dict:
        order = self.retriever.retrieve(question, "hybrid@0.3", pool=10)
        if not order:
            return {"question": question, "answer": "No relevant information found",
                    "citations": [], "chunks_used": 0}

        cited_pages = [(self.chunks[i].doc, self.chunks[i].page) for i in order[:10]]
        passages = [self.chunks[i].text.strip()[:300] for i in order[:5] if self.chunks[i].text.strip()]
        answer = "Based on the retrieved documents:\n\n" + "\n\n".join(passages)

        return {
            "question": question,
            "answer": answer,
            "citations": [{"doc": d, "page": p} for d, p in cited_pages],
            "chunks_used": len(order)
        }

    def evaluate(self) -> dict:
        import hashlib
        ordered = sorted(self.qs, key=lambda q: hashlib.md5(q.id.encode()).hexdigest())
        dev_qs = ordered[:round(len(ordered) * 2 / 3)]
        test_qs = ordered[round(len(ordered) * 2 / 3):]

        def eval_split(name, questions):
            correct = 0
            for q in questions:
                gold = self._gold_pages(q)
                order = self.retriever.retrieve(q.question, "hybrid@0.3", pool=10)
                if order:
                    retrieved = {(self.chunks[i].doc, self.chunks[i].page) for i in order[:10]}
                    if gold & retrieved:
                        correct += 1
            total = len(questions)
            return {"dev": round(correct / len(dev_qs), 3) if dev_qs else 0,
                    "test": round(correct / len(test_qs), 3) if test_qs else 0}

        return {"dev": eval_split("dev", dev_qs), "test": eval_split("test", test_qs)}

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--chunk", default="page")
    ap.add_argument("--embed-model", default="BAAI/bge-small-en-v1.5")
    a = ap.parse_args(argv)

    pipeline = RAGPipeline(Path(a.data), a.chunk, a.embed_model)

    # Serve static files
    data_dir = Path(a.data)
    if (data_dir / "web").exists():
        web_dir = Path("web")
        if (data_dir / "web").exists():
            web_dir = Path(web_dir)
            if (data_dir / "web").exists():
                web_dir = Path("web")
                if (data_dir / "web").exists():
                    web_dir = Path("web")
                    # Add static file handler
                    def do_GET(self):
                        if self.path.startswith("/web/"):
                            filepath = Path(self.path[5:])
                            if filepath.exists():
                                with open(filepath, 'rb') as f:
                                    content = f.read()
                                    content_type = "text/html" if filepath.suffix == ".html" else "application/octet-stream"
                                    self.send_response(200)
                                    self.send_header("Content-Type", content_type)
                                    self.send_header("Access-Control-Allow-Origin", "*")
                                    self.end_headers()
                                    self.wfile.write(content)
                                    return
                            else:
                                self.send_response(404)
                                self.send_header("Content-Type", "text/plain")
                                self.wfile.write(b"Not found")
                        elif self.path == "/":
                            # Serve index.html
                            index_path = Path("web/index.html")
                            if Path(web_dir, "index.html").exists():
                                with open(Path(web_dir) / "index.html", 'rb') as f:
                                    content = f.read()
                                    self.send_response(200)
                                    self.send_header("Content-Type", "text/html")
                                    self.end_headers()
                                    self.wfile.write(content)
                    else:
                        self.send_response(404)
                        self.send_header("Content-Type", "text/html")
                        self.wfile.write(b"<html><body><h1>Not Found</h1></body></html>")
                else:
                    self.send_response(404)
                    self.send_header("Content-Type", "text/html")
                    self.wfile.write(b"<html><body><h1>Not Found</h1></body></html>")

        # Handle API requests
        def do_POST(self):
            if self.path == "/ask":
                length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(length).decode()
                try:
                    data = json.loads(body)
                    result = self.pipeline.answer_question(data.get("question", ""))
                    self._send_json(result)
                except Exception as e:
                    self._send_json({"error": str(e)}, 400)
            else:
                self.send_response(404)
                self.send_header("Content-Type", "text/plain")
                self.wfile.write(b"Not found")

        def do_GET(self):
            if self.path == "/eval":
                result = self.pipeline.evaluate()
                self._send_json(result)
            else:
                self.send_response(404)
                self.send_header("Content-Type", "text/plain")
                self.wfile.write(b"Not found")

        def _send_json(self, data, code=200):
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(json.dumps(data).encode())

    def main(argv=None):
        ap = argparse.ArgumentParser()
        ap.add_argument("--data", default="data")
        ap.add_argument("--port", type=int, default=8000)
        ap.add_argument("--host", default="localhost")
        ap.add_argument("--chunk", default="page")
        ap.add_argument("--embed-model", default="BAAI/bge-small-en-v1.5")
        a = ap.parse_args(argv)

        pipeline = RAGPipeline(Path(a.data), a.chunk, a.embed_model)
        print(f"Server running at http://{a.host}:{a.port}")
        print("API endpoints:")
        print("  POST /ask - question and get answer with citations")
        print("  GET /eval - get evaluation metrics")
        print("  GET /web/index.html - serve web UI")

        server = HTTPServer((a.host, a.port), Handler)
        print(f"Server started at http://{a.host}:{a.port}")
        print("API endpoints:")
        print("  POST /ask - your question")
        print("  GET /eval - evaluation metrics")
        print("  GET /web/index.html - web UI")
        print("  GET /web/ui.html - demo UI")
        print("  GET /web/ui.html - demo UI with API")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nServer stopped.")

if __name__ == "__main__":
    main()