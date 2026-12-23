"""Week 1 baseline: BM25 retrieval scored against FinanceBench evidence pages.

  python -m filings_rag.evaluate                    # page-level chunks
  python -m filings_rag.evaluate --chunk page 300   # also 300-word windows

Two settings per chunking:
  global      search every page of every downloaded document (the realistic setting)
  oracle-doc  search only inside the question's own filing. This uses the gold document, so it is an
              upper bound; later it is replaced by a company filter predicted from the question.
"""
import argparse
import json
from pathlib import Path

from .bm25 import BM25
from .chunking import Chunk, page_chunks, window_chunks
from .data import Question, gold_pages, load_questions
from .metrics import dedupe_pages, hit_at_k, reciprocal_rank
from .pdf_pages import load_pages
from .tokenize import tokenize


def detect_page_offset(questions: list[Question], pages_by_doc: dict[str, list[str]],
                       offsets=(0, -1, 1), threshold: float = 0.6) -> tuple[int, dict[int, float]]:
    """Datasets disagree on whether pages start at 0 or 1. Try offsets and pick the one where the
    evidence text really appears on the page (share of evidence words found on that page)."""
    rates = {}
    for off in offsets:
        hits = total = 0
        for q in questions:
            for e in q.evidence:
                pages = pages_by_doc.get(e["doc"])
                words = set(tokenize(e["text"]))
                if not pages or not words:
                    continue
                idx = e["page"] + off
                total += 1
                if 0 <= idx < len(pages):
                    hits += len(words & set(tokenize(pages[idx]))) / len(words) >= threshold
        rates[off] = hits / total if total else 0.0
    best = max(offsets, key=lambda o: (rates[o], o == 0))
    return best, rates


def build_chunks(pages_by_doc: dict[str, list[str]], chunk: str) -> list[Chunk]:
    out = []
    for doc, pages in pages_by_doc.items():
        out += page_chunks(doc, pages) if chunk == "page" else window_chunks(doc, pages, int(chunk), overlap=int(chunk) // 5)
    return out


def run_config(name: str, questions: list[Question], chunks: list[Chunk], index: BM25,
               offset: int, oracle: bool) -> dict:
    by_doc: dict[str, set[int]] = {}
    for i, c in enumerate(chunks):
        by_doc.setdefault(c.doc, set()).add(i)
    rows, failures = [], []
    for q in questions:
        gold = gold_pages(q, offset)
        hits = index.search(tokenize(q.question), k=100, allowed=by_doc.get(q.doc_name, set()) if oracle else None)
        ranked = dedupe_pages([(chunks[i].doc, chunks[i].page) for i, _ in hits])
        row = {"hit@1": hit_at_k(ranked, gold, 1), "hit@5": hit_at_k(ranked, gold, 5),
               "hit@10": hit_at_k(ranked, gold, 10), "mrr@10": reciprocal_rank(ranked, gold, 10)}
        rows.append(row)
        if not row["hit@5"]:
            failures.append({"id": q.id, "question": q.question, "gold": sorted(gold), "top3": ranked[:3]})
    n = len(rows)
    summary = {k: round(sum(r[k] for r in rows) / n, 3) if n else 0.0 for k in rows[0]} if rows else {}
    return {"config": name, "n": n, **summary, "failures": failures[:15]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--chunk", nargs="+", default=["page"], help="'page' or window sizes in words, e.g. 300")
    ap.add_argument("--offset", default="auto", help="page offset: auto, 0, -1 or 1")
    a = ap.parse_args(argv)
    data = Path(a.data)
    qs = [q for q in load_questions(data / "financebench_open_source.jsonl") if q.evidence]
    pages_by_doc = {}
    for d in sorted({q.doc_name for q in qs}):
        pages = load_pages(d, data / "pdfs", data / "pages")
        if pages:
            pages_by_doc[d] = pages
    qs = [q for q in qs if q.doc_name in pages_by_doc]
    if not qs:
        raise SystemExit("No questions with downloaded PDFs. Run: python -m filings_rag.download --max-docs 10")
    print(f"{len(qs)} questions over {len(pages_by_doc)} documents "
          f"({sum(len(p) for p in pages_by_doc.values())} pages)")

    if a.offset == "auto":
        offset, rates = detect_page_offset(qs, pages_by_doc)
        print("page offset check (share of evidence found on the page):", {k: round(v, 2) for k, v in rates.items()})
        if rates[offset] < 0.5:
            print("WARNING: evidence text rarely matches any page; page numbers or PDF text extraction may be off.")
    else:
        offset = int(a.offset)
    print("using page offset", offset)

    results = []
    for chunk in a.chunk:
        chunks = build_chunks(pages_by_doc, chunk)
        index = BM25([tokenize(c.text) for c in chunks])
        for oracle in (False, True):
            name = f"bm25 | chunk={chunk} | {'oracle-doc' if oracle else 'global'}"
            results.append(run_config(name, qs, chunks, index, offset, oracle))
    print(f"\n{'config':<42}{'n':>5}{'hit@1':>8}{'hit@5':>8}{'hit@10':>8}{'mrr@10':>8}")
    for r in results:
        print(f"{r['config']:<42}{r['n']:>5}{r['hit@1']:>8}{r['hit@5']:>8}{r['hit@10']:>8}{r['mrr@10']:>8}")
    Path("results").mkdir(exist_ok=True)
    Path("results/week1_bm25.json").write_text(json.dumps({"offset": offset, "results": results}, indent=2), encoding="utf-8")
    print("\nsaved results/week1_bm25.json (failures are inside, for failure analysis)")


if __name__ == "__main__":
    main()
