"""Week 2: compare retrieval strategies on FinanceBench evidence pages.

  python -m filings_rag.experiments                 # dev split (use this while building)
  python -m filings_rag.experiments --split test    # final numbers: run once, after all choices are made
  python -m filings_rag.experiments --skip-dense    # BM25-only experiments, no model downloads

The 150 questions are split 2/3 dev and 1/3 test by a hash of the question id. Query cleaning, fusion and
filter choices are made on dev; test is only for the final report.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

from .bm25 import BM25
from .clean import clean_query
from .data import gold_pages, load_questions
from .dense import DenseIndex, SentenceEmbedder, load_or_build
from .docfilter import DocFilter
from .evaluate import build_chunks, detect_page_offset
from .metrics import dedupe_pages, hit_at_k, reciprocal_rank
from .pdf_pages import load_pages
from .rerank import CrossEncoderReranker
from .retriever import Retriever
from .tokenize import tokenize

# name, retrieval mode, clean the question?, document filter (None / predicted / oracle)
EXPERIMENTS = [
    ("1 bm25 raw question",                "bm25",          False, None),
    ("2 bm25 cleaned question",            "bm25",          True,  None),
    ("3 dense",                            "dense",         True,  None),
    ("4 hybrid RRF (equal weights)",       "hybrid",        True,  None),
    ("5 hybrid RRF (bm25 weight 0.3)",     "hybrid@0.3",    True,  None),
    ("6 dense + predicted filter",         "dense",         True,  "predicted"),
    ("7 hybrid + predicted filter",        "hybrid",        True,  "predicted"),
    ("8 hybrid@0.3 + predicted filter",    "hybrid@0.3",    True,  "predicted"),
    ("9 dense + filter + reranker",        "dense+rerank",  True,  "predicted"),
    ("10 hybrid + filter + reranker",      "hybrid+rerank", True,  "predicted"),
    ("11 upper bound: dense + oracle doc", "dense",         True,  "oracle"),
    ("12 upper bound: hybrid + oracle doc", "hybrid",       True,  "oracle"),
]


def split_questions(qs, which: str):
    ordered = sorted(qs, key=lambda q: hashlib.md5(q.id.encode()).hexdigest())
    n_dev = round(len(ordered) * 2 / 3)
    return {"dev": ordered[:n_dev], "test": ordered[n_dev:], "all": ordered}[which]


def run_experiment(name, mode, clean, filt, questions, retriever, offset, docfilter):
    by_doc: dict[str, set[int]] = {}
    for i, c in enumerate(retriever.chunks):
        by_doc.setdefault(c.doc, set()).add(i)
    rows, failures, applied, covered, cand_sizes = [], [], 0, 0, []
    started = time.time()
    for q in questions:
        allowed = None
        if filt == "oracle":
            allowed = by_doc.get(q.doc_name, set())
        elif filt == "predicted":
            cands = docfilter.candidates(q.question)
            if cands is not None:
                applied += 1
                covered += q.doc_name in cands
                cand_sizes.append(len(cands))
                allowed = set().union(*(by_doc.get(d, set()) for d in cands))
        text = clean_query(q.question) if clean else q.question
        order = retriever.retrieve(text, mode, allowed)
        ranked = dedupe_pages([(retriever.chunks[i].doc, retriever.chunks[i].page) for i in order])
        gold = gold_pages(q, offset)
        row = {"hit@1": hit_at_k(ranked, gold, 1), "hit@5": hit_at_k(ranked, gold, 5),
               "hit@10": hit_at_k(ranked, gold, 10), "mrr@10": reciprocal_rank(ranked, gold, 10)}
        rows.append(row)
        if not row["hit@5"]:
            failures.append({"id": q.id, "question": q.question, "gold": sorted(gold), "top3": ranked[:3]})
    n = len(rows)
    out = {"experiment": name, "n": n,
           **{k: round(sum(r[k] for r in rows) / n, 3) for k in ("hit@1", "hit@5", "hit@10", "mrr@10")},
           "ms_per_query": round(1000 * (time.time() - started) / max(n, 1)), "failures": failures[:15]}
    if filt == "predicted":
        out["filter"] = {"applied": round(applied / max(n, 1), 3),
                         "gold_doc_kept": round(covered / applied, 3) if applied else None,
                         "avg_candidate_docs": round(sum(cand_sizes) / len(cand_sizes), 1) if cand_sizes else None}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--chunk", default="200", help="window size in words (overlap = 20%)")
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--skip-dense", action="store_true")
    ap.add_argument("--skip-rerank", action="store_true")
    ap.add_argument("--docs-limit", type=int, default=0, help="use only the first N filings (faster iteration)")
    ap.add_argument("--embed-model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--rerank-model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    a = ap.parse_args(argv)
    data = Path(a.data)

    qs = [q for q in load_questions(data / "financebench_open_source.jsonl") if q.evidence]
    docs = sorted({q.doc_name for q in qs})
    if a.docs_limit:
        docs = docs[:a.docs_limit]
    pages_by_doc = {d: p for d in docs if (p := load_pages(d, data / "pdfs", data / "pages"))}
    qs = [q for q in qs if q.doc_name in pages_by_doc]
    offset, _ = detect_page_offset(qs, pages_by_doc)
    print(f"{len(qs)} questions, {len(pages_by_doc)} filings, page offset {offset}")

    chunks = build_chunks(pages_by_doc, a.chunk)
    print(f"{len(chunks)} chunks of ~{a.chunk} words")
    bm25 = BM25([tokenize(c.text) for c in chunks])
    embedder = dense = reranker = None
    if not a.skip_dense:
        embedder = SentenceEmbedder(a.embed_model)
        print("embedding chunks (one-time, cached afterwards)...")
        dense = DenseIndex(load_or_build(embedder, [c.text for c in chunks], data / "cache", f"chunk{a.chunk}"))
        if not a.skip_rerank:
            reranker = CrossEncoderReranker(a.rerank_model)
    retriever = Retriever(chunks, bm25, embedder, dense, reranker)
    docfilter = DocFilter({q.doc_name: q.company for q in qs})

    questions = split_questions(qs, a.split)
    print(f"evaluating on the {a.split} split: {len(questions)} questions\n")
    if a.split == "test":
        print("NOTE: the test split is for final numbers. Do not tune anything on it.\n")
    results = []
    for name, mode, clean, filt in EXPERIMENTS:
        if (not mode.startswith("bm25") and dense is None) or (mode.endswith("+rerank") and reranker is None):
            continue
        results.append(run_experiment(name, mode, clean, filt, questions, retriever, offset, docfilter))
        r = results[-1]
        print(f"{r['experiment']:<40}{r['n']:>5}{r['hit@1']:>8}{r['hit@5']:>8}{r['hit@10']:>8}{r['mrr@10']:>8}{r['ms_per_query']:>8} ms"
              + (f"  filter: {r['filter']}" if "filter" in r else ""), flush=True)
    Path("results").mkdir(exist_ok=True)
    out = Path(f"results/week2_{a.split}.json")
    out.write_text(json.dumps({"chunk": a.chunk, "offset": offset, "split": a.split, "results": results}, indent=2), encoding="utf-8")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
