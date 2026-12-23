import os, re
from pathlib import Path
from filings_rag.api import RAGPipeline
from filings_rag.data import gold_pages
from filings_rag.metrics import dedupe_pages, hit_at_k

p = RAGPipeline(Path("data"), os.environ.get("CHUNK", "page"))
p._generate = lambda *a, **k: None  # retrieval only, skip the LLM
n = d10 = h5 = h10 = 0
misses = []
for q in p.qs:
    res = p.answer_question(q.question)
    cited = [(c["doc"], c["page"] - 1) for c in res.get("citations", [])]
    gold = gold_pages(q, p.offset)
    ranked = dedupe_pages(cited)
    gdocs = {d for d, _ in gold}
    n += 1
    dh = any(d in gdocs for d, _ in cited)
    d10 += dh
    h5 += hit_at_k(ranked, gold, 5)
    h10 += hit_at_k(ranked, gold, 10)
    if not dh and len(misses) < 8:
        misses.append((q.question[:80], sorted(gdocs)[:2], sorted({d for d, _ in cited})[:3]))
print(f"RETRIEVAL ({n} questions, full pipeline): right document in top10 = {d10/n:.0%}, page hit@5 = {h5/n:.0%}, page hit@10 = {h10/n:.0%}")
for m in misses:
    print("  MISS:", m)
