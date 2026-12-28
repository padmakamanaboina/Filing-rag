import os, re, json, random
from pathlib import Path
import filings_rag.api as A
from filings_rag.api import RAGPipeline
from filings_rag.data import gold_pages

N = int(os.environ.get("E2E_N", "20"))
SKIP = int(os.environ.get("E2E_SKIP", "0"))
data = Path("data")

gold = {}
with open(data / "financebench_open_source.jsonl", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            r = json.loads(line)
            gold[r["question"].strip()] = str(r.get("answer", ""))

NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def nums(text):
    out = []
    for t in NUM.findall(text or ""):
        try:
            out.append(float(t.replace(",", "")))
        except ValueError:
            pass
    return out


p = RAGPipeline(data)
p._generate = lambda *a, **k: None
cands = [q for q in p.qs if gold.get(q.question.strip())]
random.Random(7).shuffle(cands)
picked = []
for q in cands:
    g = gold[q.question.strip()]
    gn = [x for x in nums(g) if not (1990 <= x <= 2035 and float(x).is_integer())]
    if gn:
        picked.append((q, g, gn))
    if len(picked) >= N + SKIP:
        break
picked = picked[SKIP:]

byk = {(c.doc, c.page): c for c in p.chunks}
fed_n = A.CTX_CHUNKS
counts = {"A": 0, "B": 0, "C": 0, "D": 0}
for i, (q, g, gn) in enumerate(picked, 1):
    res = p._answer_uncached(q.question)
    cited = [(c["doc"], c["page"] - 1) for c in res.get("citations", [])]
    gp = gold_pages(q, p.offset)
    rank = next((k + 1 for k, c in enumerate(cited) if c in gp), None)
    ctx = ""
    for c in cited[:fed_n]:
        ch = byk.get(c)
        if ch is not None:
            ctx += " " + p._with_labeled_rows(ch.text, None, q.question)
    ctxn = ctx.replace(",", "")
    g0 = gn[0]
    forms = {str(int(g0))} if float(g0).is_integer() else {f"{g0:g}", f"{g0:.2f}", f"{g0:.1f}"}
    has = any(f in ctxn for f in forms)
    if rank is None:
        tag, why = "A", "gold page not in top 10 (retrieval miss)"
    elif rank > fed_n:
        tag, why = "B", f"gold page at rank {rank}, not fed to the LLM (only top {fed_n})"
    elif not has:
        tag, why = "C", "gold page fed but gold number not in context (context building miss or needs calculation)"
    else:
        tag, why = "D", "gold number is in the context (generation failure if it still fails)"
    counts[tag] += 1
    print(f"RESULT [{i}] {tag} | {q.question[:70]} | {why}", flush=True)
print(f"RESULT SUMMARY of {len(picked)}: A retrieval miss={counts['A']}, B ranked too low={counts['B']}, C context miss or calculation={counts['C']}, D answerable from context={counts['D']}")
