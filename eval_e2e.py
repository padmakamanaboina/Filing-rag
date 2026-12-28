import os, re, json, time, csv, random
from pathlib import Path
from filings_rag.api import RAGPipeline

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


def close(a, b, tol=0.015):
    if a == b:
        return True
    d = max(abs(a), abs(b))
    return d > 0 and abs(a - b) / d <= tol


def match(g, m):
    return any(close(g, m * k) for k in (1, 1e3, 1e-3, 1e6, 1e-6, 1e9, 1e-9))


p = RAGPipeline(data)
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
rows = []
passed = 0
for i, (q, g, gn) in enumerate(picked, 1):
    t0 = time.time()
    res = (getattr(p, "_answer_uncached", None) or p.answer_question)(q.question)
    dt = time.time() - t0
    ans = res.get("answer", "")
    clean = re.sub(r"\[[^\]]*\]", " ", ans)
    mnums = nums(clean)
    ok = any(match(gn[0], m) for m in mnums)
    passed += ok
    rows.append([i, "PASS" if ok else "FAIL", round(dt), q.question, g, ans.replace("\n", " ")[:300], res.get("generated_by", "")])
    print(f"[{i}/{len(picked)}] {'PASS' if ok else 'FAIL'} {round(dt)}s | {q.question[:90]}", flush=True)
    if not ok:
        print("    gold  :", g[:140].replace("\n", " "), flush=True)
        print("    answer:", ans[:140].replace("\n", " "), flush=True)

out = data / "e2e_results.csv"
with open(out, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["n", "result", "seconds", "question", "gold", "answer", "generated_by"])
    w.writerows(rows)
print(f"\nSUMMARY: {passed}/{len(picked)} numeric answers match gold (approx check). Details: {out}")
