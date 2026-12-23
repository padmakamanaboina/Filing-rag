import os, time
from pathlib import Path
from filings_rag.api import RAGPipeline

CHECKS = [
    ("What was Ulta Beauty net sales in fiscal 2022?", ["10,208,580", "10,208.6", "10.2 billion"]),
    ("What was Ulta Beauty net income in fiscal 2022?", ["1,242,408", "1,242.4"]),
    ("What was Ulta Beauty diluted earnings per share in fiscal 2022?", ["24.01"]),
    ("What is the year end FY2019 total amount of inventories for Best Buy? Answer in USD millions.", ["5,409", "5409"]),
    ("What was Tesla revenue in 2022?", ["cannot find"]),
]

p = RAGPipeline(Path("data"), os.environ.get("CHUNK", "page"))
run = getattr(p, "_answer_uncached", p.answer_question)
ok = 0
total = 0.0
for q, wants in CHECKS:
    t0 = time.time()
    ans = run(q).get("answer", "")
    dt = time.time() - t0
    total += dt
    good = any(w.lower() in ans.lower() for w in wants)
    ok += good
    print(f"{'PASS' if good else 'FAIL'} {dt:.0f}s | {q[:70]}\n      -> {ans[:110]}", flush=True)
print(f"\nBENCH: {ok}/{len(CHECKS)} pass, total {total:.0f}s, avg {total/len(CHECKS):.0f}s per question")
