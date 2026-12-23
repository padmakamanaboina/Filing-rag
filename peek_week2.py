import json
import sys

r = json.load(open("results/week2_dev.json", encoding="utf-8"))
want = sys.argv[1] if len(sys.argv) > 1 else "8 "
exp = next(e for e in r["results"] if e["experiment"].startswith(want))
print(f"{len(exp['failures'])} failures shown for: {exp['experiment']} (hit@5 = {exp['hit@5']})\n")
for f in exp["failures"][:6]:
    doc, page = f["gold"][0]
    pages = json.load(open(f"data/pages/{doc}.json", encoding="utf-8"))
    print("QUESTION:", f["question"][:300])
    print("GOLD PAGE:", doc, page, "->", (" ".join(pages[page].split())[:300] if 0 <= page < len(pages) else "(page number outside the document)"))
    if f["top3"]:
        d, p = f["top3"][0]
        top = json.load(open(f"data/pages/{d}.json", encoding="utf-8"))
        print("TOP-1 PAGE:", d, p, "->", " ".join(top[p].split())[:200])
    print("-" * 60)
