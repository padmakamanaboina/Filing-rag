import json

r = json.load(open("results/week1_bm25.json", encoding="utf-8"))
cfg = [c for c in r["results"] if "chunk=page" in c["config"] and "oracle" in c["config"]][0]
print(f"{len(cfg['failures'])} failures shown for: {cfg['config']}\n")
for f in cfg["failures"][:5]:
    doc, page = f["gold"][0]
    pages = json.load(open(f"data/pages/{doc}.json", encoding="utf-8"))
    print("QUESTION:", f["question"])
    print("GOLD PAGE:", doc, page, "->", (" ".join(pages[page].split())[:350] if 0 <= page < len(pages) else "(page number outside the document)"))
    if f["top3"]:
        d, p = f["top3"][0]
        top = json.load(open(f"data/pages/{d}.json", encoding="utf-8"))
        print("TOP-1 PAGE:", d, p, "->", " ".join(top[p].split())[:200])
    print("-" * 60)
