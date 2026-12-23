"""Download the FinanceBench open sample and the PDFs of the first N documents.

  python -m filings_rag.download --max-docs 10

License: the dataset is noncommercial (check its dataset page). Downloaded files stay in data/ and
are git-ignored: never commit the PDFs.
"""
import argparse
import urllib.error
import urllib.request
from pathlib import Path

from .data import Question, load_questions

BASE = "https://raw.githubusercontent.com/patronus-ai/financebench/main"
JSONL = ["data/financebench_open_source.jsonl", "data/financebench_document_information.jsonl"]


def pick_docs(questions: list[Question], n: int) -> list[str]:
    """First n distinct documents in file order."""
    seen: list[str] = []
    for q in questions:
        if q.doc_name and q.doc_name not in seen:
            seen.append(q.doc_name)
    return seen[:n]


def fetch(url: str, dest: Path) -> bool:
    if dest.exists():
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "filings-rag"})
        with urllib.request.urlopen(req, timeout=60) as r:
            dest.write_bytes(r.read())
        return True
    except (urllib.error.URLError, TimeoutError) as exc:
        print(f"  FAILED {url}\n  {exc}")
        return False


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--max-docs", type=int, default=10)
    a = ap.parse_args(argv)
    out = Path(a.out)
    for rel in JSONL:
        print("downloading", rel)
        if not fetch(f"{BASE}/{rel}", out / Path(rel).name):
            raise SystemExit("Could not download the dataset files. Send me the error above.")
    qs = load_questions(out / "financebench_open_source.jsonl")
    docs = pick_docs(qs, a.max_docs)
    print(f"{len(qs)} questions in the sample; downloading {len(docs)} PDFs")
    ok = sum(fetch(f"{BASE}/pdfs/{d}.pdf", out / "pdfs" / f"{d}.pdf") for d in docs)
    print(f"done: {ok}/{len(docs)} PDFs in {out / 'pdfs'}")


if __name__ == "__main__":
    main()
