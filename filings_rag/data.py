"""Load FinanceBench-style questions. Field names are read defensively because the dataset
files are not under my control; run `python -m filings_rag.data` to see what your copy contains."""
import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Question:
    id: str
    company: str
    doc_name: str
    question: str
    answer: str
    evidence: list[dict] = field(default_factory=list)   # {"doc": str, "page": int, "text": str}


def load_questions(path: str | Path) -> list[Question]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        doc = r.get("doc_name", "")
        ev = []
        for e in r.get("evidence") or []:
            page = e.get("evidence_page_num", e.get("page"))
            if page is None:
                continue
            ev.append({"doc": e.get("doc_name") or e.get("evidence_doc_name") or doc, "page": int(page),
                       "text": e.get("evidence_text") or e.get("evidence_text_full_page") or ""})
        out.append(Question(str(r.get("financebench_id", len(out))), r.get("company", ""), doc,
                            r.get("question", ""), str(r.get("answer", "")), ev))
    return out


def gold_pages(q: Question, offset: int = 0) -> set[tuple[str, int]]:
    return {(e["doc"], e["page"] + offset) for e in q.evidence}


if __name__ == "__main__":      # quick look at the real files
    import sys
    p = sys.argv[1] if len(sys.argv) > 1 else "data/financebench_open_source.jsonl"
    first = json.loads(Path(p).read_text(encoding="utf-8").splitlines()[0])
    print("keys:", sorted(first))
    print("evidence entry keys:", sorted((first.get("evidence") or [{}])[0]))
    qs = load_questions(p)
    print(f"{len(qs)} questions, {len({q.doc_name for q in qs})} documents, "
          f"{sum(bool(q.evidence) for q in qs)} with evidence pages")
