"""Predict which filings a question is about from the company and year it mentions.

The company list comes from the corpus itself (doc name -> company), the way a deployed system knows which
companies it has indexed. The gold document of a question is never used. If no company is recognised the
filter returns None and search covers the whole corpus."""
import re

_SUFFIX = re.compile(r"\b(inc|corp|corporation|company|co|ltd|plc|holdings|group|llc|the)\b")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()


def _squash(s: str) -> str:
    return _norm(s).replace(" ", "")


class DocFilter:
    def __init__(self, doc_company: dict[str, str]):
        self.doc_company = doc_company
        self.aliases: dict[str, set[str]] = {}
        for doc, company in doc_company.items():
            base = _norm(_SUFFIX.sub(" ", _norm(company))) or _norm(company)
            names = {_norm(company), base, _squash(doc.split("_")[0])}
            self.aliases.setdefault(company, set()).update(n for n in names if n)

    def _mentions(self, qn: str, qs: str, alias: str) -> bool:
        if len(alias) < 5:                       # short names ('3m', 'ge'): whole-word match only
            return f" {alias} " in f" {qn} "
        return f" {alias} " in f" {qn} " or alias in qs

    def candidates(self, question: str) -> set[str] | None:
        qn, qs = _norm(question), _squash(question)
        companies = {c for c, names in self.aliases.items() if any(self._mentions(qn, qs, a) for a in names)}
        if not companies:
            return None
        docs = {d for d, c in self.doc_company.items() if c in companies}
        years = {y for pair in re.findall(r"(?:fy|fiscal\s+year|year)\s*'?(20\d\d)|\b(20\d\d)\b", question, re.I)
                 for y in pair if y}
        by_year = {d for d in docs if any(y in d for y in years)} if years else set()
        return by_year or docs
