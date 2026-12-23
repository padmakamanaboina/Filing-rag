"""Remove instruction boilerplate from questions. 'Assume you are a public equities analyst...' adds words
('public', 'equities') that match unrelated pages. The statement hint ('balance sheet') is kept: it is useful."""
import re

_KEEP_HINT = re.compile(r"answer\s+(?:the\s+following\s+question\s+)?(?:by\s+)?(?:primarily\s+)?"
                        r"(?:using|based\s+on)\s+(?:the\s+)?information\s+(?:that\s+is\s+)?"
                        r"(?:shown|found|contained|presented|provided)\s+in\s+(?:the\s+)?([^:]*):", re.I)
_DROP = [
    r"(?:assume|imagine|suppose)\s+(?:that\s+)?you\s+are\s+(?:an?\s+)?[^.?]*[.?]",
    r"answer\s+(?:the\s+following\s+question\s+)?(?:by|using|based\s+on)\b[^:]*:",
    r"answer\s+in\s+(?:usd\s+)?(?:\$\s*)?(?:millions?|billions?|thousands?)\b[^.?]*[.?]?",
    r"round\s+(?:your\s+answer\s+)?to\s+[^.?]*[.?]",
]


def clean_query(q: str) -> str:
    s = _KEEP_HINT.sub(lambda m: f" {m.group(1)} ", q)
    for p in _DROP:
        s = re.sub(p, " ", s, flags=re.I)
    s = re.sub(r"\s+", " ", s).strip()
    return s or q
