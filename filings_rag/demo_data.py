"""Demo data and sentence extraction helper."""

DEMO_PAGES = {
    "ACME_2020_10K": [
        "Acme Corporation fiscal 2020 results. Total revenue grew to 1,577 million dollars in fiscal 2020, "
        "driven by subscription growth. Net income was 214 million. Gross margin improved to 38 percent.",
        "Acme capital expenditure was 320 million dollars in 2020, primarily for data centres and platform "
        "investment. Research and development expense reached 410 million, up 12 percent year over year.",
        "Risk factors: Acme faces supply chain disruption, foreign exchange headwinds, and increasing "
        "competition in cloud services. Customer concentration remains a material risk.",
        "Acme carried long term debt of 900 million at year end 2020. The company paid a dividend per "
        "share of 0.85 dollars and repurchased shares worth 150 million during the year.",
    ],
    "BOLT_2020_10K": [
        "Bolt Industries fiscal 2020. Revenue was 980 million dollars, down 4 percent as industrial demand "
        "softened. Operating income fell to 96 million.",
        "Bolt capital expenditure was 45 million dollars for fiscal 2020. Management guided 2021 capital "
        "expenditure of roughly 60 million focused on automation.",
        "Legal proceedings: Bolt is a defendant in product liability litigation described in Note 14. "
        "Management believes the outcome will not materially affect results.",
    ],
    "CORE_2021_10K": [
        "Core Systems fiscal 2021. Core dividend per share was 2.10 dollars, a 10 percent increase on "
        "the prior year. Revenue reached 3,240 million dollars.",
        "Core headcount reached 12,000 employees at year end 2021. A goodwill impairment charge of "
        "85 million was recorded for the legacy hardware unit.",
        "Core researches quantum networking and expects enterprise adoption to accelerate from 2023. "
        "Operating cash flow was 640 million and free cash flow 520 million.",
    ],
}
DEMO_COMPANY = {
    "ACME_2020_10K": "Acme Corporation",
    "BOLT_2020_10K": "Bolt Industries",
    "CORE_2021_10K": "Core Systems",
}


def _best_sentences(question: str, texts: list[str], n: int = 3) -> list[str]:
    import re
    from .tokenize import tokenize
    qtok = set(tokenize(question))
    scored = []
    for t in texts:
        for s in re.split(r"(?<=[.!?])\s+", t):
            s = s.strip()
            if len(s) < 25:
                continue
            overlap = len(qtok & set(tokenize(s)))
            scored.append((overlap, -len(scored), s))
    scored.sort(reverse=True)
    out, used = [], []
    for _, _, s in scored:
        if any(s.lower()[:40] in u.lower() for u in used):
            continue
        used.append(s)
        out.append(re.sub(r"\s+", " ", s))
        if len(out) >= n:
            break
    return out
