"""Retrieval metrics against gold evidence pages."""


def dedupe_pages(ranked: list[tuple[str, int]]) -> list[tuple[str, int]]:
    """Several chunks can come from one page; keep the best-ranked occurrence of each page."""
    seen, out = set(), []
    for item in ranked:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def hit_at_k(ranked: list[tuple[str, int]], gold: set[tuple[str, int]], k: int) -> float:
    return float(any(p in gold for p in ranked[:k]))


def reciprocal_rank(ranked: list[tuple[str, int]], gold: set[tuple[str, int]], k: int = 10) -> float:
    for i, p in enumerate(ranked[:k], start=1):
        if p in gold:
            return 1.0 / i
    return 0.0
