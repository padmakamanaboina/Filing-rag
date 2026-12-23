"""Reciprocal Rank Fusion: combine ranked lists without having to compare their raw scores."""


def rrf(rank_lists: list[list[int]], k: int = 60, weights: list[float] | None = None) -> list[tuple[int, float]]:
    weights = weights or [1.0] * len(rank_lists)
    scores: dict[int, float] = {}
    for ranks, w in zip(rank_lists, weights):
        for pos, item in enumerate(ranks, start=1):
            scores[item] = scores.get(item, 0.0) + w / (k + pos)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))
