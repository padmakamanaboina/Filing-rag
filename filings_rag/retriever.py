import re

from .fusion import rrf
from .tokenize import tokenize

# Modes: bm25 | dense | hybrid | hybrid@0.3 (BM25 weight 0.3 in the fusion) | any of them + "+rerank"
_MODE = re.compile(r"(bm25|dense|hybrid)(?:@([0-9.]+))?(\+rerank)?")


class Retriever:
    """One entry point for every retrieval strategy, so experiments differ only in their settings."""

    def __init__(self, chunks, bm25, embedder=None, dense=None, reranker=None):
        self.chunks, self.bm25, self.embedder, self.dense, self.reranker = chunks, bm25, embedder, dense, reranker

    def retrieve(self, query: str, mode: str, allowed: set[int] | None = None,
                 pool: int = 100, rerank_top: int = 20) -> list[int]:
        """Chunk indices, best first."""
        m = _MODE.fullmatch(mode)
        assert m, mode
        base, weight, rerank = m.group(1), float(m.group(2) or 1.0), bool(m.group(3))
        lexical = [i for i, _ in self.bm25.search(tokenize(query), pool, allowed)] if base != "dense" else []
        semantic = []
        if base != "bm25":
            semantic = [i for i, _ in self.dense.search(self.embedder.encode_query(query), pool, allowed)]
        if base == "bm25":
            ranked = lexical
        elif base == "dense":
            ranked = semantic
        else:
            ranked = [i for i, _ in rrf([lexical, semantic], weights=[weight, 1.0])][:pool]
        if not rerank or not ranked:
            return ranked
        head = ranked[:rerank_top]
        scores = self.reranker.score(query, [self.chunks[i].text for i in head])
        return [i for _, i in sorted(zip(scores, head), key=lambda x: -x[0])] + ranked[rerank_top:]
