"""Chunks always remember their document and page, so retrieval can be scored against evidence pages."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    doc: str
    page: int      # 0-based index of the page the chunk starts on
    text: str


def page_chunks(doc: str, pages: list[str]) -> list[Chunk]:
    return [Chunk(doc, i, t) for i, t in enumerate(pages) if t.strip()]


def window_chunks(doc: str, pages: list[str], size: int, overlap: int = 0) -> list[Chunk]:
    """Fixed-size word windows inside each page (a window never crosses a page boundary)."""
    assert 0 <= overlap < size
    out = []
    for i, text in enumerate(pages):
        words = text.split()
        step = size - overlap
        for start in range(0, max(len(words), 1), step):
            piece = " ".join(words[start:start + size])
            if piece.strip():
                out.append(Chunk(doc, i, piece))
            if start + size >= len(words):
                break
    return out
