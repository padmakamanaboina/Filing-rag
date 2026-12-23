"""Vector search. Embedding is slow on CPU, so vectors are cached on disk."""
import hashlib
import json
from pathlib import Path

import numpy as np


class SentenceEmbedder:
    """sentence-transformers wrapper (pip install sentence-transformers). Vectors are L2-normalised."""

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5",
                 query_prefix: str = "Represent this sentence for searching relevant passages: "):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise SystemExit("sentence-transformers is missing. Run: pip install sentence-transformers")
        self.name, self.query_prefix = model, query_prefix
        self.model = SentenceTransformer(model, device="cpu")
        self.model.max_seq_length = 384

    def encode_docs(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=True).astype("float32")

    def encode_query(self, text: str) -> np.ndarray:
        return self.model.encode([self.query_prefix + text], normalize_embeddings=True)[0].astype("float32")


def load_or_build(embedder, texts: list[str], cache_dir: Path, tag: str) -> np.ndarray:
    """Vectors for `texts`, cached under a key made from the model name and the exact texts."""
    key = hashlib.sha1((embedder.name + "\x00" + "\x00".join(texts)).encode()).hexdigest()[:16]
    path = cache_dir / f"emb_{tag}_{key}.npy"
    if path.exists():
        return np.load(path)
    vectors = embedder.encode_docs(texts)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    (cache_dir / f"emb_{tag}_{key}.json").write_text(json.dumps({"model": embedder.name, "n": len(texts)}))
    return vectors


class DenseIndex:
    def __init__(self, vectors: np.ndarray):
        self.v = vectors

    def search(self, qvec: np.ndarray, k: int = 10, allowed: set[int] | None = None) -> list[tuple[int, float]]:
        idx = np.fromiter(sorted(allowed), dtype=np.int64) if allowed is not None else None
        if idx is not None and idx.size == 0:
            return []
        scores = (self.v if idx is None else self.v[idx]) @ qvec
        top = np.argsort(-scores, kind="stable")[:k]
        return [(int(idx[i] if idx is not None else i), float(scores[i])) for i in top]
