"""Cross-encoder reranker: reads the question and a passage together, so it judges relevance more
carefully than vector similarity, but is far slower. Used only on a short candidate list."""


class CrossEncoderReranker:
    def __init__(self, model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError:
            raise SystemExit("sentence-transformers is missing. Run: pip install sentence-transformers")
        self.name = model
        self.model = CrossEncoder(model, max_length=512, device="cpu")

    def score(self, query: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self.model.predict([(query, t[:2500]) for t in texts], batch_size=16)]
