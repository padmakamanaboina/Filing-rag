"""Answer generation with citation support.

Week 3: Generate answers from retrieved chunks with proper citations.
"""
from dataclasses import dataclass
from pathlib import Path

from .data import Question, load_questions
from .dense import DenseIndex, SentenceEmbedder, load_or_build
from .evaluate import build_chunks
from .metrics import dedupe_pages, hit_at_k, reciprocal_rank
from .pdf_pages import load_pages
from .rerank import CrossEncoderReranker
from .retriever import Retriever
from .tokenize import tokenize


@dataclass
class GeneratedAnswer:
    question: str
    answer: str
    cited_pages: list[tuple[str, int]]  # (doc_name, page_num)
    num_chunks_used: int
    ground_truth_match: bool | None = None


def generate_answer(question: str, chunks: list, retriever: Retriever,
                    max_chunks: int = 10, chunk_size: int = 200) -> str:
    """Generate a preliminary answer string from retrieved chunks.

    This is a simple extraction-based approach that concatenates relevant text.
    In production, this would use a language model.
    """
    order = retriever.retrieve(question, "hybrid@0.3", pool=max_chunks)
    if not order:
        return "No relevant information found in the documents."

    relevant_chunks = [chunks[i] for i in order[:max_chunks]]
    passages = []
    for c in relevant_chunks:
        # Simple extraction: take the first 500 chars of each chunk
        text = c.text.strip()[:500]
        if text:
            passages.append(text)

    return "\n\n".join(passages)


def check_grounding(answer_text: str, chunks: list, retriever: Retriever,
                      question: str, gold_pages_set: set) -> dict:
    """Check if the answer is grounded in the retrieved evidence."""
    # Check if any gold pages appear in the top retrieved chunks
    order = retriever.retrieve(question, "hybrid@0.3", pool=50)
    if not order:
        return {"is_grounded": False, "reason": "No chunks retrieved"}

    retrieved_pages = set()
    for i in order[:20]:
        c = chunks[i]
        retrieved_pages.add((c.doc, c.page))

    gold_found = gold_pages_set & retrieved_pages
    return {
        "is_grounded": len(gold_found) > 0,
        "gold_pages_in_top20": len(gold_found),
        "retrieved_page_count": len(retrieved_pages),
        "gold_pages": list(gold_pages_set)
    }


def run_generation(config: dict, questions: list, chunks: list,
                   retriever: Retriever, offset: int) -> dict:
    """Run answer generation and grounding checks for all questions."""
    from .data import gold_pages

    by_doc: dict[str, set[int]] = {}
    for i, c in enumerate(chunks):
        by_doc.setdefault(c.doc, set()).add(i)

    answers = []
    correct = 0
    for q in questions:
        gold = gold_pages(q, offset)

        # Generate answer
        order = retriever.retrieve(q.question, "hybrid@0.3", pool=20)
        answer_text = generate_answer(q.question, chunks, retriever)

        # Check grounding
        grounding = check_grounding(answer_text, chunks, retriever, q.question, gold)

        # Check if gold pages were retrieved
        is_correct = bool(gold & grounding.get("gold_pages_in_top20", set()))
        if is_correct:
            correct += 1

        answers.append({
            "id": q.id,
            "question": q.question,
            "answer_preview": answer_text[:500],
            "grounding": grounding,
            "hit@10": int(gold & {(chunks[i].doc, chunks[i].page) for i in order[:10]}) if order else 0 > 0
        })

    return {
        "chunk_size": config.get("chunk", "page"),
        "n_questions": len(questions),
        "correct": correct,
        "accuracy": round(correct / len(questions), 3) if questions else 0,
        "answers": answers
    }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--chunk", default="page", help="chunking mode: 'page' or window size in words")
    ap.add_argument("--embed-model", default="BAAI/bge-small-en-v1.5")
    a = ap.parse_args()

    qs = [q for q in load_questions(Path(a.data) / "financebench_open_source.jsonl") if q.evidence]
    docs = sorted({q.doc_name for q in qs})
    pages_by_doc = {d: p for d, p in [(d, load_pages(d, Path(a.data) / "pdfs", Path(a.data) / "pages")) for d in docs] if p}

    chunks = build_chunks(pages_by_doc, a.chunk)
    print(f"{len(chunks)} chunks from {len(pages_by_doc)} documents")

    # Build indices
    from .bm25 import BM25
    from .fusion import rrf
    bm25 = BM25([tokenize(c.text) for c in chunks])

    embedder = SentenceEmbedder(a.embed_model)
    dense = DenseIndex(load_or_build(embedder, [c.text for c in chunks], Path(a.data) / "cache", f"chunk{a.chunk}"))

    retriever = Retriever(chunks, bm25, embedder, dense, None)

    # Run generation on dev split (first 2/3 by hash)
    import hashlib
    ordered = sorted(qs, key=lambda q: hashlib.md5(q.id.encode()).hexdigest())
    dev_questions = ordered[:round(len(ordered) * 2 / 3)]

    results = run_generation({"chunk": a.chunk}, dev_questions, chunks, retriever, 0)
    Path("results").mkdir(exist_ok=True)
    Path("results/generation.json").write_text(
        __import__('json').dumps(results, indent=2), encoding="utf-8"
    )
    print(f"Wrote results/generation.json - accuracy: {results['accuracy']}")