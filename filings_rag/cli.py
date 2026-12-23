"""Command-line interface for SEC Filings RAG.
Week 3: User-friendly CLI for running queries and evaluations.
"""
import argparse
import json
from pathlib import Path

from .data import load_questions, gold_pages
from .bm25 import BM25
from .evaluate import build_chunks
from .pdf_pages import load_pages
from .metrics import hit_at_k
from .tokenize import tokenize


def cmd_download(args):
    """Download dataset and PDFs."""
    from .download import main as download_main
    download_main(["--max-docs", str(args.max_docs)])


def cmd_evaluate(args):
    """Run BM25 evaluation."""
    from .evaluate import main as eval_main
    eval_main(["--chunk", args.chunk])


def cmd_query(args):
    """Search and answer a single question."""
    data_dir = Path(args.data)

    # Load documents
    qs = [q for q in load_questions(data_dir / "financebench_open_source.jsonl") if q.evidence]
    docs = sorted({q.doc_name for q in qs})
    pages_by_doc = {d: p for d, p in [(d, load_pages(d, data_dir / "pdfs", data_dir / "pages")) for d in docs] if p}

    # Build chunks and index
    chunks = build_chunks(pages_by_doc, args.chunk) if args.chunk != "page" else []
    if args.chunk == "page":
        chunks = []
        for doc, pages in pages_by_doc.items():
            from .chunking import page_chunks
            chunks.extend(page_chunks(doc, pages))

    bm25 = BM25([tokenize(c.text) for c in chunks])
    offset = 0

    # Search
    query_tokens = tokenize(args.question)
    results = bm25.search(query_tokens, k=args.top_k)

    print(f"\nQuery: {args.question}")
    print(f"Found {len(results)} results in top-{args.top_k}")
    print("-" * 60)

    for i, (chunk_idx, score) in enumerate(results[:args.top_k], 1):
        c = chunks[chunk_idx]
        page_text = " ".join(c.text.split()[:100])
        print(f"{i}. [{c.doc}, page {c.page}] (score: {score:.4f})")
        print(f"   {page_text}...")
        if args.show_evidence and i == 1:
            print()


def cmd_analysis(args):
    """Run offline analysis on results."""
    from .analyze import main as analyze_main
    analyze_main()


def cmd_api(args):
    """Start the HTTP API server."""
    from .api import main as api_main
    api_main(["--port", str(args.port), "--host", args.host, "--chunk", args.chunk])


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="filings-rag",
        description="SEC Filings RAG - Question answering over 10-K filings"
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Download command
    dl = subparsers.add_parser("download", help="Download dataset and PDFs")
    dl.add_argument("--max-docs", type=int, default=84, help="Number of PDFs to download")
    dl.set_defaults(func=cmd_download)

    # Evaluate command
    ev = subparsers.add_parser("evaluate", help="Run BM25 evaluation")
    ev.add_argument("--chunk", default="page", help="Chunking mode")
    ev.set_defaults(func=cmd_evaluate)

    # Query command
    q = subparsers.add_parser("query", help="Search documents")
    q.add_argument("question", nargs="?", help="Question to search for")
    q.add_argument("--data", default="data")
    q.add_argument("--chunk", default="page")
    q.add_argument("--top-k", type=int, default=10)
    q.add_argument("--show-evidence", action="store_true")
    q.set_defaults(func=cmd_query)

    # Analysis command
    a = subparsers.add_parser("analyze", help="Run offline analysis")
    a.set_defaults(func=cmd_analysis)

    # API command
    api = subparsers.add_parser("api", help="Start HTTP API server")
    api.add_argument("--port", type=int, default=8000)
    api.add_argument("--host", default="localhost")
    api.add_argument("--chunk", default="page")
    api.set_defaults(func=cmd_api)

    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return

    args.func(args)


if __name__ == "__main__":
    main()