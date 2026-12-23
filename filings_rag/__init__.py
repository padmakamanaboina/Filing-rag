"""SEC Filings RAG - Hybrid search over SEC 10-K filings.

A Research and Development project for question answering over annual reports.
Measures how retrieval techniques improve accuracy on FinanceBench.

Usage:
    python -m filings_rag.cli download --max-docs 84
    python -m filings_rag.cli evaluate
    python -m filings_rag.cli query "What was Apple's revenue in 2023?"
    python -m filings_rag.cli api --port 8000

Or use the web demo:
    open web_demo.html

Key concepts:
- BM25: Lexical keyword search (fast, no training)
- Dense: Vector search with embeddings (semantic matching)
- Hybrid: Combines BM25 + Dense with RRF fusion
- Reranker: Cross-encoder for refined scoring (slower but more accurate)
- Company filter: Predicts which filing contains the answer
"""

__version__ = "0.1.0"
__author__ = "SEC Filings RAG Team"