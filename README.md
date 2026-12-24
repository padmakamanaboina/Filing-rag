# Filings RAG

![MindLink UI](docs/mindlink-ui.png)

Question answering over SEC filings (FinanceBench sample: 84 documents, about 12k pages) with hybrid retrieval and a free, local LLM served by Ollama. Every answer cites the source document and page. Includes a web UI (MindLink).

## How it works
1. **Company and year detection** from the question (handles short names like JnJ and AMEX) restricts the search to the right filings
2. **Hybrid retrieval:** BM25 + dense embeddings (BAAI/bge-small-en-v1.5) fused with RRF
3. **Optional reranking:** cross-encoder (ms-marco-MiniLM-L-6-v2), fused with the hybrid rank (RERANK_MODE: fuse, replace or off)
4. **Context building:** for statement tables, rows matching the question are extracted and labeled with their column (fiscal year or period end date); otherwise the most relevant window of each page is selected with IDF-weighted keywords. Fiscal-year naming (for example a fiscal 2022 that ends in January 2023) is resolved from the filing text
5. **Grounded generation** with a local LLM (qwen2.5:7b via Ollama): answers only from the context, cites [Doc p.N], and says it cannot find the answer when the context lacks it
6. **Answer cache** (persisted, invalidated when code or settings change), model warm-up at startup, and an extractive fallback if Ollama is offline

## Retrieval results (150 FinanceBench questions, full pipeline)
| Stage | Right filing in top 10 | Page hit@5 | Page hit@10 |
|---|---|---|---|
| Hybrid + company filter | 97% | 42% | 57% |
| + year filter and alias detection | 99% | 43% | 57% |
| + cross-encoder reranker (replace order) | 97% | 45% | 59% |
| 200-word windows instead of pages (not used) | 97% | 46% | 55% |

The reranker helps only slightly and a plain replace order hurt some balance-sheet questions, so it is configurable.

## Regression check and speed
`bench_demo.py` runs 5 known questions (3 Ulta Beauty values, a Best Buy balance-sheet value and a negative control): **5/5 pass**, about **17 s per new question** on a CPU laptop with a 7B model. Repeated questions are answered instantly from the cache.

## Run
```
ollama pull qwen2.5:7b
python -m filings_rag.download
python -m filings_rag.api --port 8000
```
Open http://localhost:8000. Optional environment variables: OLLAMA_MODEL, CTX_CHUNKS (default 8), CTX_CHARS (default 500), RERANK_MODE, RERANK_TOP, OLLAMA_NUM_THREAD. PDFs and caches are not stored in the repository.

## Evaluation scripts
- `diag_retrieval.py`: retrieval-only metrics over all questions
- `eval_e2e.py`: end-to-end numeric answer check against FinanceBench gold answers (approximate)
- `bench_demo.py`: fast regression check

## Known limitations
- FinanceBench is hard: many questions need numbers from several pages or multi-step calculations (ratios, growth rates, comparisons), and small local models are unreliable there
- Single-value lookups from financial statements work best (net sales, net income, EPS, inventories)
- Page-level retrieval is the main bottleneck (hit@5 is about 45%)

## Next steps
Table-aware chunking, query rewriting for multi-hop questions, a calculator tool for ratio questions, optional hosted LLM
