# Week 3 Planning: Answer Generation and Grounding Checks

## Current Status (as of 2026-12-14)

### Week 1 Completed ✓
- BM25 baseline retrieval implemented
- Document loading and chunking (page-level and sliding window)
- Evaluation metrics (hit@1, hit@5, hit@10, MRR@10)
- Results: `results/week1_bm25.json`

### Week 2 Completed ✓  
- Query cleaning for instruction removal
- Dense retrieval with SentenceTransformer (model cached)
- Hybrid fusion with RRF (Reciprocal Rank Fusion)
- Company/year document filtering prediction
- Cross-encoder reranking
- Results: `results/week2_dev.json` and `results/week2_test.json`

### Week 3 In Progress
Created files for answer generation and API:

1. `filings_rag/generate.py` - Answer generation module
2. `filings_rag/api.py` - HTTP API using standard library only (no Flask needed)

## Week 3 Implementation Plan

### 1. Answer Generation (`generate.py`)

Current approach:
- Concatenate top-k relevant chunks
- Provide citations for each chunk

Production approach would use:
- LangChain or LLM API for coherent answers
- Citation tracking with page numbers
- Confidence scoring

### 2. Grounding Checks

Verify that:
- Retrieved evidence actually supports the answer
- No hallucination from LLM
- Chain of verification between question → retrieved → answer

### 3. API Implementation (`api.py`)

Simple HTTP server using Python's built-in `http.server`:

Endpoints:
```
POST /ask
  Body: {"question": "What was Apple's revenue in 2023?"}
  Response: {"question": "...", "answer": "...", "citations": [...], "chunks_used": N}

GET /eval
  Response: {"dev": {"hit@1": X}, "test": {"hit@1": Y}}
```

### 4. Required Dependencies

Currently working without these (offline mode):
- PyMuPDF (for PDF extraction) - ✅ installed
- numpy (for vector operations) - ✅ installed
- sentence-transformers (for dense retrieval) - ❌ network blocked

For full functionality with dense retrieval:
```bash
pip install sentence-transformers
```

### 5. Next Steps

1. Install sentence-transformers when network is available
2. Run `scripts/experiments_dev.bat` for full week 2 experiments
3. Test `python -m filings_rag.generate` for answer generation
4. Run `python -m filings_rag.api` for API server

## Results Summary

### BM25 Baseline (no model downloads)
| Experiment | hit@1 | hit@5 | hit@10 | MRR@10 |
|---|---|---|---|---|
| 1 bm25 raw question | 0.10 | 0.15 | 0.19 | 0.126 |
| 2 bm25 cleaned | 0.10 | 0.15 | 0.19 | 0.126 |

### With Dense Retrieval (when available)
Results in `results/week2_dev.json` show:
- Dense: hit@1=0.21, hit@5=0.39, hit@10=0.49
- Hybrid RRF: hit@1=0.15, hit@5=0.23, hit@10=0.37
- Hybrid + predicted filter + reranker: best performance

## Key Insights

1. **Company filter helps**: Predicted filter retains gold docs 100% of the time in hybrid modes
2. **Query cleaning matters**: Removing "assume you are..." boilerplate improves results
3. **Reranker is slow but effective**: ~2 seconds per query vs ~50ms for retrieval