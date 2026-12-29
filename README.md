# Filings RAG

Question answering over SEC 10-K filings (FinanceBench sample: 84 documents, about 12k pages) with hybrid retrieval and a free, local LLM served by Ollama. Every answer cites the source document and page.

![MindLink UI](docs/mindlink-ui.png)

## TL;DR
- **Works well:** single-value lookups from financial statements (net sales, net income, EPS, inventories), with the exact page cited and "cannot find" when the evidence is missing
- **Measured honestly:** 6/40 strict numeric matches on random FinanceBench questions (4/20 on a held-out set); the failure analysis below shows where and why it fails
- **Fast on a laptop CPU:** about 15 s per new question with a 7B model when the machine is idle, instant for repeated questions (answer cache)

## Architecture
```mermaid
flowchart LR
  Q["Question"] --> F["Company and year detection"]
  F --> R["Hybrid retrieval: BM25 + dense, RRF"]
  R --> X["Optional cross-encoder, rank fusion"]
  X --> C["Context builder: table rows, windows, fiscal-year note"]
  C --> L["Local LLM via Ollama"]
  L --> A["Answer with page citation"]
```

1. **Company and year detection** from the question (handles short names like JnJ and AMEX) restricts the search to the right filings; boilerplate such as "Answer as if you are an equity research analyst" is stripped from the query
2. **Hybrid retrieval:** BM25 + dense embeddings (BAAI/bge-small-en-v1.5) fused with RRF, plus a small synonym map for statement line items (capex, COGS, operating income)
3. **Optional reranking:** cross-encoder (ms-marco-MiniLM-L-6-v2) fused with the hybrid rank (RERANK_MODE: fuse, replace, off)
4. **Context building:** for statement tables, rows matching the question are extracted and labeled with their column (fiscal year or period end date); otherwise the most relevant window of each page is selected with IDF-weighted keywords. Fiscal-year naming (for example Ulta's fiscal 2022 ends in January 2023) is resolved from the filing text
5. **Grounded generation** with a local LLM (qwen2.5:7b via Ollama): answers only from the context, cites [Doc p.N], and says it cannot find the answer when the context lacks it
6. **Answer cache** (persisted, invalidated when code or settings change), model warm-up at startup, extractive fallback if Ollama is offline, and the MindLink web UI

## Results

### Retrieval (150 FinanceBench questions, full pipeline)
Each row is a separate measurement on the same questions; the last row is the final pipeline.

| Configuration | Right filing in top 10 | Page hit@5 | Page hit@10 |
|---|---|---|---|
| Hybrid + company filter | 97% | 42% | 57% |
| + year filter and alias detection | 99% | 43% | 57% |
| + cross-encoder reranker, replace order | 97% | 45% | 59% |
| 200-word windows instead of pages (not used) | 97% | 46% | 55% |
| + synonym query expansion | 99% | 43% | 61% |
| + query preamble stripping (final) | 99% | 47% | 61% |

### End to end (strict numeric match against the gold answer, approximate check)
| Set | Questions | Matches |
|---|---|---|
| Dev (used for failure analysis) | 20 | 2 (10%) |
| Held-out (different questions) | 20 | 4 (20%) |
| Total | 40 | 6 (15%) |

The samples are small, so treat these as indicative. Across the 40 questions: 6 match, 24 end in "cannot find", and 10 give a wrong or partial answer.

### Where the failures come from (held-out set, no LLM involved)
| Cause | Questions |
|---|---|
| A: the gold page is not in the top 10 (retrieval miss) | 8 of 20 |
| B: gold page ranked below the pages given to the LLM | 1 of 20 |
| C: gold page given to the LLM but the number is not in the context (context miss or the question needs a calculation) | 6 of 20 |
| D: the number is in the context (reading or generation failure if it still fails) | 5 of 20 |

So 40% of the held-out questions cannot be answered because retrieval never finds the page, 30% need calculations (CAGR, turnover ratios, EBITDA less capex), and only a quarter are limited by the LLM reading the context.

### Regression check and speed
`bench_demo.py` runs 5 known questions (3 Ulta Beauty values, a Best Buy balance-sheet value and a negative control): **5/5 pass**. Generation is about 15 s per new question on a 4-core laptop CPU when idle (about 120 s before setting the Ollama thread count; slower when the machine is busy).

## What I learned (engineering log)
- **Wrong column in flattened tables:** the 7B model picked the wrong fiscal year. Fix: extract the matching row and label each column, then give the model only that line
- **Fiscal-year naming:** "fiscal 2022" can end in January 2023. Fix: derive the mapping from the filing text
- **Prompt leak:** an example date in my prompt was copied into answers for other companies. Fix: remove company-specific examples
- **Context truncation:** most answers were "cannot find" because only the first 500-1000 characters of a page reached the model. Found by measuring, fixed with query-focused windows
- **Window scoring bug:** common words ("total", "end") outweighed the real keyword. Fix: IDF weights and date-header row extraction for balance sheets
- **Reranker:** replacing the hybrid order demoted a balance-sheet page. Fix: rank fusion, configurable mode
- **Configuration drift:** removing environment variables silently dropped the context to 2 pages. Fix: defaults in code plus the regression check
- **Latency 120 s to 15 s:** Ollama's default thread count was slow on this CPU; setting OLLAMA_NUM_THREAD to the physical core count fixed it without changing outputs
- **Short names and years:** JnJ and AMEX were not detected as companies and old filings polluted results. Fix: alias detection and year-aware filtering

## Run
```
pip install -r requirements.txt
ollama pull qwen2.5:7b
python -m filings_rag.download
python -m filings_rag.api --port 8000
```
Open http://localhost:8000. Optional environment variables: OLLAMA_MODEL, OLLAMA_NUM_THREAD (set to your physical core count), CTX_CHUNKS (default 8), CTX_CHARS (default 500), RERANK_MODE, RERANK_TOP, SYN_QUERY, STRIP_PRE. PDFs and caches are not stored in the repository.

## Evaluation scripts
- `diag_retrieval.py`: retrieval-only metrics over all questions
- `eval_e2e.py`: end-to-end numeric check against FinanceBench gold answers (E2E_N, E2E_SKIP select a dev or held-out slice)
- `attrib.py`: attributes each failure to retrieval, ranking, context or generation
- `bench_demo.py`: fast regression check

## Known limitations
- FinanceBench is hard: many questions need several pages or multi-step calculations, and a free local 7B model is unreliable there
- Page-level retrieval is the main bottleneck (hit@10 is about 61%)
- The numeric check is approximate and the evaluation samples are small

## Next steps
1. A calculator tool for ratio questions: retrieve the inputs, compute in code, let the LLM only explain (targets the 30% in category C)
2. Table-aware chunking and better reranking for page coverage (targets category A)
3. An LLM judge or manual labels for a more reliable evaluation
4. Optional hosted LLM to compare against the local model on the same evaluation set
