import json, sys, pathlib, tempfile, unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from filings_rag.bm25 import BM25
from filings_rag.chunking import page_chunks, window_chunks
from filings_rag.data import gold_pages, load_questions
from filings_rag.download import pick_docs
from filings_rag.evaluate import build_chunks, detect_page_offset, run_config
from filings_rag.metrics import dedupe_pages, hit_at_k, reciprocal_rank
from filings_rag.pdf_pages import load_pages
from filings_rag.tokenize import tokenize

# Tiny synthetic corpus: 3 filings x 3 pages, each page has a distinct topic.
PAGES = {
    "ACME_2020_10K": ["acme revenue grew to 1,577 million in fiscal 2020", "acme capital expenditure was 320 million",
                      "acme risk factors include supply chain disruption"],
    "BOLT_2020_10K": ["bolt revenue was 980 million", "bolt capital expenditure was 45 million for fiscal 2020",
                      "bolt legal proceedings are described here"],
    "CORE_2021_10K": ["core dividend per share 2.10 dollars", "core headcount reached 12,000 employees",
                      "core goodwill impairment charge recorded"],
}


def make_questions(one_indexed: bool):
    shift = 1 if one_indexed else 0
    rows = [("ACME_2020_10K", 1, "What was ACME capital expenditure in fiscal 2020?"),
            ("BOLT_2020_10K", 1, "What was BOLT capital expenditure in fiscal 2020?"),
            ("CORE_2021_10K", 0, "What dividend per share did CORE pay?")]
    lines = [json.dumps({"financebench_id": f"q{i}", "company": d.split("_")[0], "doc_name": d, "question": q,
                         "answer": "x", "evidence": [{"evidence_page_num": p + shift, "doc_name": d,
                                                     "evidence_text": PAGES[d][p]}]}) for i, (d, p, q) in enumerate(rows)]
    f = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8")
    f.write("\n".join(lines)); f.close()
    return load_questions(f.name)


class TokenizerBm25Tests(unittest.TestCase):
    def test_numbers_survive_tokenization(self):
        self.assertIn("1577", tokenize("Revenue was $1,577 million"))
        self.assertIn("2.10", tokenize("dividend 2.10 dollars"))
        self.assertNotIn("the", tokenize("the revenue"))

    def test_bm25_ranks_matching_doc_first_and_respects_filter(self):
        docs = [tokenize(t) for t in ["apple pie recipe", "capital expenditure table", "capital capital goods"]]
        idx = BM25(docs)
        top = idx.search(tokenize("capital expenditure"), k=3)
        self.assertEqual(top[0][0], 1)
        self.assertEqual([i for i, _ in idx.search(tokenize("capital"), k=3, allowed={2})], [2])
        self.assertEqual(idx.search(tokenize("zebra"), k=3), [])


class ChunkMetricTests(unittest.TestCase):
    def test_chunks_keep_page_numbers(self):
        chunks = window_chunks("D", ["a b c d e f", "g h"], size=3, overlap=1)
        self.assertEqual([(c.page, c.text) for c in chunks], [(0, "a b c"), (0, "c d e"), (0, "e f"), (1, "g h")])
        self.assertEqual(len(page_chunks("D", ["x", "  ", "y"])), 2)

    def test_metrics(self):
        ranked = dedupe_pages([("D", 3), ("D", 3), ("D", 7), ("D", 1)])
        self.assertEqual(ranked, [("D", 3), ("D", 7), ("D", 1)])
        gold = {("D", 7)}
        self.assertEqual((hit_at_k(ranked, gold, 1), hit_at_k(ranked, gold, 2)), (0.0, 1.0))
        self.assertEqual(reciprocal_rank(ranked, gold), 0.5)


class DataAndEvalTests(unittest.TestCase):
    def test_loader_and_doc_picking(self):
        qs = make_questions(False)
        self.assertEqual(len(qs), 3)
        self.assertEqual(gold_pages(qs[0]), {("ACME_2020_10K", 1)})
        self.assertEqual(pick_docs(qs, 2), ["ACME_2020_10K", "BOLT_2020_10K"])

    def test_page_offset_detection(self):
        self.assertEqual(detect_page_offset(make_questions(False), PAGES)[0], 0)
        off, rates = detect_page_offset(make_questions(True), PAGES)      # dataset pages start at 1
        self.assertEqual(off, -1)
        self.assertGreater(rates[-1], rates[0])

    def test_end_to_end_retrieval_on_synthetic_corpus(self):
        qs = make_questions(False)
        for chunk in ("page", "4"):
            chunks = build_chunks(PAGES, chunk)
            index = BM25([tokenize(c.text) for c in chunks])
            oracle = run_config("o", qs, chunks, index, 0, oracle=True)
            self.assertEqual((oracle["hit@1"], oracle["hit@5"]), (1.0, 1.0))
            glob = run_config("g", qs, chunks, index, 0, oracle=False)
            self.assertEqual(glob["n"], 3)
            self.assertGreaterEqual(glob["mrr@10"], 0.5)

    def test_failures_are_recorded(self):
        qs = make_questions(False)
        chunks = build_chunks(PAGES, "page")
        index = BM25([tokenize(c.text) for c in chunks])
        wrong = run_config("w", qs, chunks, index, 2, oracle=True)     # deliberately wrong offset
        self.assertLess(wrong["hit@5"], 1.0)
        self.assertTrue(wrong["failures"])

    def test_page_cache_extracts_once(self):
        calls = []
        with tempfile.TemporaryDirectory() as t:
            t = pathlib.Path(t)
            (t / "pdfs").mkdir(); (t / "pdfs" / "D.pdf").write_bytes(b"x")
            ex = lambda p: calls.append(p) or ["p1", "p2"]
            self.assertEqual(load_pages("D", t / "pdfs", t / "pages", ex), ["p1", "p2"])
            self.assertEqual(load_pages("D", t / "pdfs", t / "pages", ex), ["p1", "p2"])
            self.assertEqual(len(calls), 1)
            self.assertIsNone(load_pages("missing", t / "pdfs", t / "pages", ex))


if __name__ == "__main__":
    unittest.main()
