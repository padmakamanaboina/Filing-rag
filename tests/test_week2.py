import sys, pathlib, tempfile, unittest, zlib

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from test_core import PAGES, make_questions
from filings_rag.bm25 import BM25
from filings_rag.clean import clean_query
from filings_rag.dense import DenseIndex, load_or_build
from filings_rag.docfilter import DocFilter
from filings_rag.evaluate import build_chunks
from filings_rag.experiments import EXPERIMENTS, run_experiment, split_questions
from filings_rag.fusion import rrf
from filings_rag.retriever import Retriever
from filings_rag.tokenize import tokenize


class FakeEmbedder:
    """Bag-of-words hashing vectors: deterministic, no model download."""
    name, calls = "fake", 0

    def _vec(self, text):
        v = np.zeros(64, dtype="float32")
        for t in tokenize(text):
            v[zlib.crc32(t.encode()) % 64] += 1
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode_docs(self, texts):
        self.calls += 1
        return np.stack([self._vec(t) for t in texts])

    def encode_query(self, text):
        return self._vec(text)


class FakeReranker:
    name = "fake-rerank"

    def score(self, query, texts):
        q = set(tokenize(query))
        return [len(q & set(tokenize(t))) for t in texts]


def make_retriever(with_models=True):
    chunks = build_chunks(PAGES, "page")
    bm25 = BM25([tokenize(c.text) for c in chunks])
    if not with_models:
        return Retriever(chunks, bm25)
    emb = FakeEmbedder()
    return Retriever(chunks, bm25, emb, DenseIndex(emb.encode_docs([c.text for c in chunks])), FakeReranker())


class CleanFilterFusionTests(unittest.TestCase):
    def test_clean_query_removes_boilerplate_but_keeps_statement_hint(self):
        q = ("Assume that you are a public equities analyst. Answer the following question by primarily using "
             "information that is shown in the balance sheet: what is the year end FY2018 net PPNE for 3M? "
             "Answer in USD billions.")
        out = clean_query(q)
        self.assertNotIn("equities", out)
        self.assertNotIn("USD", out)
        for kept in ("balance sheet", "FY2018", "PPNE", "3M"):
            self.assertIn(kept, out)
        plain = "Is 3M a capital-intensive business based on FY2022 data?"
        self.assertEqual(clean_query(plain), plain)

    def test_docfilter_company_and_year(self):
        f = DocFilter({"3M_2018_10K": "3M", "3M_2022_10K": "3M", "AMERICANEXPRESS_2021_10K": "American Express Company",
                       "ADOBE_2017_10K": "Adobe"})
        self.assertEqual(f.candidates("What was 3M capital expenditure in FY2018?"), {"3M_2018_10K"})
        self.assertEqual(f.candidates("Is 3M capital intensive?"), {"3M_2018_10K", "3M_2022_10K"})
        self.assertEqual(f.candidates("Did American Express grow in FY2021?"), {"AMERICANEXPRESS_2021_10K"})
        self.assertEqual(f.candidates("how did adobe do in 2017"), {"ADOBE_2017_10K"})
        self.assertIsNone(f.candidates("Which company has the highest margin?"))
        self.assertIsNone(f.candidates("What is the gem market like?"))      # 'gem' must not match a short alias

    def test_rrf_rewards_agreement(self):
        fused = [i for i, _ in rrf([[1, 2, 3], [3, 1, 4]])]
        self.assertEqual(fused[:2], [1, 3])
        self.assertEqual([i for i, _ in rrf([[1, 2], [2, 1]], weights=[1.0, 0.1])][0], 1)


class DenseAndRetrieverTests(unittest.TestCase):
    def test_dense_search_respects_allowed_and_cache_builds_once(self):
        emb = FakeEmbedder()
        texts = [t for pages in PAGES.values() for t in pages]
        with tempfile.TemporaryDirectory() as t:
            v1 = load_or_build(emb, texts, pathlib.Path(t), "x")
            v2 = load_or_build(emb, texts, pathlib.Path(t), "x")
            self.assertEqual(emb.calls, 1)
            self.assertTrue(np.allclose(v1, v2))
        idx = DenseIndex(v1)
        top = idx.search(emb.encode_query("acme capital expenditure"), k=3)
        self.assertEqual(top[0][0], 1)
        self.assertEqual([i for i, _ in idx.search(emb.encode_query("acme capital"), k=3, allowed={4, 5})][0] in (4, 5), True)
        self.assertEqual(idx.search(emb.encode_query("x"), allowed=set()), [])

    def test_every_mode_finds_the_right_page(self):
        r = make_retriever()
        for mode in ("bm25", "dense", "hybrid", "hybrid+rerank"):
            order = r.retrieve("bolt capital expenditure fiscal 2020", mode)
            self.assertEqual((r.chunks[order[0]].doc, r.chunks[order[0]].page), ("BOLT_2020_10K", 1), mode)

    def test_reranker_changes_order(self):
        class Reverse:
            def score(self, q, texts): return list(range(len(texts)))        # prefers the last candidate
        r = make_retriever()
        r.reranker = Reverse()
        plain = r.retrieve("capital expenditure", "hybrid")
        reranked = r.retrieve("capital expenditure", "hybrid+rerank", rerank_top=3)
        self.assertEqual(reranked[0], plain[2])


class ExperimentTests(unittest.TestCase):
    def test_split_is_stable_and_disjoint(self):
        qs = make_questions(False) * 1
        dev, test = split_questions(qs, "dev"), split_questions(qs, "test")
        self.assertEqual(len(dev) + len(test), len(qs))
        self.assertFalse({q.id for q in dev} & {q.id for q in test})
        self.assertEqual([q.id for q in dev], [q.id for q in split_questions(qs, "dev")])

    def test_all_experiments_run_and_filter_stats_are_reported(self):
        qs = make_questions(False)
        r = make_retriever()
        f = DocFilter({q.doc_name: q.company for q in qs})
        for name, mode, clean, filt in EXPERIMENTS:
            out = run_experiment(name, mode, clean, filt, qs, r, 0, f)
            self.assertEqual(out["n"], 3)
            if filt in ("predicted", "oracle"):
                self.assertEqual(out["hit@5"], 1.0, name)
        out = run_experiment("p", "hybrid", True, "predicted", qs, r, 0, f)
        self.assertEqual(out["filter"]["applied"], 1.0)
        self.assertEqual(out["filter"]["gold_doc_kept"], 1.0)


if __name__ == "__main__":
    unittest.main()
