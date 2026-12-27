"""Tests for the E-LongRAG paragraph-filter miniature. Stdlib only."""

import statistics
import unittest

import elongrag_filter as e


class TestRetrieval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.queries, cls.chunks, cls.gold = e.build_corpus()

    def test_corpus_shape(self):
        self.assertEqual(len(self.queries), 60)
        self.assertTrue(all(len(c.paragraphs) == 8 for c in self.chunks))
        self.assertTrue(all(len(v) == 3 for v in self.gold.values()))

    def test_rrf_rewards_agreement(self):
        fused = e.rrf_fuse([[1, 2, 3], [2, 1, 4]])
        self.assertEqual(set(fused[:2]), {1, 2})
        self.assertEqual(fused[-1], 4)

    def test_retrieval_returns_requested_count(self):
        got = e.retrieve_chunks(self.queries[0].text, self.chunks, top_n=5)
        self.assertEqual(len(got), 5)
        self.assertEqual(len({c.cid for c in got}), 5)

    def test_bm25_prefers_matching_document(self):
        bm25 = e.BM25(["harbour ferry timetable", "bakery sourdough starter"])
        self.assertGreater(bm25.score("harbour ferry", 0),
                           bm25.score("harbour ferry", 1))


class TestPruning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.queries, cls.chunks, cls.gold = e.build_corpus()

    def test_adaptive_threshold_formula(self):
        scores = [0.1, 0.2, 0.3, 0.9]
        expected = max(0.05, statistics.mean(scores)
                       - 0.5 * statistics.pstdev(scores))
        self.assertAlmostEqual(
            e.adaptive_threshold(scores, tau_min=0.05, alpha=0.5), expected)

    def test_adaptive_threshold_floor(self):
        self.assertEqual(e.adaptive_threshold([0.01, 0.02], tau_min=0.4), 0.4)
        self.assertEqual(e.adaptive_threshold([], tau_min=0.4), 0.4)

    def test_gold_scores_above_filler(self):
        gold_scores, filler_scores = [], []
        for q in self.queries:
            for chunk in e.retrieve_chunks(q.text, self.chunks, top_n=5):
                for p in chunk.paragraphs:
                    target = gold_scores if p.gold_for == q.qid else filler_scores
                    target.append(e.paragraph_score(q.text, p))
        self.assertGreater(statistics.mean(gold_scores),
                           statistics.mean(filler_scores) + 0.3)

    def test_dedup_never_keeps_original_and_copy(self):
        for q in self.queries:
            kept = e.select_paragraphs(
                q.text, e.retrieve_chunks(q.text, self.chunks, top_n=5),
                "adaptive")
            ids = {p.pid for p in kept}
            self.assertFalse(any(p.duplicate_of in ids for p in kept))

    def test_unknown_strategy_rejected(self):
        with self.assertRaises(ValueError):
            e.select_paragraphs("x", self.chunks[:1], "bogus")


class TestExperiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.queries, cls.chunks, _ = e.build_corpus()
        cls.results = {s: e.evaluate(s, cls.queries, cls.chunks)
                       for s in ("none", "topk", "fixed", "adaptive")}

    def test_filtering_preserves_retrieved_gold_recall(self):
        base = self.results["none"]["gold_recall"]
        for strategy in ("topk", "fixed", "adaptive"):
            self.assertAlmostEqual(self.results[strategy]["gold_recall"], base)

    def test_adaptive_is_smallest_prompt(self):
        sizes = {s: r["mean_tokens"] for s, r in self.results.items()}
        self.assertEqual(min(sizes, key=sizes.get), "adaptive")
        self.assertLess(sizes["adaptive"], 0.15 * sizes["none"])

    def test_adaptive_precision_beats_unfiltered(self):
        self.assertGreater(self.results["adaptive"]["precision"],
                           5 * self.results["none"]["precision"])


if __name__ == "__main__":
    unittest.main()
