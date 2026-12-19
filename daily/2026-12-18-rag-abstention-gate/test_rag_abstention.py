"""Tests for the RAG abstention miniature."""

import unittest

from rag_abstention import (
    DRUGS,
    ConceptRetriever,
    TfidfRetriever,
    build_corpus,
    evaluate,
    run_all,
    supported,
    tokenise,
)


class CorpusTest(unittest.TestCase):
    def setUp(self):
        self.passages, self.questions = build_corpus()

    def test_counts(self):
        self.assertEqual(len(self.passages), 40)
        self.assertEqual(
            sum(1 for q in self.questions if q.gold_pid is not None), 40)
        self.assertEqual(
            sum(1 for q in self.questions if q.gold_pid is None), 20)

    def test_held_out_partners_absent_from_corpus(self):
        corpus_tokens = set()
        for passage in self.passages:
            corpus_tokens.update(tokenise(passage.text))
        for *_, partner in DRUGS:
            self.assertNotIn(partner, corpus_tokens)

    def test_no_passage_supports_an_interaction_answer(self):
        for q in self.questions:
            if q.gold_pid is None:
                for passage in self.passages:
                    self.assertFalse(supported(q, passage))


class BehaviourTest(unittest.TestCase):
    def setUp(self):
        self.passages, self.questions = build_corpus()
        self.results = {(r.retriever, r.policy): r
                        for r in run_all(threshold=0.50)}

    def test_both_retrievers_answer_answerable_questions(self):
        for res in self.results.values():
            self.assertEqual(res.accuracy, 1.0)

    def test_dense_false_answers_more_than_sparse_score_only(self):
        sparse = self.results[("sparse TF-IDF", "score-only gate")]
        dense = self.results[("dense concepts", "score-only gate")]
        self.assertEqual(sparse.false_answer_rate, 0.55)
        self.assertEqual(dense.false_answer_rate, 1.0)
        self.assertGreater(dense.false_answer_rate,
                           sparse.false_answer_rate)

    def test_support_gate_removes_false_answers_keeps_accuracy(self):
        for name in ("sparse TF-IDF", "dense concepts"):
            gated = self.results[(name, "support gate")]
            self.assertEqual(gated.false_answer_rate, 0.0)
            self.assertEqual(gated.accuracy, 1.0)
            self.assertEqual(gated.abstain_rate_answerable, 0.0)

    def test_threshold_tightening_trades_accuracy_on_sparse(self):
        sparse = TfidfRetriever(self.passages)
        loose = evaluate(sparse, "sparse", self.questions, 0.50, False)
        tight = evaluate(sparse, "sparse", self.questions, 0.60, False)
        self.assertLess(tight.false_answer_rate, loose.false_answer_rate)
        self.assertLess(tight.accuracy, loose.accuracy)

    def test_dense_still_false_answers_at_tight_threshold(self):
        dense = ConceptRetriever(self.passages)
        res = evaluate(dense, "dense", self.questions, 0.55, False)
        self.assertEqual(res.accuracy, 1.0)
        self.assertEqual(res.false_answer_rate, 1.0)


if __name__ == "__main__":
    unittest.main()
