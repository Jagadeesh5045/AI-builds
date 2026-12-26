"""Tests for the dual-index triplet retrieval miniature."""

import unittest

from dual_index_triplet_rag import (
    CONTROL_QUERIES,
    CORPUS,
    QUERIES,
    BM25Index,
    Document,
    dual_evidence,
    dual_ranking,
    evaluate,
    inline_index,
    rankings,
    text_index,
    tokenise,
    triplet_index,
    verbalise,
)


class TestTokeniseAndVerbalise(unittest.TestCase):
    def test_tokenise_lowercases_and_drops_stopwords(self):
        self.assertEqual(tokenise("Which plan supports SAML?"),
                         ["plan", "supports", "saml"])

    def test_verbalise_expands_relation_underscores(self):
        self.assertEqual(
            verbalise(("enterprise plan", "supports", "SAML sign-on")),
            "enterprise plan supports SAML sign-on")


class TestBM25(unittest.TestCase):
    def test_exact_short_record_beats_long_partial_match(self):
        index = BM25Index([
            ("short", "saml single sign-on"),
            ("long", "saml " + "filler words about other topics " * 20),
        ])
        self.assertEqual(index.ranking("saml single sign-on")[0], "short")

    def test_unknown_term_scores_zero_everywhere(self):
        index = BM25Index([("a", "alpha beta"), ("b", "gamma delta")])
        self.assertEqual(set(index.scores("nonexistent").values()), {0.0})

    def test_ranking_is_deterministic_on_ties(self):
        index = BM25Index([("b", "same text"), ("a", "same text")])
        self.assertEqual(index.ranking("same"), ["a", "b"])


class TestDeliveryForms(unittest.TestCase):
    def test_inline_and_dual_index_the_same_tokens(self):
        inline = inline_index(CORPUS).total_tokens
        dual = (text_index(CORPUS).total_tokens
                + triplet_index(CORPUS).total_tokens)
        self.assertEqual(inline, dual)

    def test_triplet_records_are_much_shorter_than_inline_bodies(self):
        self.assertLess(triplet_index(CORPUS).avg_len,
                        inline_index(CORPUS).avg_len / 4)

    def test_dual_ranking_has_no_duplicate_documents(self):
        for query, _ in QUERIES:
            ranking = dual_ranking(CORPUS, query)
            self.assertEqual(len(ranking), len(set(ranking)))
            self.assertEqual(len(ranking), len(CORPUS))

    def test_every_gold_document_exists(self):
        ids = {d.doc_id for d in CORPUS}
        for _, gold in QUERIES + CONTROL_QUERIES:
            self.assertIn(gold, ids)


class TestMeasuredBehaviour(unittest.TestCase):
    def test_dual_beats_text_only_on_relation_queries(self):
        summary = evaluate(CORPUS, QUERIES)
        self.assertGreater(summary["dual"]["recall@1"],
                           summary["text-only"]["recall@1"])
        self.assertGreater(summary["dual"]["mrr"],
                           summary["text-only"]["mrr"])

    def test_dual_at_least_matches_inline_on_relation_queries(self):
        summary = evaluate(CORPUS, QUERIES)
        self.assertGreaterEqual(summary["dual"]["recall@1"],
                                summary["inline"]["recall@1"])
        self.assertGreaterEqual(summary["dual"]["mrr"],
                                summary["inline"]["mrr"])

    def test_second_index_does_not_hurt_body_worded_queries(self):
        summary = evaluate(CORPUS, CONTROL_QUERIES)
        self.assertEqual(summary["dual"]["recall@1"], 1.0)
        self.assertEqual(summary["text-only"]["recall@1"], 1.0)

    def test_saml_query_is_lifted_by_its_triplet(self):
        query, gold = QUERIES[0]
        result = rankings(CORPUS, query)
        self.assertGreater(result["text-only"].index(gold), 0)
        self.assertEqual(result["dual"][0], gold)

    def test_dual_evidence_names_the_matching_triplet(self):
        doc_id, triplet, body_rank, triplet_rank = dual_evidence(
            CORPUS, QUERIES[0][0])[0]
        self.assertEqual(doc_id, "enterprise-security")
        self.assertIn("SAML single sign-on", triplet)
        self.assertEqual(triplet_rank, 1)
        self.assertGreater(body_rank, triplet_rank)

    def test_dual_works_on_a_minimal_corpus(self):
        corpus = [
            Document("a", "Alpha", "general words about the product",
                     [("alpha plan", "supports", "saml sign-on")]),
            Document("b", "Beta", "saml sign-on mentioned in passing here",
                     [("beta plan", "supports", "email login")]),
        ]
        self.assertEqual(
            dual_ranking(corpus, "alpha plan supports saml sign-on")[0],
            "a")


if __name__ == "__main__":
    unittest.main()
