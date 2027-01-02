"""Tests for the RAGossip membership-inference miniature (stdlib only)."""

import random
import unittest

from ragossip_membership import (
    answer,
    attack_score,
    auroc,
    make_corpus,
    question_for,
    retrieve,
    run_attack,
)


class CorpusTests(unittest.TestCase):
    def test_membership_is_balanced(self):
        docs = make_corpus()
        self.assertEqual(len(docs), 80)
        self.assertEqual(sum(d.member for d in docs), 40)

    def test_facts_are_unique_across_corpus(self):
        docs = make_corpus()
        all_facts = [f for d in docs for f in d.facts]
        self.assertEqual(len(all_facts), len(set(all_facts)))

    def test_corpus_is_deterministic(self):
        self.assertEqual(make_corpus(), make_corpus())


class RetrievalAndAnswerTests(unittest.TestCase):
    def setUp(self):
        self.docs = make_corpus()
        self.index = [d for d in self.docs if d.member]

    def test_retrieval_only_returns_indexed_documents(self):
        for doc in self.docs:
            found = retrieve(question_for(doc), self.index)
            self.assertTrue(found.member)

    def test_answer_never_contains_nonmember_facts(self):
        rng = random.Random(1)
        for doc in self.docs:
            if doc.member:
                continue
            response = answer(question_for(doc), self.index, rng)
            for fact in doc.facts:
                self.assertNotIn(fact, response)

    def test_fact_cap_limits_stated_facts(self):
        rng = random.Random(2)
        member = self.index[0]
        response = answer(question_for(member), self.index, rng,
                          fact_cap=2, inclusion_p=1.0)
        stated = sum(1 for f in member.facts if f in response)
        self.assertLessEqual(stated, 2)

    def test_redaction_removes_values_but_keeps_categories(self):
        rng = random.Random(3)
        member = self.index[0]
        response = answer(question_for(member), self.index, rng,
                          redact=True, inclusion_p=1.0)
        for fact in member.facts:
            self.assertNotIn(fact, response)
        self.assertIn(member.topic, response)


class AttackTests(unittest.TestCase):
    def test_auroc_perfect_and_chance(self):
        self.assertEqual(auroc([0.9, 0.8, 0.1, 0.2],
                               [True, True, False, False]), 1.0)
        self.assertEqual(auroc([0.5, 0.5], [True, False]), 0.5)

    def test_score_rewards_recovered_facts(self):
        doc = make_corpus()[0]
        question = question_for(doc)
        full = " ".join(doc.facts)
        empty = "nothing specific here"
        self.assertGreater(attack_score(full, doc, question),
                           attack_score(empty, doc, question))

    def test_undefended_attack_separates_membership(self):
        result = run_attack(make_corpus())
        self.assertGreater(result["auroc"], 0.95)
        self.assertGreater(result["mean_member_score"],
                           result["mean_nonmember_score"] + 0.3)

    def test_redaction_kills_signal_and_usefulness(self):
        docs = make_corpus()
        defended = run_attack(docs, redact=True)
        self.assertLess(defended["auroc"], 0.75)
        self.assertEqual(defended["useful_facts_per_answer"], 0.0)

    def test_capping_reduces_usefulness_monotonically(self):
        docs = make_corpus()
        open_result = run_attack(docs)
        capped = run_attack(docs, fact_cap=1)
        self.assertLess(capped["useful_facts_per_answer"],
                        open_result["useful_facts_per_answer"])


if __name__ == "__main__":
    unittest.main()
