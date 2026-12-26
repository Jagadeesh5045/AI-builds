"""Tests for the BayesianRAG miniature. Run: python3 -m unittest -v"""

import random
import unittest

from bayesian_rag import (
    Node,
    Question,
    community_coherence,
    expected_belief_after,
    expected_posterior_improvement,
    fresh_copy,
    make_question,
    root_posterior,
    run_experiment,
    run_strategy,
)


def hop(name, belief, contribution=1.0, confidence=0.5, community="payments"):
    return Node(name, community, belief=belief, contribution=contribution,
                local_confidence=confidence, ceiling=0.95, is_gold_hop=True)


def distractor(name, belief=0.9, confidence=0.99, community="shipping"):
    return Node(name, community, belief=belief, contribution=0.0,
                local_confidence=confidence, ceiling=0.95, is_gold_hop=False)


class TestRootPosterior(unittest.TestCase):
    def test_bottleneck_caps_the_root(self):
        nodes = [hop("a", 0.99), hop("b", 0.99), hop("c", 0.10)]
        self.assertLess(root_posterior(nodes), 0.55)

    def test_distractors_do_not_enter_the_root(self):
        base = [hop("a", 0.8), hop("b", 0.6)]
        with_distractor = base + [distractor("d", belief=0.99)]
        self.assertAlmostEqual(
            root_posterior(base), root_posterior(with_distractor), places=12
        )

    def test_raising_any_hop_raises_the_root(self):
        nodes = [hop("a", 0.8), hop("b", 0.4)]
        before = root_posterior(nodes)
        nodes[1].belief = 0.9
        self.assertGreater(root_posterior(nodes), before)

    def test_higher_contribution_hop_matters_more(self):
        low_weight = [hop("a", 0.9, contribution=0.2), hop("b", 0.3, contribution=1.0)]
        high_weight = [hop("a", 0.9, contribution=1.0), hop("b", 0.3, contribution=0.2)]
        self.assertLess(root_posterior(low_weight), root_posterior(high_weight))


class TestExpectedPosteriorImprovement(unittest.TestCase):
    def setUp(self):
        self.question = Question(
            root="q", community="payments",
            nodes=[
                hop("confident", 0.92, confidence=0.88),
                hop("bottleneck", 0.25, contribution=1.5, confidence=0.52),
                distractor("shiny", belief=0.9, confidence=0.99),
            ],
        )

    def test_distractor_epi_is_small_next_to_the_bottleneck(self):
        shiny = self.question.nodes[2]
        shiny.estimated_contribution = 0.15
        bottleneck = self.question.nodes[1]
        self.assertLess(
            expected_posterior_improvement(self.question, shiny),
            0.25 * expected_posterior_improvement(self.question, bottleneck),
        )

    def test_bottleneck_beats_confident_hop(self):
        confident, bottleneck = self.question.nodes[0], self.question.nodes[1]
        self.assertGreater(
            expected_posterior_improvement(self.question, bottleneck),
            expected_posterior_improvement(self.question, confident),
        )

    def test_epi_does_not_mutate_belief(self):
        bottleneck = self.question.nodes[1]
        expected_posterior_improvement(self.question, bottleneck)
        self.assertEqual(bottleneck.belief, 0.25)

    def test_community_coherence_discounts_expected_belief(self):
        same = hop("same", 0.4, confidence=0.8, community="payments")
        cross = hop("cross", 0.4, confidence=0.8, community="shipping")
        self.assertGreater(community_coherence(self.question, same),
                           community_coherence(self.question, cross))
        self.assertGreater(expected_belief_after(self.question, same),
                           expected_belief_after(self.question, cross))


class TestStrategies(unittest.TestCase):
    def test_greedy_picks_the_shiny_distractor_first(self):
        question = make_question(random.Random(7), 0)
        result = run_strategy(question, budget=1, strategy="greedy")
        self.assertIn("distractor", result["picked"][0])

    def test_epi_rarely_wastes_budget_on_distractors(self):
        rng = random.Random(11)
        wasted = sum(
            run_strategy(make_question(rng, i), budget=3, strategy="epi")["wasted"]
            for i in range(20)
        )
        self.assertLessEqual(wasted, 3)

    def test_budget_is_respected(self):
        question = make_question(random.Random(3), 1)
        result = run_strategy(question, budget=2, strategy="epi")
        self.assertEqual(len(result["picked"]), 2)

    def test_both_strategies_start_from_identical_beliefs(self):
        question = make_question(random.Random(5), 2)
        copy_a, copy_b = fresh_copy(question), fresh_copy(question)
        self.assertAlmostEqual(root_posterior(copy_a.nodes),
                               root_posterior(copy_b.nodes), places=12)
        run_strategy(copy_a, budget=2, strategy="greedy")
        self.assertAlmostEqual(root_posterior(copy_b.nodes),
                               root_posterior(question.nodes), places=12)

    def test_unknown_strategy_is_rejected(self):
        question = make_question(random.Random(1), 0)
        with self.assertRaises(ValueError):
            run_strategy(question, budget=1, strategy="random")


class TestExperiment(unittest.TestCase):
    def test_epi_beats_greedy_on_the_seeded_suite(self):
        results = run_experiment()
        self.assertGreater(results["epi"]["mean_root_posterior"],
                           results["greedy"]["mean_root_posterior"])
        self.assertGreater(results["epi"]["gold_selected"],
                           results["greedy"]["gold_selected"])
        self.assertLess(results["epi"]["wasted"], results["greedy"]["wasted"])
        self.assertGreater(results["greedy"]["wasted"], 0)

    def test_experiment_is_deterministic(self):
        self.assertEqual(run_experiment(), run_experiment())


if __name__ == "__main__":
    unittest.main()
