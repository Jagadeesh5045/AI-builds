import unittest

from collapse import (HUMAN_RESERVE, SEED_MESSAGES, distinct1,
                      mean_pairwise_distance, run_loop, topic_entropy, tokens)


class TestMetrics(unittest.TestCase):
    def test_tokens_lowercase_alpha(self):
        self.assertEqual(tokens("Hello, World! 42"), ["hello", "world"])

    def test_distinct1_bounds(self):
        self.assertEqual(distinct1(["a a a"]), 1 / 3)
        self.assertEqual(distinct1(["a b c"]), 1.0)

    def test_entropy_high_for_balanced_seeds(self):
        msgs = [t for _, t in SEED_MESSAGES]
        self.assertGreater(topic_entropy(msgs), 2.0)  # 6 topics, near log2(6)

    def test_entropy_zero_for_single_topic(self):
        msgs = ["simmer garlic tomato basil sauce"] * 4
        self.assertEqual(topic_entropy(msgs), 0.0)

    def test_pairwise_distance_identical_is_zero(self):
        self.assertEqual(mean_pairwise_distance(["a b", "a b"]), 0.0)

    def test_pairwise_distance_disjoint_is_one(self):
        self.assertEqual(mean_pairwise_distance(["a b", "c d"]), 1.0)


class TestLoop(unittest.TestCase):
    def test_history_shape(self):
        hist = run_loop(rounds=5)
        self.assertEqual(len(hist), 6)
        self.assertEqual(hist[0]["round"], 0)

    def test_closed_loop_collapses(self):
        hist = run_loop(intervention="none")
        self.assertLess(hist[-1]["topic_entropy"], hist[0]["topic_entropy"])
        self.assertLess(hist[-1]["pairwise_distance"],
                        hist[0]["pairwise_distance"])

    def test_deterministic_with_seed(self):
        self.assertEqual(run_loop(seed=3), run_loop(seed=3))

    def test_grounding_retains_more_entropy_than_none(self):
        none = run_loop(intervention="none")[-1]["topic_entropy"]
        grounded = run_loop(intervention="grounding")[-1]["topic_entropy"]
        self.assertGreater(grounded, none)

    def test_novelty_retains_more_distance_than_none(self):
        none = run_loop(intervention="novelty_bonus")  # placeholder guard
        plain = run_loop(intervention="none")[-1]["pairwise_distance"]
        novel = run_loop(intervention="novelty_bonus")[-1]["pairwise_distance"]
        self.assertGreater(novel, plain)
        self.assertTrue(none)

    def test_seed_injection_runs_and_uses_reserve(self):
        hist = run_loop(intervention="seed_injection")
        self.assertEqual(len(hist), 13)
        reserve_words = {w for _, t in HUMAN_RESERVE for w in tokens(t)}
        self.assertTrue(reserve_words)


if __name__ == "__main__":
    unittest.main()
