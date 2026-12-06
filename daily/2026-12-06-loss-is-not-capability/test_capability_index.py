import unittest

from capability_index import composite_index, default_runs, evaluate, spearman


class TestLossIsNotCapability(unittest.TestCase):
    def setUp(self):
        self.runs = {r.name: r for r in default_runs()}
        self.stats = evaluate(default_runs())

    def test_rl_raises_capability_at_same_loss(self):
        # RL happens after pretraining: identical loss, much higher capability.
        a, b = self.runs["base-mid"], self.runs["base-mid+RL"]
        self.assertAlmostEqual(a.pretraining_loss, b.pretraining_loss, places=9)
        self.assertGreater(b.capability - a.capability, 0.25)

    def test_loss_can_be_inflated_without_changing_capability(self):
        honest, gamed = self.runs["honest-strong"], self.runs["gamed-strong"]
        self.assertAlmostEqual(honest.capability, gamed.capability, places=9)
        self.assertGreater(gamed.pretraining_loss, honest.pretraining_loss + 0.2)

    def test_composite_index_tracks_capability_far_better_than_loss(self):
        self.assertGreater(self.stats["spearman_index_vs_capability"], 0.95)
        self.assertLess(self.stats["spearman_loss_vs_capability"],
                        self.stats["spearman_index_vs_capability"] - 0.3)

    def test_index_orders_paired_runs_correctly(self):
        for weak, strong in [("base-small", "base-small+RL"),
                             ("base-mid", "base-mid+RL"),
                             ("honest-weak", "honest-strong")]:
            self.assertGreater(composite_index(self.runs[strong]),
                               composite_index(self.runs[weak]))

    def test_spearman_perfect_and_reversed(self):
        self.assertAlmostEqual(spearman([1, 2, 3], [10, 20, 30]), 1.0)
        self.assertAlmostEqual(spearman([1, 2, 3], [30, 20, 10]), -1.0)

    def test_scores_are_bounded_and_deterministic(self):
        r = self.runs["base-large+RL"]
        self.assertEqual(composite_index(r), composite_index(r))
        self.assertTrue(0.0 <= composite_index(r) <= 1.0)


if __name__ == "__main__":
    unittest.main()
