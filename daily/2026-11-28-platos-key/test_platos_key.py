"""Tests for the Plato's Key miniature. Run: python3 -m pytest -q (or unittest)."""
import unittest

import numpy as np

import platos_key as pk


class TestKey(unittest.TestCase):
    def test_rotation_is_orthogonal(self):
        _, ha, hb = pk.build_models()
        r, s = pk.learn_key(ha[:200], hb[:200])
        np.testing.assert_allclose(r.T @ r, np.eye(pk.DIM), atol=1e-8)
        self.assertGreater(s, 0.0)

    def test_noiseless_key_recovers_exact_rotation(self):
        rng = np.random.default_rng(0)
        z = rng.standard_normal((300, pk.DIM))
        qa = pk.random_orthogonal(pk.DIM, rng)
        qb = pk.random_orthogonal(pk.DIM, rng)
        ha, hb = z @ qa, z @ qb
        r, s = pk.learn_key(ha, hb)
        moved = s * (ha @ r)
        np.testing.assert_allclose(moved, hb, atol=1e-8)

    def test_transfer_beats_raw_baseline_by_wide_margin(self):
        res = pk.run_experiment()
        self.assertGreater(res["cross_transfer"], 0.40)
        self.assertLess(res["raw_baseline"], 0.02)
        self.assertGreater(res["cross_transfer"], 20 * max(res["raw_baseline"], 0.001))

    def test_transfer_below_self_ceiling(self):
        res = pk.run_experiment()
        self.assertLess(res["cross_transfer"], res["self_ceiling"])
        self.assertGreater(res["ratio_of_ceiling"], 0.4)
        self.assertLess(res["ratio_of_ceiling"], 0.9)

    def test_more_anchors_do_not_hurt(self):
        res = pk.run_experiment()
        self.assertGreater(res["sweep"][2000], res["sweep"][25])
        self.assertGreater(res["sweep"][400], res["sweep"][25])

    def test_dark_memory_rescue_is_real_but_partial(self):
        res = pk.run_experiment()
        self.assertGreater(res["dark_rescued"], 0)
        self.assertLess(res["dark_rescue_rate"], 1.0)
        self.assertGreater(res["dark_failed_self"], 150)


if __name__ == "__main__":
    unittest.main()
