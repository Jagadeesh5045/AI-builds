"""Tests for the compaction-livelock miniature. Run: python3 -m pytest -q
(or plain unittest: python3 -m unittest test_compaction_livelock -v)
"""

import unittest

from compaction_livelock import (
    PI_FILES,
    PI_NEEDED,
    Governor,
    HarnessSizes,
    classify,
    min_trigger,
    pi_like_sizes,
    run_harness,
)


class TestOnsetLemma(unittest.TestCase):
    def test_pi_like_configuration_is_livelock(self):
        self.assertEqual(classify(pi_like_sizes(), 9000), "livelock")

    def test_small_working_set_survives(self):
        sizes = HarnessSizes(floor=2000, summary=1500, tail=6000,
                             trigger=10000)
        self.assertEqual(classify(sizes, 4500), "survives")

    def test_big_working_set_with_room_reloads(self):
        sizes = HarnessSizes(floor=2000, summary=1500, tail=6000,
                             trigger=13000)
        self.assertEqual(classify(sizes, 9000), "reloads")

    def test_min_trigger_is_floor_summary_working_set_growth(self):
        sizes = HarnessSizes(floor=2000, summary=1500, tail=6000,
                             trigger=9000, growth=500)
        self.assertEqual(min_trigger(sizes, 9000), 13000)

    def test_at_min_trigger_livelock_becomes_reloads(self):
        sizes = pi_like_sizes()
        raised = HarnessSizes(floor=sizes.floor, summary=sizes.summary,
                              tail=sizes.tail,
                              trigger=min_trigger(sizes, 9000))
        self.assertEqual(classify(raised, 9000), "reloads")

    def test_one_token_below_min_trigger_still_livelock(self):
        sizes = pi_like_sizes()
        raised = HarnessSizes(floor=sizes.floor, summary=sizes.summary,
                              tail=sizes.tail,
                              trigger=min_trigger(sizes, 9000) - 1)
        self.assertEqual(classify(raised, 9000), "livelock")


class TestHarnessSimulation(unittest.TestCase):
    def test_cooperative_script_never_writes_unguarded(self):
        result = run_harness(pi_like_sizes(), PI_FILES, PI_NEEDED,
                             max_steps=60)
        self.assertEqual(result.outcome, "livelock-capped")
        self.assertGreater(result.compactions, 10)
        # The eviction cycle rotates through all three files.
        self.assertEqual(set(result.evictions), {"a.py", "b.py", "c.py"})

    def test_governor_stops_the_loop_early(self):
        unguarded = run_harness(pi_like_sizes(), PI_FILES, PI_NEEDED,
                                max_steps=60)
        governed = run_harness(pi_like_sizes(), PI_FILES, PI_NEEDED,
                               governor=Governor(max_stale_epochs=3),
                               max_steps=60)
        self.assertEqual(governed.outcome, "governor-stop")
        self.assertLess(governed.tokens_forwarded,
                        unguarded.tokens_forwarded // 2)

    def test_governor_lets_a_healthy_run_finish(self):
        roomy = HarnessSizes(floor=2000, summary=1500, tail=6000,
                             trigger=10000)
        small = {"a.py": 1500, "b.py": 1500, "c.py": 1500}
        result = run_harness(roomy, small, PI_NEEDED,
                             governor=Governor(max_stale_epochs=3))
        self.assertEqual(result.outcome, "wrote")
        self.assertEqual(result.reads, 3)

    def test_pinning_the_working_set_fixes_it(self):
        result = run_harness(pi_like_sizes(), PI_FILES, PI_NEEDED,
                             pin_working_set=True)
        self.assertEqual(result.outcome, "wrote")
        self.assertEqual(result.reads, 3)

    def test_raising_trigger_to_minimum_fixes_it(self):
        sizes = pi_like_sizes()
        raised = HarnessSizes(floor=sizes.floor, summary=sizes.summary,
                              tail=sizes.tail,
                              trigger=min_trigger(sizes, 9000))
        result = run_harness(raised, PI_FILES, PI_NEEDED)
        self.assertEqual(result.outcome, "wrote")
        self.assertEqual(result.reads, 3)

    def test_reloads_case_finishes_after_one_reload(self):
        sizes = HarnessSizes(floor=2000, summary=1500, tail=6000,
                             trigger=13000)
        files = dict(PI_FILES, **{"history.log": 5000})
        result = run_harness(sizes, files, PI_NEEDED,
                             initial_visible=["history.log"])
        self.assertEqual(result.outcome, "wrote")
        self.assertEqual(result.compactions, 1)
        self.assertEqual(result.reads, 4)  # three files + one reload


if __name__ == "__main__":
    unittest.main()
