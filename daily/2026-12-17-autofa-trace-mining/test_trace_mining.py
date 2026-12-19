import unittest

from trace_mining import (Check, Pattern, Step, Trace, apply_fixes,
                          evaluate_checks, generate_traces, make_checks,
                          mine_patterns)


def trace(tid, tokens, success, mode=None):
    steps = tuple(Step(*tok.split(":")) for tok in tokens)
    return Trace(tid, steps, success, mode)


class TestMining(unittest.TestCase):
    def test_confidence_and_lift_math(self):
        traces = (
            [trace(f"f{i}", ["plan:ok", "search:empty", "search:empty",
                              "give_up:error"], False) for i in range(8)]
            + [trace(f"s{i}", ["plan:ok", "search:empty", "reformulate:ok",
                               "answer:ok"], True) for i in range(8)]
            + [trace(f"h{i}", ["plan:ok", "search:ok", "answer:ok"], True)
               for i in range(16)]
        )
        patterns = mine_patterns(traces, min_support=5, min_confidence=0.7)
        loop = [p for p in patterns
                if p.sequence == ("search:empty", "search:empty")]
        self.assertEqual(len(loop), 1)
        p = loop[0]
        self.assertEqual((p.support, p.fail_support), (8, 8))
        self.assertEqual(p.confidence, 1.0)
        # base failure rate 8/32 = 0.25, so lift is exactly 4x
        self.assertAlmostEqual(p.lift, 4.0)
        self.assertEqual(p.fail_coverage, 1.0)

    def test_single_bad_step_with_recovery_is_not_mined(self):
        # search:empty followed by reformulate always succeeds: the
        # sequence, not the step, is the signature.
        traces = generate_traces(n=400, seed=17)
        patterns = mine_patterns(traces)
        for p in patterns:
            self.assertNotIn("reformulate:ok", p.sequence)
            self.assertNotIn("auth:refresh", p.sequence)
            self.assertNotIn("upload:chunked", p.sequence)

    def test_recovers_all_three_planted_modes(self):
        traces = generate_traces(n=400, seed=17)
        patterns = mine_patterns(traces)
        sequences = [p.sequence for p in patterns]
        self.assertTrue(any(set(s) == {"search:empty"} for s in sequences))
        self.assertIn(("api:auth_expired", "api:auth_expired"), sequences)
        self.assertIn(("upload:timeout", "upload:timeout"), sequences)
        for p in patterns:
            self.assertGreaterEqual(p.confidence, 0.7)
            self.assertGreater(p.lift, 1.5)

    def test_near_duplicate_patterns_deduped(self):
        # The empty-search 3-gram and its sub-2-gram cover the same
        # failing traces; only one should survive.
        traces = generate_traces(n=400, seed=17)
        patterns = mine_patterns(traces)
        empty_patterns = [p for p in patterns
                          if set(p.sequence) == {"search:empty"}]
        self.assertEqual(len(empty_patterns), 1)

    def test_empty_and_all_success_inputs(self):
        self.assertEqual(mine_patterns([]), [])
        ok = [trace("a", ["plan:ok", "answer:ok"], True)]
        self.assertEqual(mine_patterns(ok), [])


class TestChecks(unittest.TestCase):
    def _check(self, sequence):
        pattern = Pattern(sequence=sequence, support=10, fail_support=9,
                          confidence=0.9, lift=3.0, fail_coverage=0.5)
        return Check(name="check_01", pattern=pattern)

    def test_fires_only_on_contiguous_match(self):
        check = self._check(("search:empty", "search:empty"))
        loop = trace("a", ["plan:ok", "search:empty", "search:empty"], False)
        split = trace("b", ["search:empty", "reformulate:ok",
                            "search:empty"], True)
        self.assertTrue(check.fires(loop))
        self.assertFalse(check.fires(split))

    def test_evaluate_precision_recall(self):
        traces = generate_traces(n=400, seed=17)
        checks = make_checks(mine_patterns(traces))
        result = evaluate_checks(checks, traces)
        self.assertGreater(result["precision"], 0.9)
        # Recall is capped by the signature-less noise failures.
        self.assertGreater(result["recall"], 0.8)
        self.assertLess(result["recall"], 1.0)
        self.assertEqual(result["tp"] + result["fn"],
                         sum(1 for t in traces if not t.success))

    def test_checks_go_quiet_after_fixes(self):
        traces = generate_traces(n=400, seed=17)
        checks = make_checks(mine_patterns(traces))
        after = evaluate_checks(checks, apply_fixes(traces))
        self.assertEqual(sum(c["fired"] for c in after["per_check"]), 0)
        remaining = [t for t in apply_fixes(traces) if not t.success]
        self.assertTrue(all(t.failure_mode == "noise" for t in remaining))

    def test_generator_is_deterministic(self):
        a = generate_traces(n=50, seed=17)
        b = generate_traces(n=50, seed=17)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
