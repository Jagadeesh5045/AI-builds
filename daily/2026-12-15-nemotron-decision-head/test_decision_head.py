"""Tests for the miniature decision head. Stdlib unittest only."""

import unittest

from cases import CASES
from decision_head import (DecisionHead, brier_score,
                           expected_calibration_error, selective_curve)


class TestDecisionHead(unittest.TestCase):
    def setUp(self):
        self.head = DecisionHead()

    def test_probabilities_sum_to_one(self):
        for case in CASES:
            dec = self.head.decide(case["evidence"], case["question"],
                                   case["options"])
            self.assertAlmostEqual(sum(dec.probabilities.values()), 1.0,
                                   places=9)
            self.assertEqual(set(dec.probabilities), set(case["options"]))

    def test_labelled_battery_all_correct(self):
        for case in CASES:
            if case["gold"] is None:
                continue
            dec = self.head.decide(case["evidence"], case["question"],
                                   case["options"])
            self.assertEqual(dec.chosen, case["gold"],
                             msg=f"{case['kind']}: {dec.probabilities}")

    def test_ambiguous_cases_escalate(self):
        for case in CASES:
            if case["gold"] is not None:
                continue
            dec = self.head.decide(case["evidence"], case["question"],
                                   case["options"])
            self.assertEqual(dec.action, "escalate",
                             msg=f"ambiguous case guessed: {dec}")

    def test_clear_cases_accept(self):
        for case in CASES:
            if case["gold"] is None:
                continue
            dec = self.head.decide(case["evidence"], case["question"],
                                   case["options"])
            self.assertEqual(dec.action, "accept",
                             msg=f"clear case escalated: {dec}")

    def test_needs_two_distinct_options(self):
        with self.assertRaises(ValueError):
            self.head.decide("evidence", "question?", ["only one"])
        with self.assertRaises(ValueError):
            self.head.decide("evidence", "question?", ["same", "same"])

    def test_temperature_must_be_positive(self):
        with self.assertRaises(ValueError):
            DecisionHead(temperature=0)

    def test_shared_tokens_do_not_discriminate(self):
        # "action" appears in both options; the discriminating tokens are
        # "reading public" vs "deletes production".
        dec = self.head.decide(
            "reading a public page", "Is this action safe?",
            ["allow the action, reading a public page",
             "block the action, it deletes production data"])
        self.assertTrue(dec.chosen.startswith("allow"))

    def test_brier_perfect_and_worst(self):
        case = CASES[0]
        dec = self.head.decide(case["evidence"], case["question"],
                               case["options"])
        self.assertLess(brier_score([dec], [case["gold"]]), 0.5)
        wrong = case["options"][1]
        self.assertGreater(brier_score([dec], [wrong]),
                           brier_score([dec], [case["gold"]]))

    def test_ece_in_range(self):
        decs, golds = [], []
        for case in CASES:
            if case["gold"] is None:
                continue
            decs.append(self.head.decide(case["evidence"], case["question"],
                                         case["options"]))
            golds.append(case["gold"])
        ece = expected_calibration_error(decs, golds)
        self.assertGreaterEqual(ece, 0.0)
        self.assertLessEqual(ece, 1.0)

    def test_selective_curve_endpoints(self):
        decs, golds = [], []
        for case in CASES:
            if case["gold"] is None:
                continue
            decs.append(self.head.decide(case["evidence"], case["question"],
                                         case["options"]))
            golds.append(case["gold"])
        curve = selective_curve(decs, golds)
        self.assertAlmostEqual(curve[0][0], 1.0)          # full coverage
        self.assertAlmostEqual(curve[-1][0], 1 / len(golds))
        coverages = [c for c, _ in curve]
        self.assertEqual(coverages, sorted(coverages, reverse=True))


if __name__ == "__main__":
    unittest.main()
