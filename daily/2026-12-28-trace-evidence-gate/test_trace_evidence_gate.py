"""Tests for the TRACE-style evidence gate miniature."""

import unittest

from trace_evidence_gate import (
    Claim,
    ClaimType,
    Evidence,
    build_synthetic,
    conventional_rag,
    direct_generation,
    metrics,
    trace_gate,
)

EVIDENCE = {
    "e1": Evidence("e1", "A: 10 turns", {"speaker": "A", "turns": 10,
                                         "questions": 3}),
    "e2": Evidence("e2", "B: 10 turns", {"speaker": "B", "turns": 10,
                                         "questions": 1}),
}


def fact(cid, value, ids=("e1",), supported=True):
    return Claim(cid, "claim", ClaimType.FACT, ids, "turns", value,
                 supported=supported)


class GateTests(unittest.TestCase):
    def test_correct_fact_retained(self):
        result = trace_gate([fact("c1", 10)], EVIDENCE)
        self.assertEqual([c.claim_id for c in result.retained], ["c1"])

    def test_misstated_fact_dropped_despite_citation(self):
        result = trace_gate([fact("c1", 15, supported=False)], EVIDENCE)
        self.assertEqual(result.retained, [])
        self.assertEqual(result.dropped[0][1], "fact value not in evidence")

    def test_missing_evidence_dropped(self):
        result = trace_gate([fact("c1", 10, ids=("nope",))], EVIDENCE)
        self.assertEqual(result.retained, [])

    def test_uncited_claim_dropped(self):
        result = trace_gate([fact("c1", 10, ids=())], EVIDENCE)
        self.assertEqual(result.retained, [])

    def test_derived_claim_recomputed(self):
        good = Claim("d1", "share", ClaimType.DERIVED, ("e1", "e2"),
                     rule="participation_share", asserted=0.5, supported=True)
        bad = Claim("d2", "share", ClaimType.DERIVED, ("e1", "e2"),
                    rule="participation_share", asserted=0.9, supported=False)
        result = trace_gate([good, bad], EVIDENCE)
        self.assertEqual([c.claim_id for c in result.retained], ["d1"])

    def test_unknown_rule_fails_closed(self):
        claim = Claim("d1", "x", ClaimType.DERIVED, ("e1",),
                      rule="vibes", asserted=True)
        result = trace_gate([claim], EVIDENCE)
        self.assertEqual(result.retained, [])
        self.assertEqual(result.dropped[0][1], "unknown derivation rule")

    def test_interpretive_goes_to_review_never_retained(self):
        claim = Claim("i1", "disengaged", ClaimType.INTERPRETIVE,
                      ("e1", "e2"))
        result = trace_gate([claim], EVIDENCE)
        self.assertEqual(result.retained, [])
        self.assertEqual([c.claim_id for c in result.review_queue], ["i1"])

    def test_interpretive_without_evidence_dropped_not_reviewed(self):
        claim = Claim("i1", "disengaged", ClaimType.INTERPRETIVE, ())
        result = trace_gate([claim], EVIDENCE)
        self.assertEqual(result.review_queue, [])
        self.assertEqual(len(result.dropped), 1)


class StrategyComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.claims, cls.evidence = build_synthetic()

    def test_synthetic_shape(self):
        self.assertEqual(len(self.claims), 105)
        self.assertEqual(len(self.evidence), 45)

    def test_trace_gate_has_zero_unsupported_and_full_traceability(self):
        m = metrics(trace_gate(self.claims, self.evidence), len(self.claims))
        self.assertEqual(m["unsupported_claim_rate"], 0.0)
        self.assertEqual(m["evidence_traceability_rate"], 1.0)
        self.assertEqual(m["fact_consistency_rate"], 1.0)

    def test_conventional_rag_keeps_misstated_and_interpretive(self):
        # Citations alone cannot catch a wrong number or a judgement
        # dressed as a finding, so unsupported claims survive.
        m = metrics(conventional_rag(self.claims, self.evidence),
                    len(self.claims))
        self.assertGreater(m["unsupported_claim_rate"], 0.4)

    def test_direct_generation_is_worst_on_unsupported(self):
        direct = metrics(direct_generation(self.claims, self.evidence),
                         len(self.claims))
        rag = metrics(conventional_rag(self.claims, self.evidence),
                      len(self.claims))
        self.assertGreater(direct["unsupported_claim_rate"],
                           rag["unsupported_claim_rate"])
        self.assertLess(direct["evidence_traceability_rate"], 1.0)

    def test_gate_retains_less_but_reviews_interpretive(self):
        gate = trace_gate(self.claims, self.evidence)
        m = metrics(gate, len(self.claims))
        self.assertAlmostEqual(m["retention_rate"], 45 / 105)
        self.assertEqual(len(gate.review_queue), 15)

    def test_deterministic(self):
        claims2, evidence2 = build_synthetic()
        self.assertEqual([c.claim_id for c in claims2],
                         [c.claim_id for c in self.claims])
        self.assertEqual(evidence2["s0-A"].attributes,
                         self.evidence["s0-A"].attributes)


if __name__ == "__main__":
    unittest.main()
