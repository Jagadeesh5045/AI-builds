"""Tests for the TAGGRAPH-style 5W memory retrieval miniature."""

import unittest
from datetime import date, timedelta

from taggraph_5w_memory import (
    BASE,
    Memory,
    Query,
    admit,
    build_store,
    demo_queries,
    evaluate,
    gold_ids,
    rank_score,
    retrieve_5w,
    retrieve_keyword,
    tokens,
)


def mem(mem_id="m1", body="Priya moved the clinic appointment booking.",
        who="Priya", what="appointment", when=date(2026, 11, 16),
        where="clinic", why="reschedule", extra=("week2",)):
    return Memory(mem_id, body, who, what, when, where, why, extra)


class AdmissionTests(unittest.TestCase):
    def test_matching_memory_admitted(self):
        rec = admit(mem(), Query("appointment", who="Priya", what="appointment"))
        self.assertTrue(rec.admitted)
        self.assertEqual(rec.stage, "admitted")

    def test_wrong_who_rejected_at_who_stage(self):
        rec = admit(mem(), Query("appointment", who="Marcus"))
        self.assertFalse(rec.admitted)
        self.assertEqual(rec.stage, "who")
        self.assertIn("Marcus", rec.reason)

    def test_outside_when_window_rejected(self):
        q = Query("x", when_from=date(2026, 12, 1), when_to=date(2026, 12, 7))
        rec = admit(mem(), q)
        self.assertFalse(rec.admitted)
        self.assertEqual(rec.stage, "when")

    def test_window_bounds_are_inclusive(self):
        q = Query("x", when_from=date(2026, 11, 16), when_to=date(2026, 11, 16))
        self.assertTrue(admit(mem(), q).admitted)

    def test_hierarchy_stops_at_coarsest_failure(self):
        # Wrong who AND wrong where: the trace must blame who, not where.
        rec = admit(mem(), Query("x", who="Tom", where="depot"))
        self.assertEqual(rec.stage, "who")

    def test_unconstrained_facets_admit(self):
        self.assertTrue(admit(mem(), Query("anything")).admitted)

    def test_missing_extra_tag_rejected(self):
        rec = admit(mem(), Query("x", extra=("week9",)))
        self.assertFalse(rec.admitted)
        self.assertEqual(rec.stage, "extra")
        self.assertIn("week9", rec.reason)


class PackingTests(unittest.TestCase):
    def test_budget_never_exceeded_and_bodies_whole(self):
        store = build_store()
        for q in demo_queries():
            packed, _ = retrieve_5w(store, q, budget_tokens=120)
            self.assertLessEqual(sum(m.size for m in packed), 120)
            for m in packed:  # packed body is the original, untruncated
                self.assertIn(m, store)

    def test_oversized_body_skipped_smaller_one_still_packed(self):
        big = mem("big", body=" ".join(["word"] * 50))
        small = mem("small", body="Priya clinic appointment.")
        packed, audit = retrieve_5w(
            [big, small], Query("Priya clinic appointment", who="Priya"),
            budget_tokens=10,
        )
        self.assertEqual([m.mem_id for m in packed], ["small"])
        big_rec = next(a for a in audit if a.mem_id == "big")
        self.assertIn("skipped whole", big_rec.pack_reason)

    def test_every_memory_has_an_audit_record(self):
        store = build_store()
        _, audit = retrieve_5w(store, demo_queries()[0], budget_tokens=220)
        self.assertEqual(len(audit), len(store))
        self.assertTrue(all(a.reason for a in audit))
        rejected = [a for a in audit if not a.admitted]
        self.assertTrue(all(a.stage != "admitted" for a in rejected))


class RetrievalQualityTests(unittest.TestCase):
    def test_5w_precision_and_recall_beat_keyword_baseline(self):
        store = build_store()
        rows = evaluate(store, demo_queries(), budget=220, k=5)
        for row in rows:
            self.assertEqual(row["precision_5w"], 1.0)
            self.assertEqual(row["recall_5w"], 1.0)
            self.assertLess(row["precision_keyword"], 1.0)

    def test_packed_set_equals_gold_when_budget_allows(self):
        store = build_store()
        for q in demo_queries():
            packed, _ = retrieve_5w(store, q, budget_tokens=10_000)
            self.assertEqual({m.mem_id for m in packed}, gold_ids(store, q))

    def test_keyword_baseline_returns_k(self):
        store = build_store()
        self.assertEqual(len(retrieve_keyword(store, demo_queries()[0], 5)), 5)

    def test_rank_score_rewards_tag_agreement(self):
        q = Query("clinic appointment", who="Priya", what="appointment",
                  where="clinic", why="reschedule")
        self.assertGreater(rank_score(mem(), q),
                           rank_score(mem(who="Tom", where="depot"), q))


class StoreTests(unittest.TestCase):
    def test_store_is_deterministic_and_sized(self):
        a, b = build_store(), build_store()
        self.assertEqual([m.mem_id for m in a], [m.mem_id for m in b])
        self.assertEqual(len(a), 4 * 4 * 6)  # people x topics x weeks

    def test_tokens_drop_stopwords(self):
        self.assertEqual(tokens("The clinic and the Lab"), ["clinic", "lab"])

    def test_demo_queries_have_nonempty_gold(self):
        store = build_store()
        for q in demo_queries():
            self.assertGreater(len(gold_ids(store, q)), 0)
            if q.when_from:
                self.assertGreaterEqual(q.when_from, BASE - timedelta(days=1))


if __name__ == "__main__":
    unittest.main()
