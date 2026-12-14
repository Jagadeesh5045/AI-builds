import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from service_desk.data import PRIORITIES, generate_tickets
from service_desk.kpis import build_db, headline, run_kpis
from service_desk.queries import QUERIES
from service_desk.report import render_report


class TestData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tickets = generate_tickets(days=60, seed=7)

    def test_deterministic(self):
        again = generate_tickets(days=60, seed=7)
        self.assertEqual(self.tickets, again)

    def test_ids_unique_and_sequential(self):
        ids = [t["ticket_id"] for t in self.tickets]
        self.assertEqual(ids, list(range(1, len(ids) + 1)))

    def test_priorities_valid(self):
        self.assertTrue(all(t["priority"] in PRIORITIES for t in self.tickets))

    def test_closed_tickets_have_resolution(self):
        for t in self.tickets:
            if t["status"] == "closed":
                self.assertIsNotNone(t["resolution_hours"])
                self.assertGreater(t["resolution_hours"], 0)

    def test_csat_in_range(self):
        for t in self.tickets:
            if t["csat"] is not None:
                self.assertIn(t["csat"], (1, 2, 3, 4, 5))


class TestKpis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conn = build_db(generate_tickets(days=180, seed=42))
        cls.kpis = run_kpis(cls.conn)
        cls.head = headline(cls.conn)

    def test_every_named_query_runs(self):
        self.assertEqual(set(self.kpis), set(QUERIES))
        for rows in self.kpis.values():
            self.assertTrue(rows)

    def test_breach_pct_between_0_and_100(self):
        pct = self.head["sla"]["breach_pct"]
        self.assertGreaterEqual(pct, 0)
        self.assertLessEqual(pct, 100)

    def test_volume_sums_to_total(self):
        total = sum(r["tickets"] for r in self.kpis["volume_by_month"])
        self.assertEqual(total, self.head["total_tickets"])

    def test_backlog_buckets_sum_to_open(self):
        b = self.head["backlog"]
        self.assertEqual(
            b["age_0_1d"] + b["age_1_3d"] + b["age_3_7d"] + b["age_over_7d"],
            b["open_total"])

    def test_channel_shares_sum_to_100(self):
        total = sum(r["share_pct"] for r in self.kpis["channel_mix"])
        self.assertAlmostEqual(total, 100.0, delta=0.1)

    def test_report_contains_headlines(self):
        report = render_report(self.conn)
        self.assertIn("Service Desk KPI Board", report)
        self.assertIn("SLA breach rate", report)
        self.assertIn("Backlog ageing", report)


if __name__ == "__main__":
    unittest.main()
