"""Tests for index_tuning_lab on a small seeded dataset."""

import sqlite3
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from index_tuning_lab import (  # noqa: E402
    INDEXES, apply_indexes, build_dataset, plan_shape, rerun_indexed,
    rewrite_traps, run_workload, workload,
)

ROOT = Path(__file__).resolve().parent.parent


class LabTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conn = sqlite3.connect(":memory:")
        cls.counts = build_dataset(cls.conn, n_customers=500,
                                   n_products=80, n_orders=6000)
        cls.heavy = cls.conn.execute(
            "SELECT customer_id FROM orders WHERE customer_id IS NOT NULL "
            "GROUP BY customer_id ORDER BY COUNT(*) DESC LIMIT 1"
        ).fetchone()[0]
        cls.queries = workload(cls.heavy)

    @classmethod
    def tearDownClass(cls):
        cls.conn.close()


class TestDataset(LabTestCase):
    def test_counts(self):
        self.assertEqual(self.counts["orders"], 6000)
        self.assertEqual(self.counts["payments"], 6000)
        self.assertGreater(self.counts["order_items"], 6000)

    def test_guest_orders_have_null_customer(self):
        nulls = self.conn.execute(
            "SELECT COUNT(*) FROM orders WHERE customer_id IS NULL"
        ).fetchone()[0]
        self.assertGreater(nulls, 0)

    def test_heavy_customer_skew(self):
        top = self.conn.execute(
            "SELECT COUNT(*) FROM orders WHERE customer_id = ?",
            (self.heavy,)).fetchone()[0]
        average = 6000 / 500
        self.assertGreater(top, average * 3)


class TestWorkloadAndIndexes(LabTestCase):
    def setUp(self):
        # Tests share the class connection; start each from no indexes.
        for name in INDEXES:
            self.conn.execute(f"DROP INDEX IF EXISTS {name}")
        self.conn.commit()

    def test_results_identical_and_plans_improve(self):
        results = run_workload(self.conn, self.queries)
        # Baseline: at least the orders scans show up as SCAN.
        self.assertTrue(any("SCAN" in r.baseline_plan for r in results))
        sizes = apply_indexes(self.conn)
        self.assertEqual(set(sizes), set(INDEXES))
        self.assertTrue(all(v > 0 for v in sizes.values()))
        rerun_indexed(self.conn, self.queries, results)
        for r in results:
            self.assertTrue(r.identical, f"{r.name} result changed")
            self.assertIn("SEARCH", r.indexed_plan, r.name)

    def test_partial_index_is_smaller_than_full_would_be(self):
        apply_indexes(self.conn)
        pending = self.conn.execute(
            "SELECT COUNT(*) FROM payments WHERE status = 'pending'"
        ).fetchone()[0]
        total = self.conn.execute(
            "SELECT COUNT(*) FROM payments").fetchone()[0]
        self.assertLess(pending, total * 0.2)


class TestRewriteTraps(LabTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        apply_indexes(cls.conn)
        cls.traps = {t["trap"]: t for t in rewrite_traps(cls.conn)}

    def test_function_on_column_trap(self):
        trap = self.traps["Function on the indexed column"]
        self.assertTrue(trap["same_answer"])
        self.assertIn("SCAN", trap["bad_plan"])
        self.assertIn("SEARCH", trap["good_plan"])

    def test_not_in_null_trap(self):
        trap = self.traps["NOT IN over a column containing NULLs"]
        # The wrong form claims every customer has ordered.
        self.assertEqual(trap["bad_answer"], 0)
        self.assertGreater(trap["good_answer"], 0)
        self.assertGreater(trap["guest_orders_with_null_customer"], 0)

    def test_leading_wildcard_trap(self):
        trap = self.traps["Leading-wildcard LIKE"]
        self.assertIn("SCAN", trap["bad_plan"])
        self.assertIn("SEARCH", trap["good_plan"])


class TestQueriesSqlSync(unittest.TestCase):
    def test_every_query_and_index_is_in_queries_sql(self):
        sql = (ROOT / "queries.sql").read_text()
        for q in workload(heavy_customer=1):
            self.assertIn(q.name, sql)
        for name in INDEXES:
            self.assertIn(name, sql)


if __name__ == "__main__":
    unittest.main()
