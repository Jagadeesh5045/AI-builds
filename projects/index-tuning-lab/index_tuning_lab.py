"""Index tuning lab: query plans, index design and SQL rewrite traps.

The scenario is a small e-commerce orders database that has grown past the
point where full table scans are free. The lab:

1. builds a seeded dataset (customers, products, orders, order_items,
   payments) with realistic skew: a few heavy customers, guest checkouts
   with NULL customer_id, pending payments ageing in a queue;
2. runs a named workload of reporting queries with no secondary indexes,
   recording the EXPLAIN QUERY PLAN shape and median runtime;
3. applies a designed set of indexes (composite, covering and partial),
   re-runs the same workload, and proves the results are byte-identical
   while the plans change from SCAN to SEARCH;
4. measures what the indexes cost: storage per index (dbstat) and the
   insert slowdown on a write batch;
5. demonstrates three classic SQL traps with before/after rewrites:
   a function wrapped around an indexed column, NOT IN over a column
   that contains NULLs, and a leading-wildcard LIKE.

Pure Python standard library (sqlite3). Timings are machine-dependent;
the plan shapes and the identical-results proof are the durable result.
"""

from __future__ import annotations

import json
import random
import sqlite3
import statistics
import time
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

CATEGORIES = [
    "electronics", "home", "clothing", "sports",
    "beauty", "grocery", "toys", "books",
]
CHANNELS = ["web", "mobile", "marketplace", "store"]
STATUSES = ["completed", "shipped", "cancelled", "refunded"]
STATUS_WEIGHTS = [0.78, 0.10, 0.07, 0.05]

SCHEMA = """
CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    name        TEXT NOT NULL,
    email       TEXT NOT NULL,
    region      TEXT NOT NULL,
    joined_on   TEXT NOT NULL
);
CREATE TABLE products (
    product_id INTEGER PRIMARY KEY,
    sku        TEXT NOT NULL,
    name       TEXT NOT NULL,
    category   TEXT NOT NULL,
    price_gbp  REAL NOT NULL
);
CREATE TABLE orders (
    order_id    INTEGER PRIMARY KEY,
    customer_id INTEGER REFERENCES customers(customer_id),  -- NULL = guest
    order_date  TEXT NOT NULL,                              -- ISO date
    status      TEXT NOT NULL,
    channel     TEXT NOT NULL,
    total_gbp   REAL NOT NULL
);
CREATE TABLE order_items (
    order_id   INTEGER NOT NULL REFERENCES orders(order_id),
    product_id INTEGER NOT NULL REFERENCES products(product_id),
    quantity   INTEGER NOT NULL,
    unit_price REAL NOT NULL
);
CREATE TABLE payments (
    payment_id INTEGER PRIMARY KEY,
    order_id   INTEGER NOT NULL REFERENCES orders(order_id),
    status     TEXT NOT NULL,           -- paid / pending / failed
    amount_gbp REAL NOT NULL,
    due_date   TEXT NOT NULL
);
"""

# The designed index set. Each one exists for a named workload query.
INDEXES = {
    # customer_history: equality on customer + status, then date order,
    # total included so the query never touches the table (covering).
    "idx_orders_customer_history":
        "CREATE INDEX idx_orders_customer_history "
        "ON orders(customer_id, status, order_date DESC, total_gbp)",
    # monthly_category_revenue / top_products_quarter: date-range first,
    # then the join keys, covering every column those queries read.
    "idx_orders_date_status":
        "CREATE INDEX idx_orders_date_status "
        "ON orders(order_date, status, order_id)",
    "idx_items_order_covering":
        "CREATE INDEX idx_items_order_covering "
        "ON order_items(order_id, product_id, quantity, unit_price)",
    # pending_payments_ageing: only ~6% of payments are pending, so a
    # partial index stores just the queue the query actually reads.
    "idx_payments_pending":
        "CREATE INDEX idx_payments_pending "
        "ON payments(due_date, order_id, amount_gbp) "
        "WHERE status = 'pending'",
    # channel_daily_revenue: channel equality, date range, covering.
    "idx_orders_channel_date":
        "CREATE INDEX idx_orders_channel_date "
        "ON orders(channel, order_date, status, total_gbp)",
    # email prefix lookup (rewrite-trap section).
    "idx_customers_email":
        "CREATE INDEX idx_customers_email ON customers(email)",
}


@dataclass
class WorkloadQuery:
    name: str
    question: str
    sql: str
    params: tuple


def workload(heavy_customer: int) -> list[WorkloadQuery]:
    return [
        WorkloadQuery(
            "customer_history",
            "A customer's 20 most recent completed orders (account page).",
            """
            SELECT order_id, order_date, total_gbp
            FROM orders
            WHERE customer_id = ? AND status = 'completed'
            ORDER BY order_date DESC, order_id DESC
            LIMIT 20
            """,
            (heavy_customer,),
        ),
        WorkloadQuery(
            "monthly_category_revenue",
            "Revenue by product category for one month (finance report).",
            """
            SELECT p.category,
                   COUNT(DISTINCT o.order_id) AS orders,
                   ROUND(SUM(i.quantity * i.unit_price), 2) AS revenue_gbp
            FROM orders o
            JOIN order_items i ON i.order_id = o.order_id
            JOIN products p ON p.product_id = i.product_id
            WHERE o.order_date >= '2025-06-01'
              AND o.order_date <  '2025-07-01'
              AND o.status = 'completed'
            GROUP BY p.category
            ORDER BY revenue_gbp DESC
            """,
            (),
        ),
        WorkloadQuery(
            "pending_payments_ageing",
            "Oldest 50 pending payments past their due date (collections).",
            """
            SELECT payment_id, order_id, amount_gbp, due_date
            FROM payments
            WHERE status = 'pending' AND due_date < '2025-07-01'
            ORDER BY due_date
            LIMIT 50
            """,
            (),
        ),
        WorkloadQuery(
            "top_products_quarter",
            "Top 10 products by units sold in a quarter (merchandising).",
            """
            SELECT i.product_id, SUM(i.quantity) AS units,
                   ROUND(SUM(i.quantity * i.unit_price), 2) AS revenue_gbp
            FROM order_items i
            JOIN orders o ON o.order_id = i.order_id
            WHERE o.order_date >= '2025-04-01'
              AND o.order_date <  '2025-07-01'
              AND o.status = 'completed'
            GROUP BY i.product_id
            ORDER BY units DESC
            LIMIT 10
            """,
            (),
        ),
        WorkloadQuery(
            "channel_daily_revenue",
            "Daily completed revenue for one channel over a month.",
            """
            SELECT order_date, COUNT(*) AS orders,
                   ROUND(SUM(total_gbp), 2) AS revenue_gbp
            FROM orders
            WHERE channel = 'mobile'
              AND order_date >= '2025-06-01'
              AND order_date <  '2025-07-01'
              AND status = 'completed'
            GROUP BY order_date
            ORDER BY order_date
            """,
            (),
        ),
    ]


def build_dataset(conn: sqlite3.Connection, n_customers: int = 8000,
                  n_products: int = 400, n_orders: int = 120_000,
                  seed: int = 42) -> dict:
    """Seeded, skewed orders dataset. Returns row counts per table."""
    rng = random.Random(seed)
    conn.executescript(SCHEMA)

    regions = ["London", "Midlands", "North West", "Scotland",
               "Wales", "South East", "Yorkshire", "South West"]
    first = ["Amelia", "Oliver", "Priya", "George", "Ananya", "Harry",
             "Meera", "Jack", "Kavya", "Charlie", "Divya", "Alfie"]
    last = ["Sharma", "Smith", "Patel", "Jones", "Kaur", "Brown",
            "Reddy", "Taylor", "Nair", "Wilson", "Iyer", "Evans"]
    customers = []
    for cid in range(1, n_customers + 1):
        name = f"{rng.choice(first)} {rng.choice(last)}"
        email = f"{name.lower().replace(' ', '.')}{cid}@example.co.uk"
        joined = date(2022, 1, 1) + timedelta(days=rng.randrange(0, 900))
        customers.append((cid, name, email, rng.choice(regions),
                          joined.isoformat()))
    conn.executemany("INSERT INTO customers VALUES (?,?,?,?,?)", customers)

    products = []
    for pid in range(1, n_products + 1):
        category = CATEGORIES[pid % len(CATEGORIES)]
        products.append((pid, f"SKU-{pid:05d}", f"{category} item {pid}",
                         category, round(rng.uniform(4, 240), 2)))
    conn.executemany("INSERT INTO products VALUES (?,?,?,?,?)", products)
    price = {p[0]: p[4] for p in products}

    # Skew: the top 2% of customers place ~25% of orders; 4% are guests;
    # the last 15% of customers have never ordered at all.
    heavy = list(range(1, max(2, n_customers // 50) + 1))
    ordering_pool = max(2, int(n_customers * 0.85))
    start = date(2024, 1, 1)
    orders, items, payments = [], [], []
    for oid in range(1, n_orders + 1):
        roll = rng.random()
        if roll < 0.04:
            customer_id = None                      # guest checkout
        elif roll < 0.29:
            customer_id = rng.choice(heavy)
        else:
            customer_id = rng.randint(1, ordering_pool)
        order_date = start + timedelta(days=rng.randrange(0, 730))
        status = rng.choices(STATUSES, STATUS_WEIGHTS)[0]
        channel = rng.choices(CHANNELS, [0.42, 0.38, 0.13, 0.07])[0]
        total = 0.0
        for _ in range(rng.choices([1, 2, 3, 4], [0.45, 0.32, 0.16, 0.07])[0]):
            pid = rng.randint(1, n_products)
            qty = rng.choices([1, 2, 3], [0.7, 0.22, 0.08])[0]
            items.append((oid, pid, qty, price[pid]))
            total += qty * price[pid]
        orders.append((oid, customer_id, order_date.isoformat(), status,
                       channel, round(total, 2)))
        pay_status = rng.choices(["paid", "pending", "failed"],
                                 [0.90, 0.06, 0.04])[0]
        due = order_date + timedelta(days=rng.choice([0, 7, 14, 30]))
        payments.append((oid, oid, pay_status, round(total, 2),
                         due.isoformat()))

    conn.executemany("INSERT INTO orders VALUES (?,?,?,?,?,?)", orders)
    conn.executemany("INSERT INTO order_items VALUES (?,?,?,?)", items)
    conn.executemany("INSERT INTO payments VALUES (?,?,?,?,?)", payments)
    conn.commit()
    return {"customers": len(customers), "products": len(products),
            "orders": len(orders), "order_items": len(items),
            "payments": len(payments)}


def plan_shape(conn: sqlite3.Connection, sql: str, params: tuple) -> str:
    """One-line summary of EXPLAIN QUERY PLAN: SCAN vs SEARCH per table."""
    rows = conn.execute("EXPLAIN QUERY PLAN " + sql, params).fetchall()
    parts = []
    for row in rows:
        detail = row[3]
        if "SCAN" in detail or "SEARCH" in detail:
            parts.append(detail)
    return " | ".join(parts) if parts else "; ".join(r[3] for r in rows)


def time_query(conn: sqlite3.Connection, sql: str, params: tuple,
               repeats: int = 7) -> tuple[float, list]:
    """Median wall-clock ms over repeats, plus the result rows."""
    result = conn.execute(sql, params).fetchall()   # warm-up + result
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        conn.execute(sql, params).fetchall()
        samples.append((time.perf_counter() - t0) * 1000)
    return statistics.median(samples), result


@dataclass
class QueryResult:
    name: str
    question: str
    rows: int
    baseline_ms: float
    baseline_plan: str
    indexed_ms: float = 0.0
    indexed_plan: str = ""
    identical: bool = False

    @property
    def speedup(self) -> float:
        return self.baseline_ms / self.indexed_ms if self.indexed_ms else 0.0


def run_workload(conn: sqlite3.Connection,
                 queries: list[WorkloadQuery]) -> list[QueryResult]:
    results = []
    for q in queries:
        ms, rows = time_query(conn, q.sql, q.params)
        results.append(QueryResult(
            name=q.name, question=q.question, rows=len(rows),
            baseline_ms=ms, baseline_plan=plan_shape(conn, q.sql, q.params),
        ))
        results[-1]._baseline_rows = rows  # kept for the identity proof
    return results


def apply_indexes(conn: sqlite3.Connection) -> dict[str, int]:
    """Create the designed indexes; return storage bytes per index."""
    for ddl in INDEXES.values():
        conn.execute(ddl)
    conn.execute("ANALYZE")
    conn.commit()
    sizes = {}
    for name, pages in conn.execute(
            "SELECT name, SUM(pgsize) FROM dbstat "
            "WHERE name LIKE 'idx_%' GROUP BY name"):
        sizes[name] = pages
    return sizes


def rerun_indexed(conn: sqlite3.Connection, queries: list[WorkloadQuery],
                  results: list[QueryResult]) -> None:
    for q, r in zip(queries, results):
        ms, rows = time_query(conn, q.sql, q.params)
        r.indexed_ms = ms
        r.indexed_plan = plan_shape(conn, q.sql, q.params)
        r.identical = rows == r._baseline_rows


def write_cost(conn: sqlite3.Connection, batch: int = 5000,
               seed: int = 7) -> dict:
    """Time inserting a batch of orders+items with indexes present,
    then drop the indexes on a scratch copy comparison is not possible
    in-place, so measure indexed first, drop, measure, and rebuild."""
    rng = random.Random(seed)
    base_id = conn.execute("SELECT MAX(order_id) FROM orders").fetchone()[0]

    def make_rows(offset: int):
        orders, items = [], []
        for i in range(1, batch + 1):
            oid = base_id + offset + i
            orders.append((oid, rng.randint(1, 8000), "2025-12-01",
                           "completed", "web", 49.99))
            items.append((oid, rng.randint(1, 400), 1, 49.99))
            items.append((oid, rng.randint(1, 400), 2, 12.50))
        return orders, items

    def insert(orders, items):
        t0 = time.perf_counter()
        conn.executemany("INSERT INTO orders VALUES (?,?,?,?,?,?)", orders)
        conn.executemany("INSERT INTO order_items VALUES (?,?,?,?)", items)
        conn.commit()
        return (time.perf_counter() - t0) * 1000

    orders, items = make_rows(0)
    indexed_ms = insert(orders, items)
    conn.execute("DELETE FROM order_items WHERE order_id > ?", (base_id,))
    conn.execute("DELETE FROM orders WHERE order_id > ?", (base_id,))
    conn.commit()

    for name in INDEXES:
        conn.execute(f"DROP INDEX IF EXISTS {name}")
    conn.commit()
    orders, items = make_rows(0)
    plain_ms = insert(orders, items)
    conn.execute("DELETE FROM order_items WHERE order_id > ?", (base_id,))
    conn.execute("DELETE FROM orders WHERE order_id > ?", (base_id,))
    conn.commit()
    apply_indexes(conn)  # leave the database as the workload expects
    return {"batch_orders": batch, "with_indexes_ms": indexed_ms,
            "without_indexes_ms": plain_ms,
            "overhead_pct": (indexed_ms / plain_ms - 1) * 100
            if plain_ms else 0.0}


def rewrite_traps(conn: sqlite3.Connection) -> list[dict]:
    """Three classic traps, each with the wrong and right form measured."""
    traps = []

    # 1. Function around the column defeats the date index.
    bad = ("SELECT COUNT(*), ROUND(SUM(total_gbp),2) FROM orders "
           "WHERE strftime('%Y-%m', order_date) = '2025-06'")
    good = ("SELECT COUNT(*), ROUND(SUM(total_gbp),2) FROM orders "
            "WHERE order_date >= '2025-06-01' "
            "AND order_date < '2025-07-01'")
    bad_ms, bad_rows = time_query(conn, bad, ())
    good_ms, good_rows = time_query(conn, good, ())
    traps.append({
        "trap": "Function on the indexed column",
        "bad_sql": "WHERE strftime('%Y-%m', order_date) = '2025-06'",
        "good_sql": "WHERE order_date >= '2025-06-01' "
                    "AND order_date < '2025-07-01'",
        "bad_plan": plan_shape(conn, bad, ()),
        "good_plan": plan_shape(conn, good, ()),
        "bad_ms": bad_ms, "good_ms": good_ms,
        "same_answer": bad_rows == good_rows,
        "lesson": "Wrapping the column in a function means the index on "
                  "that column cannot be searched. Rewrite as a range.",
    })

    # 2. NOT IN over a nullable column silently returns no rows.
    bad = ("SELECT COUNT(*) FROM customers WHERE customer_id NOT IN "
           "(SELECT customer_id FROM orders)")
    good = ("SELECT COUNT(*) FROM customers c WHERE NOT EXISTS "
            "(SELECT 1 FROM orders o WHERE o.customer_id = c.customer_id)")
    bad_rows = conn.execute(bad).fetchone()[0]
    good_rows = conn.execute(good).fetchone()[0]
    nulls = conn.execute(
        "SELECT COUNT(*) FROM orders WHERE customer_id IS NULL"
    ).fetchone()[0]
    traps.append({
        "trap": "NOT IN over a column containing NULLs",
        "bad_sql": "WHERE customer_id NOT IN (SELECT customer_id FROM orders)",
        "good_sql": "WHERE NOT EXISTS (SELECT 1 FROM orders o "
                    "WHERE o.customer_id = c.customer_id)",
        "bad_answer": bad_rows, "good_answer": good_rows,
        "guest_orders_with_null_customer": nulls,
        "same_answer": bad_rows == good_rows,
        "lesson": "One guest checkout (NULL customer_id) makes every "
                  "NOT IN comparison UNKNOWN, so the query reports that "
                  "every customer has ordered. NOT EXISTS is NULL-safe.",
    })

    # 3. Leading-wildcard LIKE cannot use the email index; a prefix can.
    bad = ("SELECT COUNT(*) FROM customers "
           "WHERE email LIKE '%sharma%'")
    good = ("SELECT COUNT(*) FROM customers "
            "WHERE email GLOB 'priya.sharma*'")
    bad_ms, _ = time_query(conn, bad, ())
    good_ms, _ = time_query(conn, good, ())
    traps.append({
        "trap": "Leading-wildcard LIKE",
        "bad_sql": "WHERE email LIKE '%sharma%'",
        "good_sql": "WHERE email GLOB 'priya.sharma*'",
        "bad_plan": plan_shape(conn, bad, ()),
        "good_plan": plan_shape(conn, good, ()),
        "bad_ms": bad_ms, "good_ms": good_ms,
        "lesson": "An index is sorted from the first character, so a "
                  "pattern starting with % has nothing to seek to. "
                  "Prefix patterns search; contains patterns scan "
                  "(use full-text search for real contains queries). "
                  "Note the good form uses GLOB: SQLite LIKE is "
                  "case-insensitive for ASCII and cannot seek in a "
                  "plain index without COLLATE NOCASE.",
    })
    return traps


def render_report(counts: dict, results: list[QueryResult],
                  sizes: dict[str, int], writes: dict,
                  traps: list[dict]) -> str:
    lines = [
        "# Index tuning lab: results",
        "",
        "Dataset: " + ", ".join(f"{k} {v:,}" for k, v in counts.items())
        + " rows (seeded, skewed: top 2% of customers place ~25% of "
          "orders, 4% guest checkouts, 15% of customers never ordered).",
        "",
        "## Workload: before and after indexes",
        "",
        "| Query | Rows | Baseline | Indexed | Speedup | Same result |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for r in results:
        lines.append(
            f"| {r.name} | {r.rows} | {r.baseline_ms:.2f} ms | "
            f"{r.indexed_ms:.2f} ms | {r.speedup:.1f}x | "
            f"{'yes' if r.identical else 'NO'} |")
    lines += ["", "Plans (baseline -> indexed):", ""]
    for r in results:
        lines.append(f"- **{r.name}**: {r.question}")
        lines.append(f"  - before: `{r.baseline_plan}`")
        lines.append(f"  - after:  `{r.indexed_plan}`")
    total_index_kb = sum(sizes.values()) / 1024
    lines += [
        "",
        "## What the indexes cost",
        "",
        f"Total index storage: {total_index_kb:,.0f} KB across "
        f"{len(sizes)} indexes.",
        "",
    ]
    for name in sorted(sizes):
        lines.append(f"- `{name}`: {sizes[name] / 1024:,.0f} KB")
    lines += [
        "",
        f"Inserting {writes['batch_orders']:,} orders with 2 items each "
        f"took {writes['with_indexes_ms']:.0f} ms with indexes vs "
        f"{writes['without_indexes_ms']:.0f} ms without "
        f"({writes['overhead_pct']:+.0f}% write overhead). Reads win "
        "far more than writes lose here because the workload is "
        "read-heavy reporting; on a write-heavy table the same indexes "
        "would need a harder look.",
        "",
        "## Rewrite traps",
        "",
    ]
    for t in traps:
        lines.append(f"### {t['trap']}")
        lines.append(f"- Wrong: `{t['bad_sql']}`")
        lines.append(f"- Right: `{t['good_sql']}`")
        if "bad_ms" in t:
            lines.append(f"- Median runtime: {t['bad_ms']:.2f} ms -> "
                         f"{t['good_ms']:.2f} ms")
            lines.append(f"- Plan: `{t['bad_plan']}` -> `{t['good_plan']}`")
        if "bad_answer" in t:
            lines.append(
                f"- Answer: {t['bad_answer']:,} customers (wrong) vs "
                f"{t['good_answer']:,} (right); "
                f"{t['guest_orders_with_null_customer']:,} guest orders "
                "carry a NULL customer_id.")
        lines.append(f"- {t['lesson']}")
        lines.append("")
    lines.append("Timings are medians on the machine that ran the demo "
                 "and will vary. Plan shapes and identical results are "
                 "the parts that should reproduce everywhere.")
    return "\n".join(lines) + "\n"


def run(db_path: str = ":memory:", out_dir: str | None = None,
        n_orders: int = 120_000) -> dict:
    conn = sqlite3.connect(db_path)
    counts = build_dataset(conn, n_orders=n_orders)
    heavy_customer = conn.execute(
        "SELECT customer_id FROM orders WHERE customer_id IS NOT NULL "
        "GROUP BY customer_id ORDER BY COUNT(*) DESC LIMIT 1"
    ).fetchone()[0]
    queries = workload(heavy_customer)
    results = run_workload(conn, queries)
    sizes = apply_indexes(conn)
    rerun_indexed(conn, queries, results)
    traps = rewrite_traps(conn)
    writes = write_cost(conn)
    report = render_report(counts, results, sizes, writes, traps)
    summary = {
        "counts": counts,
        "heavy_customer": heavy_customer,
        "queries": [
            {"name": r.name, "rows": r.rows,
             "baseline_ms": round(r.baseline_ms, 2),
             "indexed_ms": round(r.indexed_ms, 2),
             "speedup": round(r.speedup, 1),
             "identical": r.identical,
             "baseline_plan": r.baseline_plan,
             "indexed_plan": r.indexed_plan}
            for r in results
        ],
        "index_sizes_bytes": sizes,
        "write_cost": writes,
        "traps": traps,
    }
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.md").write_text(report)
        (out / "results.json").write_text(json.dumps(summary, indent=2,
                                                     default=str))
    summary["report"] = report
    conn.close()
    return summary


if __name__ == "__main__":
    print(run(out_dir=".")["report"])
