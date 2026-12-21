# index-tuning-lab

SQL query tuning with receipts: take a reporting workload that full-scans
every table, design indexes for it, and prove three things: the plans
change from `SCAN` to `SEARCH`, the results are byte-identical, and the
indexes cost something measurable in storage and write time.

## Problem

Most slow reporting queries are not slow because the SQL is exotic. They
are slow because the database has no index that matches the question, so
it reads the whole table to answer it. Adding indexes blindly is the
opposite failure: every index costs storage and slows inserts, and an
index the planner never chooses is pure overhead.

## Real-world use case

An e-commerce orders database (customers, products, orders, order_items,
payments) serving an account page, a finance month-end report, a
collections queue, a merchandising top-10 and a channel dashboard. The
dataset is seeded and skewed the way real order data is: 8,000 customers,
400 products, 120,000 orders, 222,087 order items, 120,000 payments, the
top 2% of customers placing about 25% of orders, 4% guest checkouts with
a NULL customer_id, and 15% of customers who have never ordered.

## Approach

1. Run five named workload queries with no secondary indexes. Record the
   `EXPLAIN QUERY PLAN` shape and the median runtime of 7 runs.
2. Apply six designed indexes: composite (equality columns first, then
   the sort or range column), covering (payload columns included so the
   table is never read), and one partial index that stores only the
   pending-payments queue (about 6% of payments).
3. Re-run the workload and check every result is identical to baseline.
4. Measure the cost: index storage via `dbstat`, and insert time for a
   5,000-order batch with and without the indexes.
5. Demonstrate three rewrite traps with wrong and right forms measured
   side by side.

One designed index (`order_items(product_id, ...)`) was dropped before
shipping because the planner never chose it for this workload. That check
is part of the point.

## Sample output (one run; timings vary by machine)

| Query | Rows | Baseline | Indexed | Speedup | Same result |
|---|---:|---:|---:|---:|---|
| customer_history | 20 | 7.48 ms | 0.04 ms | 213x | yes |
| monthly_category_revenue | 8 | 41.61 ms | 17.60 ms | 2.4x | yes |
| pending_payments_ageing | 50 | 9.81 ms | 0.06 ms | 166x | yes |
| top_products_quarter | 10 | 48.22 ms | 27.35 ms | 1.8x | yes |
| channel_daily_revenue | 30 | 13.00 ms | 0.69 ms | 19x | yes |

Plans move from `SCAN orders` / `SCAN payments` / `SCAN i` to
`SEARCH ... USING COVERING INDEX ...` on every query. The two aggregate
reports only gain 2x or so, honestly: they still have to read and sum a
month or a quarter of line items, and no index removes that work. The
point lookups and the queue query gain two orders of magnitude because
they stop reading 120,000 rows to return 20 or 50.

Cost side: 19,604 KB of index storage across 6 indexes (the partial
pending-payments index is just 228 KB). Inserting 5,000 orders with
2 items each took 62 ms with indexes vs 20 ms without. On this read-heavy
reporting workload that trade is easy; on a write-heavy table it would
need a harder look.

## Rewrite traps included

- **Function on the indexed column.** `strftime('%Y-%m', order_date) =
  '2025-06'` scans (50.26 ms); the half-open range
  `order_date >= '2025-06-01' AND order_date < '2025-07-01'` searches
  (0.63 ms), same answer.
- **NOT IN over a nullable column.** "Customers who never ordered" via
  `NOT IN (SELECT customer_id FROM orders)` returns 0, because 4,717
  guest orders carry NULL and every comparison becomes UNKNOWN.
  `NOT EXISTS` returns the true 1,200. This one is a wrong-answer bug,
  not a performance issue.
- **Leading-wildcard LIKE.** `email LIKE '%sharma%'` scans;
  `email GLOB 'priya.sharma*'` seeks in the email index (0.77 ms to
  0.01 ms). SQLite `LIKE` is case-insensitive for ASCII and cannot seek
  in a plain index without `COLLATE NOCASE`, which the report notes.

## How to run

```bash
python3 run_demo.py          # builds the dataset, runs the lab,
                             # writes report.md and results.json
python3 -m unittest discover -s tests -v   # 9 tests
```

No dependencies beyond Python 3.10+ standard library (`sqlite3`).
`queries.sql` holds the workload SQL and index DDL in plain form; a test
keeps it in sync with the code.

## Tech stack

Python (standard library only), SQLite, SQL: composite, covering and
partial indexes, `EXPLAIN QUERY PLAN`, `ANALYZE`, `dbstat`, median-of-7
benchmarking, result-identity verification.

## Limits

SQLite plans and timings do not transfer number-for-number to Postgres
or MySQL, though the design rules (equality before range, covering
payloads, partial indexes for queues, sargable predicates, NULL-safe
anti-joins) do. The dataset is synthetic and seeded; it is shaped like
order data, it is not anyone's real orders.
