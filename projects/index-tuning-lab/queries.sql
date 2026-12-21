-- index-tuning-lab: the workload queries and the designed indexes.
-- Kept in sync with index_tuning_lab.py by tests/test_index_tuning_lab.py.

-- customer_history: a customer's 20 most recent completed orders.
SELECT order_id, order_date, total_gbp
FROM orders
WHERE customer_id = ? AND status = 'completed'
ORDER BY order_date DESC, order_id DESC
LIMIT 20;

-- monthly_category_revenue: revenue by category for one month.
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
ORDER BY revenue_gbp DESC;

-- pending_payments_ageing: oldest 50 pending payments past due.
SELECT payment_id, order_id, amount_gbp, due_date
FROM payments
WHERE status = 'pending' AND due_date < '2025-07-01'
ORDER BY due_date
LIMIT 50;

-- top_products_quarter: top 10 products by units in a quarter.
SELECT i.product_id, SUM(i.quantity) AS units,
       ROUND(SUM(i.quantity * i.unit_price), 2) AS revenue_gbp
FROM order_items i
JOIN orders o ON o.order_id = i.order_id
WHERE o.order_date >= '2025-04-01'
  AND o.order_date <  '2025-07-01'
  AND o.status = 'completed'
GROUP BY i.product_id
ORDER BY units DESC
LIMIT 10;

-- channel_daily_revenue: daily completed revenue for one channel.
SELECT order_date, COUNT(*) AS orders,
       ROUND(SUM(total_gbp), 2) AS revenue_gbp
FROM orders
WHERE channel = 'mobile'
  AND order_date >= '2025-06-01'
  AND order_date <  '2025-07-01'
  AND status = 'completed'
GROUP BY order_date
ORDER BY order_date;

-- Designed indexes -----------------------------------------------------

-- Composite + covering: equality columns first, then the sort column,
-- then the payload column so the table itself is never read.
CREATE INDEX idx_orders_customer_history
    ON orders(customer_id, status, order_date DESC, total_gbp);

-- Date-range reporting joins.
CREATE INDEX idx_orders_date_status
    ON orders(order_date, status, order_id);
CREATE INDEX idx_items_order_covering
    ON order_items(order_id, product_id, quantity, unit_price);

-- Partial index: only the pending queue (~6% of payments) is stored.
CREATE INDEX idx_payments_pending
    ON payments(due_date, order_id, amount_gbp)
    WHERE status = 'pending';

-- Channel equality, then date range, covering the aggregate inputs.
CREATE INDEX idx_orders_channel_date
    ON orders(channel, order_date, status, total_gbp);

-- Prefix email lookups.
CREATE INDEX idx_customers_email ON customers(email);

ANALYZE;
