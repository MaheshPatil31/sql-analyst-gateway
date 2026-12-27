-- Reference PostgreSQL Monthly Range Partitioning DDL for Million-Row Fact Tables.
--
-- PostgreSQL requires the PRIMARY KEY of a partitioned table to include the partition key
-- (order_date). Because of that constraint, this file serves as a production template and
-- is used by evals/bench_scale.py to benchmark partition pruning without breaking the
-- default shop schema's single-column foreign key.

CREATE SCHEMA IF NOT EXISTS shop_partitioned;

CREATE TABLE IF NOT EXISTS shop_partitioned.orders (
  id bigint NOT NULL,
  customer_id int NOT NULL,
  order_date date NOT NULL,
  status text NOT NULL,
  total_amount numeric(12, 2) NOT NULL DEFAULT 0,
  PRIMARY KEY (id, order_date)
) PARTITION BY RANGE (order_date);

-- Monthly partitions for 2025 (partition pruning skips 11 of 12 partitions for single-month queries)
CREATE TABLE IF NOT EXISTS shop_partitioned.orders_2025_01
  PARTITION OF shop_partitioned.orders FOR VALUES FROM ('2025-01-01') TO ('2025-02-01');
CREATE TABLE IF NOT EXISTS shop_partitioned.orders_2025_02
  PARTITION OF shop_partitioned.orders FOR VALUES FROM ('2025-02-01') TO ('2025-03-01');
CREATE TABLE IF NOT EXISTS shop_partitioned.orders_2025_03
  PARTITION OF shop_partitioned.orders FOR VALUES FROM ('2025-03-01') TO ('2025-04-01');
CREATE TABLE IF NOT EXISTS shop_partitioned.orders_2025_04
  PARTITION OF shop_partitioned.orders FOR VALUES FROM ('2025-04-01') TO ('2025-05-01');
CREATE TABLE IF NOT EXISTS shop_partitioned.orders_2025_05
  PARTITION OF shop_partitioned.orders FOR VALUES FROM ('2025-05-01') TO ('2025-06-01');
CREATE TABLE IF NOT EXISTS shop_partitioned.orders_2025_06
  PARTITION OF shop_partitioned.orders FOR VALUES FROM ('2025-06-01') TO ('2025-07-01');
CREATE TABLE IF NOT EXISTS shop_partitioned.orders_2025_07
  PARTITION OF shop_partitioned.orders FOR VALUES FROM ('2025-07-01') TO ('2025-08-01');
CREATE TABLE IF NOT EXISTS shop_partitioned.orders_2025_08
  PARTITION OF shop_partitioned.orders FOR VALUES FROM ('2025-08-01') TO ('2025-09-01');
CREATE TABLE IF NOT EXISTS shop_partitioned.orders_2025_09
  PARTITION OF shop_partitioned.orders FOR VALUES FROM ('2025-09-01') TO ('2025-10-01');
CREATE TABLE IF NOT EXISTS shop_partitioned.orders_2025_10
  PARTITION OF shop_partitioned.orders FOR VALUES FROM ('2025-10-01') TO ('2025-11-01');
CREATE TABLE IF NOT EXISTS shop_partitioned.orders_2025_11
  PARTITION OF shop_partitioned.orders FOR VALUES FROM ('2025-11-01') TO ('2025-12-01');
CREATE TABLE IF NOT EXISTS shop_partitioned.orders_2025_12
  PARTITION OF shop_partitioned.orders FOR VALUES FROM ('2025-12-01') TO ('2026-01-01');
CREATE TABLE IF NOT EXISTS shop_partitioned.orders_default
  PARTITION OF shop_partitioned.orders DEFAULT;

-- Indexes declared on the parent partitioned table automatically propagate to every partition
CREATE INDEX IF NOT EXISTS idx_orders_part_status_date
  ON shop_partitioned.orders (status, order_date) INCLUDE (customer_id, total_amount);
CREATE INDEX IF NOT EXISTS idx_orders_part_customer_date
  ON shop_partitioned.orders (customer_id, order_date);
CREATE INDEX IF NOT EXISTS idx_orders_part_date_brin
  ON shop_partitioned.orders USING brin (order_date);

COMMENT ON TABLE shop_partitioned.orders IS
  'Monthly RANGE-partitioned orders table (partition key: order_date). Always filter by order_date.';
