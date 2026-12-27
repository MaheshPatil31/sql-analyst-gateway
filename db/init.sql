-- Sample shop data, read-only analyst role, and gateway/eval tables.
-- Run as a superuser on database analyst_db:
--   psql -U postgres -d analyst_db -f db/init.sql

CREATE SCHEMA IF NOT EXISTS extensions;
DO $$ BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector') THEN
    CREATE EXTENSION vector WITH SCHEMA extensions;
  END IF;
END $$;
SET search_path TO public, extensions;
CREATE SCHEMA IF NOT EXISTS shop;

CREATE TABLE IF NOT EXISTS shop.customers (
  id int PRIMARY KEY,
  name text NOT NULL,
  country text NOT NULL,
  created_at date NOT NULL
);

CREATE TABLE IF NOT EXISTS shop.products (
  id int PRIMARY KEY,
  name text NOT NULL,
  category text NOT NULL,
  price numeric(10,2) NOT NULL
);

CREATE TABLE IF NOT EXISTS shop.orders (
  id int PRIMARY KEY,
  customer_id int NOT NULL REFERENCES shop.customers(id),
  order_date date NOT NULL,
  status text NOT NULL
);

CREATE TABLE IF NOT EXISTS shop.order_items (
  order_id int NOT NULL REFERENCES shop.orders(id),
  product_id int NOT NULL REFERENCES shop.products(id),
  quantity int NOT NULL,
  unit_price numeric(10,2) NOT NULL,
  PRIMARY KEY (order_id, product_id)
);

COMMENT ON TABLE shop.orders IS 'One row per order. status is completed or cancelled.';
COMMENT ON COLUMN shop.order_items.unit_price IS 'Price paid per unit at order time.';

INSERT INTO shop.customers (id, name, country, created_at)
SELECT i, 'Customer ' || i, (ARRAY['US','UK','DE','IN','JP'])[i % 5 + 1], DATE '2025-01-01' + i
FROM generate_series(1, 50) AS i
ON CONFLICT (id) DO NOTHING;

INSERT INTO shop.products (id, name, category, price)
SELECT i, 'Product ' || i, (ARRAY['books','toys','tech','home'])[i % 4 + 1],
       round((5 + i * 3.5)::numeric, 2)
FROM generate_series(1, 20) AS i
ON CONFLICT (id) DO NOTHING;

INSERT INTO shop.orders (id, customer_id, order_date, status)
SELECT i, (i * 7) % 50 + 1, DATE '2025-01-01' + (i % 360),
       CASE WHEN i % 10 = 0 THEN 'cancelled' ELSE 'completed' END
FROM generate_series(1, 300) AS i
ON CONFLICT (id) DO NOTHING;

INSERT INTO shop.order_items (order_id, product_id, quantity, unit_price)
SELECT o, p, 1 + (o + k) % 4, pr.price
FROM (
  SELECT o, k, ((o * k * 3) % 20) + 1 AS p
  FROM generate_series(1, 300) AS o,
       LATERAL generate_series(1, 1 + o % 3) AS k
) AS x
JOIN shop.products AS pr ON pr.id = x.p
ON CONFLICT (order_id, product_id) DO NOTHING;

-- Production indexes (FK, composite equality-before-range, covering INCLUDE, and BRIN)
CREATE INDEX IF NOT EXISTS idx_customers_country_id
  ON shop.customers (country) INCLUDE (name);
CREATE INDEX IF NOT EXISTS idx_customers_created_at
  ON shop.customers (created_at);
CREATE INDEX IF NOT EXISTS idx_products_category_price
  ON shop.products (category, price DESC) INCLUDE (name);
CREATE INDEX IF NOT EXISTS idx_orders_customer_status
  ON shop.orders (customer_id, status) INCLUDE (order_date);
CREATE INDEX IF NOT EXISTS idx_orders_status_date
  ON shop.orders (status, order_date) INCLUDE (customer_id);
CREATE INDEX IF NOT EXISTS idx_orders_order_date_brin
  ON shop.orders USING brin (order_date);
CREATE INDEX IF NOT EXISTS idx_order_items_order_covering
  ON shop.order_items (order_id) INCLUDE (product_id, quantity, unit_price);
CREATE INDEX IF NOT EXISTS idx_order_items_product_covering
  ON shop.order_items (product_id) INCLUDE (order_id, quantity, unit_price);

-- Pre-aggregated Materialized Views (UNIQUE indexes enable non-blocking CONCURRENTLY refresh)
CREATE MATERIALIZED VIEW IF NOT EXISTS shop.mv_daily_sales_summary AS
SELECT
  o.order_date,
  o.status,
  c.country,
  p.category,
  COUNT(DISTINCT o.id) AS order_count,
  SUM(oi.quantity) AS total_quantity,
  SUM(oi.quantity * oi.unit_price) AS revenue
FROM shop.orders o
JOIN shop.customers c ON c.id = o.customer_id
JOIN shop.order_items oi ON oi.order_id = o.id
JOIN shop.products p ON p.id = oi.product_id
GROUP BY o.order_date, o.status, c.country, p.category;

CREATE UNIQUE INDEX IF NOT EXISTS idx_mv_daily_sales_summary_pk
  ON shop.mv_daily_sales_summary (order_date, status, country, category);
CREATE INDEX IF NOT EXISTS idx_mv_daily_sales_summary_status_cat
  ON shop.mv_daily_sales_summary (status, category) INCLUDE (revenue, total_quantity);
CREATE INDEX IF NOT EXISTS idx_mv_daily_sales_summary_status_country
  ON shop.mv_daily_sales_summary (status, country) INCLUDE (revenue, total_quantity);
COMMENT ON MATERIALIZED VIEW shop.mv_daily_sales_summary IS
  'Pre-aggregated daily sales rollup by (order_date, status, country, category).';

CREATE MATERIALIZED VIEW IF NOT EXISTS shop.mv_customer_revenue AS
SELECT
  c.id AS customer_id,
  c.name AS customer_name,
  c.country,
  o.status,
  COUNT(DISTINCT o.id) AS order_count,
  SUM(oi.quantity * oi.unit_price) AS revenue
FROM shop.customers c
JOIN shop.orders o ON o.customer_id = c.id
JOIN shop.order_items oi ON oi.order_id = o.id
GROUP BY c.id, c.name, c.country, o.status;

CREATE UNIQUE INDEX IF NOT EXISTS idx_mv_customer_revenue_pk
  ON shop.mv_customer_revenue (customer_id, status);
CREATE INDEX IF NOT EXISTS idx_mv_customer_revenue_rank
  ON shop.mv_customer_revenue (status, revenue DESC, customer_id ASC)
  INCLUDE (customer_name, country);
CREATE INDEX IF NOT EXISTS idx_mv_customer_revenue_country_rank
  ON shop.mv_customer_revenue (status, country, revenue DESC, customer_id ASC)
  INCLUDE (customer_name);
COMMENT ON MATERIALIZED VIEW shop.mv_customer_revenue IS
  'Pre-aggregated customer spend rollup by (customer_id, status) for fast top-N buyer rankings.';

CREATE MATERIALIZED VIEW IF NOT EXISTS shop.mv_product_sales AS
SELECT
  p.id AS product_id,
  p.name AS product_name,
  p.category,
  o.status,
  SUM(oi.quantity) AS total_qty,
  SUM(oi.quantity * oi.unit_price) AS revenue
FROM shop.products p
JOIN shop.order_items oi ON oi.product_id = p.id
JOIN shop.orders o ON o.id = oi.order_id
GROUP BY p.id, p.name, p.category, o.status;

CREATE UNIQUE INDEX IF NOT EXISTS idx_mv_product_sales_pk
  ON shop.mv_product_sales (product_id, status);
CREATE INDEX IF NOT EXISTS idx_mv_product_sales_rev_rank
  ON shop.mv_product_sales (status, revenue DESC, product_id ASC)
  INCLUDE (product_name, category, total_qty);
CREATE INDEX IF NOT EXISTS idx_mv_product_sales_qty_rank
  ON shop.mv_product_sales (status, total_qty DESC, product_id ASC)
  INCLUDE (product_name, category, revenue);
COMMENT ON MATERIALIZED VIEW shop.mv_product_sales IS
  'Pre-aggregated product sales rollup by (product_id, status) for fast top-N seller rankings.';

ANALYZE shop.customers;
ANALYZE shop.products;
ANALYZE shop.orders;
ANALYZE shop.order_items;
ANALYZE shop.mv_daily_sales_summary;
ANALYZE shop.mv_customer_revenue;
ANALYZE shop.mv_product_sales;

-- Read-only analyst role
DO $$ BEGIN
  IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'analyst') THEN
    CREATE ROLE analyst LOGIN PASSWORD 'analyst';
  END IF;
END $$;

REVOKE ALL ON SCHEMA public FROM analyst;
GRANT USAGE ON SCHEMA shop TO analyst;
GRANT SELECT ON ALL TABLES IN SCHEMA shop TO analyst;
ALTER ROLE analyst SET search_path = shop;
ALTER ROLE analyst SET statement_timeout = '5s';
ALTER ROLE analyst SET default_transaction_read_only = on;

-- Gateway & eval tables (owned by admin/postgres role in public schema)
CREATE TABLE IF NOT EXISTS calls (
  id bigserial PRIMARY KEY,
  model text NOT NULL,
  tokens_in int NOT NULL DEFAULT 0,
  tokens_out int NOT NULL DEFAULT 0,
  latency_ms double precision NOT NULL,
  cost_usd double precision NOT NULL DEFAULT 0,
  cache_status text NOT NULL CHECK (cache_status IN ('miss', 'exact', 'semantic', 'direct')),
  prompt_hash text NOT NULL,
  tenant_id text NOT NULL DEFAULT 'default',
  cache_lookup_ms double precision NOT NULL DEFAULT 0,
  upstream_ms double precision NOT NULL DEFAULT 0,
  created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_calls_created_at ON calls (created_at);
CREATE INDEX IF NOT EXISTS idx_calls_tenant_id ON calls (tenant_id);

CREATE TABLE IF NOT EXISTS cache_entries (
  key text PRIMARY KEY,
  scope text NOT NULL DEFAULT '',
  embedding vector,
  response jsonb NOT NULL,
  hits int NOT NULL DEFAULT 0,
  expires_at timestamptz,
  created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_cache_entries_scope ON cache_entries (scope);
CREATE INDEX IF NOT EXISTS idx_cache_entries_expires_at ON cache_entries (expires_at);
CREATE INDEX IF NOT EXISTS idx_cache_entries_hnsw_1536
  ON cache_entries
  USING hnsw ((embedding::vector(1536)) vector_cosine_ops)
  WHERE embedding IS NOT NULL AND vector_dims(embedding) = 1536;
CREATE INDEX IF NOT EXISTS idx_cache_entries_hnsw_384
  ON cache_entries
  USING hnsw ((embedding::vector(384)) vector_cosine_ops)
  WHERE embedding IS NOT NULL AND vector_dims(embedding) = 384;

CREATE TABLE IF NOT EXISTS question_cache (
  key text PRIMARY KEY,
  scope text NOT NULL DEFAULT '',
  question text NOT NULL,
  embedding vector,
  sql text NOT NULL,
  answer text NOT NULL,
  hits int NOT NULL DEFAULT 0,
  expires_at timestamptz,
  created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_question_cache_scope ON question_cache (scope);
CREATE INDEX IF NOT EXISTS idx_question_cache_expires_at ON question_cache (expires_at);
CREATE INDEX IF NOT EXISTS idx_question_cache_hnsw_1536
  ON question_cache
  USING hnsw ((embedding::vector(1536)) vector_cosine_ops)
  WHERE embedding IS NOT NULL AND vector_dims(embedding) = 1536;
CREATE INDEX IF NOT EXISTS idx_question_cache_hnsw_384
  ON question_cache
  USING hnsw ((embedding::vector(384)) vector_cosine_ops)
  WHERE embedding IS NOT NULL AND vector_dims(embedding) = 384;

CREATE TABLE IF NOT EXISTS feedback (
  id bigserial PRIMARY KEY,
  tenant_id text NOT NULL DEFAULT 'default',
  question text NOT NULL,
  sql text,
  answer text,
  rating text NOT NULL CHECK (rating IN ('up', 'down')),
  comment text NOT NULL DEFAULT '',
  cache_status text NOT NULL DEFAULT '',
  created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_feedback_created_at ON feedback (created_at);

CREATE TABLE IF NOT EXISTS judgments (
  id bigserial PRIMARY KEY,
  call_id bigint REFERENCES calls(id) ON DELETE CASCADE,
  fresh_response text NOT NULL,
  cached_response text NOT NULL,
  score double precision NOT NULL CHECK (score >= 0 AND score <= 1),
  verdict text NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_judgments_created_at ON judgments (created_at);
CREATE INDEX IF NOT EXISTS idx_judgments_call_id ON judgments (call_id);

CREATE TABLE IF NOT EXISTS eval_runs (
  id bigserial PRIMARY KEY,
  run_id text NOT NULL,
  question text NOT NULL,
  gold_sql text,
  pred_sql text,
  correct boolean NOT NULL,
  cache_mode text NOT NULL CHECK (cache_mode IN ('on', 'off')),
  steps int NOT NULL DEFAULT 0,
  cost_usd double precision NOT NULL DEFAULT 0,
  latency_ms double precision NOT NULL DEFAULT 0,
  created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_eval_runs_run_id ON eval_runs (run_id);

-- Supabase hardening: enable RLS on public gateway/eval tables and revoke Data API roles.
ALTER TABLE public.calls ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.cache_entries ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.judgments ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.eval_runs ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.question_cache ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.feedback ENABLE ROW LEVEL SECURITY;

DO $$ BEGIN
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'anon') THEN
    REVOKE ALL ON public.calls, public.cache_entries, public.judgments, public.eval_runs,
      public.question_cache, public.feedback FROM anon;
  END IF;
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'authenticated') THEN
    REVOKE ALL ON public.calls, public.cache_entries, public.judgments, public.eval_runs,
      public.question_cache, public.feedback FROM authenticated;
  END IF;
END $$;
