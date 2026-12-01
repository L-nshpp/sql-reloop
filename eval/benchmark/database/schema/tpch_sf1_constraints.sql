-- Exported read-only from PostgreSQL public system catalogs, 2026-12-01.
-- Schema only; no database rows, owners, grants, or credentials.
SET search_path = public, pg_catalog;

ALTER TABLE "public"."customer" ADD CONSTRAINT "customer_pkey" PRIMARY KEY (c_custkey);

ALTER TABLE "public"."lineitem" ADD CONSTRAINT "lineitem_pkey" PRIMARY KEY (l_orderkey, l_linenumber);

ALTER TABLE "public"."nation" ADD CONSTRAINT "nation_pkey" PRIMARY KEY (n_nationkey);

ALTER TABLE "public"."orders" ADD CONSTRAINT "orders_pkey" PRIMARY KEY (o_orderkey);

ALTER TABLE "public"."part" ADD CONSTRAINT "part_pkey" PRIMARY KEY (p_partkey);

ALTER TABLE "public"."partsupp" ADD CONSTRAINT "partsupp_pkey" PRIMARY KEY (ps_partkey, ps_suppkey);

ALTER TABLE "public"."region" ADD CONSTRAINT "region_pkey" PRIMARY KEY (r_regionkey);

ALTER TABLE "public"."supplier" ADD CONSTRAINT "supplier_pkey" PRIMARY KEY (s_suppkey);

ALTER TABLE "public"."customer" ADD CONSTRAINT "customer_fk1" FOREIGN KEY (c_nationkey) REFERENCES nation(n_nationkey);

ALTER TABLE "public"."lineitem" ADD CONSTRAINT "lineitem_fk1" FOREIGN KEY (l_orderkey) REFERENCES orders(o_orderkey);

ALTER TABLE "public"."lineitem" ADD CONSTRAINT "lineitem_fk2" FOREIGN KEY (l_partkey, l_suppkey) REFERENCES partsupp(ps_partkey, ps_suppkey);

ALTER TABLE "public"."nation" ADD CONSTRAINT "nation_fk1" FOREIGN KEY (n_regionkey) REFERENCES region(r_regionkey);

ALTER TABLE "public"."orders" ADD CONSTRAINT "orders_fk1" FOREIGN KEY (o_custkey) REFERENCES customer(c_custkey);

ALTER TABLE "public"."partsupp" ADD CONSTRAINT "partsupp_fk1" FOREIGN KEY (ps_suppkey) REFERENCES supplier(s_suppkey);

ALTER TABLE "public"."partsupp" ADD CONSTRAINT "partsupp_fk2" FOREIGN KEY (ps_partkey) REFERENCES part(p_partkey);

ALTER TABLE "public"."supplier" ADD CONSTRAINT "supplier_fk1" FOREIGN KEY (s_nationkey) REFERENCES nation(n_nationkey);
