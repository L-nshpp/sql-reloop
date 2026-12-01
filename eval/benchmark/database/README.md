# Database preparation

Source revisions are listed in `sources.json`. Table definitions are in `schema/`; expected row counts and source-file hashes are in `expected/`.
Primary keys, foreign keys, and indexes are recorded in `schema_manifest.json` and `schema/*_catalog.json`.

## TPC-H and TPC-DS

Build the generators at the revisions in `sources.json`:

```bash
git clone https://github.com/gregrahn/tpch-kit.git
git -C tpch-kit checkout 852ad0a5ee31ebefeed884cea4188781dd9613a3
make -C tpch-kit/dbgen -j8 MACHINE=LINUX DATABASE=POSTGRESQL

git clone https://github.com/gregrahn/tpcds-kit.git
git -C tpcds-kit checkout 5a3a81796992b725c2a8b216767e142609966752
make -C tpcds-kit/tools -j8 OS=LINUX LINUX_CFLAGS='-O2 -Wall -fcommon'
```

Generate SF10 evaluation data into separate, empty output directories. Use scale 1 and separate directories for training data:

```bash
cd tpch-kit/dbgen
DSS_CONFIG="$PWD" DSS_PATH=/path/to/raw/tpch_sf10 ./dbgen -s 10
cd /path/to/tpcds-kit/tools
./dsdgen -SCALE 10 -DIR /path/to/raw/tpcds_sf10
```

Create the tables with the matching `schema/*_tables.sql`. Import the files in column order using `|` as the delimiter and an empty field as NULL. TPC-DS files have an extra trailing delimiter; remove only that extra field, preserving NULL values in the last data column.

After import, apply the matching constraints file, then run `VACUUM (FREEZE, ANALYZE)`:

| Database | Constraints file | Primary keys | Foreign keys | Primary-key indexes |
| --- | --- | ---: | ---: | ---: |
| TPC-H SF1 | `schema/tpch_sf1_constraints.sql` | 8 | 8 | 8 |
| TPC-H SF10 | `schema/tpch_sf10_constraints.sql` | 8 | 8 | 8 |
| TPC-DS SF1 | `schema/tpcds_sf1_constraints.sql` | 24 | 102 | 24 |
| TPC-DS SF10 | `schema/tpcds_sf10_constraints.sql` | 24 | 102 | 24 |

For example, from this directory:

```bash
psql -v ON_ERROR_STOP=1 -d tpch_sf10 -f schema/tpch_sf10_constraints.sql
psql -v ON_ERROR_STOP=1 -d tpcds_sf10 -f schema/tpcds_sf10_constraints.sql
```

The constraint scripts add primary keys before foreign keys. Apply them once to newly prepared databases; all exported foreign keys are validated. No additional secondary indexes are included. Raw data hashes in `expected/` describe generated data files; use `schema_manifest.json` to verify the database definitions.

## DSB

```bash
git clone https://github.com/microsoft/dsb.git
git -C dsb checkout ec9a156ceee923db1114cbe388f6183b53d49787
make -C dsb/code/tools -j8 OS=LINUX LINUX_CFLAGS='-g -Wall -fcommon'
cd dsb/code/tools
./dsdgen -scale 10 -terminate N -dir /path/to/raw/dsb_sf10 \
  -distributions "$PWD/tpcds.idx" -rngseed 997
```

Generate all tables in the same run. Use `schema/dsb_tables.sql`, including its primary keys; omit optional secondary indexes. `dbgen_version` contains a generation timestamp, so its file hash can vary between runs. Query parameters are already instantiated in `queries/dsb.jsonl` in the parent directory.

## Calcite

Use [SlabCity](https://github.com/eidos06/SlabCity), revision `d57a516d7249869c0c61e44f88795e1ce952e31d`:

- Generator: `benchmarks/data/calcite/calcite_uniform/calcite_sales.py`.
- Schema: `benchmarks/Calcite/schemas/calcite_sales.json`.
- Environment: Python 3.12.16, Faker 22.2.0, numpy 1.26.3, python-dateutil 2.8.2, six 1.16.0.

In the generator's `calcite_4M` branch, change `size = 4000000` to `size = 26500000`, keeping the remaining generation logic unchanged. Use uniform data with generator seed 2333. EMP, EMP_B, EMPNULLABLES, and BONUS each have 26,500,000 rows; DEPT has 265,000 and EMPNULLABLES_20 has 69. This is a custom size of approximately 10 GB, rather than TPC SF10.

Skip the first two CSV lines (column names and types), preserving identifier case. Use the schema's five primary keys and four foreign keys, with primary-key indexes and no additional secondary indexes. See `expected/calcite_uniform_10gb.json` for row counts and hashes.

## Execution environment

Use PostgreSQL 14.24 for TPC-H, TPC-DS, and DSB; PostgreSQL 17.11 for Calcite. The database settings are `work_mem=64MB`, `hash_mem_multiplier=1`, and `max_parallel_workers_per_gather=2`. The SQL timeout is 300 seconds. Run evaluation with a read-only database account.
