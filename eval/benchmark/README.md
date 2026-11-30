# Benchmark queries

| File | Queries |
| --- | ---: |
| `queries/tpch.jsonl` | 21 |
| `queries/tpcds.jsonl` | 96 |
| `queries/dsb.jsonl` | 38 |
| `queries/effisql_tpch.jsonl` | 100 |
| `queries/effisql_tpcds.jsonl` | 100 |
| `queries/calcite100.jsonl` | 100 |

Query files contain `query_id` and `base_sql` only. `suite.json` lists the groups.
The evaluation set contains 455 fixed queries in total.

Database preparation: `database/README.md`.
