"""Register PostgreSQL built-ins for SQLGlot in the effi-bench evaluation process."""

from sqlglot import exp, parse

from . import tools as benchmark_tools

EXTRA_FUNCTIONS = {
    "TIMESTAMP_TRUNC",
    "CURRENT_TIMESTAMP",
    "ARRAY",
    "EXPLODE",
    "ARRAY_AGG",
    "STRING_TO_ARRAY",
    "UNNEST",
    "UNIX_TO_TIME",
    "TIME_TO_STR",
    "ENCODE",
    "SHA2",
    "LOGICAL_OR",
    "EXPLODING_GENERATE_SERIES",
    "DATE",
    "LEFT",
}
EXTRA_ANONYMOUS = {"jsonb_array_elements_text", "to_jsonb", "cardinality", "rank", "dense_rank"}
ORIGINAL_ANONYMOUS = {"stddev_samp", "stddev_pop", "variance", "var_samp", "var_pop", "grouping"}
SAFE_FUNCTIONS = benchmark_tools.SAFE_FUNCTIONS | EXTRA_FUNCTIONS
SAFE_TYPES = benchmark_tools.SAFE_TYPES | {"BYTEA"}
ORIGINAL_REFERENCED_TABLES = benchmark_tools.referenced_tables


def validate_sql(sql):
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError("Expected a nonempty SQL string")
    trees = [tree for tree in parse(sql, read="postgres") if tree is not None]
    if len(trees) != 1 or not isinstance(trees[0], exp.Query):
        raise ValueError("Only one SELECT/query is allowed")
    tree = trees[0]
    for node in tree.walk():
        if isinstance(node, (exp.DDL, exp.DML, exp.Into, exp.Lock, exp.Command)):
            raise ValueError("Writes, DDL, locks and commands are forbidden")
        if isinstance(node, exp.Table) and (node.catalog or node.db not in ("", "public")):
            raise ValueError("Only public benchmark tables are allowed")
        if isinstance(node, exp.Dot) and isinstance(node.expression, exp.Func):
            raise ValueError("Qualified function calls are unsupported")
        if isinstance(node, exp.Anonymous) and node.name.lower() not in ORIGINAL_ANONYMOUS | EXTRA_ANONYMOUS:
            raise ValueError("Function is not on the read-only allowlist: " + node.name)
        if isinstance(node, exp.Func) and node.sql_name().upper() not in SAFE_FUNCTIONS:
            raise ValueError("Function is not on the read-only allowlist: " + node.sql_name())
        if (
            isinstance(node, exp.Cast)
            and node.args["to"].sql(dialect="postgres").upper().split("(")[0] not in SAFE_TYPES
        ):
            raise ValueError("Unsupported cast target")
    return tree


def referenced_tables(tree):
    # Table-valued functions can be represented as a Table with an empty name.
    return [name for name in ORIGINAL_REFERENCED_TABLES(tree) if name]


def install():
    benchmark_tools.validate_sql = validate_sql
    benchmark_tools.referenced_tables = referenced_tables
    from . import eval as benchmark_eval

    benchmark_eval.validate_sql = validate_sql
    if hasattr(benchmark_eval, "referenced_tables"):
        benchmark_eval.referenced_tables = referenced_tables
    return benchmark_eval
