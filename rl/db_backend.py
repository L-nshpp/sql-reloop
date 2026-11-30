"""SQL tools: compact plans, read-only PostgreSQL and exact result comparison."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import threading
import time
from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import date, datetime
from datetime import time as datetime_time
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping, Sequence
from uuid import UUID

import psycopg2
from sqlglot import exp, parse
from sqlglot.optimizer.scope import traverse_scope

from .contracts import normalize_item, validate_arguments
from .queue_wait import QueuePending
from .timing import ADAPTIVE_POLICY

# Canonical result values and fingerprints

SIGNATURE_FORMAT = "canonical_multiset_sha256_v1"


_MODULUS = 1 << 256


_ROW_DOMAIN_1 = b"sqlrl-row-v1\x00"


_ROW_DOMAIN_2 = b"sqlrl-row-v1-secondary\x00"


def _canonical_decimal(value: Decimal) -> str:
    if value.is_nan():
        return "nan"
    if value.is_infinite():
        return "-inf" if value.is_signed() else "inf"
    if value == 0:
        return "0"
    # Decimal.normalize() rounds using the ambient context (usually 28 digits).
    # SQL NUMERIC results can be wider; result equality must preserve every digit.
    exact = format(value, "f")
    return exact.rstrip("0").rstrip(".") if "." in exact else exact


def _canonical_float(value: float) -> str:
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "-inf" if value < 0 else "inf"
    if value == 0.0:
        return "0x0.0p+0"
    return value.hex()


def _canonical_value(value: Any) -> Any:
    if value is None:
        return ["null"]
    if isinstance(value, bool):
        return ["bool", value]
    if isinstance(value, int):
        return ["int", str(value)]
    if isinstance(value, Decimal):
        return ["decimal", _canonical_decimal(value)]
    if isinstance(value, float):
        return ["float", _canonical_float(value)]
    if isinstance(value, str):
        return ["str", value]
    if isinstance(value, (bytes, bytearray, memoryview)):
        return ["bytes", base64.b64encode(bytes(value)).decode("ascii")]
    if isinstance(value, datetime):
        return ["datetime", value.isoformat()]
    if isinstance(value, date):
        return ["date", value.isoformat()]
    if isinstance(value, datetime_time):
        return ["time", value.isoformat()]
    if isinstance(value, UUID):
        return ["uuid", str(value)]
    if isinstance(value, Mapping):
        items = [(_canonical_value(key), _canonical_value(item)) for key, item in value.items()]
        items.sort(key=lambda pair: json.dumps(pair[0], ensure_ascii=False, separators=(",", ":")))
        return ["map", items]
    if isinstance(value, tuple):
        return ["tuple", [_canonical_value(item) for item in value]]
    if isinstance(value, list):
        return ["list", [_canonical_value(item) for item in value]]
    return [f"python:{type(value).__module__}.{type(value).__qualname__}", str(value)]


def canonical_row_payload(row: Any) -> bytes:
    """Encode a database row deterministically across evaluator runs."""

    return json.dumps(
        _canonical_value(row),
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")


@dataclass
class CanonicalMultisetFingerprint:
    """Order-independent, multiplicity-sensitive streaming result signature."""

    row_count: int = 0
    sum_primary: int = 0
    sum_secondary: int = 0
    xor_primary: int = 0

    def update(self, row: Any) -> None:
        self.update_payload(canonical_row_payload(row))

    def update_payload(self, payload: bytes) -> None:
        primary = hashlib.sha256(_ROW_DOMAIN_1 + payload).digest()
        secondary = hashlib.sha256(_ROW_DOMAIN_2 + payload).digest()
        primary_int = int.from_bytes(primary, "big")
        self.row_count += 1
        self.sum_primary = (self.sum_primary + primary_int) % _MODULUS
        self.sum_secondary = (self.sum_secondary + int.from_bytes(secondary, "big")) % _MODULUS
        self.xor_primary ^= primary_int

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": SIGNATURE_FORMAT,
            "row_count": self.row_count,
            "sum_primary": f"{self.sum_primary:064x}",
            "sum_secondary": f"{self.sum_secondary:064x}",
            "xor_primary": f"{self.xor_primary:064x}",
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CanonicalMultisetFingerprint":
        if str(payload.get("format") or "") != SIGNATURE_FORMAT:
            raise ValueError(f"Unsupported multiset fingerprint format: {payload.get('format')!r}")
        return cls(
            row_count=int(payload.get("row_count") or 0),
            sum_primary=int(str(payload.get("sum_primary") or "0"), 16),
            sum_secondary=int(str(payload.get("sum_secondary") or "0"), 16),
            xor_primary=int(str(payload.get("xor_primary") or "0"), 16),
        )


# Exact comparison and model-visible feedback

MAX_EVIDENCE = 3


def actor_feedback(result):
    """Expose the check decision and evidence without backend-specific statuses."""
    if result.get("status") in ("MATCH_CURRENT_SNAPSHOT",):
        return {
            "status": "PASS",
            "summary": "The candidate passed the result-consistency check and may be submitted unchanged.",
            "tags": [],
            "evidence": [],
            "hints": [],
        }
    if result.get("status") in ("MISMATCH_CURRENT_SNAPSHOT", "MISMATCH"):
        feedback = {
            key: result[key]
            for key in ("summary", "tags", "evidence", "hints", "counterexample_input", "evidence_note")
            if key in result
        }
        return {**feedback, "status": "MISMATCH"}
    # Timings and quality labels are collection metadata, never performance feedback.
    feedback = {
        key: value
        for key, value in result.items()
        if key
        not in (
            "diagnostics",
            "timings",
            "result_quality",
            "base_feedback",
            "correctness_basis",
            "original_base_result_verified",
        )
    }
    if isinstance(feedback.get("execution_feedback"), dict):
        feedback["execution_feedback"] = actor_feedback(feedback["execution_feedback"])
    return feedback


def _compact_row(row: Any) -> str:
    return json.dumps(row, ensure_ascii=False, separators=(",", ":"), default=str)


def _display_canonical(value: Any) -> Any:
    """Decode canonical comparison values into compact JSON-safe evidence values."""
    if not isinstance(value, list) or not value:
        return value
    tag = value[0]
    payload = value[1] if len(value) > 1 else None
    if tag == "null":
        return None
    if tag == "int":
        return int(payload)
    if tag == "bool":
        return bool(payload)
    if tag in {"str", "decimal", "date", "datetime", "time", "uuid"}:
        return payload
    if tag == "float":
        try:
            return float.fromhex(payload)
        except ValueError:
            return payload
    if tag in {"tuple", "list"}:
        return [_display_canonical(item) for item in payload]
    if tag == "map":
        return [{"key": _display_canonical(key), "value": _display_canonical(item)} for key, item in payload]
    if tag == "bytes":
        return {"base64": payload}
    return {"type": tag, "value": payload}


def _difference_facts(
    differences: Sequence[Mapping[str, Any]],
    base_count: int | None,
    candidate_count: int | None,
    max_evidence: int = MAX_EVIDENCE,
) -> tuple[list[str], list[dict[str, Any]]]:
    tags: list[str] = []
    evidence: list[dict[str, Any]] = []
    if base_count is not None and candidate_count is not None and base_count != candidate_count:
        tags.append("ROW_COUNT_DIFF")

    for item in differences:
        expected = int(item.get("base_count", 0))
        actual = int(item.get("candidate_count", 0))
        if "MULTIPLICITY_DIFF" not in tags:
            tags.append("MULTIPLICITY_DIFF")
        kind = "MULTIPLICITY_DIFF"
        if expected and not actual:
            kind = "MISSING_ROW"
        elif actual and not expected:
            kind = "EXTRA_ROW"
        if kind not in tags:
            tags.append(kind)
        if len(evidence) < max_evidence:
            evidence.append(
                {
                    "kind": kind,
                    "row": item.get("row"),
                    "expected_count": expected,
                    "actual_count": actual,
                }
            )
    return tags, evidence


def _mismatch_summary(
    tags: Sequence[str],
    evidence: Sequence[Mapping[str, Any]],
    base_count: int | None,
    candidate_count: int | None,
) -> str:
    parts: list[str] = []
    if "OUTPUT_SCHEMA_DIFF" in tags and evidence:
        item = evidence[0]
        if (
            item.get("expected_schema")
            and item.get("actual_schema")
            and item.get("expected_columns") == item.get("actual_columns")
        ):
            names = {
                20: "bigint",
                21: "smallint",
                23: "integer",
                25: "text",
                1042: "char",
                1043: "varchar",
                1700: "numeric",
                701: "double precision",
                700: "real",
                1082: "date",
                16: "boolean",
            }
            differences = [
                f"column {i}: expected {names.get(a, 'type OID ' + str(a))}, got {names.get(b, 'type OID ' + str(b))}"
                for i, (a, b) in enumerate(zip(item["expected_schema"], item["actual_schema"]), 1)
                if a != b
            ]
            return "The output types differ: " + "; ".join(differences) + "."
        return (
            f"The output schemas differ: the base query returns "
            f"{item.get('expected_columns')} columns and the candidate returns "
            f"{item.get('actual_columns')} columns."
        )
    if "ROW_COUNT_DIFF" in tags:
        parts.append(
            f"the base query returns {base_count} rows and the candidate returns {candidate_count} rows"
        )
    if evidence:
        item = evidence[0]
        row = _compact_row(item.get("row"))
        expected = item.get("expected_count")
        actual = item.get("actual_count")
        if item.get("kind") == "MISSING_ROW":
            parts.append(
                f"the candidate is missing result row {row}, which appears "
                f"{expected} times in the base result"
            )
        elif item.get("kind") == "EXTRA_ROW":
            parts.append(
                f"the candidate adds result row {row}, which appears {actual} times in the candidate result"
            )
        else:
            parts.append(
                f"result row {row} has different multiplicity: {expected} in "
                f"the base result and {actual} in the candidate result"
            )
    if "ORDER_DIFF" in tags and not parts:
        return (
            "The row values and multiplicities match, but the candidate violates the required output order."
        )
    if "MULTIPLICITY_DIFF" in tags and not parts:
        return "At least one complete result row has different multiplicity."
    if parts:
        return "; ".join(parts).capitalize() + "."
    return (
        "The verifier observed an output difference but could not classify it "
        "reliably from the available evidence."
    )


def execution_feedback(
    base: Mapping[str, Any],
    candidate: Mapping[str, Any],
    ordered_contract: bool,
    include_evidence: bool = True,
) -> dict[str, Any]:
    """Compare already-collected complete results without executing either SQL again."""
    comparison = "exact_ordered" if ordered_contract else "exact_bag"
    common = {
        "source": "execution",
        "scope": {"kind": "current_db_snapshot"},
        "comparison": comparison,
        "evidence": [],
        "hints": [],
    }
    if base["schema"] != candidate["schema"]:
        evidence = [
            {
                "kind": "OUTPUT_SCHEMA_DIFF",
                "expected_columns": len(base["schema"]),
                "actual_columns": len(candidate["schema"]),
                "expected_schema": list(base["schema"]),
                "actual_schema": list(candidate["schema"]),
            }
        ]
        evidence = evidence if include_evidence else []
        return {
            **common,
            "status": "MISMATCH_CURRENT_SNAPSHOT",
            "tags": ["OUTPUT_SCHEMA_DIFF"],
            "summary": _mismatch_summary(["OUTPUT_SCHEMA_DIFF"], evidence, None, None),
            "evidence": evidence,
        }

    counts_base: Counter[bytes] = base["counts"]
    counts_candidate: Counter[bytes] = candidate["counts"]
    if counts_base == counts_candidate:
        order_matches = base["ordered_rows"] == candidate["ordered_rows"]
        if ordered_contract and not order_matches:
            base_keys = base.get("order_keys")
            candidate_keys = candidate.get("order_keys")
            if (
                base_keys is not None
                and candidate_keys is not None
                and len(base_keys) == len(base["ordered_rows"])
                and len(candidate_keys) == len(candidate["ordered_rows"])
            ):

                def peer_groups(keys, rows):
                    groups = []
                    for key, row in zip(keys, rows):
                        if not groups or groups[-1][0] != key:
                            groups.append([key, Counter()])
                        groups[-1][1][row] += 1
                    return tuple((key, tuple(sorted(group.items()))) for key, group in groups)

                order_matches = peer_groups(base_keys, base["ordered_rows"]) == peer_groups(
                    candidate_keys, candidate["ordered_rows"]
                )
            else:
                # Without the base sort keys, a changed sequence may merely
                # reorder peers. Neither PASS nor ORDER_DIFF is justified.
                return {
                    **common,
                    "status": "UNKNOWN",
                    "tags": ["ORDER_CHECK_INCONCLUSIVE"],
                    "summary": "The output schema, row values, and multiplicities match, "
                    "but row order differs and the base ORDER BY keys cannot "
                    "be resolved from the output. Required order is unverified.",
                }
        if ordered_contract and not order_matches:
            return {
                **common,
                "status": "MISMATCH_CURRENT_SNAPSHOT",
                "tags": ["ORDER_DIFF"],
                "summary": _mismatch_summary(["ORDER_DIFF"], [], None, None),
            }
        label = "EXACT_ORDERED_MATCH" if ordered_contract else "EXACT_BAG_MATCH"
        peer_aware = ordered_contract and base.get("order_keys") is not None
        scope_text = (
            (
                "the output schema, row values, multiplicities, and required order "
                "allowing reordering among equal sort keys"
            )
            if peer_aware
            else "the output schema, row values, multiplicities, and required order"
            if ordered_contract
            else "the output schema, row values, and multiplicities"
        )
        return {
            **common,
            "status": "MATCH_CURRENT_SNAPSHOT",
            "tags": [label],
            "summary": (
                f"The complete results match on the current database snapshot: {scope_text} are identical."
            ),
        }

    differences = []
    for payload in sorted(counts_base.keys() | counts_candidate.keys()):
        if counts_base[payload] != counts_candidate[payload]:
            differences.append(
                {
                    "row": _display_canonical(json.loads(payload)),
                    "base_count": counts_base[payload],
                    "candidate_count": counts_candidate[payload],
                }
            )
    tags, evidence = _difference_facts(differences, int(base["row_count"]), int(candidate["row_count"]))
    evidence = evidence[:MAX_EVIDENCE] if include_evidence else []
    return {
        **common,
        "status": "MISMATCH_CURRENT_SNAPSHOT",
        "tags": tags,
        "summary": _mismatch_summary(tags, evidence, base["row_count"], candidate["row_count"]),
        "evidence": evidence[:MAX_EVIDENCE],
    }


# Fixed compact_v1 estimated plans

PLAN_RENDER_VERSION = "qep_v2_full_and_compact"


COMPACT_PLAN_POLICY = {
    "version": "compact_v1",
    "omit_public_schema": True,
    "omit_false_flags": ["Parallel Aware", "Async Capable"],
    "replace_plain_column_output_with_count": True,
    "preserve_expressions_and_unknown_fields": True,
}


def plain_columns(outputs):
    if not isinstance(outputs, list) or not outputs:
        return False
    try:
        return all(
            len(trees := parse(value, read="postgres")) == 1 and isinstance(trees[0], (exp.Column, exp.Star))
            for value in outputs
        )
    except Exception:
        return False


def render_plan(raw):
    lines = ["Estimated PostgreSQL plan (cost is not measured time):"]

    def walk(node, depth=0):
        props = {k: v for k, v in node.items() if k not in ("Plans", "Node Type", "Parent Relationship")}
        if props.get("Schema") == "public":
            props.pop("Schema")
        for key in COMPACT_PLAN_POLICY["omit_false_flags"]:
            if props.get(key) is False:
                props.pop(key)
        if plain_columns(props.get("Output")) and "Output Column Count" not in props:
            props["Output Column Count"] = len(props.pop("Output"))
        relationship = node.get("Parent Relationship", "Root")
        lines.append(
            "  " * depth
            + relationship
            + ": "
            + node["Node Type"]
            + " "
            + json.dumps(props, ensure_ascii=False, separators=(",", ":"))
        )
        for child in node.get("Plans", []):
            walk(child, depth + 1)

    for index, statement in enumerate(raw):
        if len(raw) > 1:
            lines.append(f"Statement {index + 1}:")
        # Keep fields outside the Plan tree as well.
        metadata = {k: v for k, v in statement.items() if k != "Plan"}
        if metadata:
            lines.append("Plan metadata: " + json.dumps(metadata, ensure_ascii=False, separators=(",", ":")))
        walk(statement["Plan"])
    return "\n".join(lines)


# Read-only database, shared snapshot, and complete result retrieval

SAFE_TYPES = {
    "INT",
    "INTEGER",
    "BIGINT",
    "SMALLINT",
    "DECIMAL",
    "NUMERIC",
    "REAL",
    "DOUBLE PRECISION",
    "FLOAT",
    "TEXT",
    "VARCHAR",
    "CHAR",
    "DATE",
    "TIMESTAMP",
    "BOOLEAN",
    "INTERVAL",
}


SAFE_FUNCTIONS = set(
    "AND OR EXISTS ANONYMOUS SUM COUNT AVG MIN MAX COALESCE NULLIF CASE IF CAST TRY_CAST EXTRACT SUBSTRING TRIM LTRIM RTRIM UPPER LOWER LENGTH CHAR_LENGTH CONCAT CONCAT_WS ABS ROUND FLOOR CEIL CEILING MOD POWER SQRT RANK DENSE_RANK ROW_NUMBER LAG LEAD FIRST_VALUE LAST_VALUE NTH_VALUE NTILE PERCENT_RANK CUME_DIST GROUPING DATE_PART DATE_TRUNC STR_POSITION REPLACE GREATEST LEAST STDDEV STDDEV_SAMP STDDEV_POP VARIANCE VAR_SAMP VAR_POP CURRENT_DATE".split()
)


SAFE_FUNCTIONS.add("GROUP_CONCAT")


def validate_sql(sql):
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError("Expected a nonempty SQL string")
    trees = [t for t in parse(sql, read="postgres") if t is not None and not isinstance(t, exp.Semicolon)]
    if len(trees) != 1 or not isinstance(trees[0], exp.Query):
        raise ValueError("Only one SELECT/query is allowed")
    tree = trees[0]
    banned = (exp.DDL, exp.DML, exp.Into, exp.Lock, exp.Command)
    for node in tree.walk():
        if isinstance(node, banned):
            raise ValueError("Writes, DDL, locks and commands are forbidden")
        if isinstance(node, exp.Table) and (node.catalog or node.db not in ("", "public")):
            raise ValueError("Only public benchmark tables are allowed")
        if isinstance(node, exp.Dot) and isinstance(node.expression, exp.Func):
            raise ValueError("Qualified function calls are unsupported")
        if isinstance(node, exp.Anonymous) and node.name.lower() not in {
            "stddev_samp",
            "stddev_pop",
            "variance",
            "var_samp",
            "var_pop",
            "grouping",
        }:
            raise ValueError("Function is not on the read-only allowlist: " + node.name)
        if isinstance(node, exp.Func) and node.sql_name().upper() not in SAFE_FUNCTIONS:
            raise ValueError("Function is not on the read-only allowlist: " + node.sql_name())
        if (
            isinstance(node, exp.Cast)
            and node.args["to"].sql(dialect="postgres").upper().split("(")[0] not in SAFE_TYPES
        ):
            raise ValueError("Unsupported cast target")
    return tree


def sql_identity(sql):
    """Canonical identity for detecting comment- and formatting-only changes."""
    return validate_sql(sql).sql(dialect="postgres", normalize=True, comments=False, pretty=False)


def has_output_order(tree):
    """Compare returned sequences when the outer query explicitly requests order."""
    while isinstance(tree, exp.Subquery):
        if tree.args.get("order") is not None:
            return True
        tree = tree.this
    return isinstance(tree, exp.Query) and tree.args.get("order") is not None


def output_order_key_indices(tree, output_columns=None):
    """Map base sort keys to result positions, expanding stars via DB metadata.

    For a star projection, AST positions are not result-column positions. Only
    output names and ordinals can be resolved safely from cursor.description;
    source-qualified keys and expressions still require lineage information.
    """
    while isinstance(tree, exp.Subquery):
        if tree.args.get("order") is not None:
            break
        tree = tree.this
    order = tree.args.get("order") if isinstance(tree, exp.Query) else None
    if order is None:
        return None
    projections = list(tree.selects)
    if not projections:
        return None
    has_star = any(projection.is_star for projection in projections)
    if has_star and output_columns is None:
        return None

    def identifier_name(identifier):
        return identifier.name if identifier.args.get("quoted") else identifier.name.lower()

    names = {}
    expressions = {}
    if output_columns is not None:
        for index, name in enumerate(output_columns):
            names.setdefault(name, []).append(index)
    for index, projection in enumerate(projections):
        if has_star:
            continue
        value = projection.this if isinstance(projection, exp.Alias) else projection
        if output_columns is None:
            identifier = (
                projection.args.get("alias")
                if isinstance(projection, exp.Alias)
                else value.this
                if isinstance(value, exp.Column)
                else None
            )
            if isinstance(identifier, exp.Identifier):
                names.setdefault(identifier_name(identifier), []).append(index)
        expressions.setdefault(value.sql(dialect="postgres", normalize=True), []).append(index)
    indices = []
    for ordered in order.expressions:
        value = ordered.this if isinstance(ordered, exp.Ordered) else ordered
        matches = []
        if isinstance(value, exp.Literal) and not value.is_string:
            try:
                ordinal = int(value.this)
            except (TypeError, ValueError):
                return None
            column_count = len(output_columns) if output_columns is not None else len(projections)
            if ordinal < 1 or ordinal > column_count:
                return None
            matches = [ordinal - 1]
        elif isinstance(value, exp.Column) and not value.table:
            matches = names.get(identifier_name(value.this), [])
        if not matches:
            matches = expressions.get(value.sql(dialect="postgres", normalize=True), [])
        if len(matches) != 1:
            return None
        indices.append(matches[0])
    return tuple(indices)


def referenced_tables(tree):
    # PostgreSQL folds unquoted identifiers to lower case. Normalize a copy so
    # metadata lookup respects this rule without changing submitted SQL/literals.
    from sqlglot.optimizer.normalize_identifiers import normalize_identifiers

    tree = normalize_identifiers(tree.copy(), dialect="postgres")
    names = set()
    for scope in traverse_scope(tree):
        for source in scope.sources.values():
            if isinstance(source, exp.Table):
                names.add(source.name)
    return sorted(names)


def read_metadata(conn, tables=None):
    """One trusted metadata reader for exploration and verification; never reads rows."""
    with conn.cursor() as c:
        c.execute(
            "SELECT c.relname FROM pg_class c WHERE c.relnamespace='public'::regnamespace AND c.relkind IN ('r','p') ORDER BY c.relname"
        )
        available = [r[0] for r in c.fetchall()]
        if tables is None:
            return {"tables": available}
        if not isinstance(tables, list) or any(not isinstance(t, str) for t in tables):
            raise ValueError("tables must be a list of table names")
        if set(tables) - set(available):
            raise ValueError("Unknown tables: " + ", ".join(sorted(set(tables) - set(available))))
        result = {}
        for table in dict.fromkeys(tables):
            c.execute(
                """SELECT a.attname, format_type(a.atttypid,a.atttypmod), a.attnotnull
                FROM pg_attribute a JOIN pg_class r ON r.oid=a.attrelid
                WHERE r.relnamespace='public'::regnamespace AND r.relname=%s
                AND a.attnum>0 AND NOT a.attisdropped ORDER BY a.attnum""",
                (table,),
            )
            columns = [{"name": n, "type": t, "nullable": not nn} for n, t, nn in c.fetchall()]
            c.execute(
                """SELECT conname, contype, convalidated, condeferrable, condeferred,
                pg_get_constraintdef(oid,true),
                ARRAY(SELECT a.attname FROM unnest(conkey) WITH ORDINALITY k(num,ord)
                      JOIN pg_attribute a ON a.attrelid=conrelid AND a.attnum=k.num ORDER BY k.ord),
                (SELECT relname FROM pg_class WHERE oid=confrelid),
                ARRAY(SELECT a.attname FROM unnest(confkey) WITH ORDINALITY k(num,ord)
                      JOIN pg_attribute a ON a.attrelid=confrelid AND a.attnum=k.num ORDER BY k.ord),
                confmatchtype
                FROM pg_constraint WHERE conrelid=%s::regclass ORDER BY conname""",
                ("public." + table,),
            )
            constraints = [
                dict(
                    zip(
                        [
                            "name",
                            "kind",
                            "validated",
                            "deferrable",
                            "deferred",
                            "definition",
                            "columns",
                            "referenced_table",
                            "referenced_columns",
                            "match_type",
                        ],
                        r,
                    )
                )
                for r in c.fetchall()
            ]
            c.execute(
                """SELECT i.relname, pg_get_indexdef(x.indexrelid), x.indisvalid, x.indisready,
                x.indisunique, pg_get_expr(x.indpred,x.indrelid)
                FROM pg_index x JOIN pg_class i ON i.oid=x.indexrelid
                WHERE x.indrelid=%s::regclass ORDER BY i.relname""",
                ("public." + table,),
            )
            indexes = [
                dict(zip(["name", "definition", "valid", "ready", "unique", "predicate"], r))
                for r in c.fetchall()
            ]
            result[table] = {"columns": columns, "constraints": constraints, "indexes": indexes}
    return result


def get_plan(conn, sql):
    validate_sql(sql)
    from .qep import EXPLAIN_SQL

    with conn.cursor() as cur:
        cur.execute(EXPLAIN_SQL + sql)
        return cur.fetchone()[0]


def execute_signature(
    conn,
    sql,
    row_limit=1000000,
    wall_timeout=300,
    cursor_name="execution_compare",
    order_key_indices=None,
    *,
    order_tree=None,
):
    """Read a complete result into an exact canonical bag signature."""
    validate_sql(sql)
    started = time.monotonic()
    count = 0
    null_cells = 0
    all_null_rows = 0
    bag = CanonicalMultisetFingerprint()
    counts = Counter()
    ordered_rows = []
    order_keys = []
    with conn.cursor() as settings:
        settings.execute("SELECT setting::int FROM pg_settings WHERE name='statement_timeout'")
        statement_timeout = settings.fetchone()[0]

    def remaining_timeout():
        remaining = int((wall_timeout - (time.monotonic() - started)) * 1000)
        if remaining <= 0:
            raise TimeoutError(f"execution wall time exceeded {wall_timeout} seconds")
        # A named cursor runs a separate PostgreSQL statement for every FETCH.
        # Limit each blocking operation by the remaining total read budget.
        limit = min(statement_timeout, remaining) if statement_timeout else remaining
        with conn.cursor() as settings:
            settings.execute("SELECT set_config('statement_timeout', %s, true)", (str(limit),))

    remaining_timeout()
    with conn.cursor(name=cursor_name) as cur:
        cur.execute(sql)
        schema = ()
        while True:
            remaining_timeout()
            rows = cur.fetchmany(5000)
            # Named cursors expose the result description after the first FETCH,
            # including when the result has no rows.
            schema = tuple(column.type_code for column in (cur.description or ()))
            if order_tree is not None:
                order_key_indices = output_order_key_indices(
                    order_tree, [column.name for column in (cur.description or ())]
                )
                order_tree = None
            if order_key_indices is not None and any(index >= len(schema) for index in order_key_indices):
                # A candidate with fewer columns is a schema mismatch, not a read failure.
                order_key_indices = None
            if time.monotonic() - started > wall_timeout:
                raise TimeoutError(f"execution wall time exceeded {wall_timeout} seconds")
            if not rows:
                break
            for row in rows:
                count += 1
                if count > row_limit:
                    raise ValueError(f"execution result row limit exceeded ({row_limit})")
                null_count = sum(value is None for value in row)
                null_cells += null_count
                all_null_rows += int(bool(row) and null_count == len(row))
                payload = canonical_row_payload(row)
                bag.update(row)
                counts[payload] += 1
                ordered_rows.append(payload)
                if order_key_indices is not None:
                    order_keys.append(canonical_row_payload(tuple(row[index] for index in order_key_indices)))
            if time.monotonic() - started > wall_timeout:
                raise TimeoutError(f"execution wall time exceeded {wall_timeout} seconds")
    with conn.cursor() as settings:
        settings.execute("SELECT set_config('statement_timeout', %s, true)", (str(statement_timeout),))
    flags = []
    if count == 0:
        flags.append("EMPTY_RESULT")
    if count > 0 and all_null_rows == count:
        flags.append("ALL_NULL_RESULT")
    if 0 < count <= 5:
        flags.append("FEW_ROWS")
    quality = {
        "row_count": count,
        "column_count": len(schema),
        "null_cells": null_cells,
        "all_null_rows": all_null_rows,
        "few_rows_threshold": 5,
        "flags": flags,
    }
    return (time.monotonic() - started) * 1000, {
        "schema": schema,
        "row_count": count,
        "fingerprint": bag.to_dict(),
        "counts": counts,
        "ordered_rows": tuple(ordered_rows),
        "order_keys": tuple(order_keys) if order_key_indices is not None else None,
        "order_key_indices": order_key_indices,
        "result_quality": quality,
    }


def execution_error_feedback(exc, ordered_contract):
    message = type(exc).__name__ + ": " + str(exc)
    lowered = message.lower()
    from .timeouts import is_sql_execution_timeout

    if is_sql_execution_timeout(exc):
        tag = "EXECUTION_TIMEOUT"
    elif "row limit" in lowered:
        tag = "RESULT_LIMIT_EXCEEDED"
    else:
        tag = "EXECUTION_ERROR"
    return {
        "status": "UNKNOWN",
        "source": "execution",
        "scope": {"kind": "current_db_snapshot"},
        "comparison": "exact_ordered" if ordered_contract else "exact_bag",
        "tags": [tag],
        "summary": message,
        "evidence": [],
        "hints": [],
    }


def connect_postgres(dsn, timeout_sec=300):
    """Use a fixed two-worker ceiling for tools, snapshots and terminal queries."""
    try:
        conn = psycopg2.connect(dsn, connect_timeout=5)
    except psycopg2.OperationalError as exc:
        # PostgreSQL may omit pgcode on connection-establishment errors. Only
        # these explicit capacity errors are admission waits, never SQL failures.
        message = str(exc).lower()
        if getattr(exc, "pgcode", None) == "53300" or any(
            text in message
            for text in (
                "remaining connection slots are reserved",
                "sorry, too many clients already",
                "too many connections for role",
                "too many connections for database",
            )
        ):
            from .queue_wait import QueuePending

            raise QueuePending("postgres_connections", "PostgreSQL connection capacity is busy") from exc
        raise
    try:
        conn.set_session(readonly=True, autocommit=False)
        with conn.cursor() as cur:
            cur.execute(
                "SELECT set_config('statement_timeout', %s, false), "
                "set_config('lock_timeout', '3000', false), "
                "set_config('max_parallel_workers_per_gather', '2', false), "
                "set_config('search_path', 'pg_catalog,public', false)",
                (str(max(1, int(timeout_sec * 1000))),),
            )
            cur.execute(
                "SELECT rolsuper, rolcreaterole, rolcreatedb, rolreplication, "
                "rolbypassrls FROM pg_roles WHERE rolname=current_user"
            )
            if any(cur.fetchone()):
                raise ValueError("Use a restricted PostgreSQL reader role")
            cur.execute(
                "SELECT EXISTS (SELECT 1 FROM pg_class WHERE "
                "relnamespace='public'::regnamespace AND relkind IN ('r','p') AND "
                "(pg_has_role(relowner,'USAGE') OR "
                "has_table_privilege(oid,'INSERT,UPDATE,DELETE,TRUNCATE,TRIGGER')))"
            )
            if cur.fetchone()[0]:
                raise ValueError("Reader must not own or modify benchmark tables")
        conn.commit()
        return conn
    except BaseException:
        conn.close()
        raise


@contextmanager
def transaction(conn, snapshot=None):
    """Every operation uses the run's exported MVCC snapshot, including after timeout."""
    conn.rollback()
    try:
        with conn.cursor() as cur:
            cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            if snapshot is not None:
                cur.execute("SET TRANSACTION SNAPSHOT %s", (snapshot,))
        yield conn
    finally:
        conn.rollback()


class DatabaseSnapshot:
    """Keep one snapshot alive for all correctness checks, model tools and final timing."""

    def __init__(self, dsn, timeout=300):
        self.dsn, self.timeout = dsn, timeout
        self.conn = None

    def __enter__(self):
        self.conn = connect_postgres(self.dsn, self.timeout)
        try:
            with self.conn.cursor() as cur:
                cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
                cur.execute("SELECT pg_export_snapshot()")
                self.snapshot = cur.fetchone()[0]
                cur.execute(
                    "SELECT current_database(), version(), current_user, "
                    "current_setting('transaction_read_only')"
                )
                name, version, reader, readonly = cur.fetchone()
                cur.execute("SELECT datcollate, datctype FROM pg_database WHERE datname=current_database()")
                collate, ctype = cur.fetchone()
                cur.execute(
                    "SELECT name,setting,unit FROM pg_settings WHERE name IN "
                    "('work_mem','shared_buffers','max_parallel_workers_per_gather',"
                    "'random_page_cost','effective_cache_size','jit','statement_timeout') ORDER BY name"
                )
                settings = {n: {"value": s, "unit": u} for n, s, u in cur.fetchall()}
                cur.execute(
                    "SELECT count(*) FROM pg_stat_activity WHERE datname=current_database() "
                    "AND pid<>pg_backend_pid() AND state='active' AND backend_type='client backend'"
                )
                active = cur.fetchone()[0]
                cur.execute(
                    "SELECT c.relname,c.reltuples,c.relpages,s.last_analyze::text, "
                    "s.last_autoanalyze::text FROM pg_class c "
                    "LEFT JOIN pg_stat_all_tables s ON s.relid=c.oid "
                    "WHERE c.relnamespace='public'::regnamespace AND c.relkind IN ('r','p') "
                    "ORDER BY c.relname"
                )
                table_stats = [
                    dict(zip(("table", "estimated_rows", "pages", "last_analyze", "last_autoanalyze"), row))
                    for row in cur.fetchall()
                ]
                cur.execute(
                    "SELECT tablename,attname,null_frac,avg_width,n_distinct,correlation "
                    "FROM pg_stats WHERE schemaname='public' ORDER BY tablename,attname"
                )
                column_stats = [
                    dict(
                        zip(
                            (
                                "table",
                                "column",
                                "null_fraction",
                                "average_width",
                                "distinct_estimate",
                                "correlation",
                            ),
                            row,
                        )
                    )
                    for row in cur.fetchall()
                ]
            self.environment = {
                "database": name,
                "server_version": version,
                "reader": reader,
                "readonly": readonly,
                "collation": collate,
                "ctype": ctype,
                "settings": settings,
                "exported_snapshot": self.snapshot,
                "other_active_clients_at_start": active,
                "planner_table_statistics": table_stats,
                "planner_column_statistics": column_stats,
            }
            return self
        except BaseException:
            self.conn.close()
            raise

    def __exit__(self, *_):
        try:
            self.conn.rollback()
        finally:
            self.conn.close()


def compare_sql_results(
    conn, base, candidate, *, snapshot=None, row_limit=1000000, wall_timeout=300
):
    """Execute both SQL queries on the same snapshot and compare complete results."""
    tree = validate_sql(base)
    ordered = has_output_order(tree)
    keys = output_order_key_indices(tree) if ordered else None
    timings = {}
    stage = "base"
    try:
        with transaction(conn, snapshot):
            timings["base_ms"], expected = execute_signature(
                conn, base, row_limit, wall_timeout, "check_base", keys, order_tree=tree
            )
            stage = "candidate"
            keys = expected.get("order_key_indices", keys)
            timings["candidate_ms"], actual = execute_signature(
                conn, candidate, row_limit, wall_timeout, "check_candidate", keys
            )
            feedback = execution_feedback(expected, actual, ordered, include_evidence=True)
            feedback.update(
                timings=timings,
                result_quality={"base": expected["result_quality"], "candidate": actual["result_quality"]},
                correctness_basis="original_base_execution",
                original_base_result_verified=True,
            )
            return feedback
    except Exception as exc:
        result = execution_error_feedback(exc, ordered)
        result.update(
            failed_side=stage,
            candidate_executed=stage == "candidate",
            timings=timings,
            correctness_basis="original_base_execution",
        )
        return result


# Three model-facing tools


class SqlToolState:
    def __init__(self, conn, base, *, snapshot=None, row_limit=1000000, timeout=300):
        self.conn, self.base = conn, base
        self.snapshot = snapshot
        self.row_limit, self.timeout = row_limit, timeout
        self.base_identity = sql_identity(base)
        self.base_info = None
        self.checks = {}
        self.pending_comparison = None

    def take_comparison(self):
        result, self.pending_comparison = self.pending_comparison, None
        return result

    def context_key(self, sql):
        names = read_metadata(self.conn)["tables"]
        metadata = read_metadata(self.conn, names)
        # Checks remain episode/snapshot-local and metadata-sensitive. Canonical SQL
        # preserves literals, quoted names, output aliases and all query structure.
        return sql_identity(sql), hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()

    def call(self, name, arguments):
        if name == "get_base_sql_info":
            if arguments:
                raise ValueError("get_base_sql_info takes no arguments")
            if self.base_info is None:
                with transaction(self.conn, self.snapshot):
                    tables = referenced_tables(validate_sql(self.base))
                    self.base_info = {
                        "tables": read_metadata(self.conn, tables),
                        "plan": render_plan(get_plan(self.conn, self.base)),
                    }
            return self.base_info, False
        if name not in ("compare_sql", "submit_sql"):
            raise ValueError("Unknown tool: " + name)
        if set(arguments) != {"sql"}:
            raise ValueError("Exactly one sql argument is required")
        sql = arguments["sql"]
        self.pending_comparison = None
        try:
            validate_sql(sql)
            with transaction(self.conn, self.snapshot):
                key = self.context_key(sql)
                if key not in self.checks:
                    get_plan(self.conn, sql)
        except Exception as exc:
            result = {
                "status": "INVALID_CANDIDATE",
                "tags": ["INVALID_CANDIDATE"],
                "summary": str(exc),
                "evidence": [],
                "hints": [],
            }
            if name == "compare_sql":
                self.pending_comparison = {"comparison_result": result, "cached": False}
            return result, False
        if name == "compare_sql":
            cached = key in self.checks and self.checks[key]["status"] in {
                "MATCH_CURRENT_SNAPSHOT", "MISMATCH_CURRENT_SNAPSHOT", "MISMATCH"
            }
            started = time.monotonic()
            if not cached:
                self.checks[key] = compare_sql_results(
                    self.conn,
                    self.base,
                    sql,
                    snapshot=self.snapshot,
                    row_limit=self.row_limit,
                    wall_timeout=self.timeout,
                )
            self.pending_comparison = {
                "comparison_result": self.checks[key],
                "cached": cached,
                "execution_seconds": time.monotonic() - started,
            }
            return actor_feedback(self.checks[key]), False
        if sql_identity(sql) == self.base_identity:
            explored = any(k[1] == key[1] and sql_identity(k[0]) != self.base_identity for k in self.checks)
            if not explored:
                return {"submitted": False, "status": "EXPLORATION_REQUIRED", "return_base": True}, False
            return {
                "submitted": True,
                "return_base": True,
                "check": {"status": "BASE_FALLBACK"},
                "reason": "NO_PROMISING_REWRITE",
            }, True
        if key not in self.checks:
            return {"submitted": False, "status": "MISSING_CHECKS", "missing": ["compare_sql"]}, False
        check = self.checks[key]
        if check["status"] not in ("MATCH_CURRENT_SNAPSHOT",):
            return {
                "submitted": False,
                "status": "REJECTED_CANDIDATE",
                "reason": "Obtain a PASS for this exact SQL before submission",
            }, False
        return {"submitted": True, "return_base": False, "check": actor_feedback(check)}, True


class LocalSqlEpisode(SqlToolState):
    def __init__(self, extra_info, config=None):
        self.config = dict(config or {})
        from .config_validation import validate_execution_config

        validate_execution_config(self.config)
        from . import evaluation

        self.evaluator = evaluation
        self.item = normalize_item(extra_info)
        self.measurement_group_id = extra_info.get("measurement_group_id")
        self.scale = extra_info.get("database_scale", self.config.get("database_scale", 1))
        self.timeout = int(self.config.get("db_timeout_sec", 300))
        self.row_limit = int(self.config.get("compare_row_limit", 1000000))
        self.max_turns = int(self.config.get("max_turns", 8))
        self.max_tools = int(self.config.get("max_tools", 6))
        if min(self.timeout, self.row_limit, self.max_turns, self.max_tools, self.scale) <= 0:
            raise ValueError("Timeout, row limit, scale and budgets must be positive")
        self.episode_index = int(extra_info.get("episode_index", 0))
        self.lock_path = Path(self.config.get("database_lock") or self.evaluator.DATABASE_LOCK)
        self.conn = self.snapshot_context = self.database = None
        self.candidate = None
        self.submission = None
        self.comparisons = []
        self.endpoint = None
        self._opened = False
        self._closed = False
        self._mutex = threading.RLock()

    def _dsn(self):
        dsn = self.config.get("dsn") or os.environ.get("SQL_BENCHMARK_DSN")
        if not dsn:
            path = self.config.get("db_dsn_map") or os.environ.get("SQL_RL_DB_DSN_MAP")
            if path:
                dsn = json.loads(Path(path).read_text()).get(self.item["database"])
        if not dsn:
            raise ValueError("Set SQL_BENCHMARK_DSN or db_dsn_map with a database key")
        return dsn

    def open(self):
        with self._mutex:
            if self._closed:
                raise RuntimeError("Episode is closed")
            if self._opened or self.conn is not None:
                return self
            self.dsn = self._dsn()
            try:
                with self.evaluator.database_lock(self.lock_path):
                    provider = self.config.get("_snapshot_provider", DatabaseSnapshot)
                    self.snapshot_context = provider(self.dsn, self.timeout)
                    self.database = self.snapshot_context.__enter__()
                    if self.config.get("_connection_provider") is None:
                        self.conn = connect_postgres(self.dsn, self.timeout)
                    with self._connection_scope():
                        with transaction(self.conn, self.database.snapshot):
                            get_plan(self.conn, self.item["base_sql"])
                        super().__init__(
                            self.conn,
                            self.item["base_sql"],
                            snapshot=self.database.snapshot,
                                    row_limit=self.row_limit,
                            timeout=self.timeout,
                        )
                    self._opened = True
                return self
            except QueuePending:
                # Initialization has not completed; clean partial resources but
                # keep this episode eligible for the same pending open.
                self.close()
                self._closed = False
                raise
            except BaseException:
                self.close()
                raise

    @contextmanager
    def _connection_scope(self):
        """Attach a borrowed connection only for this operation; keep SQL state."""
        if self.conn is not None:
            yield self.conn
            return
        provider = self.config["_connection_provider"]
        with provider(self.dsn, self.timeout) as conn:
            self.conn = conn
            try:
                yield conn
            finally:
                self.conn = None

    def call(self, name, arguments):
        with self._mutex:
            if self.submission is not None:
                raise RuntimeError("Episode already ended with an accepted submission")
            validate_arguments(name, arguments)
            self.open()
            with self.evaluator.database_lock(self.lock_path), self._connection_scope():
                try:
                    result, ended = super().call(name, arguments)
                    if name == "compare_sql":
                        comparison = self.take_comparison() or {"comparison_result": result}
                        self.comparisons.append(comparison)
                finally:
                    self.conn.rollback()
            if ended and result.get("submitted") is True:
                self.candidate = arguments["sql"]
                self.submission = result
            return result, ended

    def finish_requires_database(self):
        """Whether finishing needs DB admission; called under the session mutex."""
        if self.endpoint is not None:
            return False
        if not self._opened and self.conn is None:
            return True  # A fresh local episode still needs open() validation.
        return self.candidate is not None and sql_identity(self.item["base_sql"]) != sql_identity(
            self.candidate
        )

    def finish(self):
        """Evaluate the accepted submission; the registry owns sharing and retry policy."""
        with self._mutex:
            if self.endpoint is not None:
                return self.endpoint
            self.open()
            needs_db = self.finish_requires_database()
            gate = self.evaluator.database_lock(self.lock_path) if needs_db else nullcontext()
            pooled = needs_db and self.config.get("_connection_provider") is not None
            lease = self._connection_scope() if pooled else nullcontext()
            with gate, lease:
                self.endpoint = self.evaluator.evaluate(
                    self.dsn,
                    self.item["base_sql"],
                    self.candidate,
                    snapshot=self.database.snapshot,
                    timeout=self.timeout,
                    row_limit=self.row_limit,
                    candidate_first=bool(self.episode_index % 2),
                    timing_policy=self.config.get("timing_policy", ADAPTIVE_POLICY),
                    **(
                        {"timing_refinement": self.config["timing_refinement"]}
                        if "timing_refinement" in self.config
                        else {}
                    ),
                    **(
                        {"shared_timing": self.config["_shared_timing"]}
                        if "_shared_timing" in self.config
                        else {}
                    ),
                    **({"connection": self.conn} if pooled else {}),
                )
            return self.endpoint

    def facts(self):
        return dict(
            query_id=self.item["query_id"],
            database=self.item["database"],
            base_sql_sha256=self.item["base_sql_sha256"],
            candidate_sql=self.candidate,
            submission=self.submission,
            comparisons=self.comparisons,
            endpoint=self.endpoint,
            implementation="local",
            reward_policy="remote_facts_only",
        )

    def close(self):
        with self._mutex:
            try:
                if self.conn is not None:
                    self.conn.close()
            finally:
                self.conn = None
                try:
                    if self.database is not None:
                        self.snapshot_context.__exit__(None, None, None)
                finally:
                    self.database = None
                    self._closed = True
