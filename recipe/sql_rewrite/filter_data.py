"""Filter existing native trajectories without rewriting messages or splitting data."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import median

from sqlglot.errors import SqlglotError

from eval.eval import submitted_sql
from eval.tools import sql_identity
from rl.qep import checked_change

MIN_SPEEDUP = 1.2
BASE_SQL = re.compile(r"## Base SQL\s*```sql\n(.*?)\n```", re.S)


def positive(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def filter_reason(row):
    """Return None for a retained trajectory, otherwise an explicit rejection reason."""
    if row.get("end_reason") != "submitted":
        return "not_submitted"
    endpoint = (row.get("evaluation") or {}).get("endpoint") or {}
    if endpoint.get("status") != "measured" or endpoint.get("is_match") is not True:
        return "not_execution_verified"
    if endpoint.get("base_time_is_imputed") or endpoint.get("original_base_result_verified") is not True:
        return "not_original_base_execution"
    if endpoint.get("return_base") is True:
        return "returned_original_sql"
    times = [endpoint.get("base_time_ms"), endpoint.get("optimized_time_ms")]
    speedup = endpoint.get("speedup")
    if not all(positive(value) for value in [*times, speedup]):
        return "missing_measured_timing"
    if not math.isclose(times[0] / times[1], speedup, rel_tol=1e-9):
        return "inconsistent_speedup"
    for side, reported in zip(("base", "optimized"), times):
        runs = endpoint.get(side + "_time_runs_ms")
        if runs is not None and (
            not runs or not all(positive(value) for value in runs)
            or not math.isclose(median(runs), reported, rel_tol=1e-9)
        ):
            return "inconsistent_timing_samples"
    if speedup <= MIN_SPEEDUP:
        return "speedup_not_above_1_2"
    base = row.get("base_sql")
    if not base:
        for message in row.get("messages", []):
            if message.get("role") == "user":
                match = BASE_SQL.search(message.get("content") or "")
                if match:
                    base = match[1]
                    break
    try:
        candidate = submitted_sql(row)
        if not base or not candidate:
            return "missing_original_or_submitted_sql"
        if sql_identity(base) == sql_identity(candidate):
            return "unchanged_canonical_sql"
    except (KeyError, TypeError, ValueError, SqlglotError):
        return "invalid_sql_or_submission"
    try:
        if not checked_change(endpoint.get("qep")):
            return "unchanged_plan_structure"
    except (KeyError, TypeError, ValueError):
        return "missing_or_invalid_plan_evidence"
    quality = (endpoint.get("result_quality") or {}).get("base") or {}
    rows, null_rows = quality.get("row_count"), quality.get("all_null_rows")
    if type(rows) is not int or type(null_rows) is not int or not 0 <= null_rows <= rows:
        return "missing_result_quality"
    if rows == 0 or null_rows == rows:
        return "uninformative_base_result"
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.resolve() in {path.resolve() for path in args.input}:
        parser.error("Output must differ from every input")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rejected = Counter()
    kept = total = 0
    # Existing output files are never overwritten. Accepted source records stay verbatim.
    with args.output.open("x") as output:
        for path in args.input:
            with path.open() as source:
                for line in source:
                    if not line.strip():
                        continue
                    total += 1
                    try:
                        row = json.loads(line)
                        reason = filter_reason(row) if isinstance(row, dict) else "invalid_record"
                    except (AttributeError, TypeError, ValueError, KeyError):
                        reason = "invalid_record"
                    if reason:
                        rejected[reason] += 1
                    else:
                        output.write(line if line.endswith("\n") else line + "\n")
                        kept += 1
    print(json.dumps({
        "input": total, "kept": kept, "rejected": dict(rejected),
        "min_speedup_exclusive": MIN_SPEEDUP,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
