"""Optional, bounded extra measurements. Never replace or discard completed runs."""

import math
import statistics
import time

VERSION = "bounded_refinement_v1"
BUDGET_MS = 30000
SPREAD_LIMIT = 1.5
BOUNDARY_FRACTION = 0.10
BOUNDARIES = (0.8, 1.0)  # Current slowdown and positive-speedup gates; no teacher RPC.


def quality(samples):
    values = [s["execution_time_ms"] for s in samples]
    diag = [s.get("diagnostics") for s in samples]
    return dict(
        spread_ratio=max(values) / min(values),
        worker_shortfall=any(d and d.get("worker_shortfall", 0) > 0 for d in diag),
        diagnostics_complete=all(d and d.get("worker_counts_complete") is True for d in diag),
        plan_variants=len({d["plan_structure_sha256"] for d in diag if d}),
    )


def reasons_for(samples, near_boundary=False):
    q = quality(samples)
    reasons = []
    if q["spread_ratio"] >= SPREAD_LIMIT:
        reasons.append("sample_spread")
    if q["worker_shortfall"]:
        reasons.append("worker_shortfall")
    if q["plan_variants"] > 1:
        reasons.append("execution_plan_changed")
    if near_boundary:
        reasons.append("reward_boundary")
    return reasons


def near_boundary(result):
    b, c = result["base_time_runs_ms"], result["optimized_time_runs_ms"]
    if not b or not c or not result.get("qep", {}).get("changed"):
        return False
    speed = statistics.median(b) / statistics.median(c)
    return any(abs(speed / threshold - 1) <= BOUNDARY_FRACTION for threshold in BOUNDARIES)


class Refiner:
    def __init__(self, result, timeout):
        self.result, self.timeout = result, timeout
        self.audit = result["timing_refinement"] = dict(
            version=VERSION, budget_ms=BUDGET_MS, spent_ms=0.0, sides={}
        )

    def refine(self, side, sql, conn, snapshot, measure, boundary=False):
        result = self.result
        runs = result[side + "_time_runs_ms"]
        samples = [s for s in result["samples"] if s["query"] == side]
        initial = len(runs)
        reasons = reasons_for(samples, boundary)
        target = (3 if initial < 3 else 5) if reasons else initial
        entry = self.audit["sides"][side] = dict(
            initial_runs=initial,
            target_runs=target,
            reasons=reasons,
            before=quality(samples),
            attempts=[],
            stop_reason="not_triggered",
        )
        if reasons:
            remaining = BUDGET_MS - self.audit["spent_ms"]
            # Conservative admission: use the slowest observed execution, not the fastest.
            if max(runs) * (target - initial) > remaining:
                entry["stop_reason"] = "estimated_cost_exceeds_budget"
            else:
                entry["stop_reason"] = "completed"
                for _ in range(target - initial):
                    remaining = BUDGET_MS - self.audit["spent_ms"]
                    if remaining < 1:
                        entry["stop_reason"] = "budget_exhausted"
                        break
                    limit = max(1, int(min(remaining, self.timeout * 1000)))
                    attempt = dict(timeout_ms=limit)
                    entry["attempts"].append(attempt)
                    started = time.monotonic()
                    try:
                        sample = measure(conn, sql, snapshot, timeout_ms=limit)
                        attempt.update(status="completed", execution_time_ms=sample["execution_time_ms"])
                        runs.append(sample["execution_time_ms"])
                        result["samples"].append(dict(sample, query=side, round=len(runs), supplemental=True))
                    except Exception as exc:
                        from .timeouts import is_sql_execution_timeout

                        if not is_sql_execution_timeout(exc):
                            raise
                        # This is an OPTIONAL, shorter-budget probe, not a 300s SQL failure.
                        attempt.update(status="budget_timeout", error=str(exc))
                        entry["stop_reason"] = "budget_timeout"
                        break
                    finally:
                        attempt["wall_ms"] = (time.monotonic() - started) * 1000
                        self.audit["spent_ms"] += attempt["wall_ms"]
                        if side == "base":
                            result["original_base_executions"] += 1
        result["timing_runs_target"][side] = len(runs)
        entry["after"] = quality([s for s in result["samples"] if s["query"] == side])
        entry["unresolved"] = (
            entry["stop_reason"] not in ("not_triggered", "completed")
            or entry["after"]["spread_ratio"] >= SPREAD_LIMIT
            or entry["after"]["worker_shortfall"]
            or entry["after"]["plan_variants"] > 1
        )
        return entry


def checked_refinement(endpoint, side, initial):
    """Validate bounded extension and exact correspondence to retained measurements."""
    audit = endpoint.get("timing_refinement")
    if not isinstance(audit, dict) or audit.get("version") != VERSION or audit.get("budget_ms") != BUDGET_MS:
        raise ValueError("Unknown timing refinement contract")
    e = audit.get("sides", {}).get(side)
    if not isinstance(e, dict) or type(e.get("initial_runs")) is not int or e["initial_runs"] != initial:
        raise ValueError("Refinement initial count disagrees with timing policy")
    reasons = e.get("reasons")
    if (
        not isinstance(reasons, list)
        or len(reasons) != len(set(reasons))
        or any(
            r not in ("sample_spread", "worker_shortfall", "execution_plan_changed", "reward_boundary")
            for r in reasons
        )
    ):
        raise ValueError("Invalid refinement reasons")
    target = (3 if initial < 3 else 5) if reasons else initial
    if type(e.get("target_runs")) is not int or e["target_runs"] != target:
        raise ValueError("Invalid refinement target")
    attempts = e.get("attempts")
    if not isinstance(attempts, list) or len(attempts) > target - initial:
        raise ValueError("Refinement exceeds extra-run limit")
    extra = []
    for i, a in enumerate(attempts):
        if (
            type(a.get("timeout_ms")) is not int
            or not 1 <= a["timeout_ms"] <= BUDGET_MS
            or not isinstance(a.get("wall_ms"), (int, float))
            or not math.isfinite(a["wall_ms"])
            or a["wall_ms"] < 0
        ):
            raise ValueError("Invalid refinement attempt budget")
        if a.get("status") == "completed":
            extra.append(a["execution_time_ms"])
        elif a.get("status") != "budget_timeout" or i != len(attempts) - 1:
            raise ValueError("Invalid refinement attempt outcome")
    stop = e.get("stop_reason")
    if stop not in (
        "not_triggered",
        "completed",
        "estimated_cost_exceeds_budget",
        "budget_exhausted",
        "budget_timeout",
    ):
        raise ValueError("Missing refinement stopping condition")
    if (
        (stop == "not_triggered" and (reasons or attempts))
        or (stop == "completed" and (not reasons or len(extra) != target - initial))
        or (stop == "estimated_cost_exceeds_budget" and (not reasons or attempts))
        or (stop == "budget_timeout" and (not attempts or attempts[-1]["status"] != "budget_timeout"))
    ):
        raise ValueError("Inconsistent refinement stopping condition")
    runs = endpoint[side + "_time_runs_ms"]
    samples = [s for s in endpoint.get("samples", []) if s.get("query") == side]
    if runs[initial:] != extra or [s.get("execution_time_ms") for s in samples] != runs:
        raise ValueError("Refinement samples disagree with recorded runs")
    if [s.get("supplemental", False) for s in samples] != [False] * initial + [True] * len(extra):
        raise ValueError("Invalid supplemental sample markers")
    return initial + len(extra)
