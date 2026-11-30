"""SQL correctness, performance, and workflow rewards."""

from __future__ import annotations

import math
from collections.abc import Mapping
from statistics import median
from typing import Any

from ..timing import checked_run_count
from .workflow import workflow_components

REWARD_POLICY = "sql_workflow_shared_timing_v15"
PERFORMANCE_FIRST_POLICY = "sql_performance_first_v16"
MAX_BEHAVIOR_REWARD = 0.10
MAX_BEHAVIOR_DISCOUNT = 0.75
WORKFLOW_CREDIT_FIELDS = (
    "format_reward",
    "tool_reward",
    "immediate_submit_reward",
    "first_pass_reward",
    "repair_reward",
)
REPETITION_FIELDS = (
    "repeated_info_penalty",
    "repeated_compare_penalty",
    "post_pass_compare_penalty",
    "post_pass_idle_penalty",
    "self_compare_penalty",
    "repeated_rejected_submit_penalty",
)
BEHAVIOR_FIELDS = WORKFLOW_CREDIT_FIELDS + REPETITION_FIELDS + ("reasoning_length_penalty",)
CORRECTNESS_REWARD = 0.30
FAILED_REWARD = -1.0
SLOWDOWN_THRESHOLD = 0.80
MAX_SLOWDOWN_PENALTY = 0.10
CANDIDATE_TIMEOUT_PENALTY = -0.20  # Applied without the behavior discount.
UNCHANGED_QEP_ZERO_REWARD = 0.0
MAX_PERFORMANCE_REWARD = 0.60
ABSOLUTE_WEIGHT_WITH_TEACHER = 0.40
TEACHER_WEIGHT = 0.20
TEACHER_RELATIVE_CAP = 1.5
LOG2_SPEEDUP_CAP = 2.0  # 4x speedup reaches the absolute performance budget.


class RewardDataError(RuntimeError):
    """Missing or inconsistent evaluator evidence."""


def reward_log_fields(scored: Mapping[str, Any]) -> dict[str, Any]:
    """Select scalar diagnostics for verl aggregation."""
    details_only = {
        "qep_changed",
        "teacher_speedup",
        "speedup",
        "base_time_ms",
        "optimized_time_ms",
        "timing_runs",
        "raw_behavior_components",
    }
    fields = {key: value for key, value in scored.items() if key not in details_only}
    if any(
        not isinstance(value, (str, bool, int, float))
        or (isinstance(value, (int, float)) and not math.isfinite(value))
        for value in fields.values()
    ):
        raise RewardDataError("Reward log fields must be strings or finite scalar values")
    return fields


def _positive_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RewardDataError(f"{name} must be a finite positive number")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise RewardDataError(f"{name} must be a finite positive number")
    return value


def _timing_median(endpoint: Mapping[str, Any], side: str) -> float:
    key = f"{side}_time_runs_ms"
    runs = endpoint.get(key)
    try:
        checked_run_count(endpoint, side)
    except (ValueError, TypeError) as exc:
        raise RewardDataError(str(exc)) from exc
    measured = median(_positive_number(value, key) for value in runs)
    reported = _positive_number(endpoint.get(f"{side}_time_ms"), f"{side}_time_ms")
    if not math.isclose(measured, reported, rel_tol=1e-9, abs_tol=1e-9):
        raise RewardDataError(f"{side} timing median disagrees with measurement samples")
    return measured


def score_facts(
    facts: Mapping[str, Any],
    policy: str = REWARD_POLICY,
    *,
    workflow: Mapping[str, Any] | None = None,
    teacher_reference: Mapping[str, Any] | None = None,
    unchanged_qep_policy: str = "measure",
) -> dict[str, Any]:
    outcome_policy = REWARD_POLICY if policy == PERFORMANCE_FIRST_POLICY else policy
    result = _score_facts(
        facts,
        outcome_policy,
        workflow=workflow,
        teacher_reference=teacher_reference,
        unchanged_qep_policy=unchanged_qep_policy,
    )
    from .length import length_fields

    length = length_fields(workflow)
    result.update(length)
    result["score"] += length["reasoning_length_penalty"]
    # Group selection uses terminal success, never reward sign or a tool PASS.
    result["optimization_success"] = bool(
        result["submitted"] and not result["return_base"] and result["correctness_reward"] > 0
    )
    if policy == PERFORMANCE_FIRST_POLICY:
        result["reward_policy"] = policy
        _compose_performance_first(result)
        # Apply after behavior composition: a verified candidate exceeding its
        # formal SQL budget is worse than a completed slow query. Base failures,
        # unverified candidates (already failed), and optional refinement budget
        # exhaustion must not receive this additional penalty.
        from ..timeouts import is_sql_timeout_endpoint

        endpoint = facts["endpoint"]
        result["candidate_timeout_penalty"] = (
            CANDIDATE_TIMEOUT_PENALTY
            if result["optimization_success"]
            and is_sql_timeout_endpoint(endpoint)
            and endpoint.get("failed_side") in {"candidate", "optimized"}
            and endpoint.get("failed_phase") in {"warmup", "measurement"}
            else 0.0
        )
        result["score"] += result["candidate_timeout_penalty"]
    return result


def _score_facts(
    facts: Mapping[str, Any],
    policy: str = REWARD_POLICY,
    *,
    workflow: Mapping[str, Any] | None = None,
    teacher_reference: Mapping[str, Any] | None = None,
    unchanged_qep_policy: str = "measure",
) -> dict[str, Any]:
    """Score trusted RPC facts and return scalar diagnostics for verl logging.

    Unknown policies and incomplete endpoint records fail explicitly. Do not
    catch RewardDataError and replace it with a negative training reward.
    """
    if unchanged_qep_policy not in {"measure", "zero"}:
        raise ValueError("Unknown unchanged QEP policy")
    if policy != REWARD_POLICY:
        raise ValueError(f"Unknown reward policy: {policy}")
    if not isinstance(facts, Mapping) or not isinstance(facts.get("endpoint"), Mapping):
        raise RewardDataError("Missing remote endpoint; model text is not reward evidence")
    endpoint = facts["endpoint"]
    status = endpoint.get("status")
    submission = facts.get("submission")
    submitted = isinstance(submission, Mapping) and submission.get("submitted") is True
    result = dict(
        reward_policy=policy,
        status=status,
        submitted=submitted,
        acc=endpoint.get("is_match") is True,
        return_base=endpoint.get("return_base") is True,
        accelerated=False,
        score=FAILED_REWARD,
        base_time_is_imputed=endpoint.get("base_time_is_imputed") is True,
        # verl batches diagnostics using the first row's keys. Every scored
        # outcome must expose the same fields, including failed/base episodes.
        # None means unmeasured; do not fabricate a zero time or speedup.
        qep_changed=None,
        performance_eligible=False,
        performance_gate="not_evaluated",
        teacher_used=False,
        teacher_reference_status="not_evaluated",
        teacher_speedup=None,
        speedup=None,
        base_time_ms=None,
        optimized_time_ms=None,
        timing_runs=None,
    )

    # An unresolved endpoint is not a confirmed failure by the model. Incomplete
    # correctness evidence cannot establish original baseline performance.
    allowed = {
        "not_submitted",
        "result_mismatch",
        "base_fallback",
        "base_fallback_unmeasured",
        "unchanged_qep_unmeasured",
        "measured",
    }
    from ..timeouts import is_sql_timeout_endpoint

    sql_timeout = is_sql_timeout_endpoint(endpoint)
    if status not in allowed and not sql_timeout:
        raise RewardDataError(f"Remote endpoint cannot be scored: {status!r}")
    process = workflow_components(workflow, facts.get("candidate_sql"), success=False)
    result.update(
        process,
        correctness_reward=0.0,
        performance_reward=0.0,
        failure_reward=0.0,
        absolute_speedup_reward=0.0,
        teacher_relative_reward=0.0,
        slowdown_penalty=0.0,
    )
    if status == "not_submitted":
        if submitted or endpoint.get("is_match") is True:
            raise RewardDataError("not_submitted endpoint conflicts with submission/correctness")
        return {
            **result,
            "reason": "not_submitted",
            "failure_reward": FAILED_REWARD,
            "score": FAILED_REWARD + sum(process.values()),
        }
    if not submitted or not isinstance(facts.get("candidate_sql"), str) or not facts["candidate_sql"].strip():
        raise RewardDataError("Terminal endpoint requires an accepted SQL submission")
    if sql_timeout:
        if endpoint.get("return_base") is not False:
            raise RewardDataError("SQL timeout must describe a non-base candidate evaluation")
        if endpoint.get("is_match") not in (None, True):
            raise RewardDataError("SQL timeout is not a confirmed semantic mismatch")
        verified = endpoint.get("is_match") is True
        if verified and endpoint.get("failed_phase") not in {"warmup", "measurement"}:
            raise RewardDataError("SQL timeout correctness conflicts with its evaluation phase")
        process = workflow_components(workflow, facts["candidate_sql"], success=verified)
        # A correct rewrite keeps its established correctness/process credit.
        # A timed-out candidate without correctness evidence fails this attempt.
        # An unverified base timeout is neutral: it is not the model's SQL error.
        baseline = (
            CORRECTNESS_REWARD if verified else (0.0 if endpoint["failed_side"] == "base" else FAILED_REWARD)
        )
        return {
            **result,
            **process,
            "correctness_reward": CORRECTNESS_REWARD if verified else 0.0,
            "failure_reward": FAILED_REWARD if baseline == FAILED_REWARD else 0.0,
            "score": baseline + sum(process.values()),
            "reason": "sql_timeout_verified"
            if verified
            else "base_sql_timeout_unverified"
            if endpoint["failed_side"] == "base"
            else "candidate_sql_timeout_unverified",
            "performance_eligible": False,
            "performance_gate": "sql_timeout",
        }
    if status == "result_mismatch":
        if endpoint.get("is_match") is not False:
            raise RewardDataError("result_mismatch endpoint lacks a confirmed mismatch")
        return {
            **result,
            "reason": "semantic_mismatch",
            "failure_reward": FAILED_REWARD,
            "score": FAILED_REWARD + sum(process.values()),
        }
    if status in {"base_fallback", "base_fallback_unmeasured"}:
        if endpoint.get("return_base") is not True:
            raise RewardDataError("Base fallback endpoint lacks return_base confirmation")
        # Accepting a fallback ends execution; it is not an optimization success.
        # Use the same failure formula as budget exhaustion, preserving existing
        # process credit and penalties instead of rewarding a prohibited shortcut.
        return {
            **result,
            "failure_reward": FAILED_REWARD,
            "score": FAILED_REWARD + sum(process.values()),
            "reason": "returned_original_sql",
        }
    from ..qep import checked_change

    try:
        qep_changed = checked_change(endpoint.get("qep"))
    except (ValueError, TypeError, KeyError) as exc:
        raise RewardDataError("Invalid ordinary-EXPLAIN evidence: " + str(exc)) from exc
    unchanged = {
        **result,
        **{key: 0.0 for key in process},
        "score": UNCHANGED_QEP_ZERO_REWARD,
        "reason": "unchanged_qep",
        "qep_changed": False,
        "performance_eligible": False,
        "performance_gate": "unchanged_qep",
    }
    if status == "unchanged_qep_unmeasured":
        if unchanged_qep_policy != "zero":
            raise RewardDataError(
                "Unchanged QEP lacks semantic/timing evidence; current policy preserves correctness credit"
            )
        if (
            qep_changed
            or endpoint.get("return_base") is not False
            or endpoint.get("is_match") is not None
            or endpoint.get("original_base_result_verified") is not False
            or any(
                endpoint.get(key) != []
                for key in ("base_time_runs_ms", "optimized_time_runs_ms", "warmup", "samples")
            )
            or any(
                endpoint.get(key) is not None
                for key in ("base_time_ms", "optimized_time_ms", "speedup", "measurement")
            )
        ):
            raise RewardDataError("Unmeasured QEP endpoint conflicts with plan/correctness/timing facts")
        return unchanged
    if endpoint.get("is_match") is not True or endpoint.get("return_base") is not False:
        raise RewardDataError("Measured rewrite requires confirmed correctness and return_base=False")

    if endpoint.get("base_time_is_imputed") is True:
        raise RewardDataError("Performance reward requires a measured original baseline")
    base_ms = _timing_median(endpoint, "base")
    candidate_ms = _timing_median(endpoint, "optimized")
    speedup = base_ms / candidate_ms
    reported = _positive_number(endpoint.get("speedup"), "speedup")
    if not math.isfinite(speedup) or not math.isclose(speedup, reported, rel_tol=1e-9):
        raise RewardDataError("Reported speedup disagrees with terminal timing medians")
    if not qep_changed and unchanged_qep_policy == "zero":
        return unchanged
    eligible = speedup > 1.0 and qep_changed
    from .teacher import reference_speedup

    teacher_speedup, teacher_status = reference_speedup(teacher_reference, facts)
    absolute = relative = 0.0
    if eligible:
        absolute_weight = (
            ABSOLUTE_WEIGHT_WITH_TEACHER if teacher_speedup is not None else MAX_PERFORMANCE_REWARD
        )
        absolute = absolute_weight * min(math.log2(speedup) / LOG2_SPEEDUP_CAP, 1.0)
        if teacher_speedup is not None:
            relative = TEACHER_WEIGHT * min(
                1.0,
                max(0.0, (math.log2(speedup) - math.log2(teacher_speedup)) / math.log2(TEACHER_RELATIVE_CAP)),
            )
    # Penalize only measured slowdown, independently of the QEP-positive gate.
    slowdown = -min(
        MAX_SLOWDOWN_PENALTY, MAX_SLOWDOWN_PENALTY * max(0.0, math.log2(SLOWDOWN_THRESHOLD / speedup))
    )
    performance = absolute + relative
    process = workflow_components(workflow, facts["candidate_sql"], success=True)
    return {
        **result,
        **process,
        "correctness_reward": CORRECTNESS_REWARD,
        "performance_reward": performance,
        "slowdown_penalty": slowdown,
        "absolute_speedup_reward": absolute,
        "teacher_relative_reward": relative,
        "teacher_used": teacher_speedup is not None,
        "teacher_reference_status": teacher_status,
        "teacher_speedup": teacher_speedup,
        "performance_eligible": eligible,
        "qep_changed": qep_changed,
        "performance_gate": (
            "eligible" if eligible else "speedup_not_above_one" if speedup <= 1.0 else "unchanged_qep"
        ),
        "score": CORRECTNESS_REWARD + performance + slowdown + sum(process.values()),
        "reason": "accelerated" if speedup > 1 else "unchanged" if speedup == 1 else "slower",
        "accelerated": speedup > 1,
        "speedup": speedup,
        "base_time_ms": base_ms,
        "optimized_time_ms": candidate_ms,
        "timing_runs": {
            side: checked_run_count(endpoint, side)
            for side in ("base", "optimized")
        },
    }


def _compose_performance_first(result: dict[str, Any]) -> None:
    """Compose v16 after the existing fact validators and event scoring.

    Successful non-base submission:
      score = correctness + performance + 0.10 - discount * cost + slowdown
      discount = 1 - 0.75 * performance / 0.60
      cost = (0.10 - workflow_credit + repetition_cost + length_cost) / 4

    The denominator is the sum of the existing budgets (0.10+0.20+0.10)
    divided by the new behavior budget (0.10). This linear conversion avoids
    a new clipping plateau. Existing repetition and length caps still apply.
    Failed, unverified-timeout and explicit legacy QEP-zero cases retain v15.

    Existing component fields become EFFECTIVE score contributions; their raw
    values remain in raw_behavior_components. behavior_base_reward accounts for
    the constant term so summing top-level components still reproduces score.
    """
    from .length import MAX_COST
    from .workflow import MAX_REPETITION_COST

    raw = {key: result[key] for key in BEHAVIOR_FIELDS}
    result.update(
        raw_behavior_components=raw,
        pre_composition_score=result["score"],
        behavior_composition_applied=False,
        behavior_base_reward=0.0,
        behavior_discount=1.0,
        behavior_normalization_scale=1.0,
        behavior_effective_scale=1.0,
        behavior_credit_raw=sum(raw[k] for k in WORKFLOW_CREDIT_FIELDS),
        behavior_repetition_cost_raw=-sum(raw[k] for k in REPETITION_FIELDS),
        behavior_length_cost_raw=-raw["reasoning_length_penalty"],
        behavior_cost=0.0,
        behavior_effective_cost=0.0,
    )
    if not result["optimization_success"]:
        return

    credit = result["behavior_credit_raw"]
    repeat = result["behavior_repetition_cost_raw"]
    length = result["behavior_length_cost_raw"]
    performance = result["performance_reward"]
    for label, value, maximum in (
        ("workflow credit", credit, MAX_BEHAVIOR_REWARD),
        ("repetition cost", repeat, MAX_REPETITION_COST),
        ("length cost", length, MAX_COST),
        ("performance", performance, MAX_PERFORMANCE_REWARD),
    ):
        if not math.isfinite(value) or not -1e-9 <= value <= maximum + 1e-9:
            raise RewardDataError(f"Out-of-range {label} for v16: {value}")
    # Clamp floating-point roundoff only; actual budget violations fail above.
    fraction = min(1.0, max(0.0, performance / MAX_PERFORMANCE_REWARD))
    discount = 1.0 - MAX_BEHAVIOR_DISCOUNT * fraction
    scale = MAX_BEHAVIOR_REWARD / (MAX_BEHAVIOR_REWARD + MAX_REPETITION_COST + MAX_COST)
    cost = scale * max(0.0, MAX_BEHAVIOR_REWARD - credit + repeat + length)
    effective_scale = discount * scale
    for key in BEHAVIOR_FIELDS:
        result[key] = raw[key] * effective_scale
    result.update(
        behavior_composition_applied=True,
        behavior_discount=discount,
        behavior_normalization_scale=scale,
        behavior_effective_scale=effective_scale,
        behavior_cost=cost,
        behavior_effective_cost=discount * cost,
        behavior_base_reward=MAX_BEHAVIOR_REWARD - effective_scale * MAX_BEHAVIOR_REWARD,
    )
    result["score"] = (
        result["correctness_reward"]
        + result["failure_reward"]
        + performance
        + result["slowdown_penalty"]
        + result["behavior_base_reward"]
        + sum(result[key] for key in BEHAVIOR_FIELDS)
    )
