"""Versioned timing contracts shared by the evaluator and reward validation."""

import math
from collections.abc import Mapping

FIXED_POLICY = "fixed_three_v1"
ADAPTIVE_POLICY = "adaptive_10s_60s_v1"
SHARED_POLICY = "shared_base_three_candidate_adaptive_v1"
POLICIES = (FIXED_POLICY, ADAPTIVE_POLICY, SHARED_POLICY)
MAX_RUNS = 3


def target_runs(policy, first_ms, side=None):
    if policy not in POLICIES:
        raise ValueError(f"Unknown timing policy: {policy!r}")
    if (
        isinstance(first_ms, bool)
        or not isinstance(first_ms, (int, float))
        or not math.isfinite(first_ms)
        or first_ms <= 0
    ):
        raise ValueError("Timing requires a finite positive execution time")
    if policy == FIXED_POLICY or (policy == SHARED_POLICY and side == "base"):
        return MAX_RUNS
    # Freeze the target from the first measured sample, excluding warmup.
    # Later samples never retroactively shorten an incomplete measurement set.
    return 1 if first_ms >= 60000 else 2 if first_ms >= 10000 else 3


def checked_run_count(endpoint, side):
    runs = endpoint.get(side + "_time_runs_ms")
    if not isinstance(runs, list) or not runs:
        raise ValueError(f"{side} requires complete timing samples")
    policy = endpoint.get("timing_policy", FIXED_POLICY)
    expected = target_runs(policy, runs[0], side)
    for value in runs:
        target_runs(policy, value, side)  # Validate every value, not just the selector.
    if "timing_refinement" in endpoint:
        if policy == FIXED_POLICY:
            raise ValueError("Fixed three-run evidence cannot include adaptive refinement")
        from .timing_refinement import checked_refinement

        expected = checked_refinement(endpoint, side, expected)
    targets = endpoint.get("timing_runs_target")
    if policy != FIXED_POLICY or "timing_runs_target" in endpoint:
        if (
            not isinstance(targets, Mapping)
            or type(targets.get(side)) is not int
            or targets[side] != expected
        ):
            raise ValueError(f"{side} timing target disagrees with policy/first sample")
    if len(runs) != expected:
        raise ValueError(f"{side} requires {expected} complete timing samples under {policy}")
    return expected
