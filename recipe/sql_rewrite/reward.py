"""verl reward entry point for evaluated SQL episodes."""

from collections.abc import Mapping

from rl.rewards import RewardDataError, reward_log_fields, score_episode


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    """Score evaluator facts supplied through extra_info."""
    if data_source != "sql_rewrite":
        raise RewardDataError(f"Unsupported reward data_source: {data_source!r}")
    if not isinstance(extra_info, Mapping):
        raise RewardDataError("SQL reward requires controller-owned extra_info")
    required = ("sql_benchmark", "sql_trajectory", "sql_config")
    if any(not isinstance(extra_info.get(key), Mapping) for key in required):
        raise RewardDataError("SQL reward requires runtime facts, trajectory, and reward configuration")
    facts = extra_info["sql_benchmark"]
    for key in ("database", "base_sql_sha256"):
        if not facts.get(key) or (extra_info.get(key) is not None and extra_info[key] != facts[key]):
            raise RewardDataError("SQL reward task identity mismatch: " + key)
    scored = score_episode(
        facts,
        workflow=extra_info["sql_trajectory"],
        config=extra_info["sql_config"],
        teacher_reference=extra_info.get("teacher_reference"),
    )
    return reward_log_fields(scored)
