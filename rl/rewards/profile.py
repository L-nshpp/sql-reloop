"""Compose performance and reference-length rewards."""

from .outcome import PERFORMANCE_FIRST_POLICY, score_facts
from .reference_length import apply_reference_length

V17_POLICY = "sql_performance_first_v16_sft_reference_length_v1"


def validate_v17(config):
    if config.get("reward_policy") != V17_POLICY:
        raise ValueError(f"This recipe supports only {V17_POLICY}")
    if "teacher_relative_reward_enabled" in config:
        raise ValueError("Teacher reward ablations are not part of the formal v17 recipe")
    if not config.get("teacher_reference_path") or not config.get("teacher_reference_sha256"):
        raise ValueError("Formal v17 requires pinned teacher references")
    if not config.get("reference_length"):
        raise ValueError("Formal v17 requires pinned SFT length references")


def score_episode(facts, *, workflow, config, teacher_reference=None):
    validate_v17(config)
    result = score_facts(
        facts, PERFORMANCE_FIRST_POLICY, workflow=workflow, teacher_reference=teacher_reference
    )
    return apply_reference_length(result, facts, config["reference_length"])
