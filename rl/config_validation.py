"""Validate SQL tool and reward configuration."""

import argparse
import json
import os

from . import prompts


def validate_execution_config(config):
    removed = {"timeout_reference_manifest", "timeout_reference_manifest_sha256", "timeout_reference_cache"}
    invalid = removed.intersection(config)
    if invalid:
        raise ValueError(
            "Live execution does not support reference substitution: " + ", ".join(sorted(invalid))
        )


def validate_strategy(values):
    legacy = (
        "SQL_RL_PROFILE",
        "SQL_RL_EXECUTION_PROFILE",
        "SQL_RL_REWARD_PROFILE",
        "SQL_RL_SUBMIT_MATCH_ONLY",
        "SQL_RL_REWARD_SPEEDUP_WEIGHT",
        "SQL_RL_EVALUATOR_URLS",
        "SQL_RL_EVALUATOR_URL_FILE",
    )
    return [
        f"{key} belongs to the archived patch/reward pipeline; unset it for benchmark tools"
        for key in legacy
        if values.get(key)
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    errors = validate_strategy(os.environ)
    if errors:
        parser.error("\n".join(errors))
    if prompts.ACTIVE_TOOL_NAMES != ("get_base_sql_info", "compare_sql", "submit_sql"):
        parser.error("Unexpected benchmark tool contract")
    print(
        json.dumps(
            dict(
                prompt_contract=prompts.PROMPT_CONTRACT_VERSION,
                tools=list(prompts.ACTIVE_TOOL_NAMES),
                reward_policy="sql_performance_first_v16_sft_reference_length_v1",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
