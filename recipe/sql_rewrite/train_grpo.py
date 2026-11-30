"""Configure and launch SQL GRPO training."""

from __future__ import annotations

import argparse
from pathlib import Path

from omegaconf import OmegaConf

from rl.rewards.profile import validate_v17
from rl.rewards.reference_length import load_references
from rl.rewards.teacher import _load as load_teacher_references

from .common import CONFIG_DIR, compose_config, save_config, validate_inputs, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_DIR / "grpo.yaml")
    parser.add_argument("--runtime", type=Path, default=CONFIG_DIR / "runtime.yaml")
    parser.add_argument("--sql-config", type=Path, default=CONFIG_DIR / "sql_v17.yaml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true", help="No RPC, database, or training")
    parser.add_argument("overrides", nargs="*", metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    output = args.output.resolve()
    cfg = compose_config("ppo_trainer", args.config, args.runtime, args.overrides)
    validate_inputs(cfg)
    sql_config = OmegaConf.to_container(OmegaConf.load(args.sql_config), resolve=True)
    validate_v17(sql_config)
    teacher = load_teacher_references(
        sql_config["teacher_reference_path"], sql_config["teacher_reference_sha256"]
    )
    length = sql_config["reference_length"]
    references = load_references(length["path"], length["sha256"])
    sql_config["recovery_output_dir"] = str(output / "infrastructure_failures")
    if cfg.algorithm.adv_estimator != "grpo" or cfg.actor_rollout_ref.actor.loss_agg_mode != "token-mean":
        parser.error("Formal v17 uses GRPO and token-mean actor loss")
    output.mkdir(parents=True, exist_ok=True)
    tools_path, agent_path = output / "tools.json", output / "agent.json"
    classes = ("GetBaseSqlInfoTool", "CompareSqlTool", "SubmitSqlTool")
    write_json(
        tools_path,
        {
            "tools": [
                dict(class_name="rl.verl_tools." + name, config={"type": "native", **sql_config})
                for name in classes
            ]
        },
    )
    write_json(
        agent_path,
        [
            dict(
                name="sql_benchmark_agent",
                _target_="rl.agent_loop.SqlBenchmarkAgentLoop",
                sql_config=sql_config,
            )
        ],
    )
    cfg.actor_rollout_ref.rollout.multi_turn.tool_config_path = str(tools_path)
    cfg.actor_rollout_ref.rollout.agent.agent_loop_config_path = str(agent_path)
    cfg.trainer.default_local_dir = str(output / "checkpoints")
    cfg.trainer.rollout_data_dir = str(output / "rollouts")
    cfg.trainer.validation_data_dir = str(output / "validation")
    from verl.experimental.reward_loop import migrate_legacy_reward_impl
    from verl.trainer.ppo.utils import need_critic, need_reference_policy
    from verl.utils.config import validate_config

    cfg = migrate_legacy_reward_impl(cfg)
    # Register the standard hook; the AgentLoop supplies its precomputed score.
    # Fail closed if a reward worker is invoked without runtime SQL evidence.
    reward_hook = dict(path=str(Path(__file__).with_name("reward.py")), name="compute_score")
    if "reward" in cfg:
        cfg.reward.custom_reward_function = reward_hook
    else:
        cfg.custom_reward_function = reward_hook
    validate_config(cfg, need_reference_policy(cfg), need_critic(cfg))
    save_config(cfg, output, "resolved_grpo")
    print(f"Validated v17: {len(teacher)} teacher references, {len(references)} length references")
    if args.check_only:
        return 0
    from rl.launcher.evaluator_preflight import check_training_agents

    check_training_agents([dict(name="sql_benchmark_agent", sql_config=sql_config)])
    from verl.trainer.main_ppo import run_ppo
    from verl.utils.device import auto_set_device

    import ray

    from rl.trainer import SqlTaskRunner

    auto_set_device(cfg)
    run_ppo(cfg, task_runner_class=ray.remote(num_cpus=1)(SqlTaskRunner))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
