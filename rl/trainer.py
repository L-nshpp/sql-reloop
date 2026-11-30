# Copyright 2024 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""SQL rollout logging and GRPO group filtering for verl."""

from verl import DataProto
from verl.trainer import main_ppo
from verl.trainer.ppo.ray_trainer import RayPPOTrainer

from .group_filter import actor_batch


class SqlRayPPOTrainer(RayPPOTrainer):
    def _update_actor(self, batch):
        if not self.config.algorithm.get("sql_skip_all_failed_groups", False):
            return super()._update_actor(batch)
        if self.config.algorithm.adv_estimator != "grpo" or self.use_critic:
            raise ValueError("SQL failed-group filtering requires GRPO without a critic")
        actor = self.config.actor_rollout_ref.actor
        if actor.loss_agg_mode != "token-mean":
            raise ValueError("SQL group-filter padding requires token-mean loss normalization")
        n = self.config.actor_rollout_ref.rollout.n
        batch, metrics = actor_batch(batch, n, actor.ppo_mini_batch_size * n)
        if batch is None:
            return DataProto.from_single_dict(data={}, meta_info={"metrics": metrics})
        result = super()._update_actor(batch)
        result.meta_info["metrics"].update(metrics)
        return result

    def _log_rollout_data(self, batch, reward_extra_infos_dict, timing_raw, rollout_data_dir):
        extra = dict(reward_extra_infos_dict)
        if "sql_token_usage" in batch.non_tensor_batch:
            extra["sql_token_usage"] = batch.non_tensor_batch["sql_token_usage"].tolist()
        return super()._log_rollout_data(batch, extra, timing_raw, rollout_data_dir)


class SqlTaskRunner(main_ppo.TaskRunner):
    def run(self, config):
        # TaskRunner constructs its trainer from this binding inside the Ray actor.
        original = main_ppo.RayPPOTrainer
        main_ppo.RayPPOTrainer = SqlRayPPOTrainer
        try:
            return super().run(config)
        finally:
            main_ppo.RayPPOTrainer = original
