# Copyright 2024 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Keep FSDP2 CPU-offloaded parameters on CPU when saving checkpoints."""

from functools import wraps

import torch
from verl.workers.engine.fsdp.transformer_impl import FSDPEngine


def _checkpoint_saver(original):
    @wraps(original)
    def save_checkpoint(
        self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None, **kwargs
    ):
        if not self._uses_fsdp2_cpu_offload_policy:
            return original(
                self,
                local_path=local_path,
                hdfs_path=hdfs_path,
                global_step=global_step,
                max_ckpt_to_keep=max_ckpt_to_keep,
                **kwargs,
            )
        # Moving CPUOffloadPolicy parameters to CUDA invalidates its gradient buffers.
        self.checkpoint_manager.save_checkpoint(
            local_path=local_path,
            hdfs_path=hdfs_path,
            global_step=global_step,
            max_ckpt_to_keep=max_ckpt_to_keep,
        )
        torch.distributed.barrier()

    return save_checkpoint


FSDPEngine.save_checkpoint = _checkpoint_saver(FSDPEngine.save_checkpoint)
