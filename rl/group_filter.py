"""Remove whole all-failed GRPO groups from the actor's training view only."""

from collections import defaultdict

import numpy as np


def actor_batch(batch, n, mini_batch_size):
    uids = batch.non_tensor_batch.get("uid")
    success = batch.non_tensor_batch.get("optimization_success")
    if uids is None or success is None or len(uids) != len(success):
        raise ValueError("SQL group filter requires uid and trusted optimization_success")
    if any(not isinstance(v, (bool, np.bool_)) for v in success):
        raise ValueError("optimization_success must contain booleans")
    groups = defaultdict(list)
    for i, uid in enumerate(uids):
        groups[uid].append(i)
    if any(len(indices) != n for indices in groups.values()):
        raise ValueError("Refuse to filter incomplete GRPO rollout groups")
    keep = sorted(i for indices in groups.values() if any(success[j] for j in indices) for i in indices)
    metrics = dict(
        sql_group_filter_total_groups=len(groups),
        sql_group_filter_kept_groups=len(keep) // n,
        sql_group_filter_dropped_groups=len(groups) - len(keep) // n,
        sql_group_filter_kept_rollouts=len(keep),
        sql_group_filter_padding=0,
        sql_group_filter_skipped_update=int(not keep),
    )
    if not keep:
        return None, metrics
    # Keep the configured global mini-batch size and complete DP splits.
    # Padding is explicitly loss-masked (PG, KL and entropy), never oversampling.
    padding = (-len(keep)) % mini_batch_size
    selected = batch.select_idxs(keep + [keep[0]] * padding)
    if padding:
        for field in ("response_mask", "advantages", "returns"):
            selected.batch[field] = selected.batch[field].clone()
            selected.batch[field][-padding:] = 0
    metrics["sql_group_filter_padding"] = padding
    return selected, metrics
