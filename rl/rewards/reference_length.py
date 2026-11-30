"""Per-query reference-length reward adjustment."""

import functools
import hashlib
import json
import math
from pathlib import Path

from .outcome import RewardDataError


@functools.lru_cache(maxsize=4)
def load_references(path, expected_sha256):
    raw = Path(path).read_bytes()
    if not expected_sha256 or hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise RewardDataError("Frozen length reference checksum mismatch")
    result = {}
    for line in raw.decode().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        key = (r["database"], r["base_sql_sha256"])
        length = r["reference_tokens"]
        if (
            isinstance(length, bool)
            or not isinstance(length, (int, float))
            or not math.isfinite(length)
            or length <= 0
        ):
            raise RewardDataError("Invalid SFT reference length")
        if key in result:
            raise RewardDataError("Duplicate SFT reference identity")
        result[key] = r
    return result


def apply_reference_length(scored, item, config):
    if not config:
        return scored
    if scored["reward_policy"] != "sql_performance_first_v16":
        raise RewardDataError("Reference length adapter requires original v16 scalarization")
    beta, floor, cap_neg, cap_pos = (
        config[k] for k in ("beta", "floor_tokens", "negative_cap", "positive_cap")
    )
    if any(
        isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0
        for v in (beta, floor, cap_neg, cap_pos)
    ):
        raise RewardDataError("Invalid reference-length configuration")
    refs = load_references(str(Path(config["path"]).resolve()), config["sha256"])
    ref = refs.get((item["database"], item["base_sql_sha256"]))
    result = dict(scored)
    result.update(
        reference_length_applied=False,
        reference_length_available=ref is not None,
        reference_length_status="not_success" if not scored["optimization_success"] else "missing_reference",
        reference_body_tokens=float(ref["reference_tokens"]) if ref else 0.0,
        reference_support=int(ref["support"]) if ref else 0,
        reference_effective_tokens=max(float(ref["reference_tokens"]), floor) if ref else 0.0,
        reference_length_ratio=0.0,
        reference_length_reward=0.0,
        reference_reward_delta=0.0,
        before_reference_score=scored["score"],
        before_reference_length_penalty=scored["reasoning_length_penalty"],
        base_reward_policy=scored["reward_policy"],
        reward_policy="sql_performance_first_v16_sft_reference_length_v1",
    )
    if not scored["optimization_success"] or ref is None:
        return result
    if not scored["reasoning_length_measured"]:
        raise RewardDataError("Successful reference reward requires audited explanation tokens")
    length = scored["reasoning_tokens"]
    if type(length) is not int or length < 0:
        raise RewardDataError("Invalid audited reasoning token count")
    ratio = length / max(ref["reference_tokens"], floor)
    length_reward = max(-cap_neg, min(cap_pos, beta * (1 - ratio)))
    delta = length_reward - scored["reasoning_length_penalty"]
    result.update(
        score=scored["score"] + delta,
        reasoning_length_penalty=length_reward,
        reference_length_reward=length_reward,
        reference_reward_delta=delta,
        reference_length_applied=True,
        reference_length_status="applied",
        reference_length_ratio=ratio,
    )
    return result
