"""Load teacher speedup references for reward computation."""

import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path


def reference_speedup(reference, facts):
    if reference is None:
        return None, "missing_reference"
    if not isinstance(reference, dict):
        return None, "invalid_reference"
    if (
        reference.get("database") != facts.get("database")
        or not isinstance(facts.get("base_sql_sha256"), str)
        or reference.get("base_sql_sha256") != facts["base_sql_sha256"]
    ):
        return None, "identity_mismatch"
    if (
        reference.get("semantic_verified") is not True
        or reference.get("reference_kind") != "historical_teacher_speedup"
    ):
        return None, "unverified_reference"
    speed = reference.get("speedup")
    if (
        isinstance(speed, bool)
        or not isinstance(speed, (int, float))
        or not math.isfinite(speed)
        or speed <= 1
    ):
        return None, "invalid_speedup"
    return float(speed), "historical_reference"


@lru_cache(maxsize=8)
def _load(path, expected_sha256):
    """Pin one immutable in-memory snapshot per configured file hash."""
    raw = Path(path).read_bytes()
    if not expected_sha256 or hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Teacher reference file hash mismatch or missing pinned SHA256")
    result = {}
    for line in raw.splitlines():
        row = json.loads(line)
        key = (row["database"], row["base_sql_sha256"])
        if key in result:
            raise ValueError("Duplicate teacher reference identity")
        result[key] = row
    return result


def lookup_teacher(config, item):
    path = config.get("teacher_reference_path")
    if not path:
        return None
    references = _load(str(Path(path).resolve()), config.get("teacher_reference_sha256"))
    result = references.get((item["database"], item["base_sql_sha256"]))
    return dict(result) if result else None
