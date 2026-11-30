"""Training-host health check; optional tiny smoke runs only on remote DB."""

import argparse
import json
import urllib.request
from pathlib import Path
from uuid import uuid4

from ..remote_client import RemoteSqlEpisode


def validate_health(health, config):
    if (
        health.get("ok") is not True
        or health.get("service") != "sql_agentic_rl"
        or health.get("protocol") != 1
    ):
        raise RuntimeError("Unexpected remote evaluator health/protocol")
    if health.get("operation_queue_polling") is not True:
        raise RuntimeError(
            "Remote service lacks recoverable operation queueing; deploy the matching runtime before training"
        )
    if health.get("correctness_basis") != "original_base_execution":
        raise RuntimeError("Remote evaluator must execute original SQL for correctness checks")
    if config.get("shared_terminal_timing") and health.get("shared_terminal_timing") is not True:
        raise RuntimeError("Remote service must be upgraded before shared timing is enabled")


def check_remote(config):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(config["evaluator_url"].rstrip("/") + "/health", timeout=10) as response:
        health = json.load(response)
    validate_health(health, config)
    return health


def check_training_agents(agents):
    configs = [agent["sql_config"] for agent in agents if agent.get("name") == "sql_benchmark_agent"]
    if not configs:
        raise ValueError("SQL training requires a sql_benchmark_agent configuration")
    return [check_remote(config) for config in configs]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    c = json.loads(a.config.read_text())
    health = check_remote(c)
    print(json.dumps(health))
    if a.smoke:
        e = RemoteSqlEpisode(
            dict(
                query_id="remote_preflight",
                database="tpch",
                base_sql="SELECT 1 AS x",
                **({"measurement_group_id": uuid4().hex} if c.get("shared_terminal_timing") else {}),
            ),
            c,
        )
        try:
            e.open()
            result, _ = e.call("compare_sql", {"sql": "SELECT 1+0 AS x"})
            assert result["status"] == "PASS", result
            print("Remote compare PASS")
        finally:
            e.close()


if __name__ == "__main__":
    main()
