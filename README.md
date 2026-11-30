# SQL Agentic Recipe

Agentic SQL optimization with SFT, GRPO, and PostgreSQL evaluation, built on verl.

## Files

| Component | Location |
| --- | --- |
| Prompts and tool schemas | `prompt/` |
| Trajectory filtering | `recipe/sql_rewrite/filter_data.py` |
| Data preparation | `recipe/sql_rewrite/prepare_data.py` |
| SFT | `recipe/sql_rewrite/train_sft.py` |
| GRPO | `recipe/sql_rewrite/train_grpo.py` |
| verl training extensions | `rl/trainer.py`, `rl/fsdp_checkpoint.py` |
| Reward entry point | `recipe/sql_rewrite/reward.py` |
| Reward components | `rl/rewards/` |
| Training and reward configuration | `recipe/sql_rewrite/config/` |
| Agent and tools | `rl/agent_loop.py`, `rl/verl_tools.py` |
| Database service | `rl/remote_server.py` |
| Evaluation | `eval/` |
| Benchmark queries and database setup | `eval/benchmark/` |
| Input examples | `examples/` |
| Dependencies | `requirements/` |
| Environment variables | `.env.example` |

## Setup

Python 3.10+. See `recipe/sql_rewrite/REQUIRED_VERL.txt` for the verl source requirement.

```bash
python -m pip install -r requirements/train.txt
python -m pip install -e /path/to/matching-verl
python -m pip install -e '.[data,recipe]'
```

For evaluation only: `python -m pip install -e .`.

## Run

Set the paths and connection settings listed in `.env.example`.
Evaluation uses the remote PostgreSQL DSN in `SQL_BENCHMARK_DSN` or `--dsn-file`; loopback addresses can be used with an SSH tunnel. The training evaluator's loopback RPC address also requires an SSH tunnel when it runs on another host.

```bash
# Filter existing trajectories.
python -m recipe.sql_rewrite.filter_data --input trajectories.jsonl --output filtered.jsonl

# Prepare data; use --stage sft for SFT examples.
python -m recipe.sql_rewrite.prepare_data --stage rl \
  --train examples/rl_train.jsonl --val examples/rl_val.jsonl --output data/rl

# Database service: fill in the supplied example configuration.
python -m rl.remote_server --config recipe/sql_rewrite/config/server.example.json

# Training
python -m recipe.sql_rewrite.train_sft --output outputs/sft
python -m recipe.sql_rewrite.train_grpo --output outputs/grpo

# Evaluation
python -m eval --stage run \
  --benchmark-group tpch --output-dir outputs/evaluation
```

Evaluation executes original and candidate SQL on the same snapshot and uses three-run timing medians. Timeouts remain in coverage counts without a speedup.
