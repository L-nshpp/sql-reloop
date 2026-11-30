"""Evaluate SQL rewrites; optionally use a vLLM context-window budget."""

from __future__ import annotations

import argparse


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--context-window", type=int, help="Enable the vLLM /tokenize context guard, e.g. 40960"
    )
    args, remaining = parser.parse_known_args(argv)
    from .json_recovery import install as install_recovery
    from .sql_compat import install as install_sql

    benchmark = install_recovery(install_sql())
    if args.context_window:
        from rl.eval_context import ContextPolicy, install

        benchmark = install(benchmark, ContextPolicy(context_window=args.context_window))
    return benchmark.main(remaining)


if __name__ == "__main__":
    raise SystemExit(main())
