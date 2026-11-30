"""Launch SFT with assistant-target loss masks."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from .common import CONFIG_DIR, compose_config, save_config, validate_inputs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_DIR / "sft.yaml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true", help="Resolve config without launching workers")
    parser.add_argument("overrides", nargs="*", metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    cfg = compose_config("sft_trainer_engine", args.config, overrides=args.overrides)
    validate_inputs(cfg)
    if cfg.data.truncation != "error":
        parser.error("Full-conversation SFT requires data.truncation=error")
    if cfg.data.custom_cls.name != "AuditedMultiTurnSFTDataset":
        parser.error("This launcher requires the audited SFT dataset")
    if cfg.trainer.nnodes != 1:
        parser.error("Use an explicit distributed torchrun launch for multi-node SFT")
    output = args.output.resolve()
    cfg.trainer.default_local_dir = str(output / "checkpoints")
    path = save_config(cfg, output, "resolved_sft")
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={cfg.trainer.n_gpus_per_node}",
        "-m",
        "verl.trainer.sft_trainer",
        "--config-path",
        str(path.parent),
        "--config-name",
        path.stem,
    ]
    print("Resolved SFT config: " + str(path), flush=True)
    if args.check_only:
        return 0
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
