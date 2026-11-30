"""Convert explicit train/validation JSONL splits to native verl Parquet."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from rl.contracts import initial_messages, normalize_item


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def prepare_rl(rows):
    prepared, identities = [], set()
    for index, row in enumerate(rows):
        item = normalize_item(row)
        identity = (item["database"], item["base_sql_sha256"])
        if identity in identities:
            raise ValueError("Duplicate SQL identity: " + item["query_id"])
        identities.add(identity)
        prepared.append(
            dict(
                data_source="sql_rewrite",
                prompt=initial_messages(item, scale=item["database_scale"]),
                ability="sql_optimization",
                reward_model=dict(style="rule", ground_truth=""),
                extra_info={**item, "index": index},
            )
        )
    return prepared, identities


def supervision_indices(messages, explicit=None):
    """Turn-split SFT supervises its final assistant; earlier turns are context."""
    indices = (
        [i for i, message in enumerate(messages) if message.get("role") == "assistant"][-1:]
        if explicit is None else list(explicit)
    )
    if not indices or any(
        type(index) is not int or index < 0 or index >= len(messages)
        or messages[index].get("role") != "assistant"
        for index in indices
    ):
        raise ValueError("Supervision must select assistant message indices")
    return indices


def prepare_sft(rows):
    prepared, identities = [], set()
    for row in rows:
        messages = row.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("SFT rows require a nonempty messages list")
        if any(
            not isinstance(m, dict) or m.get("role") not in {"system", "user", "assistant", "tool"}
            for m in messages
        ):
            raise ValueError("Invalid conversation role")
        indices = supervision_indices(messages, row.get("supervised_message_indices"))
        canonical = json.dumps(messages, ensure_ascii=False, sort_keys=True)
        identity = hashlib.sha256(canonical.encode()).hexdigest()
        if identity in identities:
            raise ValueError("Duplicate SFT conversation")
        identities.add(identity)
        tools = row.get("tools")
        if isinstance(tools, str):
            tools = json.loads(tools)
        prepared.append(
            dict(
                messages=messages,
                tools=json.dumps(tools, ensure_ascii=False),
                supervised_message_indices=indices,
            )
        )
    return prepared, identities


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("rl", "sft"), required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    prepare = prepare_rl if args.stage == "rl" else prepare_sft
    train, train_ids = prepare(read_rows(args.train))
    val, val_ids = prepare(read_rows(args.val))
    if not train or not val:
        parser.error("Both splits must be nonempty")
    if train_ids & val_ids:
        parser.error("Train and validation identities overlap")
    import pyarrow as pa
    import pyarrow.parquet as pq

    tables = [pa.Table.from_pylist(rows) for rows in (train, val)]
    # Create only after validation; do not overwrite a prepared dataset.
    args.output.mkdir(parents=True, exist_ok=False)
    for split, table in zip(("train", "val"), tables):
        pq.write_table(table, args.output / (split + ".parquet"))
    manifest = dict(
        stage=args.stage,
        train_rows=len(train),
        val_rows=len(val),
        split_overlap=0,
        input_sha256={
            split: hashlib.sha256(path.read_bytes()).hexdigest()
            for split, path in (("train", args.train), ("val", args.val))
        },
    )
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
