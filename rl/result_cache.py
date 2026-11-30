"""Cache complete base-query results per database snapshot.

Failed and partial results are excluded; timing samples are collected separately."""

import gzip
import hashlib
import json
import os
from collections import Counter
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


class BaseCache:
    def __init__(self, tools, directory, database, snapshot):
        self.tools = tools
        self.directory = Path(directory)
        self.database = database
        self.snapshot = snapshot
        from .streaming_results import execute

        self.execute = lambda *a, **kw: execute(tools, self.directory / "rows", *a, **kw)
        self.hits = 0
        self.misses = 0
        self.directory.mkdir(parents=True, exist_ok=True)
        self.memo = {}
        self.base_sql = None

    def key(self, sql, row_limit, wall_timeout):
        return digest(
            dict(
                database=self.database,
                snapshot=self.snapshot,
                sql=sql,
                row_limit=row_limit,
                wall_timeout=wall_timeout,
                version=3,
                database_identity=getattr(self, "database_identity", self.database),
            )
        )

    def path(self, sql, row_limit=10000000, wall_timeout=300):
        return self.directory / (self.key(sql, row_limit, wall_timeout) + ".json.gz")

    def ready(self, sql, row_limit=10000000, wall_timeout=300):
        return self.path(sql, row_limit, wall_timeout).exists()

    @staticmethod
    def encode(signature):
        r = dict(signature)
        r["counts"] = (
            [[k.decode("utf-8"), v] for k, v in r["counts"].items()] if r["counts"] is not None else None
        )
        r["ordered_rows"] = (
            [v.decode("utf-8") for v in r["ordered_rows"]] if r["ordered_rows"] is not None else None
        )
        if r["order_keys"] is not None:
            r["order_keys"] = [v.decode("utf-8") for v in r["order_keys"]]
        return r

    @staticmethod
    def decode(value):
        r = dict(value)
        r["schema"] = tuple(r["schema"])
        r["counts"] = (
            Counter({k.encode("utf-8"): v for k, v in r["counts"]}) if r["counts"] is not None else None
        )
        r["ordered_rows"] = (
            tuple(v.encode("utf-8") for v in r["ordered_rows"]) if r["ordered_rows"] is not None else None
        )
        if r["order_keys"] is not None:
            r["order_keys"] = tuple(v.encode("utf-8") for v in r["order_keys"])
        return r

    def call(
        self,
        conn,
        sql,
        row_limit=10000000,
        wall_timeout=300,
        cursor_name="execution_compare",
        order_key_indices=None,
        *,
        order_tree=None,
    ):
        if cursor_name != "check_base" or sql != self.base_sql:
            return self.execute(
                conn, sql, row_limit, wall_timeout, cursor_name, order_key_indices, order_tree=order_tree
            )
        key = self.key(sql, row_limit, wall_timeout)
        path = self.path(sql, row_limit, wall_timeout)
        if key in self.memo:
            self.hits += 1
            return 0.0, self.memo[key]
        if path.exists():
            with gzip.open(path, "rt") as f:
                r = json.load(f)
            assert (
                r["complete"]
                and r["snapshot"] == self.snapshot
                and r["database"] == self.database
                and r["base_sql"] == sql
            )
            signature = self.decode(r["signature"])
            assert Path(signature["full_rows_path"]).exists(), "Missing complete base row spool"
            self.memo = {key: signature}
            self.hits += 1
            return 0.0, signature
        elapsed, signature = self.execute(
            conn, sql, row_limit, wall_timeout, cursor_name, order_key_indices, order_tree=order_tree
        )
        record = dict(
            version=3,
            database_identity=getattr(self, "database_identity", self.database),
            complete=True,
            database=self.database,
            snapshot=self.snapshot,
            base_sql=sql,
            base_sql_sha256=hashlib.sha256(sql.encode()).hexdigest(),
            row_limit=row_limit,
            wall_timeout_sec=wall_timeout,
            first_execution_and_fetch_ms=elapsed,
            performance_measurement=False,
            signature=self.encode(signature),
        )
        tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False)
        tmp.replace(path)
        self.memo = {key: signature}
        self.misses += 1
        return elapsed, signature
