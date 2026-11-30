"""Compare complete results using bounded memory and exact row counts.

Large outputs use SQLite indices for row multiplicities and ordered peer groups."""

import gzip
import hashlib
import json
import sqlite3
import time
import uuid
from collections import Counter
from pathlib import Path

SMALL_ROWS = 100000
SMALL_BYTES = 32 * 1024 * 1024


def framed(h, payload):
    h.update(len(payload).to_bytes(8, "big"))
    h.update(payload)


def execute(
    t,
    directory,
    conn,
    sql,
    row_limit=10000000,
    wall_timeout=300,
    cursor_name="execution_compare",
    order_key_indices=None,
    *,
    order_tree=None,
):
    t.validate_sql(sql)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    dest = directory / (uuid.uuid4().hex + ".rows.gz")
    tmp = dest.with_suffix(".tmp")
    started = time.monotonic()
    count = 0
    size = 0
    null_cells = 0
    all_null_rows = 0
    bag = t.CanonicalMultisetFingerprint()
    counts = Counter()
    ordered_rows = []
    order_keys = []
    sequence = hashlib.sha256()
    peers = hashlib.sha256()
    peer_key = None
    peer_bag = None
    schema = ()
    columns = []
    keys_valid = True
    with conn.cursor() as c:
        c.execute("SELECT setting::int FROM pg_settings WHERE name='statement_timeout'")
        statement_timeout = c.fetchone()[0]

    def remaining():
        ms = int((wall_timeout - (time.monotonic() - started)) * 1000)
        if ms <= 0:
            raise TimeoutError(f"execution wall time exceeded {wall_timeout} seconds")
        limit = min(statement_timeout, ms) if statement_timeout else ms
        with conn.cursor() as c:
            c.execute("SELECT set_config('statement_timeout', %s, true)", (str(limit),))

    def end_peer():
        if peer_bag is not None:
            framed(peers, peer_key)
            framed(peers, json.dumps(peer_bag.to_dict(), sort_keys=True).encode())

    try:
        remaining()
        with gzip.open(tmp, "wb", compresslevel=1) as spool, conn.cursor(name=cursor_name) as cur:
            cur.execute(sql)
            while True:
                remaining()
                rows = cur.fetchmany(5000)
                schema = tuple(c.type_code for c in (cur.description or ()))
                columns = [c.name for c in (cur.description or ())]
                if order_tree is not None:
                    order_key_indices = t.output_order_key_indices(order_tree, columns)
                    order_tree = None
                if order_key_indices is not None and any(i >= len(schema) for i in order_key_indices):
                    order_key_indices = None
                keys_valid = order_key_indices is not None
                if not rows:
                    break
                for row in rows:
                    count += 1
                    if count > row_limit:
                        raise ValueError(f"execution result row limit exceeded ({row_limit})")
                    payload = t.canonical_row_payload(row)
                    size += len(payload)
                    if size > 4 * 1024**3:
                        raise ValueError("execution result byte limit exceeded (4 GiB)")
                    bag.update_payload(payload)
                    framed(sequence, payload)
                    nulls = sum(v is None for v in row)
                    null_cells += nulls
                    all_null_rows += int(bool(row) and nulls == len(row))
                    key = (
                        t.canonical_row_payload(tuple(row[i] for i in order_key_indices))
                        if keys_valid
                        else None
                    )
                    if keys_valid:
                        if peer_key != key:
                            end_peer()
                            peer_key = key
                            peer_bag = t.CanonicalMultisetFingerprint()
                        peer_bag.update_payload(payload)
                    spool.write(
                        json.dumps(
                            [payload.decode(), key.decode() if key is not None else None],
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ).encode()
                        + b"\n"
                    )
                    if counts is not None:
                        if count > SMALL_ROWS or size > SMALL_BYTES:
                            counts = None
                            ordered_rows = None
                            order_keys = None
                        else:
                            counts[payload] += 1
                            ordered_rows.append(payload)
                            if keys_valid:
                                order_keys.append(key)
                remaining()
        end_peer()
        with conn.cursor() as c:
            c.execute("SELECT set_config('statement_timeout', %s, true)", (str(statement_timeout),))
        tmp.replace(dest)
        flags = []
        if count == 0:
            flags.append("EMPTY_RESULT")
        if count > 0 and all_null_rows == count:
            flags.append("ALL_NULL_RESULT")
        if 0 < count <= 5:
            flags.append("FEW_ROWS")
        return (time.monotonic() - started) * 1000, dict(
            schema=schema,
            columns=columns,
            row_count=count,
            fingerprint=bag.to_dict(),
            counts=counts,
            ordered_rows=tuple(ordered_rows) if ordered_rows is not None else None,
            order_keys=tuple(order_keys) if keys_valid and order_keys is not None else None,
            order_key_indices=order_key_indices,
            sequence_sha256=sequence.hexdigest(),
            peer_sequence_sha256=peers.hexdigest() if keys_valid else None,
            full_rows_path=str(dest),
            large_result=counts is None,
            result_quality=dict(
                row_count=count,
                column_count=len(schema),
                null_cells=null_cells,
                all_null_rows=all_null_rows,
                few_rows_threshold=5,
                flags=flags,
            ),
        )
    except BaseException:
        tmp.unlink(missing_ok=True)
        dest.unlink(missing_ok=True)
        raise


def result_index(signature, ordered=False):
    import fcntl

    path = Path(signature["full_rows_path"] + (".ordered.sqlite" if ordered else ".bag.sqlite"))
    with Path(str(path) + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _build_result_index(signature, ordered)


def _build_result_index(signature, ordered=False):
    """Persist the base's exact row-count index; candidate indices are ephemeral."""
    path = Path(signature["full_rows_path"] + (".ordered.sqlite" if ordered else ".bag.sqlite"))
    if path.exists():
        return path
    tmp = path.with_suffix(".tmp")
    con = sqlite3.connect(str(tmp))
    try:
        con.executescript(
            "PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF; PRAGMA cache_size=-65536; CREATE TABLE counts(g INTEGER,p BLOB,n INTEGER,PRIMARY KEY(g,p)) WITHOUT ROWID; CREATE TABLE groups(g INTEGER PRIMARY KEY,k BLOB);"
        )
        previous = None
        group = 0
        batch = Counter()
        batch_rows = 0
        with gzip.open(signature["full_rows_path"], "rt") as f:
            for line in f:
                p, k = json.loads(line)
                if ordered and (group == 0 or k != previous):
                    group += 1
                    previous = k
                    con.execute("INSERT INTO groups VALUES (?,?)", (group, k))
                batch[(group, p.encode())] += 1
                batch_rows += 1
                if batch_rows >= 5000:
                    con.executemany(
                        "INSERT INTO counts VALUES (?,?,?) ON CONFLICT(g,p) DO UPDATE SET n=n+excluded.n",
                        [(g, p, n) for (g, p), n in batch.items()],
                    )
                    batch.clear()
                    batch_rows = 0
        if batch:
            con.executemany(
                "INSERT INTO counts VALUES (?,?,?) ON CONFLICT(g,p) DO UPDATE SET n=n+excluded.n",
                [(g, p, n) for (g, p), n in batch.items()],
            )
        con.commit()
        con.close()
        tmp.replace(path)
        return path
    except BaseException:
        con.close()
        tmp.unlink(missing_ok=True)
        raise


def exact_index_difference(t, base, candidate, ordered=False):
    bp = result_index(base, ordered)
    cp = result_index(candidate, ordered)
    con = sqlite3.connect(str(cp))
    try:
        con.execute("ATTACH DATABASE ? AS baseline", (str(bp),))
        if ordered:
            a = con.execute("SELECT g,k FROM baseline.groups ORDER BY g")
            b = con.execute("SELECT g,k FROM main.groups ORDER BY g")
            from itertools import zip_longest

            if any(x != y for x, y in zip_longest(a, b)):
                return [{"order_diff": True}]
        diff = []
        for row in con.execute(
            "SELECT b.p,b.n,COALESCE(c.n,0) FROM baseline.counts b LEFT JOIN main.counts c ON b.g=c.g AND b.p=c.p WHERE b.n<>COALESCE(c.n,0) LIMIT 3"
        ):
            p, b, c = row
            diff.append(dict(row=t._display_canonical(json.loads(p)), base_count=b, candidate_count=c))
        if len(diff) < 3:
            for p, c in con.execute(
                "SELECT c.p,c.n FROM main.counts c LEFT JOIN baseline.counts b ON b.g=c.g AND b.p=c.p WHERE b.p IS NULL LIMIT ?",
                (3 - len(diff),),
            ):
                diff.append(dict(row=t._display_canonical(json.loads(p)), base_count=0, candidate_count=c))
        return diff
    finally:
        con.close()


def exact_difference_examples(t, base, candidate):
    return exact_index_difference(t, base, candidate)


def feedback(t, native, base, candidate, ordered_contract, include_evidence=True):
    try:
        if not base.get("large_result") and not candidate.get("large_result"):
            return native(base, candidate, ordered_contract, include_evidence)
        common = dict(
            source="execution",
            scope={"kind": "current_db_snapshot"},
            comparison="indexed_exact_ordered" if ordered_contract else "indexed_exact_bag",
            evidence=[],
            hints=[],
            comparison_basis="streaming fingerprints plus persistent exact row-count index; full results retained",
        )
        if base["schema"] != candidate["schema"]:
            ev = [
                dict(
                    kind="OUTPUT_SCHEMA_DIFF",
                    expected_columns=len(base["schema"]),
                    actual_columns=len(candidate["schema"]),
                    expected_schema=list(base["schema"]),
                    actual_schema=list(candidate["schema"]),
                )
            ]
            return dict(
                common,
                status="MISMATCH_CURRENT_SNAPSHOT",
                tags=["OUTPUT_SCHEMA_DIFF"],
                summary=t._mismatch_summary(["OUTPUT_SCHEMA_DIFF"], ev, None, None),
                evidence=ev if include_evidence else [],
            )
        diff = exact_difference_examples(t, base, candidate)
        if diff:
            tags, ev = t._difference_facts(diff, base["row_count"], candidate["row_count"])
            return dict(
                common,
                status="MISMATCH_CURRENT_SNAPSHOT",
                tags=tags,
                summary=t._mismatch_summary(tags, ev, base["row_count"], candidate["row_count"]),
                evidence=ev if include_evidence else [],
            )
        if ordered_contract:
            bk = base.get("peer_sequence_sha256")
            ck = candidate.get("peer_sequence_sha256")
            if bk is None or ck is None:
                from itertools import zip_longest

                with (
                    gzip.open(base["full_rows_path"], "rt") as bf,
                    gzip.open(candidate["full_rows_path"], "rt") as cf,
                ):
                    same = all(
                        x is not None and y is not None and json.loads(x)[0] == json.loads(y)[0]
                        for x, y in zip_longest(bf, cf)
                    )
                if not same:
                    return dict(
                        common,
                        status="UNKNOWN",
                        tags=["ORDER_CHECK_INCONCLUSIVE"],
                        summary="Exact result multisets match, but required output order cannot be verified from the output sort keys.",
                    )
            elif exact_index_difference(t, base, candidate, True):
                return dict(
                    common,
                    status="MISMATCH_CURRENT_SNAPSHOT",
                    tags=["ORDER_DIFF"],
                    summary=t._mismatch_summary(["ORDER_DIFF"], [], None, None),
                )
        return dict(
            common,
            status="MATCH_CURRENT_SNAPSHOT",
            tags=["EXACT_ORDERED_MATCH" if ordered_contract else "EXACT_BAG_MATCH"],
            summary="Complete result types, row values and multiplicities match exactly"
            + (" with required output ordering (equal-key peers may reorder)." if ordered_contract else "."),
        )
    finally:
        # Base rows remain in the results pool. Candidate rows are only needed until feedback is built.
        if candidate.get("full_rows_path") and candidate.get("full_rows_path") != base.get("full_rows_path"):
            Path(candidate["full_rows_path"]).unlink(missing_ok=True)
            for suffix in [".bag.sqlite", ".ordered.sqlite"]:
                Path(candidate["full_rows_path"] + suffix).unlink(missing_ok=True)
            for suffix in [".bag.sqlite.lock", ".ordered.sqlite.lock"]:
                Path(candidate["full_rows_path"] + suffix).unlink(missing_ok=True)
