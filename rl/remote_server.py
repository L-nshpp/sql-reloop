"""Database-host RPC service. Bind to loopback and reach it through SSH forwarding."""

import argparse
import copy
import fcntl
import hmac
import json
import math
import os
import threading
import time
from collections import OrderedDict
from contextlib import ExitStack, contextmanager, nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

from .db_backend import LocalSqlEpisode
from .queue_wait import QueuePending
from .timeouts import is_sql_timeout_endpoint


class SqlRpcServer(ThreadingHTTPServer):
    # The DB gate queues work after accepting HTTP requests. Python's default
    # backlog of five is too small for a burst of independently generated episodes.
    request_queue_size = 128


class ReadWriteGate:
    def __init__(self):
        self.cv = threading.Condition()
        self.readers = 0
        self.writer = False
        self.waiting_writers = 0

    @contextmanager
    def enter(self, exclusive=False, timeout=None):
        with self.cv:
            if exclusive:
                self.waiting_writers += 1
                try:
                    if not self.cv.wait_for(lambda: not self.writer and self.readers == 0, timeout):
                        raise QueuePending("database_gate", "Database isolation gate is busy")
                    self.writer = True
                finally:
                    self.waiting_writers -= 1
                    self.cv.notify_all()
            else:
                if not self.cv.wait_for(lambda: not self.writer and not self.waiting_writers, timeout):
                    raise QueuePending("database_gate", "Database isolation gate is busy")
                self.readers += 1
        try:
            yield
        finally:
            with self.cv:
                if exclusive:
                    self.writer = False
                else:
                    self.readers -= 1
                self.cv.notify_all()


RETRYABLE_TERMINAL = {"pending_timeout", "validation_timeout", "validation_inconclusive", "error"}


class Registry:
    def __init__(self, config, episode_factory=LocalSqlEpisode):
        from .config_validation import validate_execution_config

        validate_execution_config(config)
        self.config = config
        self.factory = episode_factory
        self.sessions = {}
        self.lock = threading.RLock()
        self.snapshots = {}
        self.pending = OrderedDict()
        self.closed = {}
        self.max_sessions = int(config.get("max_sessions", 64))
        self.terminal_max_attempts = int(config.get("terminal_max_attempts", 3))
        self.queue_poll_sec = float(config.get("queue_poll_sec", 1.0))
        if not math.isfinite(self.queue_poll_sec) or not 0 < self.queue_poll_sec <= 30:
            raise ValueError("queue_poll_sec must be in (0,30]")
        self.queue_wait_counts = {}
        if self.max_sessions < 1 or not 1 <= self.terminal_max_attempts <= 5:
            raise ValueError("Invalid session or terminal retry capacity")
        self.db_concurrency = config.get("db_concurrency", 4)
        self.terminal_concurrency = config.get("terminal_concurrency", 1)
        if (
            type(self.db_concurrency) is not int
            or type(self.terminal_concurrency) is not int
            or not 1 <= self.terminal_concurrency <= self.db_concurrency
        ):
            raise ValueError("Require 1 <= terminal_concurrency <= db_concurrency (integers)")
        self.gate = ReadWriteGate()
        self.slots = threading.BoundedSemaphore(self.db_concurrency)
        self.terminal_slots = threading.BoundedSemaphore(self.terminal_concurrency)
        from .connection_pool import ConnectionPool

        self.connections = ConnectionPool(self.db_concurrency)
        self.output = Path(config["output_dir"])
        self.output.mkdir(parents=True, exist_ok=True)
        self.file_lock = self.output / "database.lock"
        from .shared_timing import SharedTerminalTiming

        self.shared_timing = SharedTerminalTiming(
            self.output / "terminal_measurements", wait_timeout=self.queue_poll_sec
        )

        from .cached_backend import install

        install()

    def snapshot_provider(self, dsn, timeout):
        from .db_backend import DatabaseSnapshot

        with self.lock:
            if dsn not in self.snapshots:
                self.snapshots[dsn] = DatabaseSnapshot(dsn, timeout).__enter__()
            snapshot = self.snapshots[dsn]

        class Borrowed:
            def __enter__(self):
                return snapshot

            def __exit__(self, *_):
                pass

        return Borrowed()

    @contextmanager
    def db_work(self, exclusive=False):
        # The default preserves isolated measurement. Explicit parallel terminal
        # mode shares DB admission with tools, bounded by both capacity limits.
        isolated = exclusive and self.terminal_concurrency == 1
        deadline = time.monotonic() + self.queue_poll_sec
        with ExitStack() as stack:
            for resource, slot in ([("terminal_slot", self.terminal_slots)] if exclusive else []) + [
                ("database_slot", self.slots)
            ]:
                if not slot.acquire(timeout=max(0, deadline - time.monotonic())):
                    raise QueuePending(resource, "Database execution capacity is busy")
                stack.callback(slot.release)
            stack.enter_context(self.gate.enter(isolated, timeout=max(0, deadline - time.monotonic())))
            f = stack.enter_context(self.file_lock.open("a"))
            while True:
                try:
                    fcntl.flock(f, (fcntl.LOCK_EX if isolated else fcntl.LOCK_SH) | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise QueuePending("database_file_lock", "Database execution lock is busy")
                    time.sleep(0.01)
            yield

    def facts(self, e):
        f = e.facts()
        f.update(implementation="remote", reward_policy="scalarized_on_training_host")
        return f

    def dispatch(self, r):
        eid = r["episode_id"]
        rid = r["request_id"]
        op = r["op"]
        if not isinstance(eid, str) or len(eid) != 32 or any(c not in "0123456789abcdef" for c in eid):
            raise ValueError("Invalid episode ID")
        if not isinstance(rid, str) or len(rid) > 100:
            raise ValueError("Invalid request ID")
        if op == "open":
            with self.lock:
                if eid in self.closed:
                    raise ValueError("Episode has been closed; start a fresh rollout")
                if eid not in self.sessions:
                    # Never block a client executor thread while waiting for a slot.
                    # A pending open has no DB/session resources and is safe to poll.
                    self.pending[eid] = time.monotonic()
                    if len(self.sessions) >= self.max_sessions or next(iter(self.pending)) != eid:
                        return dict(ok=True, admission_pending=True, retry_after_sec=0.25)
                    self.pending.pop(eid)
                    ec = {
                        k: self.config[k]
                        for k in (
                            "db_dsn_map",
                            "db_timeout_sec",
                            "compare_row_limit",
                            "max_turns",
                            "max_tools",
                            "timing_policy",
                            "timing_refinement",
                        )
                        if k in self.config
                    }
                    ec["database_lock"] = str(self.file_lock)
                    ec["_snapshot_provider"] = self.snapshot_provider
                    ec["_connection_provider"] = self.connections.connection
                    e = self.factory(r["item"], ec)
                    # Registry owns the reader/writer and inter-process DB locks.
                    e.evaluator = SimpleNamespace(
                        **{k: v for k, v in vars(e.evaluator).items() if k != "database_lock"},
                        database_lock=lambda *_: nullcontext(),
                    )
                    self.sessions[eid] = dict(
                        episode=e,
                        mutex=threading.RLock(),
                        last=time.monotonic(),
                        replies={},
                        calls=0,
                        terminal_attempts=[],
                    )
        with self.lock:
            s = self.sessions.get(eid)
        if s is None:
            if op == "close":
                with self.lock:
                    self.pending.pop(eid, None)
                    self.closed[eid] = time.monotonic()
                return dict(ok=True)
            raise ValueError("Episode missing or expired; start a fresh rollout")
        with s["mutex"]:
            s["last"] = time.monotonic()
            if rid in s["replies"]:
                return s["replies"][rid]
            queue_record = s.setdefault("queued_requests", {}).get(rid)
            prior_queue_seconds = time.monotonic() - queue_record["started"] if queue_record else 0.0
            attempt_started = time.monotonic()
            with self.lock:
                if eid not in self.sessions:
                    if op == "close":
                        return dict(ok=True)
                    raise ValueError("Episode has been closed")
            e = s["episode"]
            try:
                if op == "open":
                    with self.db_work():
                        e.open()
                    out = dict(ok=True, facts=self.facts(e), shared_terminal_timing=True)
                elif op == "call":
                    if s["calls"] >= e.max_tools:
                        raise ValueError("Remote tool budget exhausted")
                    from .cached_backend import scope

                    with scope(e, self.output / "base_results") as cache:
                        cache.wait_timeout = self.queue_poll_sec
                        admission = (
                            cache.admission(getattr(e, "row_limit", 10000000), getattr(e, "timeout", 300))
                            if r["name"] == "compare_sql"
                            else nullcontext()
                        )
                        with admission, self.db_work():
                            result, ended = e.call(r["name"], r["arguments"])
                    s["calls"] += 1
                    out = dict(ok=True, result=result, ended=ended, facts=self.facts(e))
                elif op == "finish":
                    from .cached_backend import scope

                    attempts = s.setdefault("terminal_attempts", [])
                    retry = bool(r.get("retry_terminal", False))
                    if e.endpoint is not None and retry:
                        if (
                            e.endpoint.get("status") in RETRYABLE_TERMINAL
                            and not is_sql_timeout_endpoint(e.endpoint)
                            and len(attempts) < self.terminal_max_attempts
                        ):
                            e.endpoint = None
                    fresh = e.endpoint is None
                    # Re-evaluate exactly the same accepted SQL, never regenerate it.
                    # Failed measurements are discarded, not mixed into a new median.
                    original_timeout = getattr(e, "timeout", self.config.get("db_timeout_sec", 300))
                    # Retries never extend the SQL execution budget. In particular,
                    # an old deployed 900s cap cannot override the fixed 300s ceiling.
                    retry_timeout = min(
                        original_timeout, 300, int(self.config.get("terminal_retry_timeout_cap_sec", 300))
                    )
                    if fresh:
                        e.timeout = retry_timeout
                    queued = time.monotonic()
                    needs_db = e.finish_requires_database()
                    gate = self.db_work(exclusive=True) if needs_db else nullcontext()
                    try:

                        def execute_terminal():
                            with ExitStack() as stack:
                                cache = stack.enter_context(scope(e, self.output / "base_results"))
                                cache.wait_timeout = self.queue_poll_sec
                                if needs_db:
                                    stack.enter_context(cache.admission(
                                        getattr(e, "row_limit", 10000000), retry_timeout
                                    ))
                                stack.enter_context(gate)
                                queue_seconds = time.monotonic() - queued
                                before = cache.hits
                                try:
                                    e.finish()
                                except QueuePending:
                                    raise
                                except Exception as exc:
                                    # Preserve infrastructure failure as unresolved evidence.
                                    # It must not become a SQL mismatch or a numeric reward.
                                    e.endpoint = dict(
                                        status="error",
                                        error=type(exc).__name__ + ": " + str(exc),
                                        is_match=None,
                                        return_base=False,
                                    )
                                e.endpoint.update(
                                    terminal_workers=self.terminal_concurrency,
                                    db_concurrency=self.db_concurrency,
                                    terminal_queue_seconds=queue_seconds,
                                    terminal_mode=(
                                        "parallel" if self.terminal_concurrency > 1 else "isolated"
                                    ),
                                )
                                if cache.hits > before:
                                    e.endpoint["correctness_base_cache_used"] = True
                                    e.endpoint["original_base_executions"] = max(
                                        0, e.endpoint.get("original_base_executions", 0) - 1
                                    )

                        self.shared_timing.finish(e, execute_terminal)
                    except QueuePending:
                        raise  # No endpoint, terminal attempt or reward was produced.
                    except Exception as exc:
                        # Admission waits are infrastructure, not SQL timeouts.
                        # Keep the accepted candidate and use the normal bounded retry.
                        e.endpoint = dict(
                            status="error",
                            error=type(exc).__name__ + ": " + str(exc),
                            is_match=None,
                            return_base=False,
                        )
                    finally:
                        e.timeout = original_timeout
                    if fresh:
                        attempts.append(copy.deepcopy(e.endpoint))
                    e.endpoint["terminal_attempt_count"] = len(attempts)
                    e.endpoint["terminal_retry_available"] = (
                        e.endpoint.get("status") in RETRYABLE_TERMINAL
                        and not is_sql_timeout_endpoint(e.endpoint)
                        and len(attempts) < self.terminal_max_attempts
                    )
                    e.endpoint["terminal_attempts"] = copy.deepcopy(attempts)
                    out = dict(ok=True, facts=self.facts(e))
                    p = self.output / (eid + ".json")
                    tmp = p.with_suffix(".tmp")
                    tmp.write_text(json.dumps(out, ensure_ascii=False, default=str))
                    tmp.replace(p)
                elif op == "close":
                    out = dict(ok=True, facts=self.facts(e))
                    e.close()
                    with self.lock:
                        self.sessions.pop(eid, None)
                        self.closed[eid] = time.monotonic()
                else:
                    raise ValueError("Unsupported operation")
            except QueuePending as exc:
                with self.lock:
                    self.queue_wait_counts[exc.resource] = self.queue_wait_counts.get(exc.resource, 0) + 1
                queue_record = s["queued_requests"].setdefault(rid, dict(started=attempt_started, polls=0))
                queue_record["polls"] += 1
                s["last"] = time.monotonic()
                # Do not cache a pending reply. The same request ID may later
                # execute exactly once; completed replies remain idempotent.
                return dict(
                    ok=True,
                    operation_pending=True,
                    request_id=rid,
                    resource=exc.resource,
                    retry_after_sec=0.25,
                )
            except BaseException:
                if op == "open":
                    e.close()
                    with self.lock:
                        self.sessions.pop(eid, None)
                raise
            queue_record = s["queued_requests"].pop(rid, None)
            if queue_record:
                out["queue_wait"] = dict(polls=queue_record["polls"], prior_seconds=prior_queue_seconds)
                if op == "finish" and e.endpoint:
                    e.endpoint["terminal_queue_seconds"] = (
                        e.endpoint.get("terminal_queue_seconds", 0) + prior_queue_seconds
                    )
                    # Rewrite the audit artifact with all prior queue polls.
                    p = self.output / (eid + ".json")
                    tmp = p.with_suffix(".tmp")
                    tmp.write_text(json.dumps(out, ensure_ascii=False, default=str))
                    tmp.replace(p)
            s["last"] = time.monotonic()
            s["replies"][rid] = out
            if len(s["replies"]) > 32:
                s["replies"].pop(next(iter(s["replies"])))
            return out

    def reap(self):
        with self.lock:
            now = time.monotonic()
            for collection in (self.pending, self.closed):
                for eid, touched in list(collection.items()):
                    if now - touched > self.config.get("idle_ttl_sec", 1800):
                        collection.pop(eid, None)
            entries = list(self.sessions.items())
        for eid, s in entries:
            if time.monotonic() - s["last"] < self.config.get("idle_ttl_sec", 1800):
                continue
            if not s["mutex"].acquire(blocking=False):
                continue
            try:
                if time.monotonic() - s["last"] >= self.config.get("idle_ttl_sec", 1800):
                    s["episode"].close()
                    with self.lock:
                        self.sessions.pop(eid, None)
            finally:
                s["mutex"].release()


def serve(config):
    token = Path(config["token_file"]).read_text().strip()
    if len(token) < 32:
        raise ValueError("Use a nonempty random evaluator token (at least 32 characters)")
    reg = Registry(config)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, value, status=200):
            raw = json.dumps(value, ensure_ascii=False, default=str).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path != "/health":
                return self.reply({"ok": False}, 404)
            self.reply(
                dict(
                    ok=True,
                    service="sql_agentic_rl",
                    protocol=1,
                    sessions=len(reg.sessions),
                    pid=os.getpid(),
                    db_concurrency=reg.db_concurrency,
                    terminal_concurrency=reg.terminal_concurrency,
                    shared_terminal_timing=True,
                    operation_queue_polling=True,
                    correctness_basis="original_base_execution",
                    queue_wait_counts=dict(reg.queue_wait_counts),
                    connection_mode="pooled_per_operation",
                    connection_pool=reg.connections.stats(),
                    max_sessions=reg.max_sessions,
                    waiting_sessions=len(reg.pending),
                    terminal_max_attempts=reg.terminal_max_attempts,
                )
            )

        def do_POST(self):
            if not hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + token):
                return self.reply({"ok": False, "error": "Unauthorized"}, 401)
            if self.path != "/rpc":
                return self.reply({"ok": False}, 404)
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 2 * 1024 * 1024:
                    raise ValueError("Invalid request size")
                self.connection.settimeout(30)
                r = json.loads(self.rfile.read(size))
                out = reg.dispatch(r)
            except Exception as exc:
                out = dict(ok=False, error=type(exc).__name__ + ": " + str(exc))
            self.reply(out)

    server = SqlRpcServer(("127.0.0.1", int(config.get("port", 18570))), Handler)
    server.daemon_threads = True

    def cleaner():
        while True:
            time.sleep(30)
            reg.reap()

    threading.Thread(target=cleaner, daemon=True).start()
    try:
        server.serve_forever()
    finally:
        server.server_close()
        for s in list(reg.sessions.values()):
            s["episode"].close()
        reg.connections.close()
        for snapshot in reg.snapshots.values():
            snapshot.__exit__(None, None, None)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    a = p.parse_args()
    serve(json.loads(a.config.read_text()))
