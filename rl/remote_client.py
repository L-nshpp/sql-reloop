"""Training-side episode client. No PostgreSQL driver or local DB fallback."""

import asyncio
import http.client
import json
import math
import os
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from .contracts import normalize_item, validate_arguments


class RemoteSqlEpisode:
    def __init__(self, extra_info, config=None):
        self.config = dict(config or {})
        self.item = normalize_item(extra_info)
        self.measurement_group_id = extra_info.get("measurement_group_id")
        if self.config.get("shared_terminal_timing") and not self.measurement_group_id:
            raise ValueError("Shared timing requires a trainer-generated group UID")
        self.max_turns = int(self.config.get("max_turns", 8))
        self.max_tools = int(self.config.get("max_tools", 6))
        self.scale = extra_info.get("database_scale", self.config.get("database_scale", 1))
        if min(self.max_turns, self.max_tools, self.scale) <= 0:
            raise ValueError("Positive budgets and scale required")
        self.episode_index = int(extra_info.get("episode_index", 0))
        self.url = (self.config.get("evaluator_url") or os.environ.get("SQL_RL_EVALUATOR_URL", "")).rstrip(
            "/"
        )
        if not self.url:
            raise ValueError("Remote evaluator_url is required; no local DB fallback")
        token_file = self.config.get("evaluator_token_file") or os.environ.get("SQL_RL_EVALUATOR_TOKEN_FILE")
        self.token = (
            Path(token_file).read_text().strip()
            if token_file
            else os.environ.get("SQL_RL_EVALUATOR_TOKEN", "")
        )
        if not self.token:
            raise ValueError("Evaluator authentication token is required")
        self.timeout = int(self.config.get("rpc_timeout_sec", 3600))
        self.episode_id = uuid.uuid4().hex
        self.opened = False
        self.closed = False
        self._lock = threading.RLock()
        self._open_requested = False
        self.candidate = None
        self.submission = None
        self.comparisons = []
        self.endpoint = None
        self._facts = {}

    def _rpc(self, op, **payload):
        request_id = uuid.uuid4().hex
        self.last_rpc = dict(op=op, request_id=request_id, episode_id=self.episode_id)
        body = json.dumps(dict(op=op, episode_id=self.episode_id, request_id=request_id, **payload)).encode()
        request = urllib.request.Request(
            self.url + "/rpc",
            data=body,
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + self.token},
        )
        # Transport retries reuse the same request ID and body. Registry caches
        # completed replies under the session mutex, so a lost reply does not
        # repeat a compare/submit or consume another tool call.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        attempts = max(1, min(5, int(self.config.get("rpc_max_attempts", 3))))
        timeout = self.timeout
        if op == "close":
            # Cleanup must not hide the original error behind another 3 hours
            # of retries. Server-side idle reaping handles a lost close reply.
            timeout = min(timeout, 10)
            attempts = 1
        started = time.monotonic()
        queue_budget = float(self.config.get("operation_wait_timeout_sec", 7200))
        if not math.isfinite(queue_budget) or queue_budget <= 0:
            raise ValueError("operation_wait_timeout_sec must be positive and finite")
        polls = 0
        while True:
            for attempt in range(attempts):
                try:
                    with opener.open(request, timeout=timeout) as response:
                        r = json.load(response)
                    break
                except (
                    urllib.error.URLError,
                    TimeoutError,
                    ConnectionError,
                    http.client.HTTPException,
                ) as exc:
                    if isinstance(exc, urllib.error.HTTPError) and exc.code not in (
                        408,
                        429,
                        500,
                        502,
                        503,
                        504,
                    ):
                        raise
                    if attempt + 1 == attempts:
                        error = TimeoutError if isinstance(exc, TimeoutError) else ConnectionError
                        raise error(
                            f"Remote RPC {op} failed for episode {self.episode_id}, "
                            f"query {self.item.get('query_id')}, after {attempts} attempt(s), "
                            f"timeout={timeout}s: {exc}"
                        ) from exc
                    time.sleep(min(2**attempt, 4))
            if not r.get("ok"):
                raise RuntimeError(
                    f"Remote evaluator {op}, episode {self.episode_id}, "
                    f"query {self.item.get('query_id')}: " + str(r.get("error", "unknown error"))
                )
            if not r.get("operation_pending"):
                break
            if op not in ("open", "call", "finish") or r.get("request_id") != request_id:
                raise RuntimeError("Invalid pending-operation response")
            if op == "open":
                # Yield to open_async's asynchronous admission loop. Keeping an
                # executor thread occupied here can starve active calls/closes.
                return r
            polls += 1
            elapsed = time.monotonic() - started
            self.last_queue_wait = dict(
                op=op, request_id=request_id, resource=r.get("resource"), polls=polls, elapsed_sec=elapsed
            )
            if elapsed >= queue_budget:
                raise TimeoutError(
                    f"Remote resource wait exceeded {queue_budget}s for {op}, "
                    f"episode {self.episode_id}, query {self.item.get('query_id')}; "
                    "no model reward assigned"
                )
            # Retain the original request ID, SQL and model trajectory. Polling
            # is controller work, never a new model tool call or terminal retry.
            time.sleep(min(max(float(r.get("retry_after_sec", 0.25)), 0.05), 2.0, queue_budget - elapsed))
        facts = r.get("facts")
        if facts is not None:
            if facts.get("base_sql_sha256") != self.item["base_sql_sha256"]:
                raise RuntimeError("Remote base SQL identity mismatch")
            self._facts = facts
            self.candidate = facts.get("candidate_sql")
            self.submission = facts.get("submission")
            self.comparisons = facts.get("comparisons", [])
            self.endpoint = facts.get("endpoint")
        return r

    def _try_open(self):
        with self._lock:
            if self.closed:
                raise RuntimeError("Episode is closed")
            if not self.opened:
                self._open_requested = True
                result = self._rpc(
                    "open",
                    item={
                        **self.item,
                        "database_scale": self.scale,
                        "episode_index": self.episode_index,
                        **(
                            {"measurement_group_id": self.measurement_group_id}
                            if self.measurement_group_id
                            else {}
                        ),
                    },
                )
                if result.get("admission_pending") or result.get("operation_pending"):
                    return False
                if (
                    self.config.get("shared_terminal_timing")
                    and result.get("shared_terminal_timing") is not True
                ):
                    raise RuntimeError(
                        "Remote service lacks shared terminal timing; deploy the matching runtime first"
                    )
                self.opened = True
            return True

    def open(self):
        deadline = time.monotonic() + float(self.config.get("admission_timeout_sec", 7200))
        while not self._try_open():
            if time.monotonic() >= deadline:
                self.close()
                raise TimeoutError("Remote session admission timed out; no model reward assigned")
            time.sleep(0.25)
        return self

    async def open_async(self):
        # Waiting opens must not occupy all asyncio executor threads: active
        # episodes need those threads to call tools and close/release their slot.
        deadline = time.monotonic() + float(self.config.get("admission_timeout_sec", 7200))
        while True:
            task = asyncio.create_task(asyncio.to_thread(self._try_open))
            try:
                admitted = await asyncio.shield(task)
            except asyncio.CancelledError:
                # Settle an in-flight open before the caller's finally closes it.
                try:
                    await task
                finally:
                    await asyncio.to_thread(self.close)
                raise
            if admitted:
                return self
            if time.monotonic() >= deadline:
                await asyncio.to_thread(self.close)
                raise TimeoutError("Remote session admission timed out; no model reward assigned")
            try:
                await asyncio.sleep(0.25)
            except asyncio.CancelledError:
                await asyncio.to_thread(self.close)
                raise

    def call(self, name, arguments):
        validate_arguments(name, arguments)
        with self._lock:
            self.open()
            r = self._rpc("call", name=name, arguments=arguments)
            return r["result"], bool(r["ended"])

    def finish(self):
        with self._lock:
            self.open()
            if self.endpoint is None:
                self._rpc("finish")
            # Re-run only unresolved terminal execution, with the original SQL
            # and model tokens fixed. Server owns the retry cap and DB timeout.
            for _ in range(4):
                if not (self.endpoint or {}).get("terminal_retry_available"):
                    break
                time.sleep(0.25)
                self._rpc("finish", retry_terminal=True)
            return self.endpoint

    def facts(self):
        return {**self._facts, "implementation": "remote", "evaluator_url": self.url}

    def close(self):
        with self._lock:
            if self.closed:
                return
            try:
                if self._open_requested or self.opened:
                    self._rpc("close")
            finally:
                self.closed = True
