"""Context-local cache routing for concurrent remote episodes."""

import fcntl
import hashlib
import time
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from contextvars import ContextVar

from . import db_backend as t
from .queue_wait import QueuePending
from .result_cache import BaseCache
from .streaming_results import feedback

ACTIVE = ContextVar("remote_base_cache", default=None)


def install():
    if getattr(t, "_remote_cache_installed", False):
        return
    native_execute = t.execute_signature
    native_feedback = t.execution_feedback

    def execute(*a, **kw):
        c = ACTIVE.get()
        if c is None:
            return native_execute(*a, **kw)
        return c.call(*a, **kw)

    t.execute_signature = execute
    t.execution_feedback = lambda *a, **kw: feedback(t, native_feedback, *a, **kw)
    t._remote_cache_installed = True


class LockedBaseCache(BaseCache):
    # Cache waits are infrastructure waits, not SQL execution timeouts.
    wait_timeout = 600

    @contextmanager
    def admission(self, row_limit=10000000, wall_timeout=300):
        """Single-flight initial base retrieval before occupying a database slot.

        An already complete result needs no reservation. The episode
        mutex ensures this instance is not entered by two threads at once.
        """
        if self.ready(self.base_sql, row_limit, wall_timeout):
            yield
            return
        path = self.path(self.base_sql, row_limit, wall_timeout)
        lock = path.with_suffix(".lock").open("a")
        owns = False
        deadline = time.monotonic() + self.wait_timeout
        try:
            while not self.ready(self.base_sql, row_limit, wall_timeout):
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    owns = True
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise QueuePending("base_cache", "Base cache admission wait exceeded its budget")
                    time.sleep(0.05)
            # A producer may have published while we waited. Release its lock
            # before DB admission; never retain a now-unnecessary reservation.
            if self.ready(self.base_sql, row_limit, wall_timeout):
                if owns:
                    fcntl.flock(lock, fcntl.LOCK_UN)
                owns = False
                lock.close()
            else:
                self._admitted_key = self.key(self.base_sql, row_limit, wall_timeout)
            yield
        finally:
            self._admitted_key = None
            if not lock.closed:
                if owns:
                    fcntl.flock(lock, fcntl.LOCK_UN)
                lock.close()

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
        if cursor_name == "check_base" and sql == self.base_sql:
            # Published entries are immutable and atomically installed. Reading
            # them must never reacquire a file lock while holding a DB slot.
            if self.ready(sql, row_limit, wall_timeout) or getattr(self, "_admitted_key", None) == self.key(
                sql, row_limit, wall_timeout
            ):
                return super().call(
                    conn, sql, row_limit, wall_timeout, cursor_name, order_key_indices, order_tree=order_tree
                )
            if getattr(self, "require_admission", False):
                raise RuntimeError("Unreserved base cache miss after DB admission")
            # Standalone callers have no server DB slot. Still bound their wait.
            with self.admission(row_limit, wall_timeout):
                return super().call(
                    conn, sql, row_limit, wall_timeout, cursor_name, order_key_indices, order_tree=order_tree
                )
        return super().call(
            conn, sql, row_limit, wall_timeout, cursor_name, order_key_indices, order_tree=order_tree
        )


@contextmanager
def scope(episode, directory):
    database = getattr(episode, "database", None)
    if database is None or not getattr(database, "snapshot", None):
        # No reusable database snapshot exists for this operation.
        token = ACTIVE.set(None)
        try:
            yield SimpleNamespace(hits=0, admission=lambda *args: nullcontext())
        finally:
            ACTIVE.reset(token)
        return
    c = getattr(episode, "_result_cache", None)
    if c is None:
        c = LockedBaseCache(t, directory, episode.item["database"], episode.database.snapshot)
        c.base_sql = episode.item["base_sql"]
        dsn = getattr(episode, "dsn", None)
        if dsn is None and callable(getattr(episode, "_dsn", None)):
            dsn = episode._dsn()
        c.database_identity = hashlib.sha256(str(dsn).encode()).hexdigest()
        episode._result_cache = c
        c.require_admission = True
    token = ACTIVE.set(c)
    try:
        yield c
    finally:
        ACTIVE.reset(token)
