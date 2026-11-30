"""Bounded operation connections, shared across databases and idle episodes."""

import threading
from contextlib import contextmanager

from .db_backend import connect_postgres


class ConnectionPool:
    def __init__(self, capacity, connect=None):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Connection pool capacity must be a positive integer")
        self.capacity = capacity
        self.connect = connect or connect_postgres
        self.cv = threading.Condition()
        self.idle = []
        self.total = self.leased = self.created = self.reused = self.discarded = 0
        self.closed = False

    @staticmethod
    def _close(conn):
        try:
            conn.close()
        except Exception:
            pass

    @contextmanager
    def connection(self, dsn, timeout):
        # One global bound, not capacity connections for each database. An idle
        # connection to another database can be replaced when the pool is full.
        key = (dsn, timeout)
        conn = replaced = None
        with self.cv:
            while True:
                if self.closed:
                    raise RuntimeError("Connection pool is closed")
                match = next((i for i, (k, _) in enumerate(self.idle) if k == key), None)
                if match is not None:
                    _, conn = self.idle.pop(match)
                    self.reused += 1
                    break
                if self.total < self.capacity:
                    self.total += 1  # Reserve before connecting outside the lock.
                    break
                if self.idle:
                    _, replaced = self.idle.pop()
                    self.discarded += 1
                    break
                self.cv.wait()
            self.leased += 1
        if replaced is not None:
            self._close(replaced)
        if conn is not None and conn.closed:
            self._close(conn)
            conn = None
            with self.cv:
                self.discarded += 1
        try:
            if conn is None:
                conn = self.connect(dsn, timeout)
                with self.cv:
                    self.created += 1
        except BaseException:
            with self.cv:
                self.total -= 1
                self.leased -= 1
                self.cv.notify_all()
            raise

        reusable = False
        try:
            yield conn
            reusable = not conn.closed
        finally:
            # A timeout/aborted transaction must never leak into the next
            # episode. Uncaught operation errors discard the connection.
            if reusable:
                try:
                    conn.rollback()
                except Exception:
                    reusable = False
            with self.cv:
                self.leased -= 1
                if reusable and not self.closed:
                    self.idle.append((key, conn))
                else:
                    self._close(conn)
                    self.total -= 1
                    self.discarded += 1
                self.cv.notify_all()

    def stats(self):
        with self.cv:
            return dict(
                capacity=self.capacity,
                total=self.total,
                leased=self.leased,
                idle=len(self.idle),
                created=self.created,
                reused=self.reused,
                discarded=self.discarded,
            )

    def close(self):
        with self.cv:
            self.closed = True
            for _, conn in self.idle:
                self._close(conn)
            self.total -= len(self.idle)
            self.idle.clear()
            self.cv.notify_all()
