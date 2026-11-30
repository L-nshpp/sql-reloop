"""Share completed timing evidence within a rollout group.

Acquire timing locks before database admission. Workflow facts remain episode-local."""

import copy
import fcntl
import hashlib
import json
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from .queue_wait import QueuePending
from .timing import SHARED_POLICY


class EvidenceLease:
    def __init__(self, path, handle, value):
        self.path, self.handle, self.value = path, handle, value
        self.hit = value is not None

    def release(self):
        if self.handle is not None:
            fcntl.flock(self.handle, fcntl.LOCK_UN)
            self.handle.close()
            self.handle = None

    def publish(self, value):
        if self.handle is None:
            raise RuntimeError("Evidence can only be published once by its owner")
        value = {**copy.deepcopy(value), "measurement_id": self.path.stem}
        tmp = self.path.with_suffix("." + uuid4().hex + ".tmp")
        try:
            tmp.write_text(json.dumps(value, allow_nan=False))
            tmp.replace(self.path)
        finally:
            tmp.unlink(missing_ok=True)
        self.value = value
        # Let other candidates use the base as soon as its third run completes.
        self.release()


class SharedTerminalTiming:
    def __init__(self, directory, wait_timeout=7200):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.wait_timeout = wait_timeout
        # A restarted service owns a new exported database snapshot/configuration.
        self.generation = uuid4().hex

    @contextmanager
    def reserve(self, key):
        digest = hashlib.sha256(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()
        path = self.directory / (digest + ".json")
        handle = path.with_suffix(".lock").open("a")
        lease = EvidenceLease(path, handle, None)
        deadline = time.monotonic() + self.wait_timeout
        try:
            while True:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise QueuePending(
                            "shared_timing", "Shared terminal evidence wait exceeded its budget"
                        )
                    time.sleep(0.05)
            if path.exists():
                lease.value = json.loads(path.read_text())
                lease.hit = True
                lease.release()
            yield lease
        finally:
            lease.release()  # Infrastructure failure leaves no cache entry.

    def finish(self, episode, execute):
        group = getattr(episode, "measurement_group_id", None)
        if not group or not episode.finish_requires_database():
            return execute()
        if not isinstance(group, str) or not 1 <= len(group) <= 128:
            raise ValueError("Invalid controller measurement group ID")
        if not (episode.submission or {}).get("submitted"):
            raise ValueError("Shared terminal evaluation requires this episode to submit")
        from .db_backend import sql_identity

        context = dict(
            generation=self.generation,
            group=group,
            policy=SHARED_POLICY,
            timing_refinement=episode.config.get("timing_refinement", False),
            dsn=episode._dsn(),
            snapshot=episode.database.snapshot,
            base=sql_identity(episode.item["base_sql"]),
            timeout=episode.timeout,
            row_limit=episode.row_limit,
        )
        started = time.monotonic()
        with self.reserve([context, "candidate", sql_identity(episode.candidate)]) as candidate:
            if candidate.hit:
                episode.endpoint = copy.deepcopy(candidate.value["endpoint"])
                episode.endpoint.update(
                    terminal_measurement_id=candidate.value["measurement_id"],
                    terminal_measurement_reused=True,
                    original_base_executions=0,
                )
                episode.endpoint["measurement_source_total_seconds"] = episode.endpoint.get("total_seconds")
                episode.endpoint["total_seconds"] = time.monotonic() - started
                episode.endpoint["terminal_queue_seconds"] = episode.endpoint["total_seconds"]
                if episode.endpoint.get("base_measurement_id"):
                    episode.endpoint["base_measurement_reused"] = True
                return episode.endpoint
            with self.reserve([context, "base"]) as baseline:
                old_policy = episode.config.get("timing_policy")
                episode.config["timing_policy"] = SHARED_POLICY
                episode.config["_shared_timing"] = dict(
                    base=baseline.value if baseline and baseline.hit else None,
                    publish_base=baseline.publish if baseline and not baseline.hit else None,
                )
                try:
                    execute()
                finally:
                    episode.config.pop("_shared_timing", None)
                    if old_policy is None:
                        episode.config.pop("timing_policy", None)
                    else:
                        episode.config["timing_policy"] = old_policy
                endpoint = episode.endpoint
                if baseline and baseline.value:
                    endpoint["base_measurement_id"] = baseline.value["measurement_id"]
                if endpoint["status"] == "measured":
                    candidate.publish(dict(endpoint=endpoint))
                    endpoint.update(
                        terminal_measurement_id=candidate.value["measurement_id"],
                        terminal_measurement_reused=False,
                    )
                return endpoint
