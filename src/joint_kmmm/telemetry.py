"""Per-run telemetry. Only this process and explicitly owned workers are sampled."""

from __future__ import annotations

import os
import threading

import psutil


class PeakMemory:
    def __init__(
        self,
        interval: float = 0.02,
        root_pid: int | None = None,
        descendants: bool = False,
    ):
        import math

        if not math.isfinite(interval) or interval <= 0:
            raise ValueError("memory sample interval must be positive")
        self.interval = interval
        self.root_pid = os.getpid() if root_pid is None else root_pid
        self.descendants = descendants
        self.pids = {self.root_pid}
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.peak = 0
        self.samples = 0
        self.errors: set[str] = set()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def add(self, pid: int):
        with self.lock:
            self.pids.add(pid)

    def sample(self):
        with self.lock:
            pids = set(self.pids)
        if self.descendants:
            try:
                pids.update(
                    process.pid
                    for process in psutil.Process(self.root_pid).children(
                        recursive=True
                    )
                )
            except psutil.NoSuchProcess:
                pass
            except psutil.Error as exc:
                self.errors.add(type(exc).__name__)
        total = 0
        for pid in pids:
            try:
                total += psutil.Process(pid).memory_info().rss
            except psutil.NoSuchProcess:
                pass
            except psutil.Error as exc:
                self.errors.add(type(exc).__name__)
        self.peak = max(self.peak, total)
        self.samples += 1

    def _loop(self):
        while not self.stop_event.wait(self.interval):
            self.sample()

    def start(self):
        self.sample()
        self.thread.start()
        return self

    def finish(self):
        self.stop_event.set()
        self.thread.join()
        self.sample()
        return {
            "peak_rss_bytes": self.peak,
            "memory_samples": self.samples,
            "memory_sample_interval_seconds": self.interval,
            "peak_memory_method": "sampled sum of parent and owned-worker RSS; shared pages can be counted twice",
            "memory_sampling_errors": sorted(self.errors),
        }


def valid_resources(schedule, workers, batch_size, window, limit):
    import math

    if schedule not in {"serial", "batch", "async"}:
        raise ValueError("schedule must be serial, batch or async")
    if any(
        not isinstance(value, int) or isinstance(value, bool)
        for value in (workers, batch_size, window)
    ):
        raise ValueError("worker/batch/window counts must be integers")
    if (
        workers < 1
        or batch_size < 1
        or window < 1
        or not math.isfinite(limit)
        or limit < 0
    ):
        raise ValueError(
            "positive worker/batch/window counts and a finite nonnegative limit are required"
        )


def metrics_record(
    stats,
    candidate_count,
    generation_seconds,
    initialization_seconds,
    bound_seconds,
    pruning_seconds,
    maintenance_seconds,
    memory,
    wall,
):
    statuses = stats["statuses"]
    from collections import Counter

    counts = Counter(statuses)
    submitted = sum(counts[key] for key in ("submitted", "completed", "failed"))
    completed, failed = counts["completed"], counts["failed"]
    return {
        "candidate_count": candidate_count,
        "candidate_checked": completed,
        "candidate_pruned": counts["pruned"],
        "candidate_failed": failed,
        "candidate_not_submitted": counts["not_submitted"],
        "candidate_unfinished": counts["submitted"] + counts["not_submitted"],
        "oracle_calls": submitted,
        "oracle_submitted": submitted,
        "oracle_started": len(stats["started"]),
        "oracle_returned": stats["returned"],
        "oracle_completed": completed,
        "oracle_failed": failed,
        "oracle_unfinished": counts["submitted"],
        "oracle_late_results": stats["late_results"],
        "oracle_calls_semantics": "submitted calls; completed means accepted before the computation deadline",
        "candidate_generation_seconds": generation_seconds,
        "initialization_seconds": initialization_seconds,
        "lower_bound_seconds": bound_seconds,
        "pruning_check_seconds": pruning_seconds,
        "envelope_maintenance_seconds": maintenance_seconds,
        "oracle_seconds": stats["oracle_seconds"],
        "oracle_seconds_scope": "sum of returned worker call durations, including failed/late returns; excludes unreturned calls",
        "oracle_wait_seconds": stats["wait_seconds"],
        "pool_startup_seconds": stats["startup_seconds"],
        "pool_shutdown_seconds": stats["shutdown_seconds"],
        "computation_seconds": stats["computation_seconds"],
        "wall_seconds": wall,
        "total_seconds": wall,
        "timing_semantics": "worker times can overlap; phase times are not an additive wall-clock decomposition",
        "worker_pids": stats["worker_pids"],
        "worker_exit_codes": stats["worker_exit_codes"],
        "terminated_owned_worker_pids": stats["terminated_worker_pids"],
        **memory,
    }
