"""Shared candidate scheduler for point and curve tasks.

All bound decisions and incumbent/envelope updates happen in the parent.
Only Process objects created by this invocation may be terminated on timeout.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from queue import Empty

from .model import Instance, pair_to_dict

NATIVE_THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def oracle_payload(instance, alpha, theta, upper_cutoff=None):
    from .oracles import solve_coordination

    begin = time.perf_counter()
    try:
        result = (
            solve_coordination(instance, alpha, theta, upper_cutoff=upper_cutoff)
            if upper_cutoff is not None
            else solve_coordination(instance, alpha, theta)
        )
        return {
            "ok": True,
            "exact_value": None
            if result.exact_value is None
            else str(result.exact_value),
            "value": result.upper_bound,
            "state": pair_to_dict(result.pair),
            "implementation": result.implementation,
            "diagnostics": result.diagnostics,
            "cutoff_pruned": bool(result.diagnostics.get("cutoff_pruned", False)),
            "oracle_seconds": time.perf_counter() - begin,
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": repr(exc),
            "error_type": type(exc).__name__,
            "oracle_seconds": time.perf_counter() - begin,
        }


def _worker_loop(instance_data, tasks, results):
    from fractions import Fraction

    for name in NATIVE_THREAD_VARIABLES:
        os.environ[name] = "1"
    try:
        instance = Instance.from_dict(instance_data)
    except Exception as exc:
        results.put({"event": "fatal", "pid": os.getpid(), "error": repr(exc)})
        return
    while True:
        task = tasks.get()
        if task is None:
            return
        if len(task) == 4:
            index, alpha, theta, cutoff = task
        else:
            index, alpha, theta = task
            cutoff = None
        results.put({"event": "started", "index": index, "pid": os.getpid()})
        payload = (
            oracle_payload(instance, Fraction(alpha), Fraction(theta), cutoff)
            if cutoff is not None
            else oracle_payload(instance, Fraction(alpha), Fraction(theta))
        )
        results.put(
            {"event": "result", "index": index, "pid": os.getpid(), "payload": payload}
        )


class _OwnedPool:
    def __init__(self, instance, workers, memory):
        context = mp.get_context("spawn")
        self.tasks, self.results = context.Queue(), context.Queue()
        self.workers = []
        self.exit_codes = {}
        old = {name: os.environ.get(name) for name in NATIVE_THREAD_VARIABLES}
        try:
            for name in NATIVE_THREAD_VARIABLES:
                os.environ[name] = "1"
            for _ in range(workers):
                process = context.Process(
                    target=_worker_loop,
                    args=(instance.to_dict(), self.tasks, self.results),
                )
                process.start()
                self.workers.append(process)
                memory.add(process.pid)
        except BaseException:
            self.close(force=True)
            raise
        finally:
            for name, value in old.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value

    def submit(self, index, candidate, cutoff=None):
        if cutoff is not None:
            self.tasks.put(
                (index, str(candidate.alpha), str(candidate.theta), float(cutoff))
            )
        else:
            self.tasks.put((index, str(candidate.alpha), str(candidate.theta)))

    def close(self, force=False):
        terminated = []
        if not force:
            for _ in self.workers:
                self.tasks.put(None)
        for process in self.workers:
            if not force:
                process.join(timeout=0.2)
            if process.is_alive():
                # Public handles for workers created above; never kill by name
                # or enumerate unrelated Python/CPLEX processes.
                terminated.append(process.pid)
                process.terminate()
        for process in self.workers:
            process.join(timeout=1)
            if process.is_alive():
                process.kill()
                process.join(timeout=1)
            self.exit_codes[process.pid] = process.exitcode
            process.close()
        self.tasks.cancel_join_thread()
        self.results.cancel_join_thread()
        self.tasks.close()
        self.results.close()
        return terminated


def run_candidates(
    instance,
    candidates,
    *,
    schedule,
    workers,
    batch_size,
    window,
    started,
    deadline,
    prune,
    accept,
    memory,
    cutoff_fn=None,
):
    stats = {
        "statuses": ["not_submitted"] * len(candidates),
        "started": set(),
        "returned": 0,
        "late_results": 0,
        "oracle_seconds": 0.0,
        "wait_seconds": 0.0,
        "startup_seconds": 0.0,
        "shutdown_seconds": 0.0,
        "worker_pids": [],
        "terminated_worker_pids": [],
        "warnings": [],
        "worker_exit_codes": {},
        "reason": "complete",
        "implementation": None,
    }
    pool = None

    def expired():
        return time.perf_counter() >= deadline

    def consume(index, payload):
        stats["returned"] += 1
        stats["oracle_seconds"] += payload.get("oracle_seconds", 0.0)
        if expired():
            stats["late_results"] += 1
            stats["reason"] = "TIME_LIMIT"
            return
        if not payload["ok"]:
            stats["statuses"][index] = "failed"
            stats["warnings"].append(f"candidate {index}: {payload['error']}")
            stats["reason"] = "FAILED"
            return
        try:
            accept(candidates[index], payload)
        except Exception as exc:
            stats["statuses"][index] = "failed"
            stats["warnings"].append(f"candidate {index} result rejected: {exc!r}")
            stats["reason"] = "FAILED"
            return
        stats["statuses"][index] = "completed"
        stats["implementation"] = payload["implementation"]

    try:
        if schedule == "serial":
            for index, candidate in enumerate(candidates):
                if expired():
                    stats["reason"] = "TIME_LIMIT"
                    break
                pruned = prune(candidate)
                if expired():
                    stats["reason"] = "TIME_LIMIT"
                    break
                if pruned:
                    stats["statuses"][index] = "pruned"
                    continue
                if expired():
                    stats["reason"] = "TIME_LIMIT"
                    break
                stats["statuses"][index] = "submitted"
                stats["started"].add(index)
                cutoff = None if cutoff_fn is None else cutoff_fn(candidate)
                payload = (
                    oracle_payload(instance, candidate.alpha, candidate.theta, cutoff)
                    if cutoff is not None
                    else oracle_payload(instance, candidate.alpha, candidate.theta)
                )
                consume(index, payload)
                if stats["reason"] != "complete":
                    break
        else:
            index, pending = 0, set()

            def submit_one(i):
                nonlocal pool
                candidate = candidates[i]
                pruned = prune(candidate)
                if expired():
                    stats["reason"] = "TIME_LIMIT"
                    return
                if pruned:
                    stats["statuses"][i] = "pruned"
                    return
                if expired():
                    stats["reason"] = "TIME_LIMIT"
                    return
                if pool is None:
                    begin = time.perf_counter()
                    pool = _OwnedPool(instance, workers, memory)
                    stats["startup_seconds"] += time.perf_counter() - begin
                    stats["worker_pids"] = [worker.pid for worker in pool.workers]
                if expired():
                    stats["reason"] = "TIME_LIMIT"
                    return
                cutoff = None if cutoff_fn is None else cutoff_fn(candidate)
                pool.submit(i, candidate, cutoff)
                stats["statuses"][i] = "submitted"
                pending.add(i)

            def receive():
                begin = time.perf_counter()
                try:
                    message = pool.results.get(
                        timeout=min(0.05, max(0.001, deadline - begin))
                    )
                except Empty:
                    if any(worker.exitcode is not None for worker in pool.workers):
                        stats["reason"] = "FAILED"
                        stats["warnings"].append(
                            "an owned worker exited before completion"
                        )
                    return
                finally:
                    stats["wait_seconds"] += time.perf_counter() - begin
                if message["event"] == "fatal":
                    stats["reason"] = "FAILED"
                    stats["warnings"].append(message["error"])
                elif message["event"] == "started":
                    stats["started"].add(message["index"])
                else:
                    pending.discard(message["index"])
                    consume(message["index"], message["payload"])

            while index < len(candidates) or pending:
                if expired():
                    stats["reason"] = "TIME_LIMIT"
                    break
                if schedule == "batch":
                    end = min(len(candidates), index + batch_size)
                    while index < end and stats["reason"] == "complete":
                        submit_one(index)
                        index += 1
                    while pending and stats["reason"] == "complete" and not expired():
                        receive()
                else:
                    while (
                        index < len(candidates)
                        and len(pending) < window
                        and not expired()
                    ):
                        submit_one(index)
                        index += 1
                        if stats["reason"] != "complete":
                            break
                    if pending and stats["reason"] == "complete" and not expired():
                        receive()
                if stats["reason"] != "complete":
                    break
            if (
                any(
                    status in {"not_submitted", "submitted"}
                    for status in stats["statuses"]
                )
                and stats["reason"] == "complete"
            ):
                stats["reason"] = "TIME_LIMIT"
    except Exception as exc:
        stats["reason"] = "FAILED"
        stats["warnings"].append(repr(exc))
    finally:
        stats["computation_seconds"] = time.perf_counter() - started
        if pool is not None:
            begin = time.perf_counter()
            stats["terminated_worker_pids"] = pool.close(
                force=stats["reason"] != "complete"
            )
            stats["worker_exit_codes"] = pool.exit_codes
            stats["shutdown_seconds"] += time.perf_counter() - begin
    return stats
