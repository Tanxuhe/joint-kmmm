"""Version-isolated, task-level experiments with append-only attempt history.

Normal TIME_LIMIT records are terminal results. Crashes/interruption require
explicit retry flags. Subprocess cleanup is restricted to the owned task tree.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import sys
import time
import uuid
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import psutil

from .exact_costs import rational
from .model import Instance
from .pruning import pruning_arithmetic
from .telemetry import PeakMemory

ROOT = Path(__file__).resolve().parents[2]
NORMAL_RESULTS = {
    "OPTIMAL_TOL",
    "OPTIMAL_EXACT",
    "TIME_LIMIT",
    "HEURISTIC",
    "ITERATION_LIMIT",
    "RESOURCE_LIMIT",
    "SOLVER_STOPPED",
}
ALGORITHMS = {
    "joint_par",
    "cg21",
    "cg21_screen",
    "do23",
    "hkw_mip",
    "cgkp19_bb",
    "cgkp19_ea",
    "sg22",
}


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def canonical_json(value):
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def digest(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def semantic_model(instance):
    out = {
        "problem_type": instance.problem_type,
        "p": instance.p,
        "c": [str(rational(value)) for value in instance.c],
        "d": list(instance.d),
        "sp_tree": instance.sp_tree,
    }
    if instance.problem_type == "min_knapsack":
        out["weights"] = list(instance.weights or ())
        out["capacity"] = instance.capacity
    return out


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(".w_" + uuid.uuid4().hex[:12] + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def code_fingerprint(root: Path = ROOT):
    files = []
    for folder in ("src", "scripts"):
        for path in sorted((root / folder).rglob("*.py")):
            files.append(
                (
                    path.relative_to(root).as_posix(),
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                )
            )
    for name in ("pyproject.toml",):
        path = root / name
        files.append((name, hashlib.sha256(path.read_bytes()).hexdigest()))
    return digest(files)


def environment_fingerprint():
    versions = {}
    for name in ("numpy", "cplex", "psutil"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    process = psutil.Process()
    return {
        "python": sys.version,
        "executable": sys.executable,
        "packages": versions,
        "platform": platform.platform(),
        "host": platform.node(),
        "cpu_affinity": process.cpu_affinity()
        if hasattr(process, "cpu_affinity")
        else None,
        "priority": int(process.nice()),
    }


def prepare_task(raw, defaults, *, root=ROOT, code=None, environment=None):
    config = {**defaults, **raw}
    supported = {
        "id",
        "label",
        "description",
        "enabled",
        "instance",
        "kind",
        "algorithm",
        "gamma",
        "gamma_min",
        "gamma_max",
        "pruning",
        "schedule",
        "workers",
        "batch_size",
        "async_window",
        "limit_seconds",
        "memory_sample_interval",
        "prune_batch_size",
        "replicate",
        "solver_threads",
        "hard_timeout_grace_seconds",
        "candidate_order",
        "order_seed",
        "theta_cap",
        "sg22_mode",
        "sg22_max_solutions",
        "sg22_pool_size",
        "sg22_max_scenarios",
    }
    if set(config) - supported:
        raise ValueError(
            f"unknown task configuration keys: {sorted(set(config) - supported)}"
        )
    sg22_keys = (
        "sg22_mode",
        "sg22_max_solutions",
        "sg22_pool_size",
        "sg22_max_scenarios",
    )
    if config.get("algorithm") != "sg22" and any(key in raw for key in sg22_keys):
        raise ValueError("sg22_* task parameters are only valid for sg22 tasks")
    path = Path(config["instance"])
    if not path.is_absolute():
        path = root / path
    instance = Instance.load(path)
    kind, algorithm = config.get("kind", "point"), config["algorithm"]
    if kind not in {"point", "curve"} or algorithm not in ALGORITHMS:
        raise ValueError("unsupported task kind/algorithm")
    outer = algorithm in {"joint_par", "cg21", "cg21_screen"}
    if kind == "curve" and not outer:
        raise ValueError("only JOINT/CG21 currently support complete curves")
    default_mode = "float" if algorithm in {"joint_par", "cg21_screen"} else "none"
    mode = config.get("pruning", default_mode)
    arithmetic = "float" if mode == "tier1" else pruning_arithmetic(mode)
    if algorithm not in {"joint_par", "cg21_screen"} and arithmetic != "none":
        raise ValueError("only JOINT/CG21-screen can use JOINT pruning")
    if kind == "curve" and mode == "point":
        raise ValueError("point pruning cannot certify a curve task")
    if kind == "point" and any(name in config for name in ("gamma_min", "gamma_max")):
        raise ValueError("point tasks must specify gamma, not a Gamma interval")
    if kind == "curve" and "gamma" in config:
        raise ValueError("curve tasks specify a Gamma interval, not a point override")
    schedule = config.get("schedule", "serial")
    if schedule not in {"serial", "batch", "async"} or (
        not outer and schedule != "serial"
    ):
        raise ValueError("invalid scheduling choice")

    def count(name, default):
        raw_value = config.get(name, default)
        value = int(raw_value)
        if isinstance(raw_value, bool) or rational(raw_value) != value:
            raise ValueError(f"{name} must be an integer")
        return value

    workers = count("workers", 1)
    if schedule == "serial" and workers != 1:
        raise ValueError("manifest serial tasks must explicitly use workers=1")
    parameters = {
        "schedule": schedule,
        "workers": workers,
        "batch_size": count("batch_size", 32),
        "async_window": count("async_window", max(2 * workers, 32)),
        "limit_seconds": float(config.get("limit_seconds", 30)),
        "memory_sample_interval": float(config.get("memory_sample_interval", 0.02)),
    }
    if (
        workers < 1
        or parameters["batch_size"] < 1
        or parameters["async_window"] < 1
        or not math.isfinite(parameters["limit_seconds"])
        or parameters["limit_seconds"] < 0
        or not math.isfinite(parameters["memory_sample_interval"])
        or parameters["memory_sample_interval"] <= 0
    ):
        raise ValueError("invalid task resource limits")
    if kind == "point":
        gamma = float(rational(config.get("gamma", instance.gamma)))
        instance = replace(instance, gamma=gamma)
        if not math.isfinite(gamma) or gamma < 0:
            raise ValueError("invalid Gamma")
        domain = {"gamma": str(rational(gamma))}
    else:
        lo = rational(config.get("gamma_min", 0))
        hi = rational(
            instance.r if config.get("gamma_max") is None else config["gamma_max"]
        )
        if not 0 <= lo <= hi:
            raise ValueError("invalid Gamma interval")
        domain = {"gamma_min": str(lo), "gamma_max": str(hi)}
        parameters["prune_batch_size"] = count("prune_batch_size", 32)
        if parameters["prune_batch_size"] < 1:
            raise ValueError("invalid prune_batch_size")
        instance = replace(
            instance, gamma=0.0
        )  # point Gamma has no role in a full curve.
    if not outer:
        parameters["solver_threads"] = count("solver_threads", 1)
        if parameters["solver_threads"] < 1:
            raise ValueError("invalid solver threads")
    if algorithm == "sg22":
        sg22_mode = config.get("sg22_mode", "auto")
        if sg22_mode not in {"auto", "exact", "heuristic"}:
            raise ValueError(f"invalid sg22_mode {sg22_mode!r}")
        sg22_max_solutions = count("sg22_max_solutions", 10_000)
        sg22_pool_size = count("sg22_pool_size", 128)
        sg22_max_scenarios = count("sg22_max_scenarios", 256)
        if sg22_max_solutions < 1 or sg22_pool_size < 2 or sg22_max_scenarios < 1:
            raise ValueError("invalid sg22 resource caps")
        parameters["sg22_mode"] = sg22_mode
        parameters["sg22_max_solutions"] = sg22_max_solutions
        parameters["sg22_pool_size"] = sg22_pool_size
        parameters["sg22_max_scenarios"] = sg22_max_scenarios
    if "candidate_order" in config:
        parameters["candidate_order"] = str(config["candidate_order"])
    if "order_seed" in config:
        parameters["order_seed"] = count("order_seed", 0)
    if "theta_cap" in config:
        parameters["theta_cap"] = bool(config["theta_cap"])
    grace = float(config.get("hard_timeout_grace_seconds", 10))
    if not math.isfinite(grace) or grace < 0:
        raise ValueError("invalid watchdog grace")
    parameters["hard_timeout_grace_seconds"] = grace
    model = semantic_model(instance)
    identity = {
        "fingerprint_schema": 3,
        "code": code or code_fingerprint(root),
        "environment": environment or environment_fingerprint(),
        "model": model,
        "kind": kind,
        "algorithm": algorithm,
        "domain": domain,
        "pruning": mode,
        "pruning_arithmetic": arithmetic,
        "resources": parameters,
        "replicate": config.get("replicate", 0),
    }
    return {
        "task_id": digest(identity),
        "identity": identity,
        "instance": instance.to_dict(),
        "label": config.get("label", config.get("id", instance.id)),
        "instance_file": str(path.resolve()),
        "input_file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def execute_prepared(task):
    identity = task["identity"]
    instance = Instance.from_dict(task["instance"])
    if semantic_model(instance) != identity["model"]:
        raise ValueError("instance snapshot does not match its semantic fingerprint")
    if (
        identity["kind"] == "point"
        and str(rational(instance.gamma)) != identity["domain"]["gamma"]
    ):
        raise ValueError("instance Gamma does not match the task domain")
    params = dict(identity["resources"])
    params.pop("hard_timeout_grace_seconds")
    if identity["kind"] == "curve":
        from .curve import solve_curve

        curve_params = {
            k: v
            for k, v in params.items()
            if k not in {"candidate_order", "order_seed", "theta_cap"}
        }
        result = solve_curve(
            instance,
            identity["algorithm"],
            pruning=identity["pruning"],
            **identity["domain"],
            **curve_params,
        )
    elif identity["algorithm"] in {"joint_par", "cg21", "cg21_screen"}:
        from .solve import solve

        result = solve(
            instance, identity["algorithm"], pruning=identity["pruning"], **params
        )
    elif identity["algorithm"] == "sg22":
        from .baselines import solve_baseline

        result = solve_baseline(
            instance,
            "sg22",
            params["limit_seconds"],
            solver_threads=params["solver_threads"],
            sg22_mode=params.get("sg22_mode", "auto"),
            sg22_max_solutions=params.get("sg22_max_solutions", 10_000),
            sg22_pool_size=params.get("sg22_pool_size", 128),
            sg22_max_scenarios=params.get("sg22_max_scenarios", 256),
        )
    else:
        from .baselines import solve_baseline

        result = solve_baseline(
            instance,
            identity["algorithm"],
            params["limit_seconds"],
            solver_threads=params["solver_threads"],
        )
    result["task_id"] = task["task_id"]
    result["task_identity"] = identity
    return result


def _worker(specification: Path, result_path: Path):
    specification_data = load_json(specification)
    task = specification_data["task"]
    nonce = specification_data["attempt_nonce"]
    try:
        if digest(task["identity"]) != task["task_id"]:
            raise ValueError("task specification fingerprint mismatch")
        if code_fingerprint() != task["identity"]["code"]:
            raise RuntimeError("code changed before task start")
        if environment_fingerprint() != task["identity"]["environment"]:
            raise RuntimeError(
                "execution environment/resource affinity changed before task start"
            )
        result = execute_prepared(task)
        if code_fingerprint() != task["identity"]["code"]:
            raise RuntimeError("code changed during task execution")
    except KeyboardInterrupt:
        result = {"status": "INTERRUPTED", "task_id": task["task_id"]}
    except Exception as exc:
        result = {"status": "FAILED", "task_id": task["task_id"], "error": repr(exc)}
    atomic_json(
        result_path,
        {"attempt_nonce": nonce, "task_id": task["task_id"], "result": result},
    )


def _alive(pid, created):
    if pid is None or created is None:
        return False
    try:
        process = psutil.Process(pid)
        if not process.is_running() or abs(process.create_time() - created) >= 0.001:
            return False
        # On Windows a terminated process object can remain queryable while
        # another handle exists. A native wait distinguishes it from a live job.
        try:
            process.wait(timeout=0)
            return False
        except psutil.TimeoutExpired:
            return True
    except psutil.Error:
        return False


def _stop_owned_tree(process, created):
    """Only the Popen child and its verified descendants, never other jobs."""
    if process.poll() is not None:
        return []
    if not _alive(process.pid, created):
        process.wait(timeout=1)
        return []
    try:
        root = psutil.Process(process.pid)
        children = root.children(recursive=True)
    except psutil.NoSuchProcess:
        process.wait(timeout=1)
        return []
    owned = [*reversed(children), root]
    stopped = []
    for item in owned:
        try:
            item.terminate()
            stopped.append(item.pid)
        except psutil.NoSuchProcess:
            pass
        except psutil.AccessDenied:
            if item.pid != process.pid or process.poll() is None:
                raise
    _, remaining = psutil.wait_procs(owned, timeout=1)
    for item in remaining:
        try:
            item.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(remaining, timeout=1)
    process.wait(timeout=3)
    return stopped


class _TaskLock:
    """OS lock; automatically released on controller death, without stale-file races."""

    def __init__(self, path):
        self.path, self.stream = path, None

    def acquire(self):
        self.stream = self.path.open("a+b")
        if self.path.stat().st_size == 0:
            self.stream.write(b"0")
            self.stream.flush()
        self.stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.stream.close()
            self.stream = None
            return False
        return True

    def release(self):
        if self.stream is None:
            return
        self.stream.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
        self.stream.close()
        self.stream = None


def run_task(task, output_dir: Path, *, retry_failed=False, retry_interrupted=False):
    if len(task["task_id"]) != 64 or digest(task["identity"]) != task["task_id"]:
        raise ValueError("invalid prepared task fingerprint")
    directory = output_dir / "tasks" / task["task_id"]
    directory.mkdir(parents=True, exist_ok=True)
    lock = _TaskLock(directory / "task.lock")
    if not lock.acquire():
        return {
            "task_id": task["task_id"],
            "action": "SKIP_ACTIVE",
            "status": "RUNNING",
        }
    try:
        attempts = sorted(directory.glob("attempt_*.meta.json"))
        if attempts:
            meta_path = attempts[-1]
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                meta.get("task_id") != task["task_id"]
                or meta.get("identity") != task["identity"]
            ):
                raise ValueError(
                    "attempt metadata identity mismatch; existing evidence was not reused"
                )
            if Path(meta["result_file"]).name != meta["result_file"]:
                raise ValueError("attempt result must remain inside its task directory")
            result_path = directory / meta["result_file"]
            prior_status = meta.get("status", "INTERRUPTED")
            if result_path.exists():
                try:
                    wrapper = json.loads(result_path.read_text(encoding="utf-8"))
                    if (
                        wrapper["task_id"] != task["task_id"]
                        or wrapper["attempt_nonce"] != meta["attempt_nonce"]
                    ):
                        raise ValueError("result identity mismatch")
                    if wrapper["result"].get("task_id") != task["task_id"]:
                        raise ValueError("inner result task identity mismatch")
                    if (
                        "task_identity" in wrapper["result"]
                        and wrapper["result"]["task_identity"] != task["identity"]
                    ):
                        raise ValueError(
                            "inner result execution configuration mismatch"
                        )
                    if (
                        meta.get("result_sha256")
                        and meta["result_sha256"]
                        != hashlib.sha256(result_path.read_bytes()).hexdigest()
                    ):
                        raise ValueError("result content changed")
                    prior_status = wrapper["result"]["status"]
                    if prior_status in NORMAL_RESULTS:
                        if meta.get("status") != prior_status:
                            meta.setdefault("history", []).append(
                                {
                                    "time": timestamp(),
                                    "from": meta.get("status"),
                                    "to": prior_status,
                                    "reason": "valid result recovered on resume",
                                }
                            )
                        meta.update(
                            {
                                "status": prior_status,
                                "reconciled_at": timestamp(),
                                "result_sha256": hashlib.sha256(
                                    result_path.read_bytes()
                                ).hexdigest(),
                            }
                        )
                        atomic_json(meta_path, meta)
                        return {
                            **_summary_metrics(wrapper["result"], meta, task),
                            "task_id": task["task_id"],
                            "label": task["label"],
                            "action": "REUSED",
                            "status": prior_status,
                            "attempt": meta["attempt"],
                            "result_file": str(result_path),
                        }
                except (ValueError, KeyError, OSError):
                    prior_status = "FAILED"
            elif _alive(meta.get("worker_pid"), meta.get("worker_created")):
                return {
                    "task_id": task["task_id"],
                    "action": "SKIP_ACTIVE",
                    "status": "RUNNING",
                }
            elif prior_status == "RUNNING":
                prior_status = "INTERRUPTED"
            if meta.get("status") != prior_status:
                meta.setdefault("history", []).append(
                    {
                        "time": timestamp(),
                        "from": meta.get("status"),
                        "to": prior_status,
                        "reason": "resume reconciliation",
                    }
                )
            meta.update({"status": prior_status, "reconciled_at": timestamp()})
            atomic_json(meta_path, meta)
            allowed = (
                retry_interrupted if prior_status == "INTERRUPTED" else retry_failed
            )
            if not allowed:
                return {
                    "task_id": task["task_id"],
                    "action": "NEEDS_EXPLICIT_RETRY",
                    "status": prior_status,
                }
        existing_numbers = [
            int(path.name.split("_")[1].split(".")[0])
            for path in directory.glob("attempt_*.*")
            if path.name.split("_")[1].split(".")[0].isdigit()
        ]
        number = max(existing_numbers, default=0) + 1
        stem = f"attempt_{number:04d}"
        result_path = directory / f"{stem}.result.json"
        spec_path = directory / f"{stem}.spec.json"
        meta_path = directory / f"{stem}.meta.json"
        nonce = uuid.uuid4().hex
        atomic_json(spec_path, {"task": task, "attempt_nonce": nonce})
        meta = {
            "task_id": task["task_id"],
            "attempt": number,
            "attempt_nonce": nonce,
            "status": "RUNNING",
            "started_at": timestamp(),
            "result_file": result_path.name,
            "identity": task["identity"],
            "history": [
                {
                    "time": timestamp(),
                    "from": None,
                    "to": "RUNNING",
                    "reason": "new attempt",
                }
            ],
            "retry_of": None
            if not attempts
            else json.loads(attempts[-1].read_text(encoding="utf-8"))["attempt"],
        }
        atomic_json(meta_path, meta)
        environment = dict(os.environ)
        environment["PYTHONPATH"] = (
            str(ROOT / "src") + os.pathsep + environment.get("PYTHONPATH", "")
        )
        command = [
            sys.executable,
            "-m",
            "joint_kmmm.experiment",
            "--worker",
            str(spec_path),
            "--result",
            str(result_path),
        ]
        begin = time.perf_counter()
        with (
            (directory / f"{stem}.stdout.log").open("wb") as stdout,
            (directory / f"{stem}.stderr.log").open("wb") as stderr,
        ):
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                env=environment,
                stdout=stdout,
                stderr=stderr,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            try:
                created = psutil.Process(process.pid).create_time()
            except psutil.NoSuchProcess:
                created = None
            meta.update({"worker_pid": process.pid, "worker_created": created})
            atomic_json(meta_path, meta)
            memory = PeakMemory(root_pid=process.pid, descendants=True).start()
            interrupted = False
            stopped = []
            watchdog = False
            hard_limit = (
                task["identity"]["resources"]["limit_seconds"]
                + task["identity"]["resources"]["hard_timeout_grace_seconds"]
            )
            try:
                while process.poll() is None:
                    if time.perf_counter() - begin >= hard_limit:
                        watchdog = True
                        stopped = _stop_owned_tree(process, created)
                        break
                    time.sleep(0.02)
            except KeyboardInterrupt:
                interrupted = True
                stopped = _stop_owned_tree(process, created)
            finally:
                peak = memory.finish()
        if watchdog and result_path.exists():
            atomic_json(
                directory / f"{stem}.late_result.json",
                json.loads(result_path.read_text(encoding="utf-8")),
            )
        if watchdog or not result_path.exists():
            wrapper = {
                "task_id": task["task_id"],
                "attempt_nonce": nonce,
                "result": _fallback_result(
                    task,
                    "INTERRUPTED"
                    if interrupted
                    else "TIME_LIMIT"
                    if watchdog
                    else "FAILED",
                    "runner watchdog" if watchdog else "process exited without result",
                ),
            }
            atomic_json(result_path, wrapper)
        wrapper = json.loads(result_path.read_text(encoding="utf-8"))
        result = wrapper["result"]
        meta["history"].append(
            {
                "time": timestamp(),
                "from": "RUNNING",
                "to": result["status"],
                "reason": "controller interrupted"
                if interrupted
                else "task process finished",
            }
        )
        meta.update(
            {
                "status": result["status"],
                "finished_at": timestamp(),
                "exit_code": process.returncode,
                "runner_wall_seconds": time.perf_counter() - begin,
                "runner_memory": peak,
                "stopped_owned_pids": stopped,
                "controller_interrupted": interrupted,
                "result_sha256": hashlib.sha256(result_path.read_bytes()).hexdigest(),
            }
        )
        atomic_json(meta_path, meta)
        return {
            **_summary_metrics(result, meta, task),
            "task_id": task["task_id"],
            "label": task["label"],
            "action": "EXECUTED",
            "status": result["status"],
            "attempt": number,
            "result_file": str(result_path),
        }
    finally:
        lock.release()


def _fallback_result(task, status: str, reason: str) -> dict:
    identity = task["identity"]
    resources = identity["resources"]
    domain = identity["domain"]
    instance = task["instance"]
    fallback = {
        "task_id": task["task_id"],
        "task_identity": identity,
        "instance_id": instance.get("id"),
        "problem_type": instance.get("problem_type"),
        "method": identity["algorithm"],
        "task_kind": identity["kind"],
        "schedule": resources.get("schedule"),
        "workers": resources.get("workers"),
        "solver_threads": resources.get("solver_threads"),
        "requested_mode": resources.get("sg22_mode"),
        "pruning": identity["pruning"],
        "pruning_arithmetic": identity["pruning_arithmetic"],
        "limit_seconds": resources.get("limit_seconds"),
        "gamma": float(rational(domain["gamma"])) if "gamma" in domain else None,
        "gamma_min": domain.get("gamma_min"),
        "gamma_max": domain.get("gamma_max"),
        "upper_bound": None,
        "lower_bound": None,
        "status": status,
        "exact_certificate": False,
        "symbolic_certificate": False,
        "telemetry_complete": False,
        "termination_reason": reason,
    }
    return fallback


def _summary_metrics(result, meta, task=None):
    names = (
        "instance_id",
        "problem_type",
        "method",
        "task_kind",
        "schedule",
        "workers",
        "solver_threads",
        "requested_mode",
        "execution_mode",
        "pruning",
        "pruning_arithmetic",
        "pruning_margin",
        "curve_accuracy",
        "exact_certificate",
        "symbolic_certificate",
        "limit_seconds",
        "gamma",
        "gamma_min",
        "gamma_max",
        "candidate_count",
        "candidate_pruned",
        "candidate_not_submitted",
        "oracle_calls",
        "oracle_submitted",
        "oracle_started",
        "oracle_returned",
        "oracle_completed",
        "oracle_failed",
        "oracle_unfinished",
        "wall_seconds",
        "candidate_generation_seconds",
        "lower_bound_seconds",
        "pruning_check_seconds",
        "pruning_serialization_seconds",
        "oracle_seconds",
        "oracle_wait_seconds",
        "envelope_maintenance_seconds",
        "screening_strategy",
        "screening_candidates",
        "screening_no_witness",
        "screening_cheap_calls",
        "screening_cheap_pruned_attempts",
        "screening_structural_calls",
        "screening_structural_pruned_attempts",
        "screening_numeric_kept",
        "screening_setup_seconds",
        "screening_cheap_seconds",
        "screening_structural_seconds",
        "peak_rss_bytes",
        "upper_bound",
        "lower_bound",
        "curve_complete",
        "segment_count",
        "policy_switches",
        "solver_calls",
        "policy_count",
        "scenario_count",
        "iterations",
        "mip_node_count",
        "native_mip_gap",
    )
    out = {
        **{name: result.get(name) for name in names},
        "runner_wall_seconds": meta.get("runner_wall_seconds"),
        "controller_interrupted": meta.get("controller_interrupted", False),
        "runner_peak_rss_bytes": meta.get("runner_memory", {}).get("peak_rss_bytes"),
    }
    if task is not None:
        out["input_file_sha256"] = task.get("input_file_sha256")
        out["instance_file"] = task.get("instance_file")
    return out


def _write_summary_csv(path, rows):
    temporary = path.with_name(".w_" + uuid.uuid4().hex[:12] + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=sorted({key for row in rows for key in row})
        )
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def run_manifest(
    path: Path,
    output_dir: Path,
    *,
    retry_failed=False,
    retry_interrupted=False,
    max_new_tasks: int | None = None,
    dry_run=False,
):
    manifest = load_json(path)
    if manifest.get("schema_version") != "experiment-plan-2":
        raise ValueError("an explicit experiment-plan-2 manifest is required")
    output_dir.mkdir(parents=True, exist_ok=True)
    code, environment = code_fingerprint(), environment_fingerprint()
    context = {"manifest": manifest, "code": code, "environment": environment}
    allowed = set(manifest.get("enabled_algorithms", ["joint_par", "cg21"]))
    if max_new_tasks is not None and max_new_tasks < 0:
        raise ValueError("max_new_tasks must be nonnegative")
    prepared = []
    for raw in manifest["tasks"]:
        if not raw.get("enabled", True):
            continue
        if raw["algorithm"] not in allowed:
            raise ValueError("enabled task violates enabled_algorithms policy")
        prepared.append(
            prepare_task(
                raw, manifest.get("defaults", {}), code=code, environment=environment
            )
        )
    session = output_dir / "sessions" / ("session_" + uuid.uuid4().hex[:12] + ".json")
    atomic_json(
        session,
        {
            **context,
            "loaded_at": timestamp(),
            "prepared_task_ids": [task["task_id"] for task in prepared],
        },
    )
    rows, executed = [], 0
    for task in prepared:
        if code_fingerprint() != code:
            raise RuntimeError("code changed while running this manifest")
        if max_new_tasks is not None and executed >= max_new_tasks:
            break
        row = (
            {
                "task_id": task["task_id"],
                "label": task["label"],
                "action": "PLANNED",
                "status": "NOT_RUN",
            }
            if dry_run
            else run_task(
                task,
                output_dir,
                retry_failed=retry_failed,
                retry_interrupted=retry_interrupted,
            )
        )
        rows.append(row)
        executed += row["action"] == "EXECUTED"
        with (output_dir / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(canonical_json({"time": timestamp(), **row}) + "\n")
        atomic_json(output_dir / "latest_summary.json", rows)
        _write_summary_csv(output_dir / "latest_summary.csv", rows)
        print(canonical_json(row), flush=True)
        if row["status"] == "INTERRUPTED" or row.get("controller_interrupted"):
            break
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--retry-interrupted", action="store_true")
    parser.add_argument("--max-new-tasks", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--result", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        _worker(args.worker, args.result)
    else:
        if args.manifest is None or args.output_dir is None:
            parser.error("--manifest and --output-dir required")
        run_manifest(
            args.manifest.resolve(),
            args.output_dir.resolve(),
            retry_failed=args.retry_failed,
            retry_interrupted=args.retry_interrupted,
            max_new_tasks=args.max_new_tasks,
            dry_run=args.dry_run,
        )


if __name__ == "__main__":
    main()
