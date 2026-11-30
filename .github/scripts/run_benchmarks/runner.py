"""Benchmark orchestrator: single-task execution and multi-worker dispatch."""

import csv
import os
import queue
import re
import shlex
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from contextlib import suppress
from pathlib import Path

from . import config
from .config import IS_WINDOWS, TestTask
from .log import fmt_duration, log
from .suites import get_suite
from .monitor import (
    get_gpu_memory_utilization,
    get_host_memory_utilization,
    parse_memory_threshold,
)


def _terminate_process_tree(proc: subprocess.Popen, grace_seconds: float = 2.0) -> None:
    """Terminate *proc* and its entire process group cleanly (SIGTERM then SIGKILL).

    Benchmark tasks run through ``numactl ... python`` and spawn Triton/Inductor/DataLoader
    child processes that inherit ``/dev/dri/renderD*`` FDs. Killing only ``proc.pid`` leaves
    children holding GPU contexts open while SIGKILL without SIGTERM forces abrupt kernel
    BCS page-table teardown.
    """
    if proc.poll() is not None:
        return
    if IS_WINDOWS:
        with suppress(OSError):
            proc.terminate()
        try:
            proc.wait(timeout=grace_seconds)
            return
        except subprocess.TimeoutExpired:
            with suppress(OSError):
                proc.kill()
            return

    pgid = None
    with suppress(ProcessLookupError, PermissionError, OSError):
        pgid = os.getpgid(proc.pid)

    if pgid is not None and pgid > 1:
        with suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(pgid, signal.SIGTERM)
    else:
        with suppress(OSError):
            proc.terminate()

    deadline = time.monotonic() + max(0.0, grace_seconds)
    while proc.poll() is None and time.monotonic() < deadline:
        time.sleep(0.1)

    if proc.poll() is None:
        if pgid is not None and pgid > 1:
            with suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(pgid, signal.SIGKILL)
        with suppress(OSError):
            proc.kill()


def _is_gpu_card_healthy(card: int, device: str) -> bool:
    """Verify *card* is still enumerated by OpenCL/Level Zero after a fatal task kill."""
    if IS_WINDOWS or device == "cpu" or shutil.which("clinfo") is None:
        return True
    env = {**os.environ, "ZE_AFFINITY_MASK": str(card)}
    try:
        res = subprocess.run(
            ["clinfo", "--list"],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    if res.returncode != 0:
        return False
    return any("Graphics" in line and " UHD " not in line for line in res.stdout.splitlines())


def _build_cmd_list(cmd: str, cmd_prefix: str) -> tuple[list[str], str]:
    """Split command (with optional prefix) into an argv list and display string."""
    posix = not IS_WINDOWS
    if cmd_prefix:
        cmd_list = shlex.split(cmd_prefix, posix=posix) + shlex.split(cmd, posix=posix)
        cmd_str = f"{cmd_prefix} {cmd}"
    else:
        cmd_list = shlex.split(cmd, posix=posix)
        cmd_str = cmd
    return cmd_list, cmd_str


SUMMARY_FILES = {
    "accuracy": "summary_accuracy.csv",
    "performance": "summary_performance.csv",
}


def _write_scenario_summaries(base_log_dir: Path) -> None:
    """Aggregate all per-task result CSVs into one summary per scenario.

    Rows are grouped by their ``scenario`` column into ``summary_accuracy.csv``
    and ``summary_performance.csv`` under *base_log_dir*; each summary's header is
    the union of columns seen across the suites contributing to that scenario.
    """
    summary_paths = {sc: base_log_dir / name for sc, name in SUMMARY_FILES.items()}
    summary_names = {p.name for p in summary_paths.values()}
    grouped: dict[str, list[dict]] = {sc: [] for sc in SUMMARY_FILES}
    fieldnames: dict[str, list[str]] = {sc: [] for sc in SUMMARY_FILES}

    for csv_file in sorted(base_log_dir.rglob("*.csv")):
        if csv_file.name in summary_names:
            continue
        try:
            with open(csv_file, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    row.pop(None, None)  # cells beyond the header from malformed lines
                    row = {k: (v if v not in (None, "") else "0") for k, v in row.items()}
                    scenario = row.get("scenario", "")
                    if scenario not in grouped:
                        continue
                    for col in reader.fieldnames or []:
                        if col not in fieldnames[scenario]:
                            fieldnames[scenario].append(col)
                    grouped[scenario].append(row)
        except Exception as e:
            log(f"Error reading {csv_file} for summary: {e}", level="WARN")

    for scenario, rows in grouped.items():
        if not rows:
            continue
        out_path = summary_paths[scenario]
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames[scenario], restval="0", extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        log(f"Wrote {scenario} summary: {out_path} ({len(rows)} rows)")


def run_single(
    task: TestTask,
    card: int,
    cmd_prefix: str,
    env_vars: dict,
    log_dir: Path,
    worker_id: int,
    device: str,
    backend: str,
    dataset_dir: str = "",
) -> tuple[int, bool, str, str | None]:
    """Run a single benchmark and return (exit_code, success, test_result, kill_reason)."""
    task.backend = backend
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"logs-{task.model.replace('/', '_')}-worker{worker_id}-card{card}.log"
    log_csv = log_dir / f"inductor-{task.suite}-{task.dt}-{task.mode}-{device}-{task.scenario}.csv"

    suite = get_suite(task)
    tmp_log_csv = None
    if suite.uses_temp_csv:
        tmp_fd, tmp_log_csv = tempfile.mkstemp(prefix='tmp_', suffix='.csv')
        os.close(tmp_fd)

    suite.prepare(task)
    cmd = suite.build_command(task, device, backend, dataset_dir, tmp_log_csv)
    full_cmd_list, full_cmd_str = _build_cmd_list(cmd, cmd_prefix)
    log(f"Running: {full_cmd_str[:200]}...", worker=worker_id)

    env = {**os.environ, **env_vars}
    if device != "cpu":
        env["ZE_AFFINITY_MASK"] = str(card)
    env.update(config.BACKEND_ENV.get(backend, {}))
    env.update(suite.env_overrides(task))

    # Shared state for threads
    log_buffer: list[str] = []
    log_buffer_lock = threading.Lock()
    kill_reason: list[str | None] = [None]
    kill_reason_lock = threading.Lock()

    popen_kwargs = {
        "shell": False, "stdout": subprocess.PIPE, "stderr": subprocess.STDOUT,
        "text": True, "env": env, "bufsize": 1,
    }
    if IS_WINDOWS:
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        popen_kwargs["start_new_session"] = True

    log_f = None
    try:
        log_f = open(log_file, "w")
        run_start = time.monotonic()
        proc = subprocess.Popen(full_cmd_list, **popen_kwargs)
    except Exception as e:
        if log_f is not None and not log_f.closed:
            log_f.close()
        raise RuntimeError(f"Failed to start benchmark for {task.model}: {e}") from e

    def _output_reader():
        if proc.stdout is None:
            return
        try:
            for line in iter(proc.stdout.readline, ""):
                formatted = f"{time.strftime('[%Y-%m-%d %H:%M:%S]')} {line.rstrip()}"
                print(formatted, flush=True)
                with log_buffer_lock:
                    log_buffer.append(formatted)
                try:
                    log_f.write(formatted + "\n")
                    log_f.flush()
                except (ValueError, OSError):
                    pass
        except (ValueError, OSError):
            pass

    def _error_monitor():
        scan_pos = 0
        in_fp64_fallback = False
        memory_threshold = parse_memory_threshold()
        deadline = time.time() + config.task_timeout_seconds

        while proc.poll() is None and time.time() < deadline:
            with log_buffer_lock:
                new_lines = log_buffer[scan_pos:]
                scan_pos = len(log_buffer)
            for raw_line in new_lines:
                line = re.sub(r"^\[[^\]]+\]\s?", "", raw_line)
                low = line.lower()
                # benchmarks/dynamo/common.py catches cast_to_fp64 OOMs, logs a
                # warning with exc_info=True, and falls back to cosine check.
                if "fp64 golden ref were not generated" in low:
                    in_fp64_fallback = True
                    continue
                if in_fp64_fallback:
                    if line.startswith(("Traceback ", " ", "\t")):
                        continue
                    in_fp64_fallback = False
                    if "out of memory" in low or "outofmemory" in low:
                        continue
                for pattern in config.error_patterns:
                    if pattern.startswith("Memory>"):
                        continue
                    if pattern.lower() in low:
                        log(f"Detected '{pattern}' — terminating process tree", level="WARN", worker=worker_id)
                        with kill_reason_lock:
                            kill_reason[0] = pattern
                        _terminate_process_tree(proc)
                        return

            if memory_threshold is not None:
                try:
                    if device == "cpu":
                        mem_util = get_host_memory_utilization(memory_threshold, task)
                    else:
                        mem_util = get_gpu_memory_utilization(card, memory_threshold, task)
                except Exception as e:
                    log(f"Memory poll error: {e}", level="WARN", worker=worker_id)
                    mem_util = None
                if mem_util is not None and mem_util >= memory_threshold:
                    mem_kind = "Host" if device == "cpu" else "GPU"
                    log(
                        f"{mem_kind} memory {mem_util:.2%} >= threshold {memory_threshold:.0%} — terminating process tree",
                        level="WARN", worker=worker_id,
                    )
                    with kill_reason_lock:
                        kill_reason[0] = f"Memory>{memory_threshold}"
                    _terminate_process_tree(proc)
                    return

            time.sleep(3)

        if proc.poll() is None:
            log("Monitor deadline reached — terminating process tree", level="WARN", worker=worker_id)
            with kill_reason_lock:
                kill_reason[0] = "timeout"
            _terminate_process_tree(proc)

    reader_thread = threading.Thread(target=_output_reader, daemon=True)
    monitor_thread = threading.Thread(target=_error_monitor, daemon=True)
    reader_thread.start()
    monitor_thread.start()

    try:
        exit_code = proc.wait()
    except Exception:
        exit_code = -1
    elapsed = time.monotonic() - run_start
    reader_thread.join(timeout=10)
    if reader_thread.is_alive():
        log("Output reader thread still running after join; some log lines may be lost",
            level="WARN", worker=worker_id)
    if log_f is not None and not log_f.closed:
        log_f.close()
    monitor_thread.join(timeout=1)

    with kill_reason_lock:
        matched_pattern = kill_reason[0]
    test_result, success = "exception", False
    try:
        test_result, success = suite.collect_results(
            log_csv, log_file, tmp_log_csv, device, task, matched_pattern, elapsed)
    except Exception as e:
        log(f"CSV collection error for {task.model}: {e}", level="ERROR", worker=worker_id)
    finally:
        if tmp_log_csv is not None:
            with suppress(OSError):
                os.unlink(tmp_log_csv)

    return exit_code, success, test_result, matched_pattern


def run_all(
    tasks: list[TestTask],
    workers: list[tuple[int, str, dict]],
    device: str,
    dataset_dir: str = "",
    base_log_dir: Path | None = None,
) -> int:
    """Dispatch tasks across workers, print a summary, and return the failed task count."""
    total = len(tasks)
    task_queue: queue.Queue[TestTask] = queue.Queue()
    for t in tasks:
        task_queue.put(t)

    results: queue.Queue[tuple[TestTask, bool, str, str | None]] = queue.Queue()
    completed = 0
    completed_lock = threading.Lock()
    base_log_dir = base_log_dir or Path.cwd().resolve() / "inductor_log"
    wall_start = time.monotonic()

    all_threads: list[threading.Thread] = []
    threads_lock = threading.Lock()

    def _spawn_worker(worker_id: int, card: int, cmd_prefix: str, env_vars: dict) -> None:
        t = threading.Thread(
            target=_worker, args=(worker_id, card, cmd_prefix, env_vars), daemon=True,
        )
        with threads_lock:
            all_threads.append(t)
        t.start()

    def _worker(worker_id: int, card: int, cmd_prefix: str, env_vars: dict) -> None:
        nonlocal completed
        while True:
            try:
                task = task_queue.get_nowait()
            except queue.Empty:
                return

            task_start = time.monotonic()
            log_dir = base_log_dir / task.suite / task.dt / task.mode / task.scenario
            if task.backend != "default":
                log_dir = log_dir / task.backend
            if task.quant:
                log_dir = log_dir / task.quant
            try:
                exit_code, success, test_result, kill_reason = run_single(
                    task=task, card=card, cmd_prefix=cmd_prefix, env_vars=env_vars,
                    log_dir=log_dir, worker_id=worker_id, device=device,
                    backend=task.backend, dataset_dir=dataset_dir,
                )
            except Exception as e:
                log(f"Exception running {task.model}: {e}", level="ERROR", worker=worker_id)
                exit_code, success, test_result, kill_reason = -1, False, "exception", None

            elapsed = fmt_duration(time.monotonic() - task_start)
            with completed_lock:
                completed += 1
                n = completed

            pct = n * 100 // total
            progress = f"[{n}/{total} {pct}%]"
            model_info = f"{task.suite}/{task.model} ({task.dt}, {task.mode}, {task.scenario})"
            if success:
                log(f"{progress} PASS  {model_info} ({elapsed}) → {test_result}", worker=worker_id)
            elif kill_reason:
                log(f"{progress} KILL  {model_info} ({elapsed}) → {kill_reason}", level="WARN", worker=worker_id)
            elif exit_code == 0:
                log(f"{progress} FAIL  {model_info} ({elapsed}) → {test_result}", level="WARN", worker=worker_id)
            else:
                log(
                    f"{progress} FAIL  {model_info} ({elapsed}) → exit code {exit_code}",
                    level="ERROR",
                    worker=worker_id,
                )

            results.put((task, success, test_result, kill_reason))

            # A kill (error pattern / OOM / timeout) may leave this worker's
            # device or process state dirty. Give the kernel driver time to
            # complete async BCS VRAM page-table cleanup, verify the GPU did not
            # wedge, and only respawn on this card if it is still responsive
            # (unless this is the last surviving worker).
            if kill_reason:
                cooldown = getattr(config, "worker_restart_cooldown_seconds", 2.0)
                if cooldown > 0:
                    time.sleep(cooldown)
                if not _is_gpu_card_healthy(card, device):
                    with threads_lock:
                        other_alive = sum(
                            1 for t in all_threads if t is not threading.current_thread() and t.is_alive()
                        )
                    if other_alive > 0:
                        log(
                            f"GPU {card} unresponsive after '{kill_reason}' — retiring worker so healthy GPUs drain remaining tasks",
                            level="ERROR",
                            worker=worker_id,
                        )
                        return
                log(
                    f"Worker killed on '{kill_reason}' — starting replacement worker",
                    level="WARN", worker=worker_id,
                )
                _spawn_worker(worker_id, card, cmd_prefix, env_vars)
                return

    for idx, (card, pfx, ev) in enumerate(workers):
        _spawn_worker(idx, card, pfx, ev)

    # Join all workers, including replacements spawned after a kill.
    while True:
        with threads_lock:
            pending = [t for t in all_threads if t.is_alive()]
        if not pending:
            break
        for t in pending:
            t.join(timeout=0.5)

    _write_scenario_summaries(base_log_dir)

    # Summary
    from .log import banner
    wall_time = fmt_duration(time.monotonic() - wall_start)
    all_results = []
    while True:
        try:
            all_results.append(results.get_nowait())
        except queue.Empty:
            break
    failed = [(task, tr, kr) for task, ok, tr, kr in all_results if not ok]
    passed = total - len(failed)

    banner("Summary")
    log(f"Total:     {total}")
    log(f"Passed:    {passed} ({passed * 100 // total}%)")
    log(f"Failed:    {len(failed)} ({len(failed) * 100 // total}%)")
    log(f"Wall time: {wall_time}")
    if failed:
        print(flush=True)
        log("Failed tasks:")
        for task, test_result, kill_reason in failed:
            reason = kill_reason or test_result
            log(f"  ✗ {task.suite}/{task.model} ({task.dt}, {task.mode}, {task.scenario}) → {reason}")
    else:
        print(flush=True)
        log("All tasks completed successfully.")

    return len(failed)
