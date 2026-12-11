"""xdist worker restart and hang/crash root-cause capture for XPU tests.

1. Worker restart on fatal/timeout errors:
   When a test fails in an xdist worker with a fatal XPU error (UR/ZE/PI error,
   OOM, device lost, segfault, distributed rank timeout/init failure) or a
   `pytest-timeout` thread timeout (`Timeout >...s`), the worker forwards the
   test report to the controller, kills any spawned child/descendant processes
   (such as `MultiProcessTestCase` ranks), and exits with code 101
   (`os._exit(101)`) without blocking on GPU synchronization, so xdist spawns a
   fresh worker and subsequent tests do not fail from contaminated state.

2. Rerun and duplicate-report protection:
   - Restricts `pytest-rerunfailures` (`--reruns`) to xdist/IPC setup/transport
     errors (`ENV_RERUN_PATTERNS`) and disables `pytest_handlecrashitem` so
     ordinary test failures are never retried or masked.
   - A case whose worker restarted on a device error (item 1) or died mid-test
     is put back in the pool and rerun at most `XPU_PATTERN_RERUNS` (2) times;
     the last attempt is the result and passes on rerun are reported as flaky.
     Patterns are matched on the error message, not the whole traceback.
   - After a worker goes down its GPU is probed and taken offline if it does
     not recover, or after `XPU_GPU_MAX_CRASHES` distinct cases crashed it with
     no clean case in between (only while another healthy GPU is left).
   - Suppresses xdist's duplicate synthetic `worker 'gwN' crashed while running`
     report when the worker already sent the real failure report before exiting
     with code 101.

3. Hang and crash root-cause capture:
   Each worker records the active test `nodeid` and arms `faulthandler` (both
   signal handlers for `SIGSEGV`/`SIGABRT`/`SIGBUS`/`SIGUSR1` and
   `dump_traceback_later(timeout + 30, exit=True)` for uninterruptible C++/GPU
   hangs holding the GIL) against a per-worker `.diag` file. When a worker dies
   mid-test without sending a report, the controller intercepts xdist's generic
   `node down` / `crashed while running` report, kills any orphaned child
   processes of that worker, and attaches the real `TimeoutError` or
   `RuntimeError` reason and stack trace from the `.diag` file.
"""

import faulthandler
import json
import os
import re
import shutil
import signal
import sys
import tempfile
import time
from pathlib import Path

import pytest

from . import gpu_health

_WORKER_RESTART_CODE = 101
_DEFAULT_COOLDOWN_SEC = 2.0
_DEFAULT_PATTERN_RERUNS = 2

_worker_id = None
_config = None
_diag_dir = None
_owns_diag_dir = False
_active_diag_f = None
_active_diag_path = None
_armed_later = False
_armed_usr1 = False
_reported_failures = set()

# Controller state for pattern reruns and GPU health (see _requeue_pattern_hit).
_rerun_counts = {}
_pattern_hits = {}
_final_outcomes = {}
_offline_cards = set()
# card -> cases that crashed its worker since the last clean case on it
_crash_cases = {}
_nodes_by_cards = {}
_events = []

ENV_RERUN_PATTERNS = [
    r"failed on setup with.*crashed while running",
    r"BrokenPipeError",
    r"ConnectionResetError",
    r"SocketError",
]

patterns = [
    "timeout >",
    "ur_result_error",
    "ze_result_error",
    re.compile(r"\bpi_error"),
    "device lost",
    "segmentation fault",
    "bus error",
    "kernel died",
    "illegal memory",
    "onecclcomminitrank failed",
    re.compile(r"process \d+ terminated or timed out"),
    re.compile(r"ranks \[.*\] did not exit"),
    re.compile(r"failed on setup with.*crashed while running"),
    re.compile(r"out.*of.*memory"),
]

# A worker death is reported by the controller (xdist `when="???"` report) with
# one of these instead of the test's own error; it is rerun like a device error.
_CRASH_MARKERS = (
    "crashed while running",
    "node down",
    "died unexpectedly",
    "test hung",
)


def _pattern_reruns():
    try:
        return max(0, int(os.environ.get("XPU_PATTERN_RERUNS", _DEFAULT_PATTERN_RERUNS)))
    except ValueError:
        return _DEFAULT_PATTERN_RERUNS


def _device_pattern(text):
    lower = (text or "").lower()
    for p in patterns:
        if isinstance(p, str):
            if p in lower:
                return p
        elif p.search(lower):
            return p.pattern
    return None


def match_pattern(text):
    """Return the device-error pattern or worker-crash marker found in `text`."""
    lower = (text or "").lower()
    return _device_pattern(lower) or next((m for m in _CRASH_MARKERS if m in lower), None)


def _error_text(report):
    """The error message of a failure, not its traceback: source lines and
    locals in a traceback must not look like a device error."""
    longrepr = getattr(report, "longrepr", None)
    message = getattr(getattr(longrepr, "reprcrash", None), "message", None)
    return message or str(longrepr or "")


def restart_pattern(report):
    """Device-error pattern that makes the worker restart after `report`.

    Worker and controller both call this on the same (serialized) report, so
    the controller reruns exactly the cases whose worker restarted.
    """
    return _device_pattern(_error_text(report))


def _crash_pattern(report):
    """Pattern for a case that crashed or restarted its worker, else None."""
    if getattr(report, "when", None) == "???":
        # xdist's synthetic report: the worker died while running the case.
        return match_pattern(str(getattr(report, "longrepr", None) or ""))
    return restart_pattern(report)


def _report_summary(report):
    crash = getattr(getattr(report, "longrepr", None), "reprcrash", None)
    message = getattr(crash, "message", None) or str(report.longrepr or "")
    lines = [ln.strip() for ln in message.splitlines() if ln.strip()]
    return (lines[-1] if lines else "")[:300]


def _record(event, **fields):
    _events.append({"event": event, "time": round(time.time(), 3), **fields})


def _node_cards(node):
    spec = getattr(getattr(node, "gateway", None), "spec", None)
    env = getattr(spec, "env", None) or {}
    mask = env.get("ZE_AFFINITY_MASK") or os.environ.get("ZE_AFFINITY_MASK")
    return tuple(gpu_health.parse_cards(mask))


def _node_name(node):
    return getattr(getattr(node, "gateway", None), "id", None) or "controller"


def _restart_cooldown_sec():
    raw = os.environ.get("XPU_WORKER_RESTART_COOLDOWN_SEC")
    if raw is None:
        return _DEFAULT_COOLDOWN_SEC
    try:
        return max(0.0, min(30.0, float(raw)))
    except ValueError:
        return _DEFAULT_COOLDOWN_SEC

_PY_FRAME_RE = re.compile(
    r'File "([^"]+)", line (\d+), in ([^\n]+)'
)
_PYTEST_FRAME_RE = re.compile(
    r"^([^\s:][^:\n]*\.py):(\d+): in ([^\n]+)", re.M
)
_GW_RE = re.compile(r"\[(gw\d+)\]|worker '(gw\d+)'")


def _descendant_pids(root_pid):
    """Return all child/descendant PIDs of `root_pid` on Linux via `/proc`."""
    if os.name == "nt" or not root_pid or root_pid <= 0:
        return []
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return []
    children_map = {}
    for entry in proc_root.iterdir():
        name = entry.name
        if not name.isdigit():
            continue
        pid = int(name)
        try:
            stat = (entry / "stat").read_text(encoding="utf-8", errors="replace")
            after_comm = stat.rsplit(")", 1)[1].split()
            ppid = int(after_comm[1])
            children_map.setdefault(ppid, []).append(pid)
        except (OSError, IndexError, ValueError):
            continue
    try:
        for children_file in (proc_root / str(root_pid) / "task").glob("*/children"):
            for tok in children_file.read_text(encoding="utf-8").split():
                if tok.isdigit():
                    cpid = int(tok)
                    if cpid not in children_map.get(root_pid, []):
                        children_map.setdefault(root_pid, []).append(cpid)
    except OSError:
        pass

    descendants = []
    seen = {root_pid}
    stack = list(children_map.get(root_pid, []))
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        descendants.append(pid)
        stack.extend(children_map.get(pid, []))
    return descendants


def _tagged_pids(env_key, env_val):
    """Return PIDs on Linux whose `/proc/<pid>/environ` has `env_key=env_val`."""
    if os.name == "nt" or not env_key or not env_val:
        return []
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return []
    needle = f"{env_key}={env_val}\0".encode("utf-8", errors="replace")
    matched = []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            raw = (entry / "environ").read_bytes()
        except OSError:
            continue
        if needle in raw:
            matched.append(pid)
    return matched


def kill_worker_descendants(worker_pid=None, *, diag_dir=None):
    """SIGKILL all child/descendant/tagged processes of `worker_pid` (or `diag_dir`)."""
    if os.name == "nt":
        return
    self_pid = os.getpid()
    self_pgid = os.getpgrp()
    targets = set()
    if worker_pid and worker_pid > 0:
        targets.update(_descendant_pids(worker_pid))
        targets.update(_tagged_pids("PYTEST_XPU_WORKER_PID", str(worker_pid)))
    if diag_dir:
        targets.update(_tagged_pids("PYTEST_XPU_DIAG_DIR", str(diag_dir)))
    targets.discard(self_pid)
    if worker_pid:
        targets.discard(int(worker_pid))

    sig = getattr(signal, "SIGKILL", signal.SIGTERM)
    for pid in sorted(targets, reverse=True):
        try:
            pgid = os.getpgid(pid)
            if pgid > 1 and pgid != self_pgid:
                os.killpg(pgid, sig)
        except OSError:
            pass
        try:
            os.kill(pid, sig)
        except OSError:
            pass

    if worker_pid == self_pid:
        while True:
            try:
                wpid, _ = os.waitpid(-1, os.WNOHANG)
                if wpid <= 0:
                    break
            except ChildProcessError:
                break
            except OSError:
                break


def _item_timeout(item):
    marker = item.get_closest_marker("timeout")
    if marker is not None:
        val = marker.args[0] if marker.args else marker.kwargs.get("timeout")
        return float(val) if val else 0.0
    val = item.config.getoption("timeout", None)
    if val is None:
        val = getattr(item.config, "_env_timeout", None)
    try:
        return float(val) if val else 0.0
    except (TypeError, ValueError):
        return 0.0


def _short_frame(filepath, lineno, func):
    name = Path(filepath.strip()).name
    return f"{func.strip()} ({name}:{lineno})"


def extract_faulthandler_location(trace_text):
    """Extract `<innermost> [<- <test_fn>]` from a faulthandler traceback."""
    # faulthandler prints "most recent call first", so frame 0 is innermost.
    frames = _PY_FRAME_RE.findall(trace_text or "")
    if not frames:
        return "unknown frame"
    inner = _short_frame(*frames[0])
    for fpath, lineno, func in frames:
        base = Path(fpath.strip()).name
        if base.startswith("test_") or func.strip().startswith("test_"):
            test_loc = _short_frame(fpath, lineno, func)
            if test_loc != inner:
                return f"{inner} <- {test_loc}"
            break
    return inner


def extract_pytest_location(longrepr_text):
    """Extract `<innermost> [<- <test_fn>]` from a pytest traceback."""
    # pytest prints "most recent call last", so frame -1 is innermost.
    frames = _PYTEST_FRAME_RE.findall(longrepr_text or "")
    if not frames:
        frames = _PY_FRAME_RE.findall(longrepr_text or "")
    if not frames:
        return None
    inner = _short_frame(*frames[-1])
    for fpath, lineno, func in reversed(frames):
        base = Path(fpath.strip()).name
        if base.startswith("test_") or func.strip().startswith("test_"):
            test_loc = _short_frame(fpath, lineno, func)
            if test_loc != inner:
                return f"{inner} <- {test_loc}"
            break
    return inner


def parse_diag_file(path):
    """Return `(meta_dict, trace_text)` from a worker `.diag` file."""
    try:
        raw = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None, ""
    if not raw.strip():
        return None, ""
    first, _, rest = raw.partition("\n")
    try:
        meta = json.loads(first)
    except ValueError:
        return None, raw.strip()
    return meta, rest.strip()


def format_diag_reason(meta, trace_text, now=None):
    """Build `(summary_line, detail_block)` from a worker `.diag` dump."""
    meta = meta or {}
    worker = meta.get("worker") or "worker"
    nodeid = meta.get("nodeid") or "unknown"
    timeout = float(meta.get("timeout") or 0)
    watchdog = float(meta.get("watchdog_timeout") or (timeout + 30 if timeout else 0))
    start = float(meta.get("start") or 0)
    elapsed = max(0.0, (now or time.time()) - start) if start else 0.0

    if "Timeout (" in trace_text:
        loc = extract_faulthandler_location(trace_text)
        limit = int(watchdog or timeout or elapsed)
        summary = (
            f"TimeoutError: Test hung for >{limit}s "
            f"(uninterruptible C++/GPU hang at {loc})"
        )
        detail = (
            f"--- Worker {worker} hang traceback ({nodeid}) ---\n"
            f"{trace_text}\n{summary}"
        )
        return summary, detail

    fatal_match = re.search(r"^Fatal Python error:[^\n]+", trace_text, re.M)
    if fatal_match:
        fatal_line = fatal_match.group(0).strip()
        loc = extract_faulthandler_location(trace_text)
        summary = f"RuntimeError: Worker {worker} crashed ({fatal_line} at {loc})"
        detail = (
            f"--- Worker {worker} crash traceback ({nodeid}) ---\n"
            f"{trace_text}\n{summary}"
        )
        return summary, detail

    if trace_text:
        loc = extract_faulthandler_location(trace_text)
        summary = (
            f"TimeoutError: Test hung for {elapsed:.0f}s "
            f"(at {loc})"
        )
        detail = (
            f"--- Worker {worker} stack dump ({nodeid}) ---\n"
            f"{trace_text}\n{summary}"
        )
        return summary, detail

    if timeout > 0 and elapsed >= timeout:
        summary = (
            f"TimeoutError: Worker {worker} terminated after {elapsed:.0f}s "
            f"while running {nodeid} (exceeded {timeout:.0f}s timeout; "
            "hang or OOM-kill)"
        )
    else:
        summary = (
            f"RuntimeError: Worker {worker} died unexpectedly after "
            f"{elapsed:.1f}s while running {nodeid} (SIGKILL or OOM-kill)"
        )
    return summary, summary


def _append_longrepr(report, extra_text, summary_line):
    if hasattr(report.longrepr, "reprcrash") and report.longrepr.reprcrash is not None:
        report.longrepr.reprcrash.message = summary_line
    extra_lines = [ln for ln in (extra_text or "").splitlines() if ln]
    if extra_lines and extra_lines[-1] != summary_line:
        extra_lines.append(summary_line)
    elif not extra_lines:
        extra_lines = [summary_line]
    if (
        hasattr(report.longrepr, "reprtraceback")
        and getattr(report.longrepr.reprtraceback, "reprentries", None)
    ):
        entry = report.longrepr.reprtraceback.reprentries[-1]
        if hasattr(entry, "lines") and isinstance(entry.lines, list):
            entry.lines.extend(extra_lines)
            return
    if hasattr(report.longrepr, "addsection"):
        report.longrepr.addsection("XPU worker diagnostics", "\n".join(extra_lines))
        return
    base = str(report.longrepr or "").rstrip()
    report.longrepr = f"{base}\n{extra_text}".strip()


def _disable_crashitem_reruns_and_wrap_dsession(config):
    """Disable pytest-rerunfailures's unconditional crashitem reruns and
    suppress duplicate synthetic crash reports for already-reported failures.
    """
    pm = getattr(config, "pluginmanager", None)
    for hook_holder in (getattr(config, "hook", None), getattr(pm, "hook", None)):
        hook = getattr(hook_holder, "pytest_handlecrashitem", None)
        if hook is not None and hasattr(hook, "get_hookimpls"):
            for impl in hook.get_hookimpls():
                impl.function = lambda *a, **kw: None

    if pm is None or not hasattr(pm, "getplugin"):
        return
    dsession = pm.getplugin("dsession")
    if dsession is None or getattr(dsession, "_xpu_wrapped_crashitem", False):
        return

    orig_handle_crashitem = dsession.handle_crashitem

    def _handle_crashitem(nodeid, worker):
        # If the worker already sent the real failing TestReport before
        # _WorkerExitPlugin exited with code 101, do not emit a second
        # synthetic "worker 'gwN' crashed while running ..." failure report.
        if nodeid in _reported_failures:
            _reported_failures.discard(nodeid)
            return
        return orig_handle_crashitem(nodeid, worker)

    dsession.handle_crashitem = _handle_crashitem
    dsession._xpu_wrapped_crashitem = True

    orig_clone_node = dsession._clone_node

    def _clone_node(node):
        cards = _node_cards(node)
        if not _offline_cards.intersection(cards):
            return orig_clone_node(node)
        sys.stderr.write(
            f"\n[xpu] not replacing {_node_name(node)}: GPU {','.join(map(str, cards))} offline\n"
        )
        _place_pending(dsession, node, orig_clone_node)
        return None

    dsession._clone_node = _clone_node

    orig_collectionfinish = dsession.worker_collectionfinish

    def _worker_collectionfinish(node, ids):
        # A replacement that came up during shutdown was told to stop and never scheduled; a later
        # crash with a pending rerun resets `shuttingdown`, so its collection must not reach xdist.
        scheduled = getattr(getattr(dsession, "sched", None), "node2pending", None)
        if scheduled is not None and node not in scheduled:
            return None
        return orig_collectionfinish(node, ids)

    dsession.worker_collectionfinish = _worker_collectionfinish


def _place_pending(dsession, dead_node, clone):
    """Keep pending cases runnable after `dead_node`'s GPU went offline.

    Uses xdist DSession/scheduler internals (`_active_nodes`, `shuttingdown`,
    `sched.pending`, `sched.collection`; checked with pytest-xdist 3.x).
    """
    sched = getattr(dsession, "sched", None)
    if sched is None or not getattr(sched, "pending", None):
        return
    usable = [
        n for n in dsession._active_nodes
        if n is not dead_node and not getattr(n, "shutting_down", False)
    ]
    if usable:
        return
    for cards, node in list(_nodes_by_cards.items()):
        if node is not dead_node and not _offline_cards.intersection(cards):
            dsession.shuttingdown = False
            clone(node)
            _record("worker_revived", cards=list(cards), reason="pending cases, other workers done")
            return
    runner = dsession.config.pluginmanager.getplugin("runner")
    offline = ",".join(sorted(str(c) for c in _offline_cards))
    for index in list(sched.pending):
        nodeid = sched.collection[index]
        msg = f"not run: no healthy GPU left (offline: {offline})"
        rep = runner.TestReport(
            nodeid, (nodeid.split("::")[0], None, nodeid), (), "failed", msg, "call"
        )
        rep.node = dead_node
        _record("not_run_gpu_offline", nodeid=nodeid, offline=sorted(map(str, _offline_cards)))
        dsession.config.hook.pytest_runtest_logreport(report=rep)
    sched.pending.clear()
    dsession.shuttingdown = True


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config):
    global _worker_id, _diag_dir, _owns_diag_dir, _config
    _config = config
    _reported_failures.clear()
    workerinput = getattr(config, "workerinput", None)
    if isinstance(workerinput, dict):
        _worker_id = workerinput.get("workerid")
    else:
        _worker_id = None

    # Never allow unrestricted --reruns to retry real test failures or timeouts.
    reruns = getattr(config.option, "reruns", 0) or 0
    if reruns > 0:
        only_rerun = getattr(config.option, "only_rerun", None)
        if not only_rerun:
            config.option.only_rerun = list(ENV_RERUN_PATTERNS)
        else:
            # Replace overly broad "crashed.*while.*running" (which also matches
            # a test's own call-phase crash) with setup-only crash matching, and
            # deduplicate across PYTEST_ADDOPTS + CLI options.
            cleaned = []
            for p in only_rerun:
                val = (
                    r"failed on setup with.*crashed while running"
                    if p == "crashed.*while.*running"
                    else p
                )
                if val not in cleaned:
                    cleaned.append(val)
            config.option.only_rerun = cleaned

    if not config.pluginmanager.hasplugin("xpu_worker_exit"):
        config.pluginmanager.register(_WorkerExitPlugin(), "xpu_worker_exit")
    if not isinstance(workerinput, dict) and not config.pluginmanager.hasplugin(
        "xpu_pattern_rerun"
    ):
        config.pluginmanager.register(_ControllerRerunPlugin(), "xpu_pattern_rerun")

    env_dir = (
        workerinput.get("xpu_diag_dir") if isinstance(workerinput, dict) else None
    ) or os.environ.get("PYTEST_XPU_DIAG_DIR")
    # A pytest launched by a test inside a worker must not adopt the parent's diag
    # dir: its unconfigure cleanup would SIGKILL every sibling xdist worker.
    if not _worker_id and os.environ.get("PYTEST_XPU_WORKER_PID"):
        env_dir = None
    if env_dir:
        _diag_dir = Path(env_dir)
        _diag_dir.mkdir(parents=True, exist_ok=True)
    elif not _worker_id:
        _diag_dir = Path(tempfile.mkdtemp(prefix="pytest_xpu_diag_"))
        os.environ["PYTEST_XPU_DIAG_DIR"] = str(_diag_dir)
        _owns_diag_dir = True

    if _worker_id:
        os.environ["PYTEST_XPU_WORKER_PID"] = str(os.getpid())
        if _diag_dir is not None:
            try:
                (_diag_dir / f"{_worker_id}.pid").write_text(
                    str(os.getpid()), encoding="utf-8"
                )
            except OSError:
                pass
    else:
        _disable_crashitem_reruns_and_wrap_dsession(config)


def pytest_sessionstart(session):
    if not _worker_id:
        _disable_crashitem_reruns_and_wrap_dsession(session.config)


def pytest_configure_node(node):
    if _diag_dir is not None and hasattr(node, "workerinput"):
        node.workerinput["xpu_diag_dir"] = str(_diag_dir)


def pytest_testnodeready(node):
    _nodes_by_cards[_node_cards(node)] = node


def _running_nodeid(node):
    """The case `node` was running when it went down (xdist scheduler state)."""
    dsession = _config.pluginmanager.getplugin("dsession") if _config else None
    sched = getattr(dsession, "sched", None)
    pending = (getattr(sched, "node2pending", None) or {}).get(node)
    if pending:
        return sched.collection[pending[0]]
    return None


def _check_node_gpus(node):
    """Probe a crashed worker's GPUs; offline the ones that do not recover."""
    if os.environ.get("XPU_GPU_HEALTH_CHECK", "1") == "0":
        return
    name = _node_name(node)
    nodeid = _running_nodeid(node)
    healthy_cards = {c for cards in _nodes_by_cards for c in cards} - _offline_cards
    for card in _node_cards(node):
        if card in _offline_cards:
            continue
        # Reruns of one case count once: a single bad case must not offline a GPU.
        cases = _crash_cases.setdefault(card, set())
        cases.add(nodeid or f"<unknown crash {len(cases)}>")
        streak = len(cases)
        if streak >= gpu_health.max_consecutive_crashes() and healthy_cards - {card, None}:
            # Probes pass but every case crashes: stop the reset storm on this GPU
            # and let the other healthy GPUs run the rest.
            result = {"card": card, "healthy": False, "recovered": False, "attempts": 0,
                      "detail": f"{streak} cases in a row crashed the worker, none ran clean"}
        else:
            result = gpu_health.check_gpu(
                card, log=lambda msg: sys.stderr.write(f"\n[xpu] {msg}\n")
            )
        _record("gpu_check", worker=name, **result)
        if result["healthy"]:
            if result["recovered"]:
                sys.stderr.write(f"\n[xpu] GPU {card} recovered after {result['attempts']} probes\n")
            continue
        _offline_cards.add(card)
        _record("gpu_offline", worker=name, card=card, detail=result["detail"])
        sys.stderr.write(
            f"\n::warning::GPU {card} is offline after worker {name} crashed: {result['detail']}\n"
        )


def pytest_testnodedown(node, error):
    """When any xdist worker goes down, kill any orphaned child processes it left."""
    if _worker_id or _diag_dir is None:
        return
    gw = getattr(getattr(node, "gateway", None), "id", None)
    if not gw:
        return
    pid_path = _diag_dir / f"{gw}.pid"
    worker_pid = None
    try:
        if pid_path.is_file():
            raw = pid_path.read_text(encoding="utf-8").strip()
            if raw.isdigit():
                worker_pid = int(raw)
            pid_path.unlink(missing_ok=True)
    except OSError:
        pass
    if worker_pid is None:
        meta, _ = parse_diag_file(_diag_dir / f"{gw}.diag")
        if meta and meta.get("pid"):
            worker_pid = int(meta["pid"])
    if worker_pid:
        kill_worker_descendants(worker_pid)
    if error is not None and error != "keyboard-interrupt":
        _check_node_gpus(node)


def pytest_unconfigure(config):
    global _owns_diag_dir
    _disarm_worker_watchdog()
    if not _worker_id and _diag_dir and _diag_dir.is_dir():
        kill_worker_descendants(diag_dir=_diag_dir)
    if _owns_diag_dir and _diag_dir and _diag_dir.is_dir():
        shutil.rmtree(_diag_dir, ignore_errors=True)
        _owns_diag_dir = False


def _disarm_worker_watchdog():
    global _active_diag_f, _active_diag_path, _armed_later, _armed_usr1
    if _armed_later:
        faulthandler.cancel_dump_traceback_later()
        _armed_later = False
    if _armed_usr1 and hasattr(signal, "SIGUSR1"):
        try:
            faulthandler.unregister(signal.SIGUSR1)
        except Exception:
            pass
        _armed_usr1 = False
    if _active_diag_f is not None:
        try:
            faulthandler.enable(file=sys.stderr, all_threads=True)
        except Exception:
            pass
        try:
            _active_diag_f.close()
        except OSError:
            pass
        _active_diag_f = None
    if _active_diag_path is not None:
        try:
            _active_diag_path.unlink(missing_ok=True)
        except OSError:
            pass
        _active_diag_path = None


def _arm_worker_watchdog(item):
    global _active_diag_f, _active_diag_path, _armed_later, _armed_usr1
    _disarm_worker_watchdog()
    if not _worker_id:
        return
    timeout = _item_timeout(item)
    if _diag_dir is not None:
        diag_path = _diag_dir / f"{_worker_id}.diag"
        try:
            diag_f = open(diag_path, "w+", encoding="utf-8", buffering=1)
            header = {
                "nodeid": item.nodeid,
                "worker": _worker_id,
                "pid": os.getpid(),
                "timeout": timeout,
                "watchdog_timeout": timeout + 30 if timeout > 0 else 0,
                "start": time.time(),
            }
            diag_f.write(json.dumps(header) + "\n")
            diag_f.flush()
            faulthandler.enable(file=diag_f, all_threads=True)
            if hasattr(signal, "SIGUSR1"):
                faulthandler.register(
                    signal.SIGUSR1,
                    file=diag_f,
                    all_threads=True,
                    chain=False,
                )
                _armed_usr1 = True
            _active_diag_f = diag_f
            _active_diag_path = diag_path
        except OSError:
            _active_diag_f = None
            _active_diag_path = None

    if timeout > 0 and hasattr(faulthandler, "dump_traceback_later"):
        # C-level backstop: pytest-timeout's thread method needs the GIL, so a
        # hung C++/SYCL/driver call holding the GIL never times out without
        # this. Dumping to diag_f lets the controller report the exact stack.
        target_file = _active_diag_f if _active_diag_f is not None else sys.stderr
        faulthandler.dump_traceback_later(
            timeout + 30, file=target_file, exit=True
        )
        _armed_later = True


# Re-arm per test attempt (setup -> teardown) so in-process reruns via
# pytest-rerunfailures reset the watchdog timer and start timestamp on each try.
@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    _arm_worker_watchdog(item)


@pytest.hookimpl(hookwrapper=True, trylast=True)
def pytest_runtest_teardown(item):
    try:
        yield
    finally:
        _disarm_worker_watchdog()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item):
    try:
        yield
    finally:
        _disarm_worker_watchdog()


def _find_worker_diag(report, text):
    if _diag_dir is None or not _diag_dir.is_dir():
        return None
    match = _GW_RE.search(text)
    if match:
        gw = match.group(1) or match.group(2)
        candidate = _diag_dir / f"{gw}.diag"
        if candidate.is_file():
            meta, _ = parse_diag_file(candidate)
            if meta and meta.get("nodeid") == report.nodeid:
                return candidate
    for path in sorted(_diag_dir.glob("*.diag")):
        meta, _ = parse_diag_file(path)
        if meta and meta.get("nodeid") == report.nodeid:
            return path
    return None


# Controller hook (tryfirst): before JUnit XML records an xdist crash report,
# attach the worker's faulthandler hang/crash stack trace and real error type.
@pytest.hookimpl(tryfirst=True)
def pytest_runtest_logreport(report):
    if not report.failed:
        return
    raw_text = str(report.longrepr or "")
    lower = raw_text.lower()

    if not _worker_id:
        # Leave collateral setup failures from a prior worker crash untouched so
        # pytest-rerunfailures can match and rerun them on a fresh worker.
        if "failed on setup with" in lower and "crashed while running" in lower:
            return
        if getattr(report, "when", "???") != "???" and not (
            "node down" in lower or "crashed while running" in lower
        ):
            _reported_failures.add(report.nodeid)
        if "node down" in lower or "crashed while running" in lower:
            diag_path = _find_worker_diag(report, raw_text)
            if diag_path is not None:
                meta, trace_text = parse_diag_file(diag_path)
                if meta and meta.get("pid"):
                    kill_worker_descendants(int(meta["pid"]))
                try:
                    diag_path.unlink(missing_ok=True)
                except OSError:
                    pass
                summary, detail = format_diag_reason(meta, trace_text)
                _append_longrepr(report, detail, summary)
                sys.stderr.write(f"\n{detail}\n")
                sys.stderr.flush()
        elif "timeout >" in lower and "timeouterror:" not in lower:
            t_match = re.search(r"Timeout >[0-9.]+s", raw_text)
            t_label = t_match.group(0) if t_match else "Timeout"
            loc = extract_pytest_location(raw_text)
            loc_suffix = f" at {loc}" if loc else ""
            summary = f"TimeoutError: Test timed out ({t_label}){loc_suffix}"
            _append_longrepr(report, summary, summary)
        _requeue_pattern_hit(report)
        return

    # Worker side: enrich timeout message before xdist serializes the report.
    if "timeout >" in lower and "timeouterror:" not in lower:
        t_match = re.search(r"Timeout >[0-9.]+s", raw_text)
        t_label = t_match.group(0) if t_match else "Timeout"
        loc = extract_pytest_location(raw_text)
        loc_suffix = f" at {loc}" if loc else ""
        summary = f"TimeoutError: Test timed out ({t_label}){loc_suffix}"
        _append_longrepr(report, summary, summary)


def _requeue_pattern_hit(report):
    """Controller: put a case that hit a device-error pattern back in the pool.

    Only cases whose worker restarted (`restart_pattern`) or died are rerun.
    The attempt becomes outcome "rerun" (not counted, not in JUnit) and any free
    worker runs it again, at most XPU_PATTERN_RERUNS (2) times. The last
    attempt is the result.
    """
    pattern = _crash_pattern(report)
    if pattern is None or _config is None:
        return
    nodeid = report.nodeid
    dsession = _config.pluginmanager.getplugin("dsession")
    sched = getattr(dsession, "sched", None)
    if (
        sched is None
        or not hasattr(sched, "mark_test_pending")
        or nodeid not in getattr(sched, "collection", ())
    ):
        # No xdist scheduler (e.g. a plain or nested pytest): nothing is rerun.
        return
    done = _rerun_counts.get(nodeid, 0)
    node = getattr(report, "node", None)
    hit = {
        "nodeid": nodeid,
        "attempt": done + 1,
        "when": getattr(report, "when", "???"),
        "pattern": pattern,
        "worker": _node_name(node),
        "cards": [c for c in _node_cards(node) if c is not None] if node else [],
        "message": _report_summary(report),
    }
    _pattern_hits.setdefault(nodeid, []).append(hit)
    if done >= _pattern_reruns():
        _record("pattern_hit", action="final", **hit)
        return
    _rerun_counts[nodeid] = done + 1
    report.outcome = "rerun"
    _record("pattern_hit", action="rerun", **hit)
    sys.stderr.write(
        f"\n[xpu] {nodeid}: '{pattern}' on {hit['worker']} -> rerun "
        f"{done + 1}/{_pattern_reruns()} in the worker pool\n"
    )
    sched.mark_test_pending(nodeid)


def _events_dir():
    base = os.environ.get("UT_LOG_DIR")
    if base:
        return Path(base) / "xpu_events"
    xmlpath = getattr(getattr(_config, "option", None), "xmlpath", None)
    return Path(xmlpath).resolve().parent / "xpu_events" if xmlpath else Path.cwd() / "xpu_events"


class _ControllerRerunPlugin:
    """Controller-side bookkeeping for pattern reruns and offline GPUs."""

    @pytest.hookimpl(trylast=True)
    def pytest_runtest_logreport(self, report):
        nodeid = report.nodeid
        if report.when == "call" and report.outcome != "rerun" and _crash_pattern(report) is None:
            # The case ran clean on this GPU (passed, skipped or an ordinary failure).
            for card in _node_cards(getattr(report, "node", None)):
                _crash_cases.pop(card, None)
        xml = _config.stash.get(_xml_key(), None) if _config else None
        if report.outcome == "rerun":
            # junitxml opened a <testcase> for this attempt's duration; drop it
            # so only the final attempt (possibly on another worker) is written.
            if xml is not None:
                # Same key as LogXML.node_reporter: pytest >= 9 keys by the structured report.id.
                key = (getattr(report, "id", nodeid), getattr(report, "node", None))
                reporter = xml.node_reporters.pop(key, None)
                if reporter is not None and reporter in xml.node_reporters_ordered:
                    xml.node_reporters_ordered.remove(reporter)
            return
        hits = _pattern_hits.get(nodeid)
        if not hits:
            return
        if xml is not None and (report.when in ("call", "???") or report.failed):
            # The worker may exit before teardown, so tag the testcase directly.
            reporter = xml.node_reporter(report)
            if not any(name == "xpu_pattern" for name, _ in reporter.properties):
                reporter.add_property("xpu_pattern_reruns", str(_rerun_counts.get(nodeid, 0)))
                reporter.add_property("xpu_pattern", hits[0]["pattern"])
        if report.failed:
            _final_outcomes[nodeid] = "failed"
        elif report.when == "call" or (report.skipped and nodeid not in _final_outcomes):
            _final_outcomes.setdefault(nodeid, report.outcome)

    def pytest_sessionfinish(self, session):
        if not _events and not _pattern_hits:
            return
        for nodeid, hits in _pattern_hits.items():
            final = _final_outcomes.get(nodeid, "unknown")
            _record(
                "pattern_result",
                nodeid=nodeid,
                final=final,
                reruns=_rerun_counts.get(nodeid, 0),
                flaky=final == "passed",
                pattern=hits[0]["pattern"],
                message=hits[0]["message"],
                cards=sorted({c for h in hits for c in h["cards"]}),
            )
        out = _events_dir()
        try:
            out.mkdir(parents=True, exist_ok=True)
            path = out / f"xpu_events_{os.getpid()}_{int(time.time())}.jsonl"
            path.write_text("".join(json.dumps(e) + "\n" for e in _events), encoding="utf-8")
        except OSError as exc:
            sys.stderr.write(f"\n[xpu] could not write events: {exc}\n")

    def pytest_terminal_summary(self, terminalreporter):
        results = [e for e in _events if e["event"] == "pattern_result"]
        offline = [e for e in _events if e["event"] == "gpu_offline"]
        if not results and not offline:
            return
        tr = terminalreporter
        tr.section("XPU pattern reruns and GPU health", sep="=")
        for e in results:
            state = "PASSED on rerun (flaky)" if e["flaky"] else f"{e['final'].upper()} after rerun"
            tr.line(f"{state}: {e['nodeid']} [{e['pattern']}] reruns={e['reruns']}")
            if e["flaky"]:
                tr.line(f"::warning::flaky (passed on rerun after '{e['pattern']}'): {e['nodeid']}")
        for e in offline:
            tr.line(f"::warning::GPU {e['card']} offline (worker {e['worker']}): {e['detail']}")


def _xml_key():
    from _pytest.junitxml import xml_key

    return xml_key


class _WorkerExitPlugin:
    # trylast: let xdist send the failing report to the controller BEFORE we
    # kill child rank processes and os._exit, so results show the real failure
    # reason instead of a worker crash.
    @pytest.hookimpl(trylast=True)
    def pytest_runtest_logreport(self, report):
        if not _worker_id or not report.failed:
            return
        if restart_pattern(report):
            # Do NOT call torch.xpu.synchronize() here: if the worker timed out
            # or hit a GPU hang/UR error, synchronizing blocks indefinitely and
            # turns a clean worker recycle into a 630s hang. Kill all spawned
            # child/descendant processes (e.g. MultiProcessTestCase ranks) first
            # so they cannot hold GPU memory or execnet pipes open after exit.
            _disarm_worker_watchdog()
            kill_worker_descendants(os.getpid())
            sys.stderr.write(f"\n!RESTART {_worker_id} {report.nodeid}\n")
            sys.stderr.flush()
            # Let the xe driver finish async DRM fd close / VRAM page-table
            # teardown before xdist respawns a worker on the same card.
            cooldown = _restart_cooldown_sec()
            if cooldown > 0:
                time.sleep(cooldown)
            os._exit(_WORKER_RESTART_CODE)


worker_exit_logreport = _WorkerExitPlugin().pytest_runtest_logreport
