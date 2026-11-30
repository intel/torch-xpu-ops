"""Ultra-minimal xdist worker restart on fatal XPU failures.

When running under pytest-xdist, an unrecoverable failure (device crash, OOM,
segfault, etc.) can leave a worker in a bad state. This plugin detects such
failures from the test report and forcibly exits the worker process so xdist
respawns a fresh one, while still forwarding the real failure to the controller.
"""

import faulthandler
import os
import re
import sys

import pytest

_WORKER_RESTART_CODE = 101

# Populated in pytest_configure when running inside an xdist worker.
_worker_id = None

patterns = [
    "ur_result_error",
    "segmentation fault",
    "bus error",
    "kernel died",
    "illegal memory",
    re.compile(r"failed on setup with.*crashed while running"),
    re.compile(r"out.*of.*memory"),
]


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


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config):
    global _worker_id
    try:
        _worker_id = config.workerinput.get("workerid")
    except Exception:
        pass


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item):
    timeout = _item_timeout(item) if _worker_id else 0.0
    armed = timeout > 0 and hasattr(faulthandler, "dump_traceback_later")
    if armed:
        # C-level backstop: pytest-timeout's thread method needs the GIL, so a
        # hung C++/SYCL/driver call holding the GIL never times out without this.
        faulthandler.dump_traceback_later(timeout + 30, exit=True)
    try:
        yield
    finally:
        if armed:
            faulthandler.cancel_dump_traceback_later()


# trylast: let xdist send this failing report to the controller BEFORE we
# os._exit, so results show the real failure reason instead of a worker crash.
@pytest.hookimpl(trylast=True)
def pytest_runtest_logreport(report):
    if not _worker_id or not report.failed:
        return

    err_msg = str(report.longrepr).lower() if report.longrepr else ""

    # Direct inline pattern checks (fastest)
    if any(p in err_msg if isinstance(p, str) else p.search(err_msg) for p in patterns):
        try:
            import gc

            import torch

            # Only force GC when XPU is actually used
            gc.collect()

            # Direct XPU operations without try-catch if possible
            torch.xpu.synchronize()
            torch.xpu.empty_cache()
        except Exception:
            # Silent fail - XPU ops might fail in some states
            pass

        sys.stderr.write(f"\n!RESTART {_worker_id} {report.nodeid}\n")
        sys.stderr.flush()
        os._exit(_WORKER_RESTART_CODE)
