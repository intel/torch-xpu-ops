"""GPU health check shared by the UT pytest plugin and the E2E benchmark runner.

After a test or benchmark hits a device error, its GPU is probed in a fresh
process. If the probe fails, it is retried after the waits in
`XPU_GPU_RECOVERY_WAITS` (seconds, comma separated) so the driver can finish
an engine reset. A GPU that never passes is reported unhealthy and its worker
is taken offline.
"""

import os
import signal
import subprocess
import sys
import tempfile
import time

# A real kernel launch + sync: a wedged GPU can still be enumerated by clinfo.
_PROBE = (
    "import torch\n"
    "x = torch.ones(1 << 20, device='xpu')\n"
    "x.add_(1)\n"
    "torch.xpu.synchronize()\n"
    "assert int(x.sum().item()) == 2 << 20\n"
    "print(torch.xpu.get_device_name())\n"
)
DEFAULT_RECOVERY_WAITS = (0.0, 30.0, 90.0)
DEFAULT_PROBE_TIMEOUT = 120.0
DEFAULT_MAX_CONSECUTIVE_CRASHES = 10


def max_consecutive_crashes():
    """Distinct cases in a row (no clean case between) crashing a GPU's worker
    after which the GPU goes offline, as long as another healthy GPU is left."""
    try:
        return max(1, int(os.environ.get("XPU_GPU_MAX_CRASHES", DEFAULT_MAX_CONSECUTIVE_CRASHES)))
    except ValueError:
        return DEFAULT_MAX_CONSECUTIVE_CRASHES


def recovery_waits():
    raw = os.environ.get("XPU_GPU_RECOVERY_WAITS")
    if not raw:
        return DEFAULT_RECOVERY_WAITS
    try:
        waits = tuple(max(0.0, float(v)) for v in raw.split(",") if v.strip())
    except ValueError:
        return DEFAULT_RECOVERY_WAITS
    return waits or (0.0,)


def probe_gpu(card=None, timeout=DEFAULT_PROBE_TIMEOUT, python=None):
    """Return (ok, detail) for one GPU; `card=None` probes the default device."""
    env = dict(os.environ)
    if card is not None:
        env["ZE_AFFINITY_MASK"] = str(card)
    env.pop("PYTEST_ADDOPTS", None)
    try:
        proc = subprocess.Popen(
            [python or sys.executable, "-c", _PROBE],
            env=env,
            # Not the caller's cwd: a pytorch source checkout would shadow torch.
            cwd=tempfile.gettempdir(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=os.name != "nt",
        )
    except OSError as exc:
        return False, f"probe could not start: {exc}"
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_probe(proc)
        return False, f"probe timed out after {timeout:.0f}s"
    if proc.returncode == 0:
        return True, (stdout.strip().splitlines() or ["ok"])[-1]
    tail = (stderr or stdout).strip().splitlines()
    return False, (tail[-1] if tail else f"probe exit code {proc.returncode}")[:300]


def _kill_probe(proc, wait=5.0):
    """Kill a timed-out probe; abandon it if it is stuck in the driver (D state)."""
    try:
        if os.name != "nt":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except OSError:
        pass
    try:
        proc.communicate(timeout=wait)
    except subprocess.TimeoutExpired:
        pass


def check_gpu(card=None, waits=None, timeout=DEFAULT_PROBE_TIMEOUT, log=None):
    """Probe `card`, retrying after each recovery wait.

    Returns a dict: card, healthy, recovered (healthy only after a retry),
    attempts, detail.
    """
    waits = recovery_waits() if waits is None else waits
    detail = ""
    for attempt, wait in enumerate(waits, start=1):
        if wait > 0:
            if log:
                log(f"GPU {card}: waiting {wait:.0f}s before health probe {attempt}/{len(waits)}")
            time.sleep(wait)
        ok, detail = probe_gpu(card, timeout=timeout)
        if ok:
            return {"card": card, "healthy": True, "recovered": attempt > 1,
                    "attempts": attempt, "detail": detail}
        if log:
            log(f"GPU {card}: health probe {attempt}/{len(waits)} failed: {detail}")
    return {"card": card, "healthy": False, "recovered": False,
            "attempts": len(waits), "detail": detail}


def parse_cards(mask):
    """Card ids from a ZE_AFFINITY_MASK value ('0,1', '0-3'); [None] when unset."""
    cards = []
    for part in (mask or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part and "." not in part:
            lo, _, hi = part.partition("-")
            if lo.isdigit() and hi.isdigit():
                cards.extend(str(c) for c in range(int(lo), int(hi) + 1))
                continue
        cards.append(part)
    return cards or [None]
