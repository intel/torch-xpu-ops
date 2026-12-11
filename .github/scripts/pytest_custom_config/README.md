# pytest-xpu-worker-restart

A [pytest-xdist](https://pypi.org/project/pytest-xdist/) plugin that restarts
an XPU worker process when a fatal failure or timeout is detected, prevents
`--reruns` from masking real test failures, and captures the root-cause stack
trace when a worker hangs or crashes.

When active, the plugin:

1. **Worker restart on fatal/timeout errors & child rank cleanup**: When a test
   fails in an xdist worker with a fatal XPU/distributed error
   (`ur_result_error`, `ze_result_error`, `pi_error`, `onecclCommInitRank
   failed`, `Process N terminated or timed out`, `ranks [...] did not exit`,
   device lost, OOM, segmentation fault) or a `pytest-timeout` timeout
   (`Timeout >...s`), forwards the failure report to the controller, kills any
   spawned child/descendant rank processes (including processes that called
   `os.setsid()`), and immediately exits the worker with code `101`
   (`os._exit(101)`) without blocking on GPU synchronization, so xdist spawns a
   fresh worker with clean GPU memory.
2. **Env-only rerun protection, device-error reruns & duplicate crash-report
   suppression**:
   Restricts `pytest-rerunfailures` (`--reruns`) to xdist/IPC setup/transport
   failures (`failed on setup with.*crashed while running`, `BrokenPipeError`,
   `ConnectionResetError`, `SocketError`) and neutralizes
   `pytest-rerunfailures`'s unconditional `pytest_handlecrashitem` hook, so
   ordinary test failures are never retried. A case whose worker restarted on
   a device error (item 1, matched on the error message only) or died mid-test
   is put back in the worker pool and rerun at most `XPU_PATTERN_RERUNS`
   (default 2) times; the last attempt is the result and a pass on rerun is
   reported as flaky. After a worker goes down its GPU is probed
   (`XPU_GPU_RECOVERY_WAITS`) and taken offline if it does not recover, or
   after `XPU_GPU_MAX_CRASHES` (default 10) distinct cases crashed it with no
   clean case in between while another healthy GPU is left. The plugin also
   suppresses xdist's duplicate synthetic `worker 'gwN' crashed while running
   ...` failure report when the worker already delivered the real test failure
   before exiting with code `101`.
3. **Hang and crash root-cause capture**: Records each worker's active test
   `nodeid` and arms `faulthandler` (including `dump_traceback_later(timeout +
   30, exit=True)` for uninterruptible C++/GPU hangs holding the GIL) into a
   per-worker `.diag` file. When a worker dies mid-test, the controller
   attaches the real `TimeoutError` or `RuntimeError` reason and stack trace to
   the JUnit XML report.

## Install

```bash
pip install .
```

Or, for development:

```bash
pip install -e .
```

## Usage

No configuration needed. Once installed, the plugin is auto-registered via its
`pytest11` entry point and activates automatically when running under xdist
(`pytest -n <N> ...`). This replaces the previous `conftest.py` +
`PYTHONPATH=.github/scripts/pytest_config` approach.

To disable it for a run:

```bash
pytest -p no:xpu_worker_restart ...
```
