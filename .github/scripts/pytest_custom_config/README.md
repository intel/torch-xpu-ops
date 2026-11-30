# pytest-xpu-worker-restart

A [pytest-xdist](https://pypi.org/project/pytest-xdist/) plugin that restarts
an XPU worker process when a fatal failure or timeout is detected, prevents
`--reruns` from masking real test failures, and captures the root-cause stack
trace when a worker hangs or crashes.

When active, the plugin:

1. **Worker restart on fatal/timeout errors**: When a test fails in an xdist
   worker with a fatal XPU error (`ur_result_error`, `ze_result_error`,
   `pi_error`, device lost, OOM, segmentation fault) or a `pytest-timeout`
   timeout (`Timeout >...s`), forwards the failure report to the controller and
   immediately exits the worker with code `101` (`os._exit(101)`) without
   blocking on GPU synchronization, so xdist spawns a fresh worker.
2. **Env-only rerun protection**: Restricts `pytest-rerunfailures` (`--reruns`)
   to xdist/IPC setup/transport failures (`failed on setup with.*crashed while
   running`, `BrokenPipeError`, `ConnectionResetError`, `SocketError`) so real
   test failures, flaky bugs, timeouts, and hangs are never retried or hidden.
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
