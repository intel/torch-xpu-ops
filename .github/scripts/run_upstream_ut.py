#!/usr/bin/env python3
"""Run upstream PyTorch unit tests on XPU with pytest, one file after another.

Every run uses pytest-xdist, keeping the caller's other PYTEST_ADDOPTS options:
  - parallel single-card tests: one worker per GPU. Without --gpus, the
    caller's xdist options are used if any (in CI: detect-devices.sh);
    otherwise they are replaced by one --tx worker per GPU in --gpus
  - serial or multi-card tests (inductor `-m serial`, distributed): `-n 1`
    with the caller's xdist options removed

inductor
    The same tests as
      part1: run_test.py --inductor --include <INDUCTOR_PART1>
      part2: run_test.py --include <INDUCTOR_PART2>
    (--inductor only sets PYTORCH_TEST_WITH_INDUCTOR=1), run from pytorch/test
    with run_test.py's pytest options. Each file runs twice: `-m serial` in one
    worker on the default GPU (ZE_AFFINITY_MASK left as is), then `-m "not serial"`.

distributed
    Files under test/distributed/ from --files or the tracking issue, with XCCL,
    on the largest contiguous run of complete 4-GPU groups (0-3, 4-7, ...) in
    --gpus (default $ZE_AFFINITY_MASK or 0-7), cut to a power-of-two number of
    groups (4, 8, 16, ... GPUs), e.g. 0-6 -> 0-3, 0,2-7 -> 4-7, 0-11 -> 0-7.

default
    The other files from --files or the tracking issue. The issue list is the
    "Done test files" minus "Not Applicable test files" sections of
    intel/torch-xpu-ops#5205 (see --repo/--issue).

Examples (from the directory that contains pytorch/):
  run_upstream_ut.py default --list
  run_upstream_ut.py default --files test/test_nn.py test/test_ops.py
  run_upstream_ut.py inductor --gpus 0,1
  run_upstream_ut.py inductor --dry-run

Exit code: 0 all passed, 1 some tests failed, 2 setup error.
"""

import argparse
from contextlib import AbstractContextManager, ExitStack, contextmanager
import importlib.util
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------- common

ISSUE_API = "https://api.github.com/repos/{repo}/issues/{number}"
DISTRIBUTED_PREFIX = "test/distributed/"
ONEAPI_SETVARS = Path("/opt/intel/oneapi/setvars.sh")

# Test paths emitted by upstream CUDA XMLs whose actual source lives elsewhere.
TEST_FILE_ALIASES = {
    "test/test_python_agnostic.py": (
        "test/cpp_extensions/python_agnostic_extension/test/test_python_agnostic.py"
    ),
}

# Virtual test targets synthesized by PyTorch's test/run_test.py from
# test/test_cpp_extensions_aot.py after pre-building the AOT C++ extensions.
AOT_CPP_EXT_SOURCE = "test/test_cpp_extensions_aot.py"
AOT_CPP_EXT_TARGETS = {
    "test/test_cpp_extensions_aot_ninja.py": "1",
    "test/test_cpp_extensions_aot_no_ninja.py": "0",
}

# Specific files that build C++ extensions in-place or share build/cache
# directories and fail with build races under multi-worker pytest-xdist.
SINGLE_WORKER_FILES = {
    "test/cpp_extensions/test_libtorch_agnostic.py",
    "test/cpp_extensions/python_agnostic_extension/test/test_python_agnostic.py",
    "test/test_cpp_extensions_jit.py",
    AOT_CPP_EXT_SOURCE,
    *AOT_CPP_EXT_TARGETS,
}

# Specific files that invoke oneAPI/SYCL compilers or headers (e.g. icpx) and
# require /opt/intel/oneapi/setvars.sh when the container entrypoint is bypassed.
ONEAPI_ENV_FILES = {
    "test/test_cpp_extensions_jit.py",
    "test/cpp_extensions/test_libtorch_agnostic.py",
    "test/cpp_extensions/python_agnostic_extension/test/test_python_agnostic.py",
    "test/inductor/test_aot_inductor_package.py",
    "test/inductor/test_cudacodecache.py",
    AOT_CPP_EXT_SOURCE,
    *AOT_CPP_EXT_TARGETS,
}

# Specific files that invoke `python -m build --wheel --no-isolation`.
PYTHON_BUILD_FILES = {
    "test/cpp_extensions/python_agnostic_extension/test/test_python_agnostic.py",
    AOT_CPP_EXT_SOURCE,
    *AOT_CPP_EXT_TARGETS,
}

# Specific distributed files that require TEMP_DIR (with barrier/ and test_dir/)
# and run across multiple backends, matching PyTorch test/run_test.py's
# test_distributed handler.
DISTRIBUTED_MULTI_BACKEND_FILES = {
    "test/distributed/test_distributed_spawn.py": ("xccl", "gloo"),
    "test/distributed/algorithms/quantization/test_quantization.py": ("xccl", "gloo"),
}

COMMON_ENV = {
    "PYTHONUNBUFFERED": "1",
    "PYTORCH_TEST_WITH_SLOW": "1",
    # "PYTORCH_TESTING_DEVICE_ONLY_FOR": "xpu",
}

# Only rerun setup/transport failures caused by xdist worker crashes, never real
# test failures, flaky bugs, timeouts, or hangs.
ENV_RERUN_REGEX = (
    "failed on setup with.*crashed while running|"
    "BrokenPipeError|ConnectionResetError|SocketError"
)

# detect-devices.sh's defaults; command-line options override PYTEST_ADDOPTS
XDIST_ARGS = [
    "--timeout_method=thread",
    "--max-worker-restart=1000000",
    "--reruns=2",
    f"--only-rerun={ENV_RERUN_REGEX}",
]

# xdist options that take a value, as in detect-devices.sh's PYTEST_ADDOPTS.
# Keep XDIST_* and strip_xdist synchronized with test/xpu/run_distributed.py.
XDIST_VALUE_OPTS = (
    "-n",
    "--numprocesses",
    "--maxprocesses",
    "--max-worker-restart",
    "--tx",
    "--dist",
)
XDIST_FLAG_OPTS = (
    "-d",
    "--distload",
    "--disteach",
    "--distno",
    "--loadscope",
    "--loadfile",
    "--loadgroup",
    "--worksteal",
)
XDIST_EQ_PREFIXES = tuple(f"{o}=" for o in XDIST_VALUE_OPTS)
XDIST_WORKER_OPTS = ("-n", "--numprocesses", "--tx")
XDIST_WORKER_EQ_PREFIXES = tuple(f"{o}=" for o in XDIST_WORKER_OPTS)


def log(msg):
    print(msg, flush=True)


def elapsed(start):
    seconds = int(time.monotonic() - start)
    return f"{seconds // 60}m{seconds % 60:02d}s"


def parse_files(body, heading):
    """Backticked *.py paths in the <details> block that starts at heading."""
    body = body[max(body.find("auto-file-lists:begin"), 0) :]
    start = body.find(heading)
    if start == -1:
        return []
    end = body.find("</details>", start)
    section = body[start : end if end != -1 else None]
    # Paths may be wrapped across lines inside the backticks
    paths = (re.sub(r"\s+", "", m) for m in re.findall(r"`([^`]+?\.py)`", section))
    return list(dict.fromkeys(p for p in paths if p))


def get_issue_files(args, category):
    req = urllib.request.Request(
        ISSUE_API.format(repo=args.repo, number=args.issue),
        headers={"Accept": "application/vnd.github+json"},
    )
    if token := os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN"):
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = json.load(resp).get("body") or ""

    done = parse_files(body, "Done test files")
    if not done:
        raise RuntimeError(f"No Done test files found in {args.repo}#{args.issue}")
    excluded = set(parse_files(body, "Not Applicable test files"))
    files = [f for f in done if f not in excluded]
    distributed = [f for f in files if f.startswith(DISTRIBUTED_PREFIX)]
    print(
        f"Done test files: {len(files)} (distributed: {len(distributed)}, "
        f"default: {len(files) - len(distributed)}; "
        f"excluded {len(done) - len(files)} Not Applicable)",
        file=sys.stderr,
    )
    return split_category(files, category)


def split_category(files, category):
    if category == "distributed":
        return [f for f in files if f.startswith(DISTRIBUTED_PREFIX)]
    return [f for f in files if not f.startswith(DISTRIBUTED_PREFIX)]


def _resolve_test_file(path):
    """Normalize a test path to `test/...` and apply known CUDA-to-source aliases."""
    norm = path if path.startswith("test/") else f"test/{path}"
    return TEST_FILE_ALIASES.get(norm, norm)


def _test_file_exists(pytorch_dir, test_file):
    if test_file in AOT_CPP_EXT_TARGETS:
        return (pytorch_dir / AOT_CPP_EXT_SOURCE).is_file()
    return (pytorch_dir / test_file).is_file()


def get_list_files(args, category):
    """*.py paths from --files-from, one per line, relative to pytorch/ or pytorch/test/."""
    lines = (line.strip() for line in args.files_from.read_text().splitlines())
    files = [
        _resolve_test_file(line)
        for line in lines
        if line and not line.startswith("#") and line.endswith(".py")
    ]
    files = split_category(list(dict.fromkeys(files)), category)
    missing = [f for f in files if not _test_file_exists(args.pytorch_dir, f)]
    for f in missing:
        print(f"[WARN] skip missing test file: {f}", file=sys.stderr)
    return [f for f in files if f not in missing]


def select_files(args, category):
    if args.files:
        return list(dict.fromkeys(_resolve_test_file(f) for f in args.files))
    if args.files_from:
        return get_list_files(args, category)
    return get_issue_files(args, category)


@dataclass(frozen=True)
class Job:
    name: str  # log/xml file stem
    label: str
    cmd: list
    env: dict
    cwd: Path | None = None
    allow_empty: bool = False  # pytest exit code 5: nothing selected
    xml: Path | None = None
    setup: Callable[[dict, Any], AbstractContextManager[dict]] | None = None


def has_xdist_workers(tokens):
    return any(
        tok in XDIST_WORKER_OPTS
        or tok.startswith(XDIST_WORKER_EQ_PREFIXES)
        or re.fullmatch(r"-n\S+", tok)
        for tok in tokens
    )


def strip_xdist(addopts):
    """addopts tokens without the xdist worker options."""
    tokens, rest = shlex.split(addopts or ""), []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in XDIST_VALUE_OPTS:
            i += 2
            continue
        if tok in XDIST_FLAG_OPTS or tok.startswith(XDIST_EQ_PREFIXES):
            i += 1
            continue
        if re.fullmatch(r"-n\S+", tok):
            i += 1
            continue
        rest.append(tok)
        i += 1
    return rest


def _pop_pytest_addopts(env):
    """Return a copy of env without PYTEST_ADDOPTS and the original value.

    Passing caller options on the outer pytest CLI instead of via PYTEST_ADDOPTS
    keeps nested pytest subprocesses (e.g. test_testing.py, spincli/test_spin.py)
    from inheriting xdist/numactl options.
    """
    clean = dict(env)
    return clean, clean.pop("PYTEST_ADDOPTS", "")


def single_worker(env, gpus=None, timeout=600):
    """(env, pytest args) for one xdist worker that sees all of gpus.

    `gpus=None` keeps the caller's ZE_AFFINITY_MASK, so a single-card run uses
    the default device instead of pinning one.
    """
    env, addopts = _pop_pytest_addopts(env)
    rest = strip_xdist(addopts)
    if gpus is not None:
        env["ZE_AFFINITY_MASK"] = ",".join(gpus)
    return env, [*rest, "-n", "1", f"--timeout={timeout}", *XDIST_ARGS]


def worker_per_card(args, env, gpus):
    """(env, pytest args) for one xdist worker per GPU."""
    env, addopts = _pop_pytest_addopts(env)
    env["ZE_AFFINITY_MASK"] = ",".join(gpus)
    caller = shlex.split(addopts)
    if not args.gpus_given and has_xdist_workers(caller):
        return env, caller
    rest = strip_xdist(addopts)
    tx = [f"--tx=popen//env:ZE_AFFINITY_MASK={g}" for g in gpus]
    return env, [*rest, "--timeout=600", *XDIST_ARGS, "--dist=worksteal", *tx]


def _ensure_localhost_no_proxy(env):
    """Ensure localhost/127.0.0.1 bypass HTTP proxies for local rendezvous/servers."""
    if not any(
        env.get(k) for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY")
    ):
        return env
    env = dict(env)
    for key in ("no_proxy", "NO_PROXY"):
        items = [x.strip() for x in env.get(key, "").split(",") if x.strip()]
        for host in ("localhost", "127.0.0.1"):
            if host not in items:
                items.append(host)
        env[key] = ",".join(items)
    return env


_ONEAPI_ENV_CACHE: dict[str, str] | None = None


def _load_oneapi_env(env):
    """Source /opt/intel/oneapi/setvars.sh when icpx is missing from PATH."""
    global _ONEAPI_ENV_CACHE
    if (
        os.name == "nt"
        or shutil.which("icpx", path=env.get("PATH"))
        or not ONEAPI_SETVARS.is_file()
    ):
        return env
    if _ONEAPI_ENV_CACHE is None:
        proc = subprocess.run(
            [
                "bash",
                "-c",
                f'source "{ONEAPI_SETVARS}" --force >/dev/null 2>&1 && env -0',
            ],
            env=env,
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            _ONEAPI_ENV_CACHE = {}
        else:
            parsed = {}
            for entry in proc.stdout.decode("utf-8", errors="replace").split("\0"):
                if "=" in entry:
                    k, v = entry.split("=", 1)
                    parsed[k] = v
            _ONEAPI_ENV_CACHE = parsed
    if not _ONEAPI_ENV_CACHE:
        return env
    # Keep job-specific overrides (e.g. ZE_AFFINITY_MASK, PYTEST_ADDOPTS,
    # PYTHONPATH) while adopting oneAPI toolchain PATH/LD_LIBRARY_PATH/etc.
    merged = {**_ONEAPI_ENV_CACHE, **env}
    for path_var in ("PATH", "LD_LIBRARY_PATH", "CMAKE_PREFIX_PATH", "CPATH"):
        if oneapi_val := _ONEAPI_ENV_CACHE.get(path_var):
            cur_val = env.get(path_var, "")
            parts = [p for p in cur_val.split(os.pathsep) if p]
            seen = set(parts)
            extra_parts = [
                p for p in oneapi_val.split(os.pathsep) if p and p not in seen
            ]
            merged[path_var] = os.pathsep.join([*parts, *extra_parts])
    return merged


@contextmanager
def _noop_setup(env, _err):
    yield env


def _compose_setups(setups):
    """Chain multiple per-job setup context managers in order."""
    if not setups:
        return None
    if len(setups) == 1:
        return setups[0]

    @contextmanager
    def _setup(env, err):
        with ExitStack() as stack:
            cur_env = env
            for item in setups:
                cur_env = stack.enter_context(item(cur_env, err))
            yield cur_env

    return _setup


def _python_build_setup():
    """Ensure the `build` Python module is installed for wheel-building tests."""

    @contextmanager
    def _setup(env, err):
        if importlib.util.find_spec("build") is None:
            res = subprocess.run(
                [sys.executable, "-m", "pip", "install", "--quiet", "build"],
                env=env,
                stdout=err,
                stderr=err,
                text=True,
                check=False,
            )
            if res.returncode != 0:
                raise RuntimeError(
                    f"Failed to install Python 'build' package (rc={res.returncode})"
                )
        yield env

    return _setup


def _distributed_temp_dir_setup():
    """Provide TEMP_DIR with barrier/ and test_dir/ for distributed spawn tests."""

    @contextmanager
    def _setup(env, _err):
        existing = env.get("TEMP_DIR")
        if existing and (Path(existing) / "barrier").is_dir():
            yield env
            return
        tmp_dir = Path(tempfile.mkdtemp(prefix="dist_spawn_"))
        (tmp_dir / "barrier").mkdir()
        (tmp_dir / "test_dir").mkdir()
        try:
            yield {**env, "TEMP_DIR": str(tmp_dir)}
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return _setup


def _aot_cpp_ext_setup(pytorch_dir, test_file, use_ninja):
    """Build AOT C++ test extensions and synthesize test_cpp_extensions_aot_*.py."""

    @contextmanager
    def _setup(env, err):
        cpp_ext_dir = (pytorch_dir / "test" / "cpp_extensions").resolve()
        build_dir = cpp_ext_dir / "build"
        if build_dir.exists():
            shutil.rmtree(build_dir)

        build_env = {**env, "USE_NINJA": use_ninja}
        install_cmd = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-build-isolation",
            ".",
            "--root",
            "./install",
        ]
        build_targets = [
            (install_cmd, cpp_ext_dir),
            (install_cmd, cpp_ext_dir / "no_python_abi_suffix_test"),
        ]
        py_agn_dir = cpp_ext_dir / "python_agnostic_extension"
        if py_agn_dir.is_dir():
            wheel_cmd = [sys.executable, "-m", "build", "--wheel", "--no-isolation"]
            build_targets.append((wheel_cmd, py_agn_dir))

        for cmd, cwd in build_targets:
            if not cwd.is_dir():
                continue
            res = subprocess.run(
                cmd,
                cwd=cwd,
                env=build_env,
                stdout=err,
                stderr=err,
                text=True,
                check=False,
            )
            if res.returncode != 0:
                if cwd == py_agn_dir:
                    err.write(
                        f"\n[WARN] optional build failed in {cwd} (rc={res.returncode})\n"
                    )
                    continue
                raise RuntimeError(
                    f"AOT cpp_extensions build failed in {cwd} (rc={res.returncode})"
                )

        install_dirs = []
        for base in (cpp_ext_dir / "install", cpp_ext_dir / "no_python_abi_suffix_test" / "install"):
            if not base.is_dir():
                continue
            for root, dirs, _ in os.walk(base):
                for d in dirs:
                    if "-packages" in d:
                        install_dirs.append(os.path.join(root, d))
        if install_dirs:
            prev_pp = build_env.get("PYTHONPATH")
            build_env["PYTHONPATH"] = os.pathsep.join(
                [*install_dirs, *([prev_pp] if prev_pp else [])]
            )

        target_path = pytorch_dir / test_file
        copied = False
        if test_file != AOT_CPP_EXT_SOURCE:
            shutil.copyfile(pytorch_dir / AOT_CPP_EXT_SOURCE, target_path)
            copied = True
        try:
            yield build_env
        finally:
            if copied:
                target_path.unlink(missing_ok=True)

    return _setup


def file_jobs(args, env, files, extra, job_overrides=None):
    """One plain pytest run per file, from the current directory."""
    jobs = []
    for test_file in files:
        job_env, job_extra, setup = (
            job_overrides(test_file, env, extra)
            if job_overrides is not None
            else (env, extra, None)
        )
        name = test_file.replace("/", "_")
        xml = args.xml_dir / f"{args.ut_name}_{name}.xml"
        cmd = [
            sys.executable,
            "-m",
            "pytest",
            "-v",
            str(args.pytorch_dir / test_file),
            *job_extra,
            f"--junit-xml={xml}",
        ]
        jobs.append(Job(name, test_file, cmd, job_env, xml=xml, setup=setup))
    return jobs


SIGINT_GRACE_SECONDS = 15
_PY_FRAME_RE = re.compile(r'File "([^"]+)", line (\d+), in ([^\n]+)')


def dump_worker_stacks(proc):
    if os.name != "nt" and hasattr(signal, "SIGUSR1"):
        try:
            os.killpg(proc.pid, signal.SIGUSR1)
        except ProcessLookupError:
            return
        time.sleep(1)


def _extract_diag_location(trace_text):
    frames = _PY_FRAME_RE.findall(trace_text or "")
    if not frames:
        return "unknown frame"
    f0, l0, fn0 = frames[0]
    inner = f"{fn0.strip()} ({Path(f0.strip()).name}:{l0})"
    for fpath, lineno, func in frames:
        base = Path(fpath.strip()).name
        if base.startswith("test_") or func.strip().startswith("test_"):
            test_loc = f"{func.strip()} ({base}:{lineno})"
            if test_loc != inner:
                return f"{inner} <- {test_loc}"
            break
    return inner


def collect_hung_diags(diag_dir):
    """Read active worker `.diag` files left by in-flight/hung tests."""
    if diag_dir is None or not Path(diag_dir).is_dir():
        return []
    hung = []
    now = time.time()
    for path in sorted(Path(diag_dir).glob("*.diag")):
        try:
            raw = path.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if not raw:
            continue
        first, _, trace = raw.partition("\n")
        try:
            meta = json.loads(first)
        except ValueError:
            continue
        nodeid = meta.get("nodeid")
        if not nodeid:
            continue
        start = float(meta.get("start") or 0)
        hung.append(
            {
                "nodeid": nodeid,
                "worker": meta.get("worker") or path.stem,
                "elapsed": max(0.0, now - start) if start else 0.0,
                "location": _extract_diag_location(trace),
                "trace": trace.strip(),
            }
        )
    return hung


def _split_nodeid(nodeid, default_cls):
    parts = [p for p in (nodeid or "").split("::") if p]
    if not parts:
        return default_cls, "runner"
    mod = parts[0].removesuffix(".py").replace("\\", ".").replace("/", ".")
    if len(parts) == 1:
        return mod, "runner"
    if len(parts) == 2:
        return mod, parts[1]
    return f"{mod}.{'.'.join(parts[1:-1])}", parts[-1]


def interrupt_process_group(proc):
    if os.name != "nt":
        try:
            os.killpg(proc.pid, signal.SIGINT)
        except ProcessLookupError:
            pass
    else:
        proc.terminate()


def kill_process_group(proc):
    if os.name != "nt":
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    else:
        proc.kill()


def kill_diag_processes(diag_dir):
    """Kill any orphaned rank/helper processes tagged with `PYTEST_XPU_DIAG_DIR`."""
    if os.name == "nt" or diag_dir is None:
        return
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return
    needle = f"PYTEST_XPU_DIAG_DIR={diag_dir}\0".encode(
        "utf-8", errors="replace"
    )
    self_pid = os.getpid()
    self_pgid = os.getpgrp()
    sig = getattr(signal, "SIGKILL", signal.SIGTERM)
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == self_pid:
            continue
        try:
            raw = (entry / "environ").read_bytes()
        except OSError:
            continue
        if needle not in raw:
            continue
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


def _raise_signal_exit(signum, _frame):
    raise SystemExit(128 + signum)


def tee_stdout(pipe, out):
    try:
        for line in pipe:
            sys.stdout.write(line)
            sys.stdout.flush()
            out.write(line)
            out.flush()
    except (OSError, ValueError):
        pass


def ensure_error_xml(job, rc, timed_out, timeout, hung_cases=None):
    """Record a run that failed without any failing <testcase> in its JUnit XML."""
    if job.xml is None:
        return
    target = job.xml
    if target.is_file():
        try:
            root = ET.parse(target).getroot()
            if not hung_cases and any(
                case.find("failure") is not None or case.find("error") is not None
                for case in root.iter("testcase")
            ):
                return
            target = target.with_name(f"{target.stem}_runner.xml")
        except (OSError, ET.ParseError):
            pass
    if hung_cases:
        suite = ET.Element(
            "testsuite",
            name="upstream-ut-runner",
            tests=str(len(hung_cases)),
            errors=str(len(hung_cases)),
            failures="0",
            skipped="0",
        )
        for item in hung_cases:
            cls_name, test_name = _split_nodeid(item["nodeid"], job.name)
            case = ET.SubElement(
                suite, "testcase", classname=cls_name, name=test_name
            )
            msg = (
                f"TimeoutError: Test hung for {item['elapsed']:.0f}s "
                f"until --job-timeout ({timeout}s) at {item['location']}"
            )
            body = f"{item['trace']}\n{msg}".strip() if item.get("trace") else msg
            ET.SubElement(case, "error", message=msg).text = body
        ET.ElementTree(suite).write(target, encoding="utf-8", xml_declaration=True)
        return

    reason = (
        f"pytest timed out after {timeout}s" if timed_out else f"pytest exited {rc}"
    )
    msg_prefix = "TimeoutError" if timed_out else "RuntimeError"
    suite = ET.Element(
        "testsuite",
        name="upstream-ut-runner",
        tests="1",
        errors="1",
        failures="0",
        skipped="0",
    )
    case = ET.SubElement(suite, "testcase", classname=job.name, name="runner")
    msg = f"{msg_prefix}: {reason} ({job.label})"
    ET.SubElement(case, "error", message=msg).text = msg
    ET.ElementTree(suite).write(target, encoding="utf-8", xml_declaration=True)


def run_jobs(args, jobs):
    if args.dry_run:
        for job in jobs:
            cwd = f"(cd {job.cwd}) " if job.cwd else ""
            print(f"{cwd}{shlex.join(job.cmd)}")
        return 0

    start_all = time.monotonic()
    failed = 0
    job_timeout = args.job_timeout or None
    handled_signals = [
        sig
        for name in ("SIGTERM", "SIGHUP")
        if (sig := getattr(signal, name, None)) is not None
    ]
    prev_handlers = {
        sig: signal.signal(sig, _raise_signal_exit) for sig in handled_signals
    }
    try:
        for i, job in enumerate(jobs, 1):
            err_log = args.log_dir / f"{args.ut_name}_test_error_{job.name}.log"
            start = time.monotonic()
            timed_out = False
            hung_cases = []
            diag_dir = Path(tempfile.mkdtemp(prefix="pytest_xpu_diag_"))
            job_env = {**job.env, "PYTEST_XPU_DIAG_DIR": str(diag_dir)}
            print(f"::group::{job.label}", flush=True)
            try:
                with (
                    open(
                        args.log_dir / f"{args.ut_name}_test_{job.name}.log", "w"
                    ) as out,
                    open(err_log, "w") as err,
                ):
                    rc = 1
                    setup_cm = job.setup(job_env, err) if job.setup else _noop_setup(job_env, err)
                    try:
                        with setup_cm as run_env:
                            # Avoid `with Popen` and read stdout on a daemon thread so a
                            # child stuck in the GPU driver or holding stdout open never
                            # hangs the suite.
                            proc = subprocess.Popen(
                                job.cmd,
                                stdout=subprocess.PIPE,
                                stderr=err,
                                env=run_env,
                                cwd=job.cwd,
                                text=True,
                                start_new_session=(os.name != "nt"),
                            )
                            reader = threading.Thread(
                                target=tee_stdout, args=(proc.stdout, out), daemon=True
                            )
                            reader.start()
                            try:
                                try:
                                    rc = proc.wait(timeout=job_timeout)
                                except subprocess.TimeoutExpired:
                                    timed_out = True
                                    # Ask workers to dump current Python stacks to *.diag
                                    # and collect them before SIGINT unlinks active diags.
                                    dump_worker_stacks(proc)
                                    hung_cases = collect_hung_diags(diag_dir)
                                    # Send SIGINT first so pytest can flush partial JUnit XML.
                                    interrupt_process_group(proc)
                                    try:
                                        rc = proc.wait(timeout=SIGINT_GRACE_SECONDS)
                                    except subprocess.TimeoutExpired:
                                        kill_process_group(proc)
                                        kill_diag_processes(diag_dir)
                                        try:
                                            rc = proc.wait(timeout=60)
                                        except subprocess.TimeoutExpired:
                                            err.write(
                                                f"\nERROR: pid {proc.pid} did not exit after "
                                                "SIGKILL (uninterruptible); abandoned\n"
                                            )
                                            rc = -getattr(signal, "SIGKILL", 9)
                                    for item in hung_cases:
                                        err.write(
                                            f"\nHUNG CASE ({item['worker']}, "
                                            f"{item['elapsed']:.0f}s): {item['nodeid']} "
                                            f"at {item['location']}\n"
                                            f"{item['trace']}\n"
                                        )
                                    err.write(
                                        "\nERROR: killed after --job-timeout "
                                        f"{args.job_timeout}s\n"
                                    )
                            finally:
                                kill_process_group(proc)
                                kill_diag_processes(diag_dir)
                                try:
                                    proc.wait(timeout=5)
                                except subprocess.TimeoutExpired:
                                    pass
                            reader.join(timeout=5)
                            if proc.stdout is not None:
                                proc.stdout.close()
                    except Exception as exc:  # noqa: BLE001
                        err.write(f"\nERROR: job setup failed: {exc}\n")
                        rc = 2
                    if rc == 5 and job.allow_empty and not timed_out:
                        rc = 0
                    if timed_out or rc != 0:
                        err.write(job.label + "\n")
                        ensure_error_xml(
                            job, rc, timed_out, args.job_timeout, hung_cases
                        )
            finally:
                shutil.rmtree(diag_dir, ignore_errors=True)
            print("::endgroup::", flush=True)
            failed += bool(timed_out or rc != 0)
            status = "TIMEOUT" if timed_out else ("PASS" if rc == 0 else "FAIL")
            log(f"[{i}/{len(jobs)}] [{status}] {job.label} ({elapsed(start)})")
    finally:
        for sig, handler in prev_handlers.items():
            signal.signal(sig, handler)
    log(
        f"[SUMMARY] {args.ut_name}: {len(jobs)} runs, {len(jobs) - failed} passed, "
        f"{failed} failed in {elapsed(start_all)}"
    )
    return 1 if failed else 0


# ---------------------------------------------------------------- inductor

# Eager tests run through inductor
INDUCTOR_PART1 = [
    "test/test_modules.py",
    "test/test_ops.py",
    "test/test_ops_gradients.py",
    "test/test_torch.py",
]

# Inductor's own tests
INDUCTOR_PART2 = [
    "test/inductor/test_torchinductor.py",
    "test/inductor/test_torchinductor_opinfo.py",
    "test/inductor/test_aot_inductor.py",
    "test/inductor/test_cpu_select_algorithm.py",
]

INDUCTOR_ENV = {
    "BUILD_ENVIRONMENT": "linux-noble-xpu-n-py3.10-client",
    "TEST_CONFIG": "inductor_xpu",
    # Empty CI makes IS_CI false in common_utils
    "CI": "",
}

# run_test.py's pytest options, minus -x and unrestricted --reruns so real test
# failures and timeouts are never retried or hidden behind <rerun> XML tags.
INDUCTOR_PYTEST_ARGS = ["-vv", "-rfEX"]


def inductor_files(args):
    return args.files or INDUCTOR_PART1 + INDUCTOR_PART2


def inductor_jobs(args, env, files):
    env = {**env, **INDUCTOR_ENV}
    # Run from test/ like run_test.py does
    test_dir = (args.pytorch_dir / "test").resolve()
    xml_dir = args.xml_dir.resolve()
    jobs = []
    for test_file in files:
        part = 1 if test_file in INDUCTOR_PART1 else 2
        rel = test_file.removeprefix("test/")
        file_env = {**env, "PYTORCH_TEST_WITH_INDUCTOR": "1"} if part == 1 else env
        if test_file in ONEAPI_ENV_FILES and not args.dry_run:
            file_env = _load_oneapi_env(file_env)
        for marker in ("serial", "not serial"):
            name = f"part{part}_{rel.replace('/', '_')}"
            label = f"part{part} {test_file} -m '{marker}'"
            if marker == "serial":
                name += "_serial"
                label += " on the default GPU"
                job_env, extra = single_worker(file_env)
            else:
                job_env, extra = worker_per_card(args, file_env, args.gpus)
            xml = xml_dir / f"{args.ut_name}_{name}.xml"
            cmd = [
                sys.executable,
                "-m",
                "pytest",
                rel,
                "-m",
                marker,
                *INDUCTOR_PYTEST_ARGS,
                *extra,
                f"--junit-xml={xml}",
            ]
            jobs.append(
                Job(name, label, cmd, job_env, test_dir, allow_empty=True, xml=xml)
            )
    return jobs


# ---------------------------------------------------------------- distributed

DISTRIBUTED_ENV = {
    "BACKEND": "xccl",
    "USE_CCL_V2": "1",
}

# Above MultiProcessTestCase's own timeouts, so pytest-timeout doesn't orphan ranks
DISTRIBUTED_TIMEOUT = 1800


def distributed_files(args):
    return select_files(args, "distributed")


# Keep 4-GPU group selection synchronized with test/xpu/run_distributed.py.
def distributed_gpus(gpus):
    """The largest contiguous run of complete 4-GPU groups (0-3, 4-7, ...) in gpus,
    cut to a power-of-two number of groups."""
    bad = [g for g in gpus if not (g.isascii() and g.isdigit())]
    if bad:
        raise RuntimeError(f"distributed needs integer GPU ids, got {','.join(bad)}")
    ids = {int(g) for g in gpus}
    groups = sorted(
        {i // 4 for i in ids if all(i // 4 * 4 + k in ids for k in range(4))}
    )
    best, run = [], []
    for group in groups:
        run = run + [group] if run and group == run[-1] + 1 else [group]
        if len(run) > len(best):
            best = run
    if best:
        best = best[: 1 << (len(best).bit_length() - 1)]
    return [str(g) for group in best for g in range(group * 4, group * 4 + 4)]


def distributed_jobs(args, env, files):
    gpus = distributed_gpus(args.gpus)
    if not gpus:
        raise RuntimeError(
            "distributed needs a complete 4-GPU group (0-3, 4-7, ...), "
            f"got {','.join(args.gpus)}"
        )
    print(
        f"Distributed GPUs: {','.join(gpus)} (from {','.join(args.gpus)})",
        file=sys.stderr,
    )
    # Each test spawns WORLD_SIZE ranks over all GPUs
    env, extra = single_worker(
        _ensure_localhost_no_proxy(
            {**env, **DISTRIBUTED_ENV, "WORLD_SIZE": str(len(gpus))}
        ),
        gpus,
        DISTRIBUTED_TIMEOUT,
    )
    pipelining = (args.pytorch_dir / "test" / "distributed" / "pipelining").resolve()
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (env.get("PYTHONPATH"), str(pipelining)) if p
    )
    if venv := env.get("VENV_ROOT"):
        env["PATH"] = f"{venv}/bin/libfabric{os.pathsep}{env['PATH']}"
    if not args.dry_run:
        out = subprocess.run(
            [
                sys.executable,
                "-c",
                "import torch;print(torch.distributed.is_xccl_available())",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        if out.lower() in ("false", "0"):
            raise RuntimeError("XCCL is not enabled")

    jobs = []
    for test_file in files:
        backends = DISTRIBUTED_MULTI_BACKEND_FILES.get(test_file)
        if not backends:
            jobs.extend(file_jobs(args, env, [test_file], extra))
            continue
        base_name = test_file.replace("/", "_")
        for idx, backend in enumerate(backends):
            name = base_name if idx == 0 else f"{base_name}_{backend}"
            label = f"{test_file} (BACKEND={backend})"
            xml = args.xml_dir / f"{args.ut_name}_{name}.xml"
            job_env = {**env, "BACKEND": backend}
            cmd = [
                sys.executable,
                "-m",
                "pytest",
                "-v",
                str(args.pytorch_dir / test_file),
                *extra,
                f"--junit-xml={xml}",
            ]
            jobs.append(
                Job(
                    name,
                    label,
                    cmd,
                    job_env,
                    xml=xml,
                    setup=_distributed_temp_dir_setup(),
                )
            )
    return jobs


# ---------------------------------------------------------------- default


def default_files(args):
    return select_files(args, "default")


def default_jobs(args, env, files):
    multi_env, multi_extra = worker_per_card(args, env, args.gpus)
    single_env, single_extra = single_worker(
        env, [args.gpus[0]] if args.gpus_given else None
    )

    def _default_override(test_file, _base_env, _base_extra):
        if test_file in SINGLE_WORKER_FILES:
            job_env, job_extra = single_env, single_extra
        else:
            job_env, job_extra = multi_env, multi_extra
        if test_file in ONEAPI_ENV_FILES and not args.dry_run:
            job_env = _load_oneapi_env(job_env)
        setups = []
        if test_file in PYTHON_BUILD_FILES:
            setups.append(_python_build_setup())
        if test_file in AOT_CPP_EXT_TARGETS or test_file == AOT_CPP_EXT_SOURCE:
            use_ninja = AOT_CPP_EXT_TARGETS.get(test_file, "1")
            job_env = {**job_env, "USE_NINJA": use_ninja}
            setups.append(_aot_cpp_ext_setup(args.pytorch_dir, test_file, use_ninja))
        return job_env, job_extra, _compose_setups(setups)

    return file_jobs(
        args, multi_env, files, multi_extra, job_overrides=_default_override
    )


# ---------------------------------------------------------------- main

CATEGORIES = {
    "inductor": (inductor_files, inductor_jobs),
    "distributed": (distributed_files, distributed_jobs),
    "default": (default_files, default_jobs),
}


def split_gpus(spec):
    return list(dict.fromkeys(g.strip() for g in (spec or "").split(",") if g.strip()))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("category", choices=list(CATEGORIES))
    parser.add_argument(
        "--ut-name", help="log/xml name prefix (default: upstream_<category>)"
    )
    parser.add_argument(
        "--pytorch-dir",
        type=Path,
        default=Path("pytorch"),
        help="PyTorch source checkout",
    )
    parser.add_argument("--log-dir", type=Path, help="default: ut_log/<ut-name>")
    parser.add_argument(
        "--xml-dir",
        type=Path,
        default=Path("ut_log"),
        help="junit xml dir",
    )
    parser.add_argument(
        "--gpus",
        help=(
            "comma-separated GPU ids (default: $ZE_AFFINITY_MASK, else 0; "
            "distributed: else 0-7)"
        ),
    )
    parser.add_argument(
        "--files",
        nargs="+",
        help="test files instead of the default/issue list",
    )
    parser.add_argument(
        "--files-from",
        type=Path,
        help="default/distributed: file listing test files (one per line) instead of the issue list",
    )
    parser.add_argument(
        "--job-timeout",
        type=int,
        default=int(os.environ.get("UPSTREAM_UT_JOB_TIMEOUT", "14400")),
        help=(
            "seconds before one pytest run is killed and the suite moves on "
            "(0 disables; default: 14400)"
        ),
    )
    parser.add_argument(
        "--repo", default="intel/torch-xpu-ops", help="owner/repo of the tracking issue"
    )
    parser.add_argument("--issue", type=int, default=5205, help="tracking issue number")
    parser.add_argument(
        "--list", action="store_true", help="print the test file list and exit"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="print what would run and exit"
    )
    args = parser.parse_args(argv)

    if args.job_timeout < 0:
        parser.error("--job-timeout must be >= 0")
    args.ut_name = args.ut_name or f"upstream_{args.category}"
    args.log_dir = args.log_dir or Path("ut_log") / args.ut_name
    args.gpus_given = args.gpus is not None
    if args.gpus_given:
        # Dedupe so each GPU gets exactly one worker
        args.gpus = split_gpus(args.gpus)
        if not args.gpus:
            parser.error("--gpus has no GPU ids")
    else:
        default_gpus = "0,1,2,3,4,5,6,7" if args.category == "distributed" else "0"
        args.gpus = split_gpus(os.environ.get("ZE_AFFINITY_MASK")) or split_gpus(
            default_gpus
        )
    return args


def main():
    args = parse_args()
    get_files, get_jobs = CATEGORIES[args.category]
    try:
        files = get_files(args)
        if args.list:
            print("\n".join(files))
            return 0
        args.log_dir.mkdir(parents=True, exist_ok=True)
        args.xml_dir.mkdir(parents=True, exist_ok=True)
        jobs = get_jobs(args, {**os.environ, **COMMON_ENV}, files)
        return run_jobs(args, jobs)
    except Exception as e:  # noqa: BLE001
        print(f"[ERROR] {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
