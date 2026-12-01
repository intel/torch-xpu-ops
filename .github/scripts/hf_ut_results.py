#!/usr/bin/env python3
"""Crash-resilient test runner, checker, and UT-style reporter for Accelerate & Transformers CI.

Subcommands (matching ut_results.py & ut_launcher.py conventions):
    run              Run test files/batches in isolated process groups, capturing all failures & file crashes
    mark-shard-crash Synthesize shard-crash metadata/XML when a job step fails or times out before completion
    check            Compare a shard's JUnit/crash outputs against known failures and emit verdict + CSVs
    summary          Aggregate all expected shards (plus GitHub job statuses) into one UT-style Markdown report
    patch-hf-hub     Patch installed huggingface_hub with HTTP 429 rate-limit backoff and Xet bypass

Standard library only: safe to invoke even if Python dependencies failed to install in a crashed container.
"""

from __future__ import annotations

import argparse
import ast
import glob
import importlib.util
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

NO_TESTS_COLLECTED = 5  # pytest.ExitCode.NO_TESTS_COLLECTED
STOP_GRACE_SECONDS = 60
REPORT_ROW_LIMIT = 100
IN_GITHUB_ACTIONS = os.environ.get("GITHUB_ACTIONS") == "true"
SCRIPT_DIR = Path(__file__).resolve().parent
CHECK_TRANSFORMERS_FILE = SCRIPT_DIR / "check-transformers.py"

ERROR_TYPES = (
    "RuntimeError",
    "ValueError",
    "TypeError",
    "AttributeError",
    "KeyError",
    "IndexError",
    "ImportError",
    "ModuleNotFoundError",
    "AssertionError",
    "Exception",
    "OSError",
    "Failed",
    "TimeoutError",
    "asyncio.TimeoutError",
    "FileNotFoundError",
    "PermissionError",
    "NotImplementedError",
)

STATUS_PRIORITY = {
    "passed": 0,
    "failed": 1,
    "error": 2,
    "skipped": 3,
}

ACCELERATE_KNOWN_FAILURES: dict[str, dict[str, dict]] = {}


def status_rank(status: str) -> int:
    return STATUS_PRIORITY.get(status, len(STATUS_PRIORITY))


def normalize(value: str | None) -> str:
    return " ".join(str(value or "").split())


def md_escape(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ").strip()


def md_row(values: list[str]) -> str:
    return "| " + " | ".join(md_escape(v) for v in values) + " |"


def md_table(header: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
        *(md_row(r) for r in rows),
    ]


def md_details(summary: str, body: list[str], *, open_by_default: bool = False) -> list[str]:
    tag = "<details open>" if open_by_default else "<details>"
    return [tag, f"<summary>{summary}</summary>", "", *body, "", "</details>"]


def fmt_duration(seconds: float) -> str:
    total = max(0, int(seconds))
    minutes, secs = divmod(total, 60)
    if minutes >= 60:
        return f"{minutes // 60}h{minutes % 60:02d}m{secs:02d}s"
    return f"{minutes}m{secs:02d}s"


def read_lines(path: Path) -> list[str]:
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8", errors="replace")
    return [line.rstrip() for line in text.splitlines() if line.strip()]


def write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")


def write_pipe_csv(path: Path, rows: list[list[str]]) -> None:
    write_lines(path, [md_row(r) for r in rows])


def read_pipe_csv(path: Path) -> list[list[str]]:
    parsed: list[list[str]] = []
    for line in read_lines(path):
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            stripped = stripped[1:-1]
        cells = [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", stripped)]
        parsed.append(cells)
    return parsed


def read_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        key, sep, value = raw.partition("=")
        if sep:
            values[key.strip()] = value.strip()
    return values


def write_env_file(path: Path, values: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{k}={v}" for k, v in values.items()]
    write_lines(path, lines)


def load_known_failures(suite: str, baseline_file: Path | None = None) -> dict[str, dict[str, dict]]:
    if suite == "accelerate" and baseline_file is None:
        return ACCELERATE_KNOWN_FAILURES
    target = baseline_file or CHECK_TRANSFORMERS_FILE
    if not target.is_file():
        return {}
    tree = ast.parse(target.read_text(encoding="utf-8"), filename=str(target))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "failing_cases":
                    raw = ast.literal_eval(node.value)
                    return {
                        cls: {name: (meta or {}) for name, meta in cases.items()}
                        for cls, cases in raw.items()
                    }
    return {}


def extract_case_message(elem: ET.Element | None) -> str:
    if elem is None:
        return ""
    full_text = (elem.get("message") or "") + "\n" + (elem.text or "")
    messages: list[str] = []
    for line in full_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        cleaned = re.sub(r"^E\s+", "", stripped)
        for error_type in ERROR_TYPES:
            if cleaned.startswith(error_type + ": "):
                msg = f"{error_type}: {cleaned[len(error_type) + 2:]}"
                if msg not in messages:
                    messages.append(msg)
                break
    if messages:
        return " ; ".join(messages)[:300]
    for line in full_text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped[:300]
    return ""


def iter_testsuites(path: Path):
    root = ET.parse(path).getroot()
    if root.tag == "testsuite":
        yield root
    else:
        yield from root.iter("testsuite")


def write_crash_xml(
    path: Path,
    *,
    classname: str,
    name: str,
    message: str,
    details: str = "",
    crash_type: str = "crash",
    file_attr: str = "",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = f"{message}\n{details}".strip() if details else message
    file_part = f" file={quoteattr(file_attr)}" if file_attr else ""
    path.write_text(
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<testsuites><testsuite name="pytest" errors="1" failures="0" skipped="0" tests="1">'
        f"<testcase classname={quoteattr(classname)} name={quoteattr(name)}{file_part} time=\"0\">"
        f"<error type={quoteattr(crash_type)} message={quoteattr(message)}>{escape(body)}</error>"
        "</testcase></testsuite></testsuites>\n",
        encoding="utf-8",
    )


# --------------------------------------------------------------------------- #
# Subcommand: run (isolated process-group test runner with crash isolation)
# --------------------------------------------------------------------------- #


@dataclass
class BatchExecution:
    label: str
    files: list[str]
    returncode: int
    status: str  # passed / failed / crash / timeout / empty
    duration: float
    tests: int = 0
    passed: int = 0
    skipped: int = 0
    failed: int = 0
    message: str = ""


def discover_test_files(work_dir: Path, targets: list[str], ignores: list[str]) -> list[str]:
    ignore_norm = {Path(ig).as_posix().rstrip("/") for ig in ignores}

    def is_ignored(rel: str) -> bool:
        if rel in ignore_norm:
            return True
        return any(rel.startswith(ig + "/") for ig in ignore_norm)

    found: list[str] = []
    seen: set[str] = set()
    for target in targets:
        candidate = work_dir / target
        matches: list[Path] = []
        if candidate.is_file():
            matches = [candidate]
        elif candidate.is_dir():
            matches = sorted(candidate.rglob("test_*.py"))
        else:
            matches = sorted(Path(p) for p in glob.glob(str(candidate), recursive=True))
        for m in matches:
            if not m.is_file() or m.suffix != ".py":
                continue
            rel = m.resolve().relative_to(work_dir.resolve()).as_posix()
            if not is_ignored(rel) and rel not in seen:
                seen.add(rel)
                found.append(rel)
    return found


def _signal_group(proc: subprocess.Popen, sig: int | None) -> None:
    if os.name == "nt" or sig is None:
        proc.kill()
        return
    try:
        os.killpg(proc.pid, sig)
    except ProcessLookupError:
        pass


def _run_Streaming_process(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    log_path: Path,
    timeout: float,
) -> tuple[int, bool, str]:
    """Run cmd in its own process group, teeing output to console and log_path."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        start_new_session=(os.name != "nt"),
    )
    previous = {}
    if os.name != "nt":
        def forward(signum, _frame):
            _signal_group(proc, signum)
            raise SystemExit(128 + signum)

        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            previous[sig] = signal.signal(sig, forward)

    deadline = time.monotonic() + timeout if timeout and timeout > 0 else None
    timed_out = False
    tail_lines: list[str] = []
    try:
        with log_path.open("w", encoding="utf-8") as log_file:
            assert proc.stdout is not None
            # Poll stdout line-by-line while checking deadline in a helper thread if needed.
            import threading

            watchdog_stop = threading.Event()

            def watchdog():
                nonlocal timed_out
                if deadline is None:
                    return
                remaining = deadline - time.monotonic()
                if remaining > 0 and watchdog_stop.wait(remaining):
                    return
                if proc.poll() is None:
                    timed_out = True
                    print(f"\n[TIMEOUT] Exceeded {timeout}s, sending SIGINT to process group...", flush=True)
                    _signal_group(proc, getattr(signal, "SIGINT", None))
                    if not watchdog_stop.wait(STOP_GRACE_SECONDS) and proc.poll() is None:
                        print("[TIMEOUT] Grace period expired, sending SIGKILL to process group...", flush=True)
                        _signal_group(proc, getattr(signal, "SIGKILL", None))

            watcher = threading.Thread(target=watchdog, daemon=True)
            watcher.start()
            try:
                for line in proc.stdout:
                    sys.stdout.write(line)
                    log_file.write(line)
                    stripped = line.rstrip()
                    if stripped:
                        tail_lines.append(stripped)
                        if len(tail_lines) > 25:
                            tail_lines.pop(0)
            finally:
                rc = proc.wait()
                watchdog_stop.set()
                watcher.join(timeout=2.0)
        return rc, timed_out, "\n".join(tail_lines[-15:])
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def inspect_junit_xml(xml_path: Path) -> tuple[bool, int, int, int, int, bool]:
    """Return (valid, tests, passed, skipped, failed_or_err, has_worker_crash)."""
    if not xml_path.is_file():
        return False, 0, 0, 0, 0, False
    try:
        suites = list(iter_testsuites(xml_path))
    except (ET.ParseError, OSError):
        return False, 0, 0, 0, 0, False
    if not suites:
        return False, 0, 0, 0, 0, False
    tests = passed = skipped = failed_or_err = 0
    has_worker_crash = False
    for suite in suites:
        for case in suite.iter("testcase"):
            if not case.get("name") and not case.get("classname"):
                continue
            tests += 1
            outcome = next((c for c in case if c.tag in ("failure", "error", "skipped")), None)
            if outcome is None:
                passed += 1
            elif outcome.tag == "skipped":
                skipped += 1
            else:
                failed_or_err += 1
                raw = (outcome.get("message") or "") + "\n" + (outcome.text or "")
                if "crashed while running" in raw or "maximum crashed workers" in raw:
                    has_worker_crash = True
    return True, tests, passed, skipped, failed_or_err, has_worker_crash


def detect_anomaly(
    rc: int,
    timed_out: bool,
    xml_valid: bool,
    failed_or_err: int,
    log_tail: str,
) -> tuple[str, str] | None:
    """Return (crash_kind, reason) if the pytest invocation crashed or lost results."""
    if timed_out:
        return "timeout", "exceeded timeout and was terminated"
    if rc < 0:
        sig_num = -rc
        try:
            sig_name = signal.Signals(sig_num).name
        except ValueError:
            sig_name = f"SIG{sig_num}"
        return "file_crash", f"killed by signal {sig_num} ({sig_name})"
    if rc == NO_TESTS_COLLECTED:
        return None
    if not xml_valid:
        return "file_crash", f"exited with code {rc} without generating valid JUnit XML"
    if "INTERNALERROR>" in log_tail or "maximum crashed workers reached" in log_tail:
        return "file_crash", f"pytest/xdist internal error (exit code {rc})"
    if rc not in (0, 1):
        return "file_crash", f"exited with unexpected pytest exit code {rc}"
    if rc != 0 and failed_or_err == 0:
        return "file_crash", f"exited with code {rc} but recorded 0 failed cases in JUnit XML"
    return None


def cmd_run(args: argparse.Namespace) -> int:
    work_dir = args.work_dir.resolve()
    data_dir = args.data_dir.resolve()
    junit_dir = data_dir / "junit"
    logs_dir = data_dir / "logs"
    junit_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    all_files = discover_test_files(work_dir, args.targets, args.ignore)
    if args.num_shards > 1:
        if not (0 <= args.shard_id < args.num_shards):
            print(f"[ERROR] Invalid shard-id {args.shard_id} for num-shards {args.num_shards}", file=sys.stderr)
            return 2
        files = all_files[args.shard_id :: args.num_shards]
    else:
        files = all_files

    meta_path = data_dir / "hf_meta.env"
    meta: dict[str, object] = {
        "SUITE": args.suite,
        "CATEGORY": args.category,
        "RUNNER": args.runner or os.environ.get("RUNNER_NAME", ""),
        "STATUS": "running",
        "EXPECTED_FILES": len(files),
        "COMPLETED_FILES": 0,
        "FILE_CRASHES": 0,
    }
    write_env_file(meta_path, meta)

    if not files:
        msg = f"Shard {args.category} discovered 0 test files under {args.targets}"
        print(f"[ERROR] {msg}", file=sys.stderr)
        write_crash_xml(
            junit_dir / f"{args.category}.shard_crash.xml",
            classname="shard_crash",
            name=args.category,
            message=msg,
            crash_type="shard_crash",
        )
        meta["STATUS"] = "shard_crash"
        write_env_file(meta_path, meta)
        return 1

    # Child env: remove PYTEST_ADDOPTS so nested subprocess pytest calls inside tests never spawn xdist gateways.
    base_env = dict(os.environ)
    base_env.pop("PYTEST_ADDOPTS", None)

    serial_set = {Path(p).as_posix() for p in args.serial_files}
    serial_files = [f for f in files if f in serial_set]
    parallel_files = [f for f in files if f not in serial_set]

    extra_xdist_args = shlex.split(args.pytest_extra_args or "")
    batch_size = max(1, args.batch_size)

    executions: list[BatchExecution] = []
    completed_files = 0
    file_crashes = 0
    start_all = time.monotonic()

    def build_pytest_cmd(target_files: list[str], xml_file: Path, *, serial: bool, report_tag: str = "") -> list[str]:
        cmd = [sys.executable, "-m", "pytest"]
        if serial or not extra_xdist_args:
            cmd += ["-p", "no:xdist", "--timeout", str(args.case_timeout), "--timeout_method=thread", "-rsf"]
        else:
            cmd += [
                "--timeout",
                str(args.case_timeout),
                "--timeout_method=thread",
                "--max-worker-restart",
                "64",
                "--dist",
                args.dist_mode,
                "-rsf",
                "--only-rerun",
                "crashed.*while.*running",
                "--reruns",
                "2",
                *extra_xdist_args,
            ]
        if args.make_reports and report_tag:
            cmd.append(f"--make-reports={report_tag}")
        cmd.append(f"--junit-xml={xml_file}")
        if args.k:
            cmd += ["-k", args.k]
        cmd += target_files
        return cmd

    def execute_unit(
        target_files: list[str],
        stem: str,
        *,
        serial: bool,
        allow_isolate: bool,
    ) -> None:
        nonlocal completed_files, file_crashes
        label = target_files[0] if len(target_files) == 1 else f"{stem} ({len(target_files)} files)"
        xml_file = junit_dir / f"{args.category}.{stem}.xml"
        crash_xml = junit_dir / f"{args.category}.{stem}.crash.xml"
        log_file = logs_dir / f"{args.category}.{stem}.log"
        for stale in (xml_file, crash_xml):
            stale.unlink(missing_ok=True)

        timeout_sec = args.file_timeout if len(target_files) == 1 else max(args.file_timeout, args.batch_timeout)
        report_tag = f"{args.make_reports}/{stem}" if args.make_reports else ""
        cmd = build_pytest_cmd(target_files, xml_file, serial=serial, report_tag=report_tag)

        if IN_GITHUB_ACTIONS:
            print(f"::group::[{args.category}] {label}", flush=True)
        print(f"[RUN] {label}", flush=True)
        t0 = time.monotonic()
        rc, timed_out, log_tail = _run_Streaming_process(
            cmd, cwd=work_dir, env=base_env, log_path=log_file, timeout=timeout_sec
        )
        dur = time.monotonic() - t0
        if IN_GITHUB_ACTIONS:
            print("::endgroup::", flush=True)

        xml_valid, tests, passed, skipped, failed_or_err, _ = inspect_junit_xml(xml_file)
        anomaly = detect_anomaly(rc, timed_out, xml_valid, failed_or_err, log_tail)

        if anomaly is not None and len(target_files) > 1 and allow_isolate:
            kind, reason = anomaly
            print(
                f"[BATCH CRASH] {label} hit {kind} ({reason}); isolating {len(target_files)} files one-by-one...",
                flush=True,
            )
            xml_file.unlink(missing_ok=True)
            for single in target_files:
                mod_stem = single.removesuffix(".py").replace("/", ".")
                execute_unit([single], mod_stem, serial=serial, allow_isolate=False)
            return

        if anomaly is not None:
            kind, reason = anomaly
            target_name = target_files[0]
            module_name = target_name.removesuffix(".py").replace("/", ".")
            msg = f"{'Timeout' if kind == 'timeout' else 'Crash'}: {target_name} {reason}"
            print(f"[{kind.upper()}] {msg}", flush=True)
            # Replace opaque single-item collection-failure XML (rc=2) so crash_xml carries the real traceback once.
            if xml_valid and rc == 2 and tests == 1 and passed == 0 and skipped == 0:
                xml_file.unlink(missing_ok=True)
                tests = failed_or_err = 0
            write_crash_xml(
                crash_xml,
                classname="file_crash",
                name=module_name,
                message=msg,
                details=log_tail,
                crash_type=kind,
                file_attr=target_name,
            )
            file_crashes += 1
            completed_files += len(target_files)
            executions.append(
                BatchExecution(
                    label=target_name,
                    files=target_files,
                    returncode=rc if rc != 0 else 1,
                    status="timeout" if kind == "timeout" else "crash",
                    duration=dur,
                    tests=tests + 1,
                    passed=passed,
                    skipped=skipped,
                    failed=failed_or_err + 1,
                    message=msg,
                )
            )
        else:
            status = "empty" if rc == NO_TESTS_COLLECTED else ("passed" if rc == 0 and failed_or_err == 0 else "failed")
            if rc == NO_TESTS_COLLECTED:
                xml_file.unlink(missing_ok=True)
            completed_files += len(target_files)
            executions.append(
                BatchExecution(
                    label=label,
                    files=target_files,
                    returncode=0 if rc in (0, NO_TESTS_COLLECTED) and failed_or_err == 0 else 1,
                    status=status,
                    duration=dur,
                    tests=tests,
                    passed=passed,
                    skipped=skipped,
                    failed=failed_or_err,
                )
            )
            print(
                f"[{status.upper()}] {label}: {tests} tests, {passed} passed, "
                f"{skipped} skipped, {failed_or_err} failed ({fmt_duration(dur)})",
                flush=True,
            )

        meta["COMPLETED_FILES"] = completed_files
        meta["FILE_CRASHES"] = file_crashes
        write_env_file(meta_path, meta)

    for sf in serial_files:
        mod_stem = sf.removesuffix(".py").replace("/", ".")
        execute_unit([sf], mod_stem, serial=True, allow_isolate=False)

    if batch_size == 1:
        for pf in parallel_files:
            mod_stem = pf.removesuffix(".py").replace("/", ".")
            execute_unit([pf], mod_stem, serial=False, allow_isolate=False)
    else:
        for idx in range(0, len(parallel_files), batch_size):
            chunk = parallel_files[idx : idx + batch_size]
            batch_idx = (idx // batch_size) + 1
            stem = chunk[0].removesuffix(".py").replace("/", ".") if len(chunk) == 1 else f"batch_{batch_idx:03d}"
            execute_unit(chunk, stem, serial=False, allow_isolate=True)

    total_elapsed = time.monotonic() - start_all
    meta["STATUS"] = "completed"
    meta["DURATION_SEC"] = round(total_elapsed, 2)
    write_env_file(meta_path, meta)

    (data_dir / "file_results.json").write_text(
        json.dumps([e.__dict__ for e in executions], indent=2),
        encoding="utf-8",
    )

    total_tests = sum(e.tests for e in executions)
    total_passed = sum(e.passed for e in executions)
    total_skipped = sum(e.skipped for e in executions)
    total_failed = sum(e.failed for e in executions)
    print(
        f"[SUMMARY] {args.category}: {completed_files}/{len(files)} files, "
        f"{total_tests} cases ({total_passed} passed, {total_skipped} skipped, "
        f"{total_failed} failed, {file_crashes} file crashes) in {fmt_duration(total_elapsed)}",
        flush=True,
    )

    if args.summary:
        crashed_execs = [e for e in executions if e.status in ("crash", "timeout")]
        lines = [
            f"### {args.category} Execution",
            "",
            f"`{completed_files}/{len(files)}` files in `{fmt_duration(total_elapsed)}` | "
            f"`{total_tests}` cases: `{total_passed}` passed, `{total_skipped}` skipped, "
            f"`{total_failed}` failed, `{file_crashes}` file crashes",
        ]
        if crashed_execs:
            lines += [
                "",
                *md_table(
                    ["File", "Status", "Time", "Message"],
                    [[f"`{e.label}`", e.status.upper(), fmt_duration(e.duration), e.message] for e in crashed_execs],
                ),
            ]
        summary_path = Path(args.summary)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with summary_path.open("a", encoding="utf-8") as sf:
            sf.write("\n".join(lines) + "\n\n")

    if args.exit_zero:
        return 0
    return 1 if (file_crashes > 0 or total_failed > 0) else 0


# --------------------------------------------------------------------------- #
# Subcommand: mark-shard-crash (called in `if: always()` step before upload)
# --------------------------------------------------------------------------- #


def cmd_mark_shard_crash(args: argparse.Namespace) -> int:
    data_dir = args.data_dir.resolve()
    junit_dir = data_dir / "junit"
    meta_path = data_dir / "hf_meta.env"
    meta = read_env_file(meta_path)
    status = meta.get("STATUS", "")
    xmls = sorted(junit_dir.glob("*.xml")) if junit_dir.is_dir() else []

    if status == "completed" and xmls:
        return 0

    reason = args.reason or (
        f"Shard '{args.category}' did not complete cleanly "
        f"(recorded status={status or 'not_started'}, xml_files={len(xmls)})"
    )
    print(f"::error::{reason}", flush=True)
    meta.setdefault("SUITE", args.suite)
    meta.setdefault("CATEGORY", args.category)
    meta.setdefault("RUNNER", args.runner or os.environ.get("RUNNER_NAME", ""))
    meta["STATUS"] = "shard_crash"
    meta["CRASH_REASON"] = reason
    write_env_file(meta_path, meta)

    crash_xml = junit_dir / f"{args.category}.shard_crash.xml"
    if not crash_xml.is_file():
        write_crash_xml(
            crash_xml,
            classname="shard_crash",
            name=args.category,
            message=f"Shard crash: {reason}",
            crash_type="shard_crash",
        )
    return 0


# --------------------------------------------------------------------------- #
# Subcommand: check (evaluate shard data against known failures + crash rules)
# --------------------------------------------------------------------------- #


@dataclass
class CaseRecord:
    category: str
    classname: str
    name: str
    status: str  # passed / skipped / failed / error
    message: str = ""
    file: str = ""
    crash_kind: str = ""  # "", "shard_crash", "file_crash", "timeout", "collection_error", "worker_crash"


def extract_xpu_ops(search_dirs: list[Path], default_category: str) -> list[list[str]]:
    ops_found: set[tuple[str, str, str]] = set()
    not_impl_re = re.compile(r"NotImplementedError:.*The operator '([^']+)' is not.*for the XPU device")
    fallback_re = re.compile(r"UserWarning:.*The operator '([^']+)' on the XPU backend")
    for root in search_dirs:
        if not root.is_dir():
            continue
        for log_file in sorted(root.rglob("*")):
            if not log_file.is_file() or log_file.suffix not in (".txt", ".log"):
                continue
            text = log_file.read_text(encoding="utf-8", errors="replace")
            for m in not_impl_re.finditer(text):
                ops_found.add((default_category, m.group(1), "not implemented"))
            for m in fallback_re.finditer(text):
                ops_found.add((default_category, m.group(1), "CPU fallback"))
    return [[cat, f"`{op}`", kind] for cat, op, kind in sorted(ops_found)]


def parse_jobs_json(jobs_json_path: Path | None) -> dict[str, dict[str, str]]:
    """Map shard/job name -> {conclusion, status, failed_step, runner_name, html_url}.

    Handles both a single JSON object and concatenated `gh api --paginate` pages.
    """
    if not jobs_json_path or not jobs_json_path.is_file():
        return {}
    try:
        raw = jobs_json_path.read_text(encoding="utf-8").strip()
    except OSError:
        return {}
    if not raw:
        return {}
    decoder = json.JSONDecoder()
    jobs: list[dict] = []
    idx = 0
    while idx < len(raw):
        while idx < len(raw) and raw[idx].isspace():
            idx += 1
        if idx >= len(raw):
            break
        try:
            payload, idx = decoder.raw_decode(raw, idx)
        except json.JSONDecodeError:
            break
        if isinstance(payload, dict):
            jobs.extend(payload.get("jobs") or [])
        elif isinstance(payload, list):
            jobs.extend(payload)
    info: dict[str, dict[str, str]] = {}
    for j in jobs:
        jname = str(j.get("name", ""))
        failed_steps = [
            s.get("name", "")
            for s in (j.get("steps") or [])
            if s.get("conclusion") in ("failure", "timed_out", "cancelled")
        ]
        entry = {
            "job_name": jname,
            "status": str(j.get("status") or ""),
            "conclusion": str(j.get("conclusion") or ""),
            "failed_step": failed_steps[0] if failed_steps else "",
            "runner_name": str(j.get("runner_name") or ""),
            "html_url": str(j.get("html_url") or ""),
        }
        info[jname] = entry
        # Match matrix names like "tests (tests_models_0, ...)" -> key "tests_models_0"
        if m := re.match(r"^tests\s*\(\s*([^,)]+)", jname):
            info[m.group(1).strip()] = entry
        elif jname == "tests":
            info["accelerate"] = entry
    return info


def check_one_category(
    *,
    suite: str,
    category: str,
    os_name: str,
    member_dirs: list[Path],
    known_map: dict[str, dict[str, dict]],
    out_cat_dir: Path,
    job_info: dict[str, str] | None = None,
) -> bool:
    out_cat_dir.mkdir(parents=True, exist_ok=True)
    crashes: list[list[str]] = []  # [Category, Scope, Target, Status, Message]

    if not member_dirs:
        detail = ""
        if job_info:
            concl = job_info.get("conclusion") or job_info.get("status") or "unknown"
            fstep = job_info.get("failed_step")
            detail = f" (job={concl}{f', step={fstep}' if fstep else ''})"
        msg = f"Shard '{category}' produced no data artifact{detail}"
        crashes.append([category, "shard", category, "shard_crash", msg])

    latest_meta: dict[str, str] = {}
    xml_files: list[Path] = []
    log_dirs: list[Path] = []
    for d in member_dirs:
        meta_file = next(iter(sorted(d.rglob("hf_meta.env"))), None)
        if meta_file:
            latest_meta = read_env_file(meta_file)
        xml_files.extend(sorted(d.rglob("*.xml")))
        log_dirs.append(d)

    if member_dirs and latest_meta.get("STATUS") != "completed":
        reason = latest_meta.get("CRASH_REASON") or (
            f"Shard '{category}' status is '{latest_meta.get('STATUS', 'missing')}' "
            f"(completed {latest_meta.get('COMPLETED_FILES', '0')}/{latest_meta.get('EXPECTED_FILES', '?')} files)"
        )
        crashes.append([category, "shard", category, "shard_crash", reason])

    best_cases: dict[tuple[str, str, str], CaseRecord] = {}
    unreadable_xmls = 0
    for xf in xml_files:
        is_crash_marker = xf.name.endswith(".crash.xml") or xf.name.endswith(".shard_crash.xml")
        try:
            suites = list(iter_testsuites(xf))
        except (ET.ParseError, OSError) as exc:
            unreadable_xmls += 1
            crashes.append([category, "file", xf.name, "corrupt_xml", f"Corrupt JUnit XML {xf.name}: {exc}"])
            continue

        for st in suites:
            for tc in st.iter("testcase"):
                cls = normalize(tc.get("classname"))
                name = normalize(tc.get("name"))
                file_attr = normalize(tc.get("file"))
                if not cls and not name:
                    continue
                outcome = next((c for c in tc if c.tag in ("failure", "error", "skipped")), None)
                status = (
                    {"failure": "failed", "error": "error", "skipped": "skipped"}.get(outcome.tag, "passed")
                    if outcome is not None
                    else "passed"
                )
                msg = extract_case_message(outcome) if status in ("failed", "error") else ""
                crash_kind = ""
                if cls == "shard_crash" or xf.name.endswith(".shard_crash.xml"):
                    crash_kind = "shard_crash"
                elif is_crash_marker or cls == "file_crash":
                    crash_kind = (outcome.get("type") if outcome is not None else "") or "file_crash"
                elif status == "error" and not cls:
                    crash_kind = "collection_error"
                elif status in ("failed", "error") and (
                    "crashed while running" in msg or "maximum crashed workers" in msg
                ):
                    crash_kind = "worker_crash"

                rec = CaseRecord(
                    category=category,
                    classname=cls,
                    name=name,
                    status=status,
                    message=msg,
                    file=file_attr,
                    crash_kind=crash_kind,
                )
                # Crash markers are never masked by deduplication; normal cases keep best outcome across reruns.
                key = (cls, name, crash_kind or "")
                prev = best_cases.get(key)
                if prev is None or (not crash_kind and status_rank(rec.status) < status_rank(prev.status)):
                    best_cases[key] = rec

    records = [r for r in best_cases.values() if r.crash_kind != "shard_crash"]
    if member_dirs and not records and not crashes:
        crashes.append(
            [category, "shard", category, "shard_crash", f"Shard '{category}' executed 0 test cases"]
        )

    new_failures: list[list[str]] = []  # [Category, Class name, Test name, Status, Message]
    known_failures: list[list[str]] = []  # [Category, Class name, Test name, Status, CUDA, Message, Link]
    flakies: list[list[str]] = []  # [Category, Class name, Test name, Status, Message, Link]
    new_passes: list[list[str]] = []  # [Category, Class name, Test name, Link]
    all_failures: list[list[str]] = []  # [Category, Class name, Test name, Status, Bucket, Message]

    passed_count = skipped_count = 0
    seen_crash_targets = {(r[1], r[2], r[3]) for r in crashes}

    for rec in sorted(records, key=lambda r: (r.classname, r.name)):
        if rec.crash_kind:
            scope = "file" if rec.crash_kind in ("file_crash", "timeout", "collection_error") else "worker"
            target = rec.file or (f"{rec.classname}::{rec.name}" if rec.classname else rec.name)
            sig = (scope, target, rec.crash_kind)
            if sig not in seen_crash_targets:
                seen_crash_targets.add(sig)
                crashes.append([category, scope, target, rec.crash_kind, rec.message or "Test runner crash"])
            new_failures.append([category, rec.classname or "<file>", rec.name, rec.crash_kind, rec.message])
            all_failures.append([category, rec.classname or "<file>", rec.name, rec.status, rec.crash_kind, rec.message])
            continue

        meta_entry = known_map.get(rec.classname, {}).get(rec.name)
        is_known = meta_entry is not None
        is_flaky = bool(meta_entry and meta_entry.get("flaky"))
        cuda_status = str(meta_entry.get("cuda", "")) if meta_entry else ""
        raw_link = str(meta_entry.get("link", "")) if meta_entry else ""
        link = f"[link]({raw_link})" if raw_link else "-"

        if rec.status == "passed":
            passed_count += 1
            if is_flaky:
                flakies.append([category, rec.classname, rec.name, "passed", "", link])
            elif is_known:
                new_passes.append([category, rec.classname, rec.name, link])
        elif rec.status == "skipped":
            skipped_count += 1
        else:
            if is_flaky:
                flakies.append([category, rec.classname, rec.name, rec.status, rec.message, link])
                all_failures.append([category, rec.classname, rec.name, rec.status, "flaky", rec.message])
            elif is_known:
                known_failures.append([category, rec.classname, rec.name, rec.status, cuda_status, rec.message, link])
                all_failures.append([category, rec.classname, rec.name, rec.status, "known_failure", rec.message])
            else:
                new_failures.append([category, rec.classname, rec.name, rec.status, rec.message])
                all_failures.append([category, rec.classname, rec.name, rec.status, "new_failure", rec.message])

    # Ensure shard-level crashes also count as failures so nothing can pass on a dead shard
    for cr in crashes:
        if cr[3] in ("shard_crash", "corrupt_xml"):
            all_failures.append([category, f"<{cr[1]}>", cr[2], "error", cr[3], cr[4]])

    total_cases = len(records)
    has_shard_crash = any(cr[3] in ("shard_crash", "corrupt_xml") for cr in crashes)
    passed_verdict = (
        not has_shard_crash
        and len(crashes) == 0
        and len(new_failures) == 0
        and total_cases > 0
        and unreadable_xmls == 0
    )
    verdict_status = (
        "shard_crash"
        if has_shard_crash
        else ("passed" if passed_verdict else "failed")
    )

    ops_rows = extract_xpu_ops(log_dirs, category)

    verdict = {
        "suite": suite,
        "os": os_name,
        "category": category,
        "runner": latest_meta.get("RUNNER", ""),
        "attempt": int(os.environ.get("GITHUB_RUN_ATTEMPT") or 1),
        "total": total_cases,
        "passed_cases": passed_count,
        "skipped_cases": skipped_count,
        "known": len(known_failures),
        "flaky": len(flakies),
        "new": len(new_failures),
        "crashes": len(crashes),
        "new_passes": len(new_passes),
        "passed": passed_verdict,
        "status": verdict_status,
    }

    (out_cat_dir / "verdict.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    write_pipe_csv(out_cat_dir / "crashes.csv", crashes)
    write_lines(out_cat_dir / "new_failures.txt", [f"{r[0]},{r[1]},{r[2]}" for r in new_failures])
    write_pipe_csv(out_cat_dir / "new_failures.csv", new_failures)
    write_pipe_csv(out_cat_dir / "known_failures.csv", known_failures)
    write_pipe_csv(out_cat_dir / "flakies.csv", flakies)
    write_pipe_csv(out_cat_dir / "new_passes.csv", new_passes)
    write_pipe_csv(out_cat_dir / "all_failures.csv", all_failures)
    write_pipe_csv(out_cat_dir / "ops.csv", ops_rows)

    mark = "✅ PASSED" if passed_verdict else ("💥 SHARD CRASH" if has_shard_crash else "❌ FAILED")
    print(
        f"[{mark}] {category}: total={total_cases}, passed={passed_count}, skipped={skipped_count}, "
        f"known={len(known_failures)}, flaky={len(flakies)}, new_failures={len(new_failures)}, "
        f"crashes={len(crashes)}, new_passes={len(new_passes)}",
        flush=True,
    )
    if crashes:
        for cr in crashes:
            print(f"  [CRASH] {cr[1]} {cr[2]} ({cr[3]}): {cr[4]}", flush=True)
    if new_failures:
        for nf in new_failures[:30]:
            print(f"  [NEW FAIL] {nf[1]}::{nf[2]} ({nf[3]}) -> {nf[4]}", flush=True)

    return passed_verdict


def cmd_check(args: argparse.Namespace) -> int:
    data_root = args.data.resolve()
    out_root = args.out.resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    known_map = load_known_failures(args.suite, args.baseline)
    jobs_map = parse_jobs_json(args.jobs_json)

    by_cat: dict[str, list[Path]] = defaultdict(list)
    if data_root.is_dir():
        meta_files = sorted(data_root.rglob("hf_meta.env"))
        if meta_files:
            for mf in meta_files:
                meta = read_env_file(mf)
                cat = meta.get("CATEGORY") or args.category or "unknown"
                by_cat[cat].append(mf.parent)
        elif args.category and list(data_root.rglob("*.xml")):
            by_cat[args.category].append(data_root)

    categories = list(dict.fromkeys([*(args.expected_shards or []), *sorted(by_cat.keys())]))
    if not categories and args.category:
        categories = [args.category]

    if not categories:
        print("::error::No shard data or expected shards provided to check", file=sys.stderr)
        return 1

    all_ok = True
    for cat in categories:
        ok = check_one_category(
            suite=args.suite,
            category=cat,
            os_name=args.platform,
            member_dirs=by_cat.get(cat, []),
            known_map=known_map,
            out_cat_dir=out_root / cat,
            job_info=jobs_map.get(cat),
        )
        all_ok = all_ok and ok

    if args.summary:
        # Also render per-job UT report block if requested
        tmp_rep = out_root / "_job_report"
        render_summary_report(
            suite=args.suite,
            checks_dir=out_root,
            out_dir=tmp_rep,
            expected_shards=categories,
            os_name=args.platform,
            jobs_map=jobs_map,
            env_dir=None,
        )
        summary_file = Path(args.summary)
        summary_file.parent.mkdir(parents=True, exist_ok=True)
        with summary_file.open("a", encoding="utf-8") as sf:
            sf.write((tmp_rep / "ut_report.md").read_text(encoding="utf-8") + "\n")

    return 0 if all_ok else 1


# --------------------------------------------------------------------------- #
# Subcommand: summary (UT-style Markdown report across all shards)
# --------------------------------------------------------------------------- #


def _fold_section(
    title: str,
    header: list[str],
    rows: list[list[str]],
    *,
    open_when_nonempty: bool = False,
    limit: int | None = REPORT_ROW_LIMIT,
) -> list[str]:
    shown = rows[:limit] if limit is not None else rows
    body = md_table(header, shown) if shown else ["_None_"]
    if limit is not None and len(shown) < len(rows):
        body += ["", f"… and {len(rows) - len(shown)} more in the report artifact."]
    return [
        "",
        *md_details(
            f"{title} ({len(rows)})",
            body,
            open_by_default=(open_when_nonempty and len(rows) > 0),
        ),
    ]


def render_summary_report(
    *,
    suite: str,
    checks_dir: Path,
    out_dir: Path,
    expected_shards: list[str],
    os_name: str,
    jobs_map: dict[str, dict[str, str]],
    env_dir: Path | None,
) -> bool:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pick latest attempt per category
    best: dict[str, tuple[int, dict, Path]] = {}
    if checks_dir.is_dir():
        for vf in sorted(checks_dir.rglob("verdict.json")):
            try:
                verdict = json.loads(vf.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            cat = str(verdict.get("category", ""))
            if not cat:
                continue
            attempt = int(verdict.get("attempt") or 0)
            if cat not in best or attempt >= best[cat][0]:
                best[cat] = (attempt, verdict, vf.parent)

    ordered_cats = list(dict.fromkeys([*expected_shards, *sorted(best.keys())]))

    summary_rows: list[list[str]] = []
    merged_crashes: list[list[str]] = []
    merged_new: list[list[str]] = []
    merged_known: list[list[str]] = []
    merged_flakies: list[list[str]] = []
    merged_passes: list[list[str]] = []
    merged_all_failures: list[list[str]] = []
    merged_ops: list[list[str]] = []

    tot_cases = tot_passed = tot_skipped = tot_known = tot_new = tot_crashes = tot_passes = 0
    overall_ok = bool(ordered_cats)

    for cat in ordered_cats:
        jinfo = jobs_map.get(cat)
        if cat not in best:
            overall_ok = False
            concl = (jinfo.get("conclusion") or jinfo.get("status") or "missing") if jinfo else "missing"
            fstep = jinfo.get("failed_step", "") if jinfo else ""
            msg = (
                f"Shard '{cat}' produced no check report "
                f"(job status={concl}{f', failed step={fstep}' if fstep else ''})"
            )
            merged_crashes.append([os_name, cat, "shard", cat, "shard_crash", msg])
            merged_all_failures.append([os_name, cat, "<shard>", cat, "error", "shard_crash", msg])
            tot_crashes += 1
            summary_rows.append([os_name, cat, "0", "0", "0", "0", "0", "1", "0", "💥 shard_crash"])
            continue

        _, verdict, cat_dir = best[cat]
        cat_os = str(verdict.get("os") or os_name)
        crashes = read_pipe_csv(cat_dir / "crashes.csv")
        new_rows = read_pipe_csv(cat_dir / "new_failures.csv")
        known_rows = read_pipe_csv(cat_dir / "known_failures.csv")
        flaky_rows = read_pipe_csv(cat_dir / "flakies.csv")
        pass_rows = read_pipe_csv(cat_dir / "new_passes.csv")
        all_fail_rows = read_pipe_csv(cat_dir / "all_failures.csv")
        ops_rows = read_pipe_csv(cat_dir / "ops.csv")

        # Enrich shard_crash messages with the exact failed GitHub Actions step when available
        if jinfo and jinfo.get("failed_step"):
            fstep = jinfo["failed_step"]
            for cr in crashes:
                if cr[3] == "shard_crash" and fstep not in cr[4]:
                    cr[4] = f"{cr[4]} (failed step: {fstep})"

        # Also cross-check GitHub job conclusion if the job crashed after check or was cancelled
        status_str = str(verdict.get("status") or ("passed" if verdict.get("passed") else "failed"))
        cat_ok = bool(verdict.get("passed"))
        if jinfo and jinfo.get("conclusion") in ("cancelled", "timed_out"):
            cat_ok = False
            status_str = "shard_crash"
            concl = jinfo["conclusion"]
            fstep = jinfo.get("failed_step", "")
            msg = f"Shard job ended with '{concl}'{f' at step {fstep}' if fstep else ''}"
            crashes.append([cat, "shard", cat, concl, msg])

        overall_ok = overall_ok and cat_ok

        n_total = int(verdict.get("total", 0))
        n_passed = int(verdict.get("passed_cases", 0))
        n_skipped = int(verdict.get("skipped_cases", 0))
        n_known = len(known_rows)
        n_new = len(new_rows)
        n_crashes = len(crashes)
        n_passes = len(pass_rows)

        tot_cases += n_total
        tot_passed += n_passed
        tot_skipped += n_skipped
        tot_known += n_known
        tot_new += n_new
        tot_crashes += n_crashes
        tot_passes += n_passes

        mark = {
            "passed": "✅ passed",
            "failed": "❌ failed",
            "shard_crash": "💥 shard_crash",
            "skipped": "⏭️ skipped",
        }.get(status_str, f"❌ {status_str}")

        summary_rows.append(
            [
                cat_os,
                cat,
                str(n_total),
                str(n_passed),
                str(n_skipped),
                str(n_known),
                str(n_new),
                str(n_crashes),
                str(n_passes),
                mark,
            ]
        )

        merged_crashes.extend([[cat_os, *r] for r in crashes])
        merged_new.extend([[cat_os, *r] for r in new_rows])
        merged_known.extend([[cat_os, *r] for r in known_rows])
        merged_flakies.extend([[cat_os, *r] for r in flaky_rows])
        merged_passes.extend([[cat_os, *r] for r in pass_rows])
        merged_all_failures.extend([[cat_os, *r] for r in all_fail_rows])
        merged_ops.extend(ops_rows)

    if len(summary_rows) > 1:
        grand_mark = "✅ passed" if overall_ok else "❌ failed"
        summary_rows.append(
            [
                "**Total**",
                f"**{len(ordered_cats)} shards**",
                f"**{tot_cases}**",
                f"**{tot_passed}**",
                f"**{tot_skipped}**",
                f"**{tot_known}**",
                f"**{tot_new}**",
                f"**{tot_crashes}**",
                f"**{tot_passes}**",
                f"**{grand_mark}**",
            ]
        )

    title_prefix = suite.capitalize()
    summary_header = [
        "OS",
        "Category",
        "Total cases",
        "Passed",
        "Skipped",
        "Known failures",
        "New failures",
        "Crashes",
        "New passes",
        "Result",
    ]

    report_lines = [
        f"## {title_prefix} UT Report",
        "",
        "### Summary",
        "",
        *(md_table(summary_header, summary_rows) if summary_rows else ["_No shard verdicts found._"]),
    ]

    report_lines += _fold_section(
        "Shard & file crashes",
        ["OS", "Category", "Scope", "Target", "Status", "Message"],
        merged_crashes,
        open_when_nonempty=True,
    )
    report_lines += _fold_section(
        "New failures",
        ["OS", "Category", "Class name", "Test name", "Status", "Message"],
        merged_new,
        open_when_nonempty=True,
    )
    report_lines += _fold_section(
        "Known failures",
        ["OS", "Category", "Class name", "Test name", "Status", "CUDA Status", "Message", "Issue"],
        merged_known,
    )
    if merged_flakies:
        report_lines += _fold_section(
            "Flaky tests",
            ["OS", "Category", "Class name", "Test name", "Status", "Message", "Issue"],
            merged_flakies,
        )
    report_lines += _fold_section(
        "New passes",
        ["OS", "Category", "Class name", "Test name", "Issue"],
        merged_passes,
    )

    # Deduplicate ops rows across shards
    uniq_ops: list[list[str]] = []
    seen_ops: set[tuple[str, ...]] = set()
    for r in merged_ops:
        t = tuple(r)
        if t not in seen_ops:
            seen_ops.add(t)
            uniq_ops.append(r)
    if uniq_ops:
        report_lines += _fold_section(
            "Not implemented & CPU fallback XPU ops",
            ["Category", "Operator", "Status"],
            uniq_ops,
            limit=200,
        )

    if env_dir and env_dir.is_dir():
        env_files = sorted(env_dir.rglob("environment*.md"))
        if env_files:
            env_text = env_files[0].read_text(encoding="utf-8", errors="replace").strip().splitlines()
            report_lines += ["", *md_details("Environment", env_text)]

    write_lines(out_dir / "ut_report.md", report_lines)
    write_pipe_csv(out_dir / "crashes.csv", merged_crashes)
    write_pipe_csv(out_dir / "new_failures.csv", merged_new)
    write_pipe_csv(out_dir / "known_failures.csv", merged_known)
    write_pipe_csv(out_dir / "flakies.csv", merged_flakies)
    write_pipe_csv(out_dir / "new_passes.csv", merged_passes)
    write_pipe_csv(out_dir / "all_failures.csv", merged_all_failures)
    write_pipe_csv(out_dir / "ops.csv", uniq_ops)
    (out_dir / "verdict_summary.json").write_text(
        json.dumps(
            {
                "suite": suite,
                "passed": overall_ok,
                "expected_shards": expected_shards,
                "total_cases": tot_cases,
                "new_failures": tot_new,
                "crashes": tot_crashes,
                "known_failures": tot_known,
                "new_passes": tot_passes,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return overall_ok


def cmd_summary(args: argparse.Namespace) -> int:
    jobs_map = parse_jobs_json(args.jobs_json)
    ok = render_summary_report(
        suite=args.suite,
        checks_dir=args.checks.resolve(),
        out_dir=args.out.resolve(),
        expected_shards=args.expected_shards or [],
        os_name=args.platform,
        jobs_map=jobs_map,
        env_dir=args.env_dir.resolve() if args.env_dir else None,
    )
    return 0 if ok else 1


# --------------------------------------------------------------------------- #
# Subcommand: patch-hf-hub (HTTP 429 backoff + Xet metadata bypass)
# --------------------------------------------------------------------------- #

_HF_XET_PATCH_MARKER = "# TORCH_XPU_OPS_HF_DISABLE_XET_PATCH"
_HF_XET_PATCH = """
# TORCH_XPU_OPS_HF_DISABLE_XET_PATCH
_orig_parse_xet_file_data = parse_xet_file_data_from_response


def parse_xet_file_data_from_response(response, endpoint=None):
    if getattr(constants, "HF_HUB_DISABLE_XET", False):
        return None
    return _orig_parse_xet_file_data(response, endpoint=endpoint)
"""

_HF_HTTP_PATCH_MARKER = "# TORCH_XPU_OPS_HF_RATE_LIMIT_PATCH"
_HF_HTTP_PATCH = """
# TORCH_XPU_OPS_HF_RATE_LIMIT_PATCH
if hasattr(UniqueRequestIdAdapter, "send"):
    _orig_unique_adapter_send = UniqueRequestIdAdapter.send

    def _rate_limit_resilient_send(self, request, *args, **kwargs):
        url = getattr(request, "url", "") or ""
        method = (getattr(request, "method", "GET") or "GET").upper()
        if "huggingface.co" not in url or method not in ("GET", "HEAD"):
            return _orig_unique_adapter_send(self, request, *args, **kwargs)
        waits = (5.0, 10.0, 20.0, 35.0, 50.0, 60.0, 60.0)
        for idx, default_wait in enumerate(waits):
            resp = _orig_unique_adapter_send(self, request, *args, **kwargs)
            if resp.status_code != 429:
                return resp
            retry_after = resp.headers.get("Retry-After")
            wait = default_wait
            if retry_after is not None:
                try:
                    wait = min(max(float(retry_after), 1.0), 60.0)
                except ValueError:
                    pass
            logger.warning(
                f"HTTP 429 rate limit on {method} {url}; sleeping {wait:.1f}s before retry {idx + 1}/{len(waits)}"
            )
            time.sleep(wait)
        return _orig_unique_adapter_send(self, request, *args, **kwargs)

    UniqueRequestIdAdapter.send = _rate_limit_resilient_send
"""


def patch_hf_hub(hf_hub_dir: Path | None = None) -> list[Path]:
    if hf_hub_dir is None:
        spec = importlib.util.find_spec("huggingface_hub")
        if spec is None or spec.origin is None:
            raise RuntimeError("huggingface_hub is not installed in the current Python environment")
        hf_hub_dir = Path(spec.origin).resolve().parent

    patched: list[Path] = []
    xet_path = hf_hub_dir / "utils" / "_xet.py"
    if xet_path.is_file():
        src = xet_path.read_text(encoding="utf-8")
        if _HF_XET_PATCH_MARKER not in src and "def parse_xet_file_data_from_response" in src:
            xet_path.write_text(src.rstrip() + "\n" + _HF_XET_PATCH, encoding="utf-8")
            patched.append(xet_path)

    http_path = hf_hub_dir / "utils" / "_http.py"
    if http_path.is_file():
        src = http_path.read_text(encoding="utf-8")
        if _HF_HTTP_PATCH_MARKER not in src and "class UniqueRequestIdAdapter" in src:
            http_path.write_text(src.rstrip() + "\n" + _HF_HTTP_PATCH, encoding="utf-8")
            patched.append(http_path)

    return patched


def cmd_patch_hf_hub(args: argparse.Namespace) -> int:
    patched = patch_hf_hub(args.hf_hub_dir.resolve() if args.hf_hub_dir else None)
    for path in patched:
        print(f"Patched {path}")
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run test files/batches with file-crash isolation")
    run_p.add_argument("--suite", required=True, choices=("accelerate", "transformers"))
    run_p.add_argument("--category", required=True, help="Shard or suite category name")
    run_p.add_argument("--work-dir", required=True, type=Path, help="Checked-out repo root")
    run_p.add_argument("--data-dir", required=True, type=Path, help="Output HF-Data directory")
    run_p.add_argument("--targets", nargs="+", required=True, help="Test dirs, globs, or files")
    run_p.add_argument("--ignore", nargs="*", default=[], help="Relative paths to ignore")
    run_p.add_argument("--serial-files", nargs="*", default=[], help="Files to run without xdist")
    run_p.add_argument("--num-shards", type=int, default=1)
    run_p.add_argument("--shard-id", type=int, default=0)
    run_p.add_argument("--batch-size", type=int, default=1)
    run_p.add_argument("--dist-mode", default="loadscope", choices=("loadscope", "loadfile"))
    run_p.add_argument("--pytest-extra-args", default="")
    run_p.add_argument("-k", dest="k", default="")
    run_p.add_argument("--make-reports", default="")
    run_p.add_argument("--case-timeout", type=int, default=600)
    run_p.add_argument("--file-timeout", type=int, default=900)
    run_p.add_argument("--batch-timeout", type=int, default=2400)
    run_p.add_argument("--runner", default="")
    run_p.add_argument("--summary", default=os.environ.get("GITHUB_STEP_SUMMARY", ""))
    run_p.add_argument("--exit-zero", action="store_true")

    msc_p = sub.add_parser("mark-shard-crash", help="Ensure crashed/aborted shard leaves crash XML")
    msc_p.add_argument("--suite", required=True, choices=("accelerate", "transformers"))
    msc_p.add_argument("--category", required=True)
    msc_p.add_argument("--data-dir", required=True, type=Path)
    msc_p.add_argument("--runner", default="")
    msc_p.add_argument("--reason", default="")

    chk_p = sub.add_parser("check", help="Check shard JUnit & crash results against known baseline")
    chk_p.add_argument("--suite", required=True, choices=("accelerate", "transformers"))
    chk_p.add_argument("--category", default="")
    chk_p.add_argument("--data", required=True, type=Path)
    chk_p.add_argument("--out", required=True, type=Path)
    chk_p.add_argument("--expected-shards", nargs="*", default=[])
    chk_p.add_argument("--baseline", type=Path, default=None)
    chk_p.add_argument("--jobs-json", type=Path, default=None)
    chk_p.add_argument("--platform", default="linux")
    chk_p.add_argument("--summary", default="")

    sum_p = sub.add_parser("summary", help="Render UT-style Markdown report across all shards")
    sum_p.add_argument("--suite", required=True, choices=("accelerate", "transformers"))
    sum_p.add_argument("--checks", required=True, type=Path)
    sum_p.add_argument("--out", required=True, type=Path)
    sum_p.add_argument("--expected-shards", nargs="*", default=[])
    sum_p.add_argument("--jobs-json", type=Path, default=None)
    sum_p.add_argument("--env-dir", type=Path, default=None)
    sum_p.add_argument("--platform", default="linux")

    phf_p = sub.add_parser("patch-hf-hub", help="Patch huggingface_hub with 429 backoff and Xet bypass")
    phf_p.add_argument("--hf-hub-dir", type=Path, default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(line_buffering=True)
    args = build_parser().parse_args(argv)
    if args.command == "run":
        return cmd_run(args)
    if args.command == "mark-shard-crash":
        return cmd_mark_shard_crash(args)
    if args.command == "check":
        return cmd_check(args)
    if args.command == "patch-hf-hub":
        return cmd_patch_hf_hub(args)
    return cmd_summary(args)


if __name__ == "__main__":
    sys.exit(main())
