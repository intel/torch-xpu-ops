# Copyright 2020-2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Run UT groups from ut.yml in an already prepared environment.

Example: python run_ut.py --pytorch-root /work/pytorch inductor non-inductor
Use --dry-run to inspect commands. Child output is written directly to per-file
logs; follow a log with tail -f. PYTEST_ADDOPTS is inherited, with xdist flags
stripped automatically for single-process or multi-GPU distributed tasks.
Each file is killed after --file-timeout seconds and the run moves on.
Exit codes: 0 all passed, 1 test failures, 2 usage/config error, 3 runner
error, 130 interrupted. A file that fails without a failing case in its JUnit
(crash, timeout, missing file, no tests) gets a <name>_runner.xml error record.
"""

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
import traceback
import xml.etree.ElementTree as ET

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scope_defs import expand_scope_tokens, resolve_group_name  # noqa: E402


class ConfigLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in result:
                raise ValueError(f"Duplicate configuration key: {key!r}")
            result[key] = self.construct_object(value_node, deep=deep)
        return result


@dataclass
class Task:
    group: str
    repo: str
    path: str
    target: str
    cwd: Path
    command: list[str]
    log: Path
    junit: Path
    env: dict[str, str] | None = None
    allow_empty: bool = False


# PyTorch wrapper suites whose allocator/mode setup lives inside `if __name__ == "__main__":`.
MAIN_MODULE_TESTS = {
    ("pytorch", "test/test_xpu_expandable_segments.py"),
}
# Suites from upstream RUN_PARALLEL_BLOCKLIST that spawn/fork child processes and must not inherit xdist.
NO_XDIST_TESTS = {
    ("pytorch", "test/test_multiprocessing.py"),
    ("pytorch", "test/test_multiprocessing_spawn.py"),
}
_XDIST_VAL_OPTS = ("-n", "--numprocesses", "--maxprocesses", "--max-worker-restart", "--tx", "--dist")
_XDIST_FLAG_OPTS = (
    "-d",
    "--distload",
    "--disteach",
    "--distno",
    "--loadscope",
    "--loadfile",
    "--loadgroup",
    "--worksteal",
)


def require_mapping(value, label):
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    return value


def require_env_mapping(value, label):
    mapping = require_mapping(value, label)
    env = {}
    for key, val in mapping.items():
        if not isinstance(key, str) or not key or any(c in key for c in "=\r\n\0"):
            raise ValueError(f"Invalid env key in {label}: {key!r}")
        if not isinstance(val, (str, int, bool)):
            raise ValueError(f"Invalid env value for {key!r} in {label}: {val!r}")
        env[key] = str(val)
    return env


def resolve_scope_configs(scope_spec: str, benchmarks_dir: Path) -> list[tuple[str, Path]]:
    """Resolve `--test-scope` tokens (`p0`, `p0,p1`, `full`, `<comp>`, `acceptance/<comp>`) to `(label, ut.yml)`."""
    expanded = expand_scope_tokens(scope_spec, benchmarks_dir)
    is_full = scope_spec.strip().lower() == "full"
    configs: list[tuple[str, Path]] = []
    for _, label, sdir in expanded:
        cfg_path = sdir / "ut.yml"
        if not cfg_path.is_file():
            if is_full:
                continue
            raise FileNotFoundError(f"UT scope file not found for {label!r}: {cfg_path}")
        short_label = label.removeprefix("acceptance/")
        configs.append((short_label, cfg_path))
    if not configs:
        raise FileNotFoundError(f"No ut.yml files found for --test-scope {scope_spec!r}")
    return configs


def pytest_command():
    """Argv prefix for pytest.

    `python -m pytest` puts the working directory first on sys.path. PyTorch
    files run in the source checkout, so `import torch` loads that unbuilt
    tree instead of the installed wheel. The import fails, and the retry is
    rejected. The console script next to this interpreter does not add cwd.
    """
    name = "pytest.exe" if sys.platform == "win32" else "pytest"
    script = Path(sys.executable).with_name(name)
    if not script.is_file():
        raise FileNotFoundError(f"pytest for {sys.executable} was not found at {script}")
    return [str(script)]


def resolve_selected_groups(selected, groups):
    if not selected:
        return list(groups)
    resolved = []
    for name in selected:
        target = resolve_group_name(name, groups)
        if target is None:
            raise ValueError(f"Select distinct groups from: {', '.join(map(str, groups))}")
        if target not in resolved:
            resolved.append(target)
    return resolved


def build_plan(config, selected, roots, output, prefix, run_id, scope_tag=""):
    require_mapping(config, "Config")
    if set(config) != {"groups"}:
        raise ValueError("Config must contain only groups")
    groups = require_mapping(config["groups"], "groups")
    selected = resolve_selected_groups(selected, groups)
    tasks = []
    for group, repos in groups.items():
        if not isinstance(group, str) or not group or not all(c.isalnum() or c in "-_" for c in group):
            raise ValueError(f"Invalid group name: {group!r}")
        group_map = require_mapping(repos, group)
        group_env = require_env_mapping(group_map["env"], f"{group}.env") if "env" in group_map else {}
        for repo, files in group_map.items():
            if repo == "env":
                continue
            if repo not in roots:
                raise ValueError(f"Unknown repository: {repo!r}")
            root = roots[repo]
            for path, options in require_mapping(files, repo).items():
                if (
                    not isinstance(path, str)
                    or not path.endswith(".py")
                    or Path(path).is_absolute()
                    or ".." in Path(path).parts
                    or any(c in path for c in "\r\n\0:")
                ):
                    raise ValueError(f"Invalid test path: {path!r}")
                posix_path = Path(path).as_posix()
                if Path(posix_path).parts[:1] != ("test",) or len(Path(posix_path).parts) < 2:
                    raise ValueError(f"Test path must be under test/: {path!r}")
                cwd = root / "test"
                target = Path(posix_path).relative_to("test").as_posix()
                require_mapping(options, path)
                unknown = set(options) - {"skip", "select", "filter", "exclude", "env", "allow_empty"}
                if unknown:
                    raise ValueError(f"Unknown options for {path}: {unknown}")
                cases = options.get("skip", [])
                if not isinstance(cases, list) or any(
                    not isinstance(case, str) or not case.strip() or any(c in case for c in "\r\n\0") for case in cases
                ):
                    raise ValueError(f"Invalid skip cases for {path}")
                nodes = options.get("select", [])
                if (
                    not isinstance(nodes, list)
                    or len(set(nodes)) != len(nodes)
                    or any(
                        not isinstance(node, str) or not node.strip() or any(c in node for c in "\r\n\0")
                        for node in nodes
                    )
                ):
                    raise ValueError(f"Invalid select nodes for {path}")
                keyword = options.get("filter")
                if keyword is not None and (
                    not isinstance(keyword, str) or not keyword.strip() or any(c in keyword for c in "\r\n\0")
                ):
                    raise ValueError(f"Invalid filter expression for {path}")
                excludes = options.get("exclude", [])
                if not isinstance(excludes, list) or any(
                    not isinstance(pat, str) or not pat.strip() or any(c in pat for c in "\r\n\0") for pat in excludes
                ):
                    raise ValueError(f"Invalid exclude patterns for {path}")
                file_env = require_env_mapping(options["env"], f"{path}.env") if "env" in options else {}
                allow_empty = options.get("allow_empty", False)
                if not isinstance(allow_empty, bool):
                    raise ValueError(f"Invalid allow_empty for {path}: {allow_empty!r}")
                if group not in selected:
                    continue
                if not (cwd / target).is_file():
                    # Reported per file at run time so the other files still run.
                    print(f"WARNING: test file does not exist: {cwd / target}", file=sys.stderr, flush=True)
                tag = f"{scope_tag}__" if scope_tag else ""
                name = f"{prefix}{tag}{group}__{repo}__{posix_path.replace('/', '__')}_{run_id}"
                junit = output / f"{name}.xml"
                use_main = (repo, posix_path) in MAIN_MODULE_TESTS
                if use_main and sys.platform == "win32":
                    allow_empty = True
                k_parts = []
                if use_main:
                    if nodes:
                        node_exprs = [
                            f"({' and '.join(n.split('::'))})" if "::" in n else n
                            for n in nodes
                        ]
                        k_parts.append("(" + " or ".join(node_exprs) + ")")
                    command = [
                        sys.executable,
                        target,
                        "--use-pytest",
                        "-p",
                        "no:xdist",
                        f"--rootdir={root}",
                        f"--junit-xml={junit}",
                        "-o",
                        "junit_family=xunit1",
                    ]
                else:
                    targets = [f"{target}::{node}" for node in nodes] if nodes else [target]
                    extra_pytest = ["-p", "no:xdist"] if (repo, posix_path) in NO_XDIST_TESTS else []
                    command = pytest_command() + extra_pytest + targets + [f"--rootdir={root}", f"--junit-xml={junit}"]
                if keyword is not None:
                    k_parts.append(f"({keyword})" if (excludes or len(k_parts) > 0) else keyword)
                if excludes:
                    k_parts.extend(f"not ({pat})" for pat in excludes)
                if k_parts:
                    command += ["-k", " and ".join(k_parts)]
                command += [f"--deselect={posix_path}::{case}" for case in cases]
                merged_env = {**group_env, **file_env}
                if use_main or (repo, posix_path) in NO_XDIST_TESTS:
                    merged_env.setdefault("__STRIP_XDIST__", "1")
                if repo == "pytorch" and posix_path.startswith("test/inductor/test_cutlass"):
                    sycl_tla_dir = roots["pytorch"] / "third_party" / "sycl-tla"
                    if "TORCHINDUCTOR_CUTLASS_DIR" not in os.environ and (sycl_tla_dir / "python").is_dir():
                        merged_env.setdefault("TORCHINDUCTOR_CUTLASS_DIR", str(sycl_tla_dir.resolve()))
                if "distributed" in group or "distributed/" in posix_path:
                    pipelining = str((roots["pytorch"] / "test/distributed/pipelining").resolve())
                    merged_env.setdefault("__DISTRIBUTED_PIPELINING__", pipelining)
                    merged_env.setdefault("__DISTRIBUTED_SERIAL__", "1")
                if repo == "xpu_ops" and "dynamo/" in posix_path:
                    merged_env.setdefault("__PYTORCH_DYNAMO_TEST__", str((roots["pytorch"] / "test/dynamo").resolve()))
                tasks.append(
                    Task(
                        group,
                        repo,
                        posix_path,
                        target,
                        cwd,
                        command,
                        output / f"{name}.log",
                        junit,
                        merged_env or None,
                        allow_empty,
                    )
                )
    # Respect CLI group order, and YAML declaration order within each group.
    tasks.sort(key=lambda task: selected.index(task.group))
    if not tasks:
        raise ValueError("Selected groups contain no tests")
    return tasks


def run_task(task, file_timeout=None):
    started = time.monotonic()
    result = {**asdict(task), "status": "failed", "returncode": None}
    print(
        f"\n[{task.group}/{task.repo}] {task.path}\ncwd: {task.cwd}\n"
        f"command: {shlex.join(task.command)}\nlog: {task.log}",
        flush=True,
    )
    with task.log.open("w", encoding="utf-8") as log:
        if not (task.cwd / task.target).is_file():
            result["status"] = "missing"
            log.write(f"ERROR: test file does not exist: {task.cwd / task.target}\n")
        else:
            run_process(task, log, result, file_timeout)
    try:
        tree = ET.parse(task.junit).getroot()
        suites = [tree] if tree.tag == "testsuite" else tree.findall("testsuite")
        result["counts"] = {
            key: sum(int(suite.get(key, "0")) for suite in suites) for key in ("tests", "failures", "errors", "skipped")
        }
        result["failed_cases"] = failed_cases(tree, task.path)
        ran = result["counts"]["tests"] - result["counts"]["skipped"]
        if result["status"] == "passed" and result["returncode"] == 5 and task.allow_empty:
            pass
        elif result["status"] == "passed" and (
            (ran <= 0 and not task.allow_empty) or result["counts"]["failures"] or result["counts"]["errors"]
        ):
            result["status"] = "failed"
    except (OSError, ET.ParseError, ValueError) as error:
        if task.allow_empty and result["returncode"] in (0, 5):
            result["counts"] = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
            result["failed_cases"] = []
        else:
            result["error"] = f"JUnit report unavailable or invalid: {error}"
            if result["status"] == "passed":
                result["status"] = "failed"
    result["seconds"] = round(time.monotonic() - started, 3)
    # Exit codes other than 0/1 (crash, timeout, internal error) may leave later cases unrun.
    ok_codes = (0, 1, 5) if task.allow_empty else (0, 1)
    if result["status"] != "passed" and (not result.get("failed_cases") or result["returncode"] not in ok_codes):
        write_file_error(task, result)
    print(
        f"{result['status'].upper()} ({result['seconds']}s, exit={result['returncode']})",
        flush=True,
    )
    return result


def _strip_xdist_addopts(raw: str) -> str:
    tokens = shlex.split(raw)
    kept: list[str] = []
    idx = 0
    eq_prefixes = tuple(f"{o}=" for o in _XDIST_VAL_OPTS)
    while idx < len(tokens):
        tok = tokens[idx]
        if tok in _XDIST_VAL_OPTS:
            idx += 2
            continue
        if (
            tok in _XDIST_FLAG_OPTS
            or tok.startswith(eq_prefixes)
            or (tok.startswith("-n") and len(tok) > 2 and (tok[2:].isdigit() or tok[2:] == "auto"))
        ):
            idx += 1
            continue
        kept.append(tok)
        idx += 1
    return shlex.join(kept)


def run_process(task, log, result, file_timeout):
    # No `with Popen`: its exit waits forever on a child stuck in the GPU driver.
    proc_env = {**os.environ, "PYTHONUNBUFFERED": "1", **(task.env or {})}
    strip_xdist = bool(proc_env.pop("__STRIP_XDIST__", None))
    dist_serial = bool(proc_env.pop("__DISTRIBUTED_SERIAL__", None))
    if strip_xdist and proc_env.get("PYTEST_ADDOPTS"):
        proc_env["PYTEST_ADDOPTS"] = _strip_xdist_addopts(proc_env["PYTEST_ADDOPTS"])
    elif dist_serial and proc_env.get("PYTEST_ADDOPTS") and "--tx" in proc_env["PYTEST_ADDOPTS"]:
        # detect-devices.sh pins each xdist worker to a single GPU via --tx ...//env:ZE_AFFINITY_MASK=<id>;
        # multi-GPU distributed tests must run serially (-n 1) with all visible GPUs.
        cleaned = _strip_xdist_addopts(proc_env["PYTEST_ADDOPTS"]).replace("--timeout 600", "--timeout 1800")
        proc_env["PYTEST_ADDOPTS"] = f"{cleaned} -n 1".strip()
    pipelining = proc_env.pop("__DISTRIBUTED_PIPELINING__", None)
    if pipelining:
        proc_env["PYTHONPATH"] = os.pathsep.join(p for p in (proc_env.get("PYTHONPATH"), pipelining) if p)
        if venv := proc_env.get("VENV_ROOT"):
            proc_env["PATH"] = f"{venv}/bin/libfabric{os.pathsep}{proc_env.get('PATH', '')}"
    dynamo_test = proc_env.pop("__PYTORCH_DYNAMO_TEST__", None)
    if dynamo_test:
        proc_env["PYTHONPATH"] = os.pathsep.join(p for p in (proc_env.get("PYTHONPATH"), dynamo_test) if p)
    try:
        process = subprocess.Popen(
            task.command,
            cwd=task.cwd,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=proc_env,
            start_new_session=True,
        )
    except OSError as error:
        result["error"] = str(error)
        log.write(f"ERROR: {error}\n")
        return
    try:
        result["returncode"] = process.wait(timeout=file_timeout)
        ok_exit = process.returncode == 0 or (task.allow_empty and process.returncode == 5)
        result["status"] = "passed" if ok_exit else "failed"
    except subprocess.TimeoutExpired:
        result["returncode"] = kill_group(process, log)
        result["status"] = "timeout"
        log.write(f"\nERROR: killed after --file-timeout {file_timeout}s\n")
    except KeyboardInterrupt:
        result["returncode"] = kill_group(process, log)
        result["status"] = "interrupted"


def kill_group(process, log):
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        return process.wait(timeout=60)
    except subprocess.TimeoutExpired:
        log.write(f"\nERROR: pid {process.pid} did not exit after SIGKILL (uninterruptible); abandoned\n")
        return None


def show_tail(log, lines=50):
    """Echo the end of a failing file's log so CI consoles show the cause."""
    try:
        tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]
    except OSError:
        return
    print(f"----- last {len(tail)} lines of {log} -----", *tail, "-----", sep="\n", flush=True)


def failed_cases(tree, path):
    """Pytest node IDs (relative to the task root) of failed/errored cases."""
    nodes = []
    for case in tree.iter("testcase"):
        if case.find("failure") is None and case.find("error") is None:
            continue
        name = case.get("name", "")
        cls = case.get("classname", "").rsplit(".", 1)[-1]
        if not cls or not name:
            # Collection error (empty classname): rerun the whole file.
            nodes.append(path)
        elif cls == Path(path).stem:
            # Module-level test function: classname is the module path.
            nodes.append(f"{path}::{name}")
        else:
            nodes.append(f"{path}::{cls}::{name}")
    return list(dict.fromkeys(nodes))


def write_file_error(task, result):
    """Record a file that failed without any failed case in its JUnit.

    A crash, an interrupt, an internal pytest error or an empty run leaves no
    failing <testcase>, so check-ut.py and ut_result_check.sh, which only read
    JUnit, would not see it. Emit the shape pytest uses for a collection error
    (empty classname, dotted module name) so it is reported against the file.
    """
    module = task.path[:-3].replace("/", ".")
    reason = f"pytest exited {result['returncode']} ({result['status']})"
    if not task.junit.is_file():
        reason += ", no JUnit report (crashed or killed)"
    suite = ET.Element("testsuite", name="p0-runner", tests="1", errors="1", failures="0", skipped="0")
    case = ET.SubElement(suite, "testcase", classname="", name=module, time=str(result["seconds"]))
    ET.SubElement(case, "error", message=f"{reason}; see {task.log.name}").text = reason
    ET.ElementTree(suite).write(
        task.junit.with_name(task.junit.stem + "_runner.xml"), encoding="utf-8", xml_declaration=True
    )


def display_root(root):
    """Root relative to the CI workspace, like other categories' hints."""
    base = os.environ.get("GITHUB_WORKSPACE")
    if base:
        try:
            return str(Path(root).relative_to(Path(base).resolve()))
        except ValueError:
            pass
    return str(root)


def write_reproduce(path, tasks, results):
    """Reproduce hints, rewritten after every file.

    The File Path/Reproduce Command header is what ut_collect_evidence.py
    parses. Node IDs are relative to each repository root, so every root is
    listed and each failed case gets a ready-to-run command in its own root.
    """
    roots = {t.repo: t.cwd.parent for t in tasks}
    if not roots:
        path.write_text("No tests scheduled.\n", encoding="utf-8")
        return
    env = " ".join(f"{k}={shlex.quote(os.environ[k])}" for k in ("PYTORCH_TEST_WITH_SLOW",) if k in os.environ)
    prefix = f"{env} " if env else ""
    lines = [
        f"File Path: cd {display_root(next(iter(roots.values())))}",
        "Reproduce Command: pytest -sv failed_case",
    ]
    lines += [f"Root ({repo}): cd {display_root(root)}" for repo, root in roots.items()]
    failed = [(r, node) for r in results for node in r.get("failed_cases", [])]
    failed += [(r, r["path"]) for r in results if r["status"] != "passed" and not r.get("failed_cases")]
    if failed:
        lines.append("Failed cases:")
        lines += [
            f"cd {display_root(Path(r['cwd']).parent)} && {prefix}pytest -sv {shlex.quote(node)}"
            for r, node in failed
        ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _atomic_write_text(dest: Path, content: str) -> None:
    tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, dest)


def write_summary(path, results, total):
    _atomic_write_text(
        path.with_suffix(".json"),
        json.dumps(
            {"planned": total, "completed": len(results), "results": results},
            indent=2,
            default=str,
        )
        + "\n",
    )
    tot_ran = tot_pass = tot_fail = tot_err = tot_skip = 0
    tot_sec = 0.0
    by_group = {}
    for r in results:
        c = r.get("counts") or {}
        tests = int(c.get("tests", 0))
        fail = int(c.get("failures", 0))
        err = int(c.get("errors", 0))
        skip = int(c.get("skipped", 0))
        ran = max(0, tests - skip)
        passed = max(0, ran - fail - err)
        tot_ran += ran
        tot_pass += passed
        tot_fail += fail
        tot_err += err
        tot_skip += skip
        tot_sec += float(r.get("seconds") or 0.0)
        g = by_group.setdefault(
            r["group"],
            {"files": 0, "ok_files": 0, "ran": 0, "pass": 0, "fail": 0, "err": 0, "skip": 0, "sec": 0.0},
        )
        g["files"] += 1
        g["ok_files"] += int(r["status"] == "passed")
        g["ran"] += ran
        g["pass"] += passed
        g["fail"] += fail
        g["err"] += err
        g["skip"] += skip
        g["sec"] += float(r.get("seconds") or 0.0)

    ok_files = sum(1 for r in results if r["status"] == "passed")
    rate = (100.0 * tot_pass / tot_ran) if tot_ran else 0.0
    lines = [
        f"## UT Summary ({len(results)}/{total} files completed)",
        "",
        f"- **Files:** {ok_files}/{total} passed · **Cases:** {tot_pass}/{tot_ran} passed ({rate:.2f}%), "
        f"{tot_fail} failures, {tot_err} errors, {tot_skip} skipped · **Time:** {tot_sec:.1f}s",
        "",
    ]
    if by_group:
        lines += [
            "| Group | Files (Pass/Run) | Ran | Passed | Failures | Errors | Skipped | Seconds |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for grp, gd in by_group.items():
            lines.append(
                f"| `{grp}` | {gd['ok_files']}/{gd['files']} | {gd['ran']} | {gd['pass']} | "
                f"{gd['fail']} | {gd['err']} | {gd['skip']} | {gd['sec']:.1f} |"
            )
        lines.append("")
    lines += [
        "| Group | Repo | File | Status | Ran | Fail | Err | Exit | Seconds |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        c = result.get("counts") or {}
        ran = max(0, int(c.get("tests", 0)) - int(c.get("skipped", 0)))
        lines.append(
            "| "
            + " | ".join(
                [
                    str(result["group"]),
                    str(result["repo"]),
                    str(result["path"]),
                    str(result["status"]),
                    str(ran),
                    str(c.get("failures", 0)),
                    str(c.get("errors", 0)),
                    str(result["returncode"]),
                    str(result["seconds"]),
                ]
            )
            + " |"
        )
    path.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _load_validated_config(cfg_path: Path) -> tuple[str, dict]:
    text = cfg_path.read_text(encoding="utf-8")
    cfg = require_mapping(yaml.load(text, Loader=ConfigLoader), str(cfg_path))
    require_mapping(cfg.get("groups"), f"{cfg_path}:groups")
    return text, cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="*", help="Groups to run; default: all groups in YAML order")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("ut.yml"))
    parser.add_argument(
        "--test-scope",
        "--tier",
        dest="test_scope",
        help="Named test scope(s): p0, p1, p2, p0,p1, full, <component>, or acceptance/<component>",
    )
    parser.add_argument("--pytorch-root", type=Path, default=os.environ.get("PYTORCH_ROOT_DIR"))
    parser.add_argument(
        "--xpu-ops-root",
        type=Path,
        help="Default: PYTORCH_ROOT_DIR/third_party/torch-xpu-ops",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=os.environ.get("XML_OUTPUT_DIR", "test-reports"),
    )
    parser.add_argument("--xml-prefix", default=os.environ.get("XML_PREFIX", "op_p0_with_"))
    parser.add_argument(
        "--reproduce-log",
        type=Path,
        help="Write per-repository reproduce commands to this file",
    )
    parser.add_argument(
        "--file-timeout",
        type=int,
        default=os.environ.get("P0_FILE_TIMEOUT", "14400"),
        help="Seconds before one test file is killed and the run continues; 0 disables",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print the plan without executing",
    )
    args = parser.parse_args()
    if args.pytorch_root is None:
        parser.error("--pytorch-root or PYTORCH_ROOT_DIR is required")
    if any(c in args.xml_prefix for c in "/\\\r\n\0"):
        parser.error("--xml-prefix must be a filename prefix")
    if args.file_timeout < 0:
        parser.error("--file-timeout must be >= 0")
    roots = {
        "pytorch": args.pytorch_root.resolve(),
        "xpu_ops": (args.xpu_ops_root or args.pytorch_root / "third_party/torch-xpu-ops").resolve(),
    }
    output = args.output_dir.resolve()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    benchmarks_dir = Path(__file__).resolve().parent.parent
    try:
        if args.test_scope:
            scope_configs = resolve_scope_configs(args.test_scope, benchmarks_dir)
            loaded = [(lbl, p, *_load_validated_config(p)) for lbl, p in scope_configs]
            known_groups = set()
            for _, _, _, cfg in loaded:
                known_groups.update(cfg["groups"].keys())
            if {lbl for lbl, _, _, _ in loaded} <= {"p0", "p1", "p2"}:
                for p in (benchmarks_dir / t / "ut.yml" for t in ("p0", "p1", "p2")):
                    if p.is_file():
                        known_groups.update(_load_validated_config(p)[1]["groups"].keys())
            for g in args.groups:
                if resolve_group_name(g, known_groups) is None:
                    raise ValueError(f"Select distinct groups from: {', '.join(sorted(known_groups))}")
            multi = len(loaded) > 1
            tasks = []
            config_texts = {}
            for label, _, text, cfg in loaded:
                config_texts[label] = text
                if args.groups:
                    avail = cfg["groups"].keys()
                    active = [g for g in args.groups if resolve_group_name(g, avail) is not None]
                    if not active:
                        continue
                    sub_groups = active
                else:
                    sub_groups = args.groups
                tasks.extend(
                    build_plan(cfg, sub_groups, roots, output, args.xml_prefix, run_id, scope_tag=label if multi else "")
                )
            if not tasks:
                raise ValueError("Selected groups contain no tests")
            config_text = config_texts
        else:
            config_text, config = _load_validated_config(args.config)
            tasks = build_plan(config, args.groups, roots, output, args.xml_prefix, run_id)
    except (OSError, ValueError, TypeError, yaml.YAMLError) as error:
        parser.error(str(error))
    if args.dry_run:
        print(json.dumps([asdict(task) for task in tasks], indent=2, default=str))
        return 0
    output.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        torch_version = version("torch")
    except PackageNotFoundError:
        torch_version = None
    manifest = {
        "python": sys.version,
        "torch": torch_version,
        "roots": roots,
        "config": config_text,
        "tasks": [asdict(task) for task in tasks],
    }
    (output / f"manifest_{run_id}.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    summary = output / f"summary_{run_id}"
    if args.reproduce_log:
        write_reproduce(args.reproduce_log, tasks, [])
    results = []
    write_summary(summary, results, len(tasks))
    try:
        return run_all(tasks, summary, results, args.reproduce_log, args.file_timeout or None)
    except KeyboardInterrupt:
        # A signal outside a running test (e.g. while writing reports).
        print("Interrupted", flush=True)
        return 130
    except Exception:
        # Exit 1 means test failures; a runner bug must not look like one.
        traceback.print_exc()
        return 3


def run_all(tasks, summary, results, reproduce_log, file_timeout=None):
    for task in tasks:
        result = run_task(task, file_timeout)
        if reproduce_log:
            write_reproduce(reproduce_log, tasks, results + [result])
        results.append(result)
        write_summary(summary, results, len(tasks))
        if result["status"] != "passed":
            show_tail(task.log)
        if result["status"] == "interrupted":
            return 130
    print(
        f"\nCompleted {len(results)} files. Summary: {summary.with_suffix('.md')}",
        flush=True,
    )
    return int(any(result["status"] != "passed" for result in results))


if __name__ == "__main__":
    sys.exit(main())
