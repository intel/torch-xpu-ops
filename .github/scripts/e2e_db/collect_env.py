#!/usr/bin/env python3
"""Collect test environment metadata JSON consumed by `db.py load --meta`.

Run inside the E2E test environment. When running inside a container, mount the
host's `/etc/hostname` and `/etc/os-release` under `--host-etc` so the `host`
record captures the underlying machine.
"""

import argparse
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
from pathlib import Path


def run(*cmd):
    try:
        out = subprocess.run(
            cmd, capture_output=True, text=True, timeout=30, check=True
        ).stdout.strip()
        return out or None
    except (OSError, subprocess.SubprocessError):
        return None


def read(path):
    path = Path(path)
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def os_name(etc):
    match = re.search(
        r'^PRETTY_NAME="?([^"\n]*)"?', read(Path(etc) / "os-release"), re.M
    )
    return match.group(1) if match else None


def cpu(cpuinfo_path="/proc/cpuinfo"):
    match = re.search(r"^model name\s*:\s*(.+)$", read(cpuinfo_path), re.M)
    return match.group(1).strip() if match else platform.processor() or None


def memory(meminfo_path="/proc/meminfo"):
    match = re.search(r"^MemTotal:\s*(\d+) kB", read(meminfo_path), re.M)
    return f"{round(int(match.group(1)) / 1024**2)}G" if match else "unknown"


def disk(path, mount_only=True):
    if not os.path.isdir(path) or (mount_only and not os.path.ismount(path)):
        return None
    return f"{round(shutil.disk_usage(path).total / 1024**3)}G"


def deb(*names):
    for name in names:
        version = run("dpkg-query", "-W", "-f=${Version}", name)
        if version:
            return version
    return None


def dist(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def gpu(torch_mod):
    xpu = getattr(torch_mod, "xpu", None)
    count = xpu.device_count() if xpu and xpu.is_available() else 0
    return f"{count}x {xpu.get_device_name(0)}" if count else None


def collect_metadata(
    *,
    host_etc="/etc",
    container_image=None,
    torch_name="pytorch",
    pytorch_dir="pytorch",
    torchbench_dir="benchmark",
    runner_label=None,
    torch_mod=None,
):
    if torch_mod is None:
        import torch as torch_mod

    stack = {
        "compute_runtime": deb("intel-opencl-icd"),
        "igc": deb("intel-igc-core-2", "intel-igc-core", "libigc2", "libigc1"),
        "l0": deb("libze1", "libze-intel-gpu1", "level-zero"),
        "gcc": run("gcc", "-dumpfullversion"),
    }
    in_container = bool(container_image)
    host_os = os_name(host_etc) or "unknown"
    host = {
        "hostname": read(Path(host_etc) / "hostname").strip()
        or platform.node()
        or "unknown",
        "cpu": cpu(),
        "gpu": gpu(torch_mod),
        "memory": memory(),
        "disk_root": disk("/", mount_only=False) or "unknown",
        "disk_home": None if in_container else disk("/home"),
        "disk_opt": None if in_container else disk("/opt"),
        "disk_var": None if in_container else disk("/var"),
        "os": host_os,
        "kernel": platform.release() or "unknown",
        **({} if in_container else stack),
    }
    container = (
        {"name": container_image, "os": os_name("/etc") or "unknown", **stack}
        if in_container
        else {"name": "none", "os": host_os}
    )
    pin_path = Path(pytorch_dir) / ".ci/docker/ci_commit_pins/torchbench.txt"
    torchbench = (
        run("git", "-C", str(torchbench_dir), "rev-parse", "HEAD")
        or read(pin_path).strip()
        or None
    )
    return {
        "runner": runner_label or None,
        "host": host,
        "container": container,
        "torch": {
            "name": torch_name,
            "version": torch_mod.__version__,
            "commit": getattr(torch_mod.version, "git_version", None) or "unknown",
            "repo": run("git", "-C", str(pytorch_dir), "remote", "get-url", "origin"),
            "torchvision": dist("torchvision"),
            "torchaudio": dist("torchaudio"),
            "torchbench": torchbench,
            "transformers": dist("transformers"),
            "timm": dist("timm"),
            "pytest": dist("pytest"),
        },
        "python": {"version": platform.python_version()},
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--host-etc",
        default="/etc",
        help="directory holding the host's hostname and os-release",
    )
    parser.add_argument(
        "--container-image",
        default=os.environ.get("E2E_CONTAINER_IMAGE"),
        help="container image name; omit on bare metal",
    )
    parser.add_argument(
        "--torch-name",
        default="pytorch",
        help="torch source label, e.g. main or nightly_wheel",
    )
    parser.add_argument("--pytorch-dir", default="pytorch")
    parser.add_argument("--torchbench-dir", default="benchmark")
    parser.add_argument(
        "--runner-label",
        help="runs-on label of the job, e.g. bmg-b60 or bmg (any BMG)",
    )
    args = parser.parse_args()

    meta = collect_metadata(
        host_etc=args.host_etc,
        container_image=args.container_image,
        torch_name=args.torch_name,
        pytorch_dir=args.pytorch_dir,
        torchbench_dir=args.torchbench_dir,
        runner_label=args.runner_label,
    )
    args.output.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
