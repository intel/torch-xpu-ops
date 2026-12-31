#!/usr/bin/env python3
"""Prepare PyTorch source tree with torch-xpu-ops for XPU builds.

Cross-platform script (Linux + Windows) that replaces the separate
prepare_pytorch.sh and prepare_pytorch.bat scripts.

Usage:
    python prepare_pytorch.py [options]

All options can also be set via environment variables.
After running, CWD is <workspace>/pytorch with source ready to build.
"""

import argparse
import os
import re
import shutil
import subprocess
from pathlib import Path

from checkout_torch_xpu_ops import force_remove_readonly, prepare_checkout


def run(cmd, **kwargs):
    """Run a command, printing it first."""
    print(f"+ {cmd if isinstance(cmd, str) else ' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, check=True, **kwargs)


def git(*args, **kwargs):
    run(["git", *args], **kwargs)


def _override_cmake_dep(
    label: str,
    spec: str,
    cmake_file: Path,
    clone_dir: Path,
    pin_file: Path | None = None,
) -> None:
    """Clone an external CMake dependency ref (including PR refs) and point `cmake_file` at it."""
    content = cmake_file.read_text(encoding="utf-8")
    if "@" in spec:
        repo_url, ref = spec.rsplit("@", 1)
    else:
        match = re.search(r"GIT_REPOSITORY\s+(\S+)", content)
        if not match:
            raise RuntimeError(f"GIT_REPOSITORY not found in {cmake_file}")
        repo_url, ref = match.group(1), spec

    # A PR merge/head commit only lives under refs/pull/*, which the plain
    # clone done by ExternalProject never fetches; mirror it onto a local
    # branch and build from that clone instead.
    if clone_dir.exists():
        shutil.rmtree(clone_dir, onerror=force_remove_readonly)
    git("clone", repo_url, str(clone_dir))
    fetched = subprocess.run(
        ["git", "-C", str(clone_dir), "fetch", "--no-tags", "origin", ref],
        check=False,
    )
    if fetched.returncode == 0:
        git("-C", str(clone_dir), "checkout", "-B", "acceptance", "FETCH_HEAD")
    else:
        git(
            "-C",
            str(clone_dir),
            "fetch",
            "--no-tags",
            "origin",
            "+refs/pull/*/head:refs/pull/*/head",
            "+refs/pull/*/merge:refs/pull/*/merge",
        )
        git("-C", str(clone_dir), "checkout", "-B", "acceptance", ref)
    git("-C", str(clone_dir), "show", "-s")
    resolved_sha = subprocess.check_output(
        ["git", "-C", str(clone_dir), "rev-parse", "HEAD"], text=True
    ).strip()

    content = re.sub(
        r"GIT_REPOSITORY\s+\S+",
        f"GIT_REPOSITORY {clone_dir.as_posix()}",
        content,
    )
    content = re.sub(r"(GIT_TAG\s+)\S+", rf"\g<1>{resolved_sha}", content)
    cmake_file.write_text(content, encoding="utf-8")
    if pin_file is not None and pin_file.is_file():
        pin_file.write_text(resolved_sha + "\n", encoding="utf-8")
    print(f"{label} override: {spec} ({resolved_sha})")
    for line in content.splitlines():
        if "GIT_REPOSITORY" in line or "GIT_TAG" in line:
            print(f"  {line.strip()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workspace",
        default=os.environ.get("WORKSPACE", "/tmp"),
        help="Workspace root directory",
    )
    parser.add_argument(
        "--pytorch-repo",
        default=os.environ.get(
            "PYTORCH_REPO", "https://github.com/pytorch/pytorch.git"
        ),
    )
    parser.add_argument(
        "--pytorch-commit",
        default=os.environ.get("PYTORCH_COMMIT", "main"),
    )
    parser.add_argument(
        "--torch-xpu-ops-repo",
        default=os.environ.get(
            "TORCH_XPU_OPS_REPO", "https://github.com/intel/torch-xpu-ops.git"
        ),
    )
    parser.add_argument(
        "--torch-xpu-ops-commit",
        default=os.environ.get("TORCH_XPU_OPS_COMMIT", "main"),
    )
    parser.add_argument(
        "--onednn-commit",
        default=os.environ.get("ONEDNN_COMMIT", ""),
        help="Optional oneDNN override: commit, or repo@commit",
    )
    parser.add_argument(
        "--sycltla-commit",
        default=os.environ.get("SYCLTLA_COMMIT", ""),
        help="Optional SYCLTLA override: commit, or repo@commit",
    )
    args = parser.parse_args()

    workspace = Path(args.workspace).resolve()
    pytorch_dir = workspace / "pytorch"
    github_event = os.environ.get("GITHUB_EVENT_NAME", "")

    # Clone PyTorch
    if pytorch_dir.exists():
        shutil.rmtree(pytorch_dir, onerror=force_remove_readonly)
    git("clone", args.pytorch_repo, str(pytorch_dir))
    os.chdir(pytorch_dir)
    git("checkout", args.pytorch_commit)
    git("remote", "-v")
    git("branch")
    git("show", "-s")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    (workspace / "pytorch.commit").write_text(commit + "\n")

    # Place torch-xpu-ops into third_party/: the PR merge checkout as-is,
    # otherwise the requested ref (``pinned`` reads third_party/xpu.txt).
    xpu_pin = pytorch_dir / "third_party" / "xpu.txt"
    source = workspace / "torch-xpu-ops" if github_event == "pull_request" else None
    torch_xpu_ops_sha = prepare_checkout(
        pytorch_dir,
        args.torch_xpu_ops_repo,
        args.torch_xpu_ops_commit,
        source=source,
    )

    # Extra PyTorch cherry-picks via apply_torch_pr.py are disabled for now.

    # Keep CMake on the prepared checkout, including PR merge commits.
    xpu_pin.write_bytes((torch_xpu_ops_sha + "\n").encode())

    # Init submodules
    git("submodule", "sync")
    git("submodule", "update", "--init", "--recursive")

    # Optional oneDNN / SYCLTLA overrides
    if args.onednn_commit and args.onednn_commit.lower() != "pinned":
        _override_cmake_dep(
            "oneDNN",
            args.onednn_commit,
            pytorch_dir / "cmake" / "Modules" / "FindMKLDNN.cmake",
            workspace / "onednn",
        )
    if args.sycltla_commit and args.sycltla_commit.lower() != "pinned":
        _override_cmake_dep(
            "SYCLTLA",
            args.sycltla_commit,
            pytorch_dir / "third_party" / "torch-xpu-ops" / "cmake" / "SYCLTLA.cmake",
            workspace / "sycl-tla",
            pin_file=pytorch_dir / ".github" / "ci_commit_pins" / "sycl-tla.txt",
        )

    print(f"\nPyTorch source prepared at: {pytorch_dir}")
    print(f"  pytorch commit: {commit}")
    print(f"  torch-xpu-ops commit: {xpu_pin.read_text().strip()}")


if __name__ == "__main__":
    main()
