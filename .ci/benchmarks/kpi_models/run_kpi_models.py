#!/usr/bin/env python3
"""Benchmark the KPI models (LeRobot VLA policies) on XPU.

Each (model, mode) runs in its own process so a crash, hang or recompile storm
only costs that one case. A timed iteration is one fresh
``policy.predict_action_chunk`` call on a synthetic observation built from the
checkpoint's declared input features; the regression metric is the median
latency per action chunk.

Outputs under --output-dir:
  raw/<model>-<mode>.json       per-iteration samples and statistics
  logs/<model>-<mode>.log       worker stdout/stderr
  kpi_models_performance.csv    one row per model with eager/compile results
  summary.md                    the same table in markdown
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODES = ("eager", "compile")
CSV_FIELDS = (
    "model",
    "repo",
    "eager_status",
    "eager_median_ms",
    "compile_status",
    "compile_median_ms",
    "speedup",
    "eager_p90_ms",
    "compile_p90_ms",
    "eager_peak_memory_gb",
    "compile_peak_memory_gb",
    "warmup",
    "repeats",
    "error",
)


def load_models() -> dict[str, dict]:
    import yaml

    with open(HERE / "models.yaml") as f:
        return yaml.safe_load(f)["models"]


def select_models(models: dict[str, dict], names: str) -> list[str]:
    if not names:
        return list(models)
    lookup = {}
    for key, spec in models.items():
        lookup[key.lower()] = key
        lookup[spec["name"].lower()] = key
    selected = []
    for name in (n.strip() for n in names.split(",")):
        if not name:
            continue
        if name.lower() not in lookup:
            raise SystemExit(f"Unknown KPI model '{name}'. Known: {', '.join(m['name'] for m in models.values())}")
        selected.append(lookup[name.lower()])
    return list(dict.fromkeys(selected))


def bootstrap_median_ci(values: list[float], resamples: int = 2000) -> tuple[float, float]:
    rng = random.Random(0)
    medians = sorted(statistics.median(rng.choices(values, k=len(values))) for _ in range(resamples))
    return medians[int(0.025 * resamples)], medians[int(0.975 * resamples) - 1]


def resolve_attr(obj, dotted: str):
    *parents, leaf = dotted.split(".")
    for name in parents:
        obj = getattr(obj, name)
    return obj, leaf


def synthetic_batch(config, task: str) -> dict:
    import torch
    from lerobot.configs.types import FeatureType

    batch = {}
    for key, feature in config.input_features.items():
        shape = (1, *feature.shape)
        if feature.type == FeatureType.VISUAL:
            batch[key] = torch.full(shape, 0.5, dtype=torch.float32)
        else:
            batch[key] = torch.zeros(shape, dtype=torch.float32)
    batch["task"] = [task]
    return batch


def load_config(repo: str, overrides: dict):
    """Load a checkpoint config, dropping keys this LeRobot release no longer knows."""
    import dataclasses
    import tempfile

    import torch
    from huggingface_hub import hf_hub_download
    from lerobot.configs.policies import PreTrainedConfig

    raw = json.loads(Path(hf_hub_download(repo, "config.json")).read_text())
    known = {f.name for f in dataclasses.fields(PreTrainedConfig.get_choice_class(raw["type"]))}
    dropped = sorted(set(raw) - known - {"type"})
    if dropped:
        print(f"Ignoring config keys unknown to this LeRobot release: {', '.join(dropped)}")
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "config.json").write_text(json.dumps({k: v for k, v in raw.items() if k not in dropped}))
        config = PreTrainedConfig.from_pretrained(tmp)
    for key, value in overrides.items():
        if isinstance(getattr(config, key, None), torch.dtype):
            value = getattr(torch, value)
        setattr(config, key, value)
    return config


def run_worker(args: argparse.Namespace) -> None:
    import torch
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    if not torch.xpu.is_available():
        raise RuntimeError("XPU is not available")
    spec = load_models()[args.model]
    repo = spec["repo"]

    config = load_config(repo, spec.get("config", {}))
    config.device = "xpu"
    compile_mode = args.mode == "compile"
    if compile_mode and hasattr(config, "compile_model"):
        config.compile_model = True
        # Same Inductor mode for every model (some policies default to max-autotune)
        if hasattr(config, "compile_mode"):
            config.compile_mode = "default"
    policy = get_policy_class(config.type).from_pretrained(repo, config=config)
    policy.to("xpu").eval()
    if compile_mode and not hasattr(config, "compile_model"):
        if "compile_module" in spec:
            parent, leaf = resolve_attr(policy, spec["compile_module"])
            getattr(parent, leaf).compile()
        elif "compile_fn" in spec:
            parent, leaf = resolve_attr(policy, spec["compile_fn"])
            setattr(parent, leaf, torch.compile(getattr(parent, leaf)))
        else:
            raise RuntimeError(f"{spec['name']} has no compile switch in models.yaml")

    # Saved processors may name the training device (e.g. cuda)
    preprocessor, _ = make_pre_post_processors(
        config,
        pretrained_path=repo,
        preprocessor_overrides={"device_processor": {"device": "xpu"}},
        postprocessor_overrides={"device_processor": {"device": "cpu"}},
    )
    batch = preprocessor(synthetic_batch(config, spec["task"]))

    def infer():
        policy.reset()
        return policy.predict_action_chunk(batch)

    # no_grad rather than inference_mode: Inductor rejects inference tensors
    # captured as constants.
    latencies = []
    peak_memory = 0.0
    with torch.no_grad():
        for _ in range(args.warmup):
            infer()
        torch.xpu.synchronize()
        for _ in range(args.repeats):
            torch.xpu.reset_peak_memory_stats()
            torch.xpu.synchronize()
            started = time.perf_counter()
            chunk = infer()
            torch.xpu.synchronize()
            latencies.append((time.perf_counter() - started) * 1000.0)
            peak_memory = max(peak_memory, torch.xpu.max_memory_allocated() / 1e9)
            if not torch.isfinite(chunk).all():
                raise RuntimeError(f"Non-finite action chunk, shape {tuple(chunk.shape)}")

    median = statistics.median(latencies)
    ci_low, ci_high = bootstrap_median_ci(latencies)
    quantiles = statistics.quantiles(latencies, n=100, method="inclusive")
    result = {
        "model": spec["name"],
        "repo": repo,
        "policy_type": config.type,
        "mode": args.mode,
        "status": "pass",
        "warmup": args.warmup,
        "repeats": args.repeats,
        "chunk_shape": list(chunk.shape),
        "median_ms": median,
        "median_ci95_low_ms": ci_low,
        "median_ci95_high_ms": ci_high,
        "mean_ms": statistics.mean(latencies),
        "p90_ms": quantiles[89],
        "p99_ms": quantiles[98],
        "min_ms": min(latencies),
        "max_ms": max(latencies),
        "stdev_ms": statistics.pstdev(latencies),
        "action_chunks_per_second": 1000.0 / median,
        "peak_memory_gb": peak_memory,
        "torch": torch.__version__,
        "device": torch.xpu.get_device_name(0),
        "latencies_ms": latencies,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"{spec['name']} {args.mode}: median {median:.3f} ms/chunk ({1000.0 / median:.2f} chunks/s)")


def log_error(path: Path) -> str:
    """Last exception line of a worker log, or its last line."""
    lines = [line.strip() for line in path.read_text(errors="replace").splitlines() if line.strip()] if path.exists() else []
    errors = [line for line in lines if re.match(r"^[\w.]+(Error|Exception|Exit)\b.*:", line)]
    return (errors or lines or [""])[-1][:300]


def run_case(key: str, mode: str, args: argparse.Namespace) -> dict:
    raw = args.output_dir / "raw" / f"{key}-{mode}.json"
    log = args.output_dir / "logs" / f"{key}-{mode}.log"
    raw.unlink(missing_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-u", __file__, "--worker",
        "--model", key, "--mode", mode,
        "--warmup", str(args.warmup), "--repeats", str(args.repeats),
        "--output", str(raw),
    ]
    print(f"::group::{key} {mode}", flush=True)
    with open(log, "w") as out:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        timer = threading.Timer(args.timeout, proc.kill)
        timer.start()
        try:
            for line in proc.stdout:
                sys.stdout.write(line)
                out.write(line)
            proc.wait()
        finally:
            timed_out = not timer.is_alive()
            timer.cancel()
    print("::endgroup::", flush=True)
    if timed_out:
        return {"status": "timeout", "error": f"{mode}: timed out after {args.timeout}s"}
    if proc.returncode == 0 and raw.exists():
        return json.loads(raw.read_text())
    return {"status": "failed", "error": f"{mode}: exit {proc.returncode}: {log_error(log)}"}


def fmt(value, digits: int = 3) -> str:
    return "" if value is None else f"{value:.{digits}f}"


def write_reports(rows: list[dict], args: argparse.Namespace) -> None:
    with open(args.output_dir / "kpi_models_performance.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        f"### KPI models (median ms per action chunk, warmup {args.warmup}, repeats {args.repeats})",
        "",
        "| Model | Eager | Compile | Speedup | Status |",
        "|---|---:|---:|---:|---|",
    ]
    for row in rows:
        statuses = {row["eager_status"], row["compile_status"]} - {""}
        status = "pass" if statuses == {"pass"} else row["error"] or ", ".join(sorted(statuses))
        lines.append(
            f"| {row['model']} | {row['eager_median_ms']} | {row['compile_median_ms']} "
            f"| {row['speedup']} | {status} |"
        )
    (args.output_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def read_results(root: Path | None) -> dict[str, dict]:
    if root is None:
        return {}
    rows = {}
    for path in sorted(root.rglob("kpi_models_performance.csv")):
        with open(path, newline="") as f:
            rows.update({row["model"]: row for row in csv.DictReader(f)})
    return rows


def compare(target_dir: Path, baseline_dir: Path | None, threshold: float) -> None:
    """Print a markdown table of target vs baseline median latency."""
    target, baseline = read_results(target_dir), read_results(baseline_dir)
    if not target:
        return
    lines = [
        "### KPI models (median ms per action chunk; ratio = baseline / target, < 1 is slower)",
        "",
        "| Model | Eager | Eager baseline | Eager ratio | Compile | Compile baseline | Compile ratio | Speedup |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model, row in target.items():
        cells = [model]
        for mode in MODES:
            value = row.get(f"{mode}_median_ms") or row.get(f"{mode}_status") or ""
            base = baseline.get(model, {}).get(f"{mode}_median_ms", "")
            ratio = ""
            if row.get(f"{mode}_median_ms") and base:
                r = float(base) / float(row[f"{mode}_median_ms"])
                ratio = f"{r:.3f}" + (" 🟡" if r < 1 - threshold else "")
            cells += [value, base, ratio]
        cells.append(row.get("speedup", ""))
        lines.append("| " + " | ".join(cells) + " |")
    print("\n".join(lines))


def run_all(args: argparse.Namespace) -> None:
    models = load_models()
    keys = select_models(models, args.models)
    modes = [m for m in args.modes.split(",") if m]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for key in keys:
        results = {mode: run_case(key, mode, args) for mode in modes}
        row = {
            "model": models[key]["name"],
            "repo": models[key]["repo"],
            "warmup": args.warmup,
            "repeats": args.repeats,
        }
        errors = []
        for mode in MODES:
            res = results.get(mode, {})
            row[f"{mode}_status"] = res.get("status", "")
            row[f"{mode}_median_ms"] = fmt(res.get("median_ms"))
            row[f"{mode}_p90_ms"] = fmt(res.get("p90_ms"))
            row[f"{mode}_peak_memory_gb"] = fmt(res.get("peak_memory_gb"), 2)
            if res.get("error"):
                errors.append(res["error"])
        eager, compiled = results.get("eager", {}), results.get("compile", {})
        if eager.get("median_ms") and compiled.get("median_ms"):
            row["speedup"] = fmt(eager["median_ms"] / compiled["median_ms"])
        else:
            row["speedup"] = ""
        row["error"] = "; ".join(errors)
        rows.append(row)
    write_reports(rows, args)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default=os.environ.get("MODEL_ONLY_NAME", ""),
                        help="Comma-separated model keys or names. Empty runs all.")
    parser.add_argument("--modes", default="eager,compile")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--timeout", type=int, default=3600, help="Seconds per (model, mode).")
    parser.add_argument("--output-dir", type=Path, default=Path("kpi_models"))
    parser.add_argument("--compare", type=Path, metavar="TARGET_DIR",
                        help="Print a target vs --baseline markdown table instead of running.")
    parser.add_argument("--baseline", type=Path, metavar="BASELINE_DIR")
    parser.add_argument("--threshold", type=float, default=0.1,
                        help="Flag ratios below 1 - threshold in --compare.")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--model", help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=MODES, help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.compare:
        compare(args.compare, args.baseline, args.threshold)
        return
    if args.warmup < 0 or args.repeats < 2:
        raise SystemExit("--warmup must be >= 0 and --repeats >= 2")
    if args.worker:
        run_worker(args)
    else:
        run_all(args)


if __name__ == "__main__":
    main()
