#!/usr/bin/env python3
"""Benchmark the key models (LeRobot VLA policies) on XPU, like the dynamo E2E suites.

Every case runs in its own process so a crash, hang or recompile storm only
costs that case. The input is a synthetic observation built from the
checkpoint's declared input features, at batch size 1.

performance: one timed iteration is one fresh ``policy.predict_action_chunk``
  call. eager_latency / abs_latency are the eager / compiled median latency in
  ms per action chunk, speedup is their ratio.
accuracy: the compiled output is compared with the eager output under the
  same seed (Inductor ``fallback_random``), after checking that two eager runs
  agree.

dtypes follow the E2E suites: bfloat16 and float16 cast the policy and its
inputs, amp_bf16 and amp_fp16 keep float32 weights. Both run under
``torch.autocast`` of that dtype, which also covers the float32 tensors the
policies create internally (noise, timestep embeddings).

Outputs under --output-dir:
  inductor-key_models-<dtype>-inference-xpu-<scenario>.csv   E2E-format results
  raw/<model>-<dtype>-<case>.json                            per-case details
  logs/<model>-<dtype>-<case>.log                            worker output
  summary.md                                                 markdown tables
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUITE = "key_models"
DTYPES = ("float32", "bfloat16", "float16", "amp_bf16", "amp_fp16")
AMP = {"amp_bf16": "bfloat16", "amp_fp16": "float16"}
SCENARIOS = ("accuracy", "performance")
# Same columns as .github/scripts/run_benchmarks (CSV_PREFIX + result columns)
CSV_PREFIX = ["dev", "backend", "suite", "dtype", "mode", "name", "scenario", "batch_size", "elapsed", "status"]
RESULT_COLS = {
    "performance": ["speedup", "abs_latency", "eager_latency"],
    "accuracy": ["accuracy", "max_abs_diff", "cosine_similarity"],
}
# Compiled vs eager tolerance per dtype
TOLERANCE = {"float32": 1e-3, "bfloat16": 4e-2, "float16": 1e-2, "amp_bf16": 4e-2, "amp_fp16": 1e-2}
COSINE_PASS = 0.99
SEED = 1337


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
        # MODEL_ONLY_NAME is shared by every suite of an on-demand run
        if name.lower() not in lookup:
            print(f"[Warning] {name} is not a key model, skipped. Known: {', '.join(m['name'] for m in models.values())}")
            continue
        selected.append(lookup[name.lower()])
    return list(dict.fromkeys(selected))


def select_dtypes(names: str) -> list[str]:
    selected = []
    for name in (n.strip() for n in names.split(",")):
        if name in DTYPES:
            selected.append(name)
        elif name:
            print(f"[Warning] {name} is not a key models dtype, skipped")
    return list(dict.fromkeys(selected))


# --- worker ---


def resolve_attr(obj, dotted: str):
    *parents, leaf = dotted.split(".")
    for name in parents:
        obj = getattr(obj, name)
    return obj, leaf


def set_config(config, key: str, value) -> None:
    import torch

    if isinstance(getattr(config, key, None), torch.dtype) and isinstance(value, str):
        value = getattr(torch, value)
    setattr(config, key, value)


def load_config(repo: str, overrides: dict):
    """Load a checkpoint config, dropping keys this LeRobot release no longer knows."""
    import dataclasses
    import tempfile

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
        set_config(config, key, value)
    return config


def synthetic_batch(config, task: str) -> dict:
    import torch
    from lerobot.configs.types import FeatureType

    batch = {}
    for key, feature in config.input_features.items():
        shape = tuple(feature.shape)
        if feature.type == FeatureType.VISUAL:
            # Some checkpoints record the dataset's HWC layout; policies take CHW
            if shape[-1] in (1, 3) and shape[0] not in (1, 3):
                shape = (shape[-1], *shape[:-1])
            batch[key] = torch.full((1, *shape), 0.5, dtype=torch.float32)
        else:
            batch[key] = torch.zeros((1, *shape), dtype=torch.float32)
    batch["task"] = [task]
    return batch


def build(spec: dict, dtype: str, compiled: bool):
    """Return (policy, infer) for one model, dtype and eager/compiled setup."""
    import contextlib

    import torch
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    repo = spec["repo"]
    weight_dtype = "float32" if dtype in AMP else dtype
    compute_dtype = AMP.get(dtype, dtype)
    config = load_config(repo, spec.get("config", {}))
    config.device = "xpu"
    native = spec.get("native_dtype", False) and dtype not in AMP
    # Build in float32 (some policies reject float16) and cast below, unless the
    # policy keeps float32 islands that a blanket cast would break
    if hasattr(config, "dtype"):
        set_config(config, "dtype", dtype if native else "float32")
    if compiled and hasattr(config, "compile_model"):
        config.compile_model = True
        # Same Inductor mode for every model (some policies default to max-autotune)
        if hasattr(config, "compile_mode"):
            config.compile_mode = "default"
    policy = get_policy_class(config.type).from_pretrained(repo, config=config)
    policy.to("xpu").eval()
    if not native:
        policy.to(dtype=getattr(torch, weight_dtype))
    if compiled and not hasattr(config, "compile_model"):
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
    if dtype not in AMP and not native:
        batch = {
            k: v.to(getattr(torch, dtype)) if torch.is_tensor(v) and v.is_floating_point() else v
            for k, v in batch.items()
        }
    autocast = (
        contextlib.nullcontext() if compute_dtype == "float32"
        else torch.autocast("xpu", dtype=getattr(torch, compute_dtype))
    )

    def infer():
        policy.reset()
        with autocast:
            return policy.predict_action_chunk(batch)

    return policy, infer


def worker_performance(spec: dict, args: argparse.Namespace) -> dict:
    import torch

    policy, infer = build(spec, args.dtype, args.mode == "compile")
    latencies = []
    # no_grad rather than inference_mode: Inductor rejects inference tensors captured as constants
    with torch.no_grad():
        for _ in range(args.warmup):
            infer()
        torch.xpu.synchronize()
        torch.xpu.reset_peak_memory_stats()
        for _ in range(args.repeats):
            torch.xpu.synchronize()
            started = time.perf_counter()
            chunk = infer()
            torch.xpu.synchronize()
            latencies.append((time.perf_counter() - started) * 1000.0)
            if not torch.isfinite(chunk).all():
                raise RuntimeError(f"Non-finite action chunk, shape {tuple(chunk.shape)}")
    quantiles = statistics.quantiles(latencies, n=100, method="inclusive")
    median = statistics.median(latencies)
    print(f"{spec['name']} {args.dtype} {args.mode}: median {median:.3f} ms/chunk")
    return {
        "mode": args.mode,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "chunk_shape": list(chunk.shape),
        "median_ms": median,
        "mean_ms": statistics.mean(latencies),
        "p90_ms": quantiles[89],
        "p99_ms": quantiles[98],
        "min_ms": min(latencies),
        "max_ms": max(latencies),
        "stdev_ms": statistics.pstdev(latencies),
        "peak_memory_gb": torch.xpu.max_memory_allocated() / 1e9,
        "latencies_ms": latencies,
    }


def compare_outputs(res, ref, dtype: str) -> tuple[bool, float, float]:
    import torch

    res, ref = res.detach().float().cpu(), ref.detach().float().cpu()
    if res.shape != ref.shape or not (torch.isfinite(res).all() and torch.isfinite(ref).all()):
        return False, float("nan"), float("nan")
    max_diff = (res - ref).abs().max().item()
    cosine = torch.nn.functional.cosine_similarity(res.flatten(), ref.flatten(), dim=0).item()
    tol = TOLERANCE[dtype]
    ok = torch.allclose(res, ref, rtol=tol, atol=tol) or cosine >= COSINE_PASS
    return ok, max_diff, cosine


def worker_accuracy(spec: dict, args: argparse.Namespace) -> dict:
    import torch
    import torch._inductor.config as inductor_config

    # Compiled graphs draw random numbers like eager, so a seed fixes the flow-matching noise
    inductor_config.fallback_random = True

    def run(infer):
        torch.manual_seed(SEED)
        with torch.no_grad():
            return infer().clone()

    policy, infer = build(spec, args.dtype, compiled=False)
    ref, ref2 = run(infer), run(infer)
    # infer holds the policy too; free both before loading the compiled copy
    del policy, infer
    gc.collect()
    torch.xpu.empty_cache()
    ok, max_diff, cosine = compare_outputs(ref2, ref, args.dtype)
    if not ok:
        print(f"{spec['name']} {args.dtype}: eager runs differ (max diff {max_diff}, cosine {cosine})")
        return {"accuracy": "eager_two_runs_differ", "max_abs_diff": max_diff, "cosine_similarity": cosine}

    policy, infer = build(spec, args.dtype, compiled=True)
    run(infer)
    res = run(infer)
    ok, max_diff, cosine = compare_outputs(res, ref, args.dtype)
    accuracy = "pass" if ok else "fail_accuracy"
    print(f"{spec['name']} {args.dtype}: {accuracy} (max diff {max_diff}, cosine {cosine})")
    return {"accuracy": accuracy, "max_abs_diff": max_diff, "cosine_similarity": cosine}


def run_worker(args: argparse.Namespace) -> None:
    import torch

    if not torch.xpu.is_available():
        raise RuntimeError("XPU is not available")
    spec = load_models()[args.model]
    if args.scenario == "accuracy":
        result = worker_accuracy(spec, args)
    else:
        result = worker_performance(spec, args)
    result.update({
        "model": spec["name"],
        "repo": spec["repo"],
        "dtype": args.dtype,
        "scenario": args.scenario,
        "torch": torch.__version__,
        "device": torch.xpu.get_device_name(0),
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


# --- controller ---


def log_error(path: Path) -> str:
    """Last exception line of a worker log, or its last line."""
    lines = [line.strip() for line in path.read_text(errors="replace").splitlines() if line.strip()] if path.exists() else []
    errors = [line for line in lines if re.match(r"^[\w.]+(Error|Exception|Exit)\b.*:", line)]
    return (errors or lines or [""])[-1][:300]


def run_case(key: str, dtype: str, scenario: str, mode: str, args: argparse.Namespace) -> dict:
    """Run one worker; return its JSON, or {"status", "error"} when it failed."""
    case = mode or scenario
    raw = args.output_dir / "raw" / f"{key}-{dtype}-{case}.json"
    log = args.output_dir / "logs" / f"{key}-{dtype}-{case}.log"
    raw.unlink(missing_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-u", __file__, "--worker",
        "--model", key, "--dtype", dtype, "--scenario", scenario,
        "--warmup", str(args.warmup), "--repeats", str(args.repeats),
        "--output", str(raw),
    ]
    if mode:
        cmd += ["--mode", mode]
    print(f"::group::{key} {dtype} {case}", flush=True)
    started = time.monotonic()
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
    elapsed = time.monotonic() - started
    if timed_out:
        return {"status": "timeout", "error": f"{case}: timed out after {args.timeout}s", "elapsed": elapsed}
    if proc.returncode == 0 and raw.exists():
        return {**json.loads(raw.read_text()), "status": "pass", "elapsed": elapsed}
    return {"status": "fail_to_run", "error": f"{case}: {log_error(log)}", "elapsed": elapsed}


def performance_row(name: str, eager: dict, compiled: dict) -> tuple[dict, str]:
    if eager["status"] != "pass":
        status = "eager_" + eager["status"] if eager["status"] == "fail_to_run" else eager["status"]
    else:
        status = compiled["status"]
    row = {"status": status, "elapsed": f"{eager['elapsed'] + compiled['elapsed']:.3f}"}
    if status == "pass":
        row.update({
            "speedup": f"{eager['median_ms'] / compiled['median_ms']:.6f}",
            "abs_latency": f"{compiled['median_ms']:.6f}",
            "eager_latency": f"{eager['median_ms']:.6f}",
        })
    else:
        row.update({"speedup": "0", "abs_latency": "0", "eager_latency": "0"})
    return row, "; ".join(r["error"] for r in (eager, compiled) if r.get("error"))


def accuracy_row(result: dict) -> tuple[dict, str]:
    accuracy = result.get("accuracy", result["status"])
    row = {
        "status": accuracy,
        "elapsed": f"{result['elapsed']:.3f}",
        "accuracy": accuracy,
        "max_abs_diff": f"{result.get('max_abs_diff', 0):.6g}",
        "cosine_similarity": f"{result.get('cosine_similarity', 0):.6f}",
    }
    return row, result.get("error", "")


def write_csv(path: Path, scenario: str, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_PREFIX + RESULT_COLS[scenario], restval="0")
        writer.writeheader()
        writer.writerows(rows)


def markdown(scenario: str, rows: list[tuple[dict, str]], args: argparse.Namespace) -> list[str]:
    if scenario == "performance":
        lines = [
            f"### Key models performance (median ms per action chunk, warmup {args.warmup}, repeats {args.repeats})",
            "",
            "| Model | dtype | Eager | Inductor | Speedup | Status |",
            "|---|---|---:|---:|---:|---|",
        ]
        for row, error in rows:
            lines.append(
                f"| {row['name']} | {row['dtype']} | {row['eager_latency']} | {row['abs_latency']} "
                f"| {row['speedup']} | {row['status']}{': ' + error if error else ''} |"
            )
    else:
        lines = [
            "### Key models accuracy (Inductor vs eager)",
            "",
            "| Model | dtype | Accuracy | Max abs diff | Cosine | Error |",
            "|---|---|---|---:|---:|---|",
        ]
        for row, error in rows:
            lines.append(
                f"| {row['name']} | {row['dtype']} | {row['accuracy']} | {row['max_abs_diff']} "
                f"| {row['cosine_similarity']} | {error} |"
            )
    return lines + [""]


def run_all(args: argparse.Namespace) -> None:
    models = load_models()
    keys = select_models(models, args.models)
    dtypes = select_dtypes(args.dtypes)
    scenarios = [s for s in args.scenario.split(",") if s in SCENARIOS]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not (keys and dtypes and scenarios):
        print("No key models case selected, nothing to run")
        (args.output_dir / "summary.md").write_text("")
        return
    summary = []
    for scenario in scenarios:
        for dtype in dtypes:
            rows = []
            for key in keys:
                if scenario == "performance":
                    row, error = performance_row(
                        models[key]["name"],
                        run_case(key, dtype, scenario, "eager", args),
                        run_case(key, dtype, scenario, "compile", args),
                    )
                else:
                    row, error = accuracy_row(run_case(key, dtype, scenario, "", args))
                row.update({
                    "dev": "xpu", "backend": "inductor", "suite": SUITE, "dtype": dtype,
                    "mode": "inference", "name": models[key]["name"], "scenario": scenario, "batch_size": "1",
                })
                rows.append((row, error))
            write_csv(args.output_dir / f"inductor-{SUITE}-{dtype}-inference-xpu-{scenario}.csv",
                      scenario, [row for row, _ in rows])
            summary += markdown(scenario, rows, args)
    (args.output_dir / "summary.md").write_text("\n".join(summary))
    print("\n".join(summary))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default=os.environ.get("MODEL_ONLY_NAME", ""),
                        help="Comma-separated model keys or names. Empty runs all.")
    parser.add_argument("--dtypes", default="bfloat16", help=f"Comma-separated: {','.join(DTYPES)}")
    parser.add_argument("--scenario", default="performance", help="Comma-separated: accuracy,performance")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--timeout", type=int, default=3600, help="Seconds per case.")
    parser.add_argument("--output-dir", type=Path, default=Path(SUITE))
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--model", help=argparse.SUPPRESS)
    parser.add_argument("--dtype", choices=DTYPES, help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=("eager", "compile"), help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 2:
        raise SystemExit("--warmup must be >= 0 and --repeats >= 2")
    if args.worker:
        run_worker(args)
    else:
        run_all(args)


if __name__ == "__main__":
    main()
