# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

"""Calibrate shapes and run the profiler overhead benchmark.

  python runner.py calibrate --out shapes.json
  python runner.py run --shapes shapes.json --out results/xpu [--quick]

Shapes are calibrated once (on XPU) and reused unchanged on every DUT. The
pre-flight guards skip (or with --step-down, shrink) shapes that don't fit the DUT.
"""

import argparse
import json
import os
import platform
import shutil
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
from backends import BACKENDS
from bench import size_head
from ops import first_working_dtype, OPS
from torch.profiler import profile, ProfilerActivity

HERE = Path(__file__).resolve().parent
# Kernel-time targets per size class (us), measured on the calibration device.
TARGETS_US = {"s": (1, 5), "m": (10, 30), "l": (100, 200)}
ISOLATED = ["s", "m", "l"]
ORDERINGS = ["sm", "ms", "sml", "slm", "lms", "lsm", "msl", "mls"]
# skip_first, wait, warmup, active
FULL_SCHEDULE = (100, 50, 50, 10200)
QUICK_SCHEDULE = (100, 50, 50, 1000)
MODES = ["cpu_only", "device"]
# Kernel bubble scenario: "off" runs without a profiler and gives the baseline gap.
BUBBLE_MODES = ["off", "cpu_only", "device"]
BUBBLE_OPS = "add,gemm,fill"
# About 20k kernels per session, whatever the burst length.
BUBBLE_KERNELS = 20000
BUBBLE_LAUNCH_US = 40
# "launch": tiny kernels wait for the host; "queued": a head GEMM lets the host run ahead.
BUBBLE_VARIANTS = "launch,queued"
HEAD_US_PER_KERNEL = 60
# Post-processing of the device-mode trace per burst kernel, for the runtime estimate.
BUBBLE_POSTPROC_US = 150
# Rough per-call costs for the runtime estimate, measured on XPU: post-processing
# (key_averages + events) per recorded op call, and device-mode host slowdown.
POSTPROC_US = {"cpu_only": 50, "device": 450}
DEVICE_HOST_FACTOR = 4
PROCESS_START_S = 10


def device_time_us(op, fn, device_type, iters=50, rounds=3):
    """Median kernel time per call from profiler device activity, synced per call as in bench.py.

    Event timing is host-bound for small kernels, so it can't hit the small target.
    """
    act = BACKENDS[device_type].activity
    sync = torch.get_device_module(device_type).synchronize
    for _ in range(10):
        fn()
    sync()
    times = []
    for _ in range(rounds):
        with profile(activities=[ProfilerActivity.CPU, act]) as prof:
            for _ in range(iters):
                fn()
                sync()
        dev = [
            e.self_device_time_total
            for e in prof.events()
            if e.name == op.key and e.self_device_time_total > 0
        ]
        if not dev:
            raise RuntimeError(f"{op.key}: no kernel correlated to the op")
        times.append(sum(dev) / len(dev))
    return statistics.median(times)


def host_time_us(fn, device_type, iters=50):
    """Unprofiled host time per call (launch cost), used for the runtime estimate."""
    sync = torch.get_device_module(device_type).synchronize
    fn()
    sync()
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    elapsed = time.perf_counter() - t
    sync()
    return elapsed * 1e6 / iters


def mem_budget(mem_fraction, device_type):
    """(device bytes, host bytes) an op may use: a fraction of free device memory and available RAM."""
    mod = torch.get_device_module(device_type)
    mod.empty_cache()
    free = mod.mem_get_info()[0]
    with open("/proc/meminfo") as f:
        avail = next(
            int(line.split()[1]) * 1024 for line in f if line.startswith("MemAvailable")
        )
    return mem_fraction * free, mem_fraction * avail


def fits(op, knob, dtype, budget):
    dev, host = op.nbytes(knob, dtype)
    return dev <= budget[0] and host <= budget[1]


def max_knob(op, dtype, budget):
    """Largest knob whose buffers fit the budget (doubling, then binary search)."""
    hi = op.knob_min
    while fits(op, hi * 2, dtype, budget):
        hi *= 2
    lo, hi = hi, hi * 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if fits(op, mid, dtype, budget) else (lo, mid)
    return lo


def calibrate_op(op, device_type, mem_fraction, tol=0.15):
    """Exponential + binary search of the knob for each kernel-time target."""
    device = torch.device(device_type, 0)
    dtype_name = first_working_dtype(op, op.dtypes, device)
    if dtype_name is None:
        sys.exit(
            f"{op.name}: none of {op.dtypes} works on this device; drop it from --ops"
        )
    dtype = getattr(torch, dtype_name)
    budget = mem_budget(mem_fraction, device_type)
    if not fits(op, op.knob_min, dtype, budget):
        sys.exit(
            f"{op.name}: even {op.knob}={op.knob_min} does not fit --mem-fraction {mem_fraction}; raise it or drop "
            "the op from --ops"
        )
    cap = max_knob(op, dtype, budget)
    measured = {}

    def measure(k):
        if k not in measured:
            measured[k] = device_time_us(op, op.setup(k, dtype, device), device_type)
        return measured[k]

    sizes = {}
    for c, (lo_us, hi_us) in TARGETS_US.items():
        target = (lo_us + hi_us) / 2
        lo = hi = op.knob_min
        while measure(hi) < target and hi < cap:
            lo, hi = hi, min(hi * 2, cap)
        flags = []
        if measure(hi) < lo_us:
            flags.append("capped")
        elif hi == op.knob_min and measure(hi) > hi_us:
            flags.append("floor-limited")
        best = min((lo, hi), key=lambda k: abs(measure(k) - target))
        if measure(lo) < target <= measure(hi):
            for _ in range(30):
                if abs(measure(best) - target) <= tol * target or hi - lo <= 1:
                    break
                mid = (lo + hi) // 2
                best = min((best, mid), key=lambda k: abs(measure(k) - target))
                lo, hi = (mid, hi) if measure(mid) < target else (lo, mid)
        sizes[c] = {
            "knob": best,
            "shape": op.shape(best),
            "device_us": measure(best),
            "flags": flags,
        }
        print(
            f"  {op.name} {c}: {op.knob}={best} device={measure(best):.2f}us target={lo_us}-{hi_us}us {' '.join(flags)}"
        )
    return {
        "dtype": dtype_name,
        "knob": op.knob,
        "sizes": sizes,
        "trail": sorted(measured.items()),
    }


def calibrate(device_type, op_names, mem_fraction):
    """Calibrate every op on this device; the result is written as shapes.json."""
    ops = {}
    for name in op_names:
        print(f"calibrating {name}")
        ops[name] = calibrate_op(OPS[name], device_type, mem_fraction)
    return {
        "calibrated_on": {
            "device_type": device_type,
            "device_name": torch.get_device_module(device_type).get_device_name(0),
            "torch": torch.__version__,
            "torch_git": torch.version.git_version,
        },
        "argv": sys.argv,
        "mem_fraction": mem_fraction,
        "targets_us": TARGETS_US,
        "ops": ops,
    }


def preflight(op, cal, device_type, args):
    """Check each imported shape on the DUT; skip or step down what doesn't fit."""
    device = torch.device(device_type, 0)
    fallbacks = (
        op.dtypes[op.dtypes.index(cal["dtype"]) :]
        if cal["dtype"] in op.dtypes
        else [cal["dtype"]]
    )
    dtype_name = first_working_dtype(op, fallbacks, device)
    out = {
        "dtype": dtype_name,
        "dtype_fallback": dtype_name != cal["dtype"],
        "sizes": {},
    }
    if dtype_name is None:
        out["sizes"] = {
            c: {
                "knob": s["knob"],
                "flags": list(s["flags"]),
                "status": "skipped (dtype)",
                "reason": f"none of {fallbacks} works",
            }
            for c, s in cal["sizes"].items()
        }
        return out
    dtype = getattr(torch, dtype_name)
    budget = mem_budget(args.mem_fraction, device_type)

    def check(knob):
        if not fits(op, knob, dtype, budget):
            dev, host = op.nbytes(knob, dtype)
            return (
                "skipped (oom)",
                f"needs {dev / 2**20:.0f} MiB device / {host / 2**20:.0f} MiB host, budget {budget[0] / 2**20:.0f} / "
                f"{budget[1] / 2**20:.0f} MiB",
                None,
            )
        fn = op.setup(knob, dtype, device)
        dev_us = device_time_us(op, fn, device_type)
        if dev_us > args.max_call_us:
            return (
                "skipped (too slow)",
                f"device {dev_us:.0f}us > --max-call-us {args.max_call_us:.0f}",
                None,
            )
        return "ok", "", {"device_us": dev_us, "host_us": host_time_us(fn, device_type)}

    for c, s in cal["sizes"].items():
        status, reason, timing = check(s["knob"])
        entry = {
            "knob": s["knob"],
            "calibrated_device_us": s["device_us"],
            "flags": list(s["flags"]),
        }
        if status != "ok" and args.step_down:
            # Stay above the next smaller size class, or the two sizes would be the same shape.
            classes = list(TARGETS_US)
            i = classes.index(c)
            floor_us = TARGETS_US[classes[i - 1]][1] if i else 0
            for k, cal_us in sorted(cal["trail"], reverse=True):
                if k < s["knob"] and cal_us > floor_us:
                    st, _, timing = check(k)
                    if st == "ok":
                        entry["flags"].append(f"stepped-down from {s['knob']}")
                        entry["knob"], status = k, "ok"
                        entry["calibrated_device_us"] = dict(cal["trail"])[k]
                        break
        entry.update(
            status=status, reason=reason if status != "ok" else "", **(timing or {})
        )
        if status == "ok":
            entry["shape"] = op.shape(entry["knob"])
        out["sizes"][c] = entry
        detail = (
            f"device={entry['device_us']:.2f}us host={entry['host_us']:.2f}us"
            if status == "ok"
            else reason
        )
        print(f"  {op.name} {c}: {status} {op.knob}={entry['knob']} {detail}")
    torch.get_device_module(device_type).empty_cache()
    return out


def estimate_s(pf, scenarios, schedule, repeats):
    """Rough runtime (s) of one op over all scenarios, modes and repeats, from pre-flight timings."""
    steps, active = sum(schedule), schedule[3]
    if not scenarios:
        return 0.0
    sizes = pf["sizes"]
    total = 0.0
    for mode in MODES:
        factor = DEVICE_HOST_FACTOR if mode == "device" else 1
        per_proc = PROCESS_START_S
        for scen in scenarios:
            step_us = sum(
                sizes[c]["device_us"] + factor * sizes[c]["host_us"] for c in scen
            )
            per_proc += (steps * step_us + active * len(scen) * POSTPROC_US[mode]) / 1e6
        total += per_proc * repeats
    return total


def bubble_schedule(burst):
    return (10, 5, 5, max(20, BUBBLE_KERNELS // burst))


def run_cmd(cmd):
    # stdout of cmd, or None if it is missing or fails.
    try:
        return subprocess.run(
            cmd, capture_output=True, text=True, timeout=30
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def read(path):
    # File content, or None if unreadable.
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def cgroup_cpu_quota():
    """'<quota> <period>' or 'max <period>', from cgroup v2 cpu.max or v1 cpu.cfs_*."""
    for line in (read("/proc/self/cgroup") or "").splitlines():
        _, controllers, path = line.split(":", 2)
        if controllers == "":
            v2 = read(f"/sys/fs/cgroup{path}/cpu.max")
            if v2:
                return v2
        elif "cpu" in controllers.split(","):
            base = f"/sys/fs/cgroup/{controllers}{path}"
            quota, period = (
                read(f"{base}/cpu.cfs_quota_us"),
                read(f"{base}/cpu.cfs_period_us"),
            )
            if quota and period:
                return f"{'max' if quota == '-1' else quota} {period}"
    return None


def probe_env(device_type, pinning, child_env):
    """Host, device, driver and library info stored as env.json and shown in the report setup."""
    backend = BACKENDS[device_type]
    mod = torch.get_device_module(device_type)
    props = mod.get_device_properties(0)
    lscpu = run_cmd(["lscpu"]) or ""
    return {
        "host": {
            "hostname": platform.node(),
            "cpu_model": next(
                (
                    line.split(":", 1)[1].strip()
                    for line in lscpu.splitlines()
                    if line.startswith("Model name")
                ),
                platform.processor(),
            ),
            "lscpu": lscpu,
            "nproc": os.cpu_count(),
            "pinning": pinning,
            "cgroup_cpu_max": cgroup_cpu_quota(),
            "cpu_governor": read(
                "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"
            ),
            "mem_available_bytes": int(mem_budget(1.0, device_type)[1]),
        },
        "python": sys.version,
        "torch": torch.__version__,
        "torch_git": torch.version.git_version,
        "device_type": device_type,
        "device_count": mod.device_count(),
        "device_name": mod.get_device_name(0),
        "device_properties": str(props),
        "device_mem_free_total": list(mod.mem_get_info()),
        "driver": props.driver_version
        if device_type == "xpu"
        else run_cmd(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
        ),
        "smi": run_cmd(backend.smi),
        "env": {
            k: child_env.get(k)
            for k in [
                *(b.visible_devices_env for b in BACKENDS.values()),
                "OMP_NUM_THREADS",
                "LD_LIBRARY_PATH",
            ]
        },
    }


def run(args):
    """Pre-flight every op, check the runtime budget, then run bench.py per (repeat, op, mode)."""
    device_type = args.device_type
    out = Path(args.out)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    op_names = args.ops.split(",")

    if args.match == "time":
        print("calibrating on the DUT (--match time)")
        shapes = calibrate(device_type, op_names, args.mem_fraction)
    else:
        shapes = json.loads(Path(args.shapes).read_text())
    (out / "shapes.json").write_text(json.dumps(shapes, indent=1))

    # Pin every bench process to the same cores and match OMP threads to them.
    prefix = []
    cpus = None if args.cpus == "none" else args.cpus
    if cpus and shutil.which("taskset"):
        prefix = ["taskset", "-c", cpus]
    elif cpus:
        print("taskset not found, running unpinned")
    child_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT")
    }
    if prefix:
        ncpu = subprocess.run(
            [*prefix, "nproc"], env=child_env, capture_output=True, text=True
        )
        if ncpu.returncode != 0:
            sys.exit(
                f"taskset -c {cpus} failed: {ncpu.stderr.strip()} (pass --cpus with cores this process may use, or "
                "--cpus none)"
            )
        child_env["OMP_NUM_THREADS"] = ncpu.stdout.strip()
    elif "OMP_NUM_THREADS" in os.environ:
        child_env["OMP_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"]
    pinning = " ".join(prefix) or "none"
    env = probe_env(device_type, pinning, child_env)
    (out / "env.json").write_text(json.dumps(env, indent=1))
    print(
        f"DUT: {env['device_name']} x{env['device_count']}, {env['host']['cpu_model']}"
    )

    schedule = QUICK_SCHEDULE if args.quick else FULL_SCHEDULE
    plan = {}
    for name in op_names:
        if name not in shapes["ops"]:
            sys.exit(
                f"{name} is not in {args.shapes or 'the calibration'}; calibrate it first"
            )
        print(f"pre-flight {name}")
        pf = preflight(OPS[name], shapes["ops"][name], device_type, args)
        ok = {c for c, s in pf["sizes"].items() if s["status"] == "ok"}
        # Only scenarios whose sizes all passed pre-flight.
        pf["scenarios"] = [s for s in ISOLATED + ORDERINGS if set(s) <= ok]
        plan[name] = pf

    total = 0.0
    for name, pf in plan.items():
        est = estimate_s(pf, pf["scenarios"], schedule, args.repeats)
        total += est
        print(
            f"estimate {name}: {est / 60:.1f} min ({len(pf['scenarios'])} scenarios x {len(MODES)} modes x "
            f"{args.repeats} repeats)"
        )
    bursts = [] if args.bubble == "none" else [int(b) for b in args.bubble.split(",")]
    variants = args.bubble_variants.split(",")
    for v in variants:
        per_kernel_us = BUBBLE_LAUNCH_US + (
            args.head_us_per_kernel if v == "queued" else 0
        )
        for b in bursts:
            steps, active = sum(bubble_schedule(b)), bubble_schedule(b)[3]
            est = args.repeats * (
                len(BUBBLE_MODES) * (PROCESS_START_S + steps * b * per_kernel_us / 1e6)
                + active * b * BUBBLE_POSTPROC_US / 1e6
            )
            total += est
            print(
                f"estimate bubble {v} {b}: {est / 60:.1f} min ({len(BUBBLE_MODES)} modes x {args.repeats} repeats)"
            )
    print(f"estimate total: {total / 60:.1f} min (budget {args.time_budget:.0f} min)")
    if total > args.time_budget * 60:
        sys.exit(
            "over --time-budget; use --quick, fewer --repeats, fewer --ops, or raise --time-budget"
        )

    # The mode order is reversed on every other repeat, so slow drift (thermal, clocks,
    # background load) does not always favor the same mode.
    runs = {name: {m: [] for m in MODES} for name in plan}
    bubble_runs = {
        v: {str(b): {m: [] for m in BUBBLE_MODES} for b in bursts} for v in variants
    }
    # The queued head is sized once per burst here, so all modes run the same head.
    heads = {}
    if "queued" in variants:
        for b in bursts:
            heads[str(b)] = size_head(
                torch.device(device_type, 0),
                b * args.head_us_per_kernel,
                args.mem_fraction,
            )
            h = heads[str(b)]
            print(
                f"queued head for burst {b}: {h['calls']} x gemm {h['gemm']} ({h['call_us']:.0f} us each)"
            )

    result = {
        "args": vars(args),
        "argv": sys.argv,
        "schedule": dict(zip(["skip_first", "wait", "warmup", "active"], schedule)),
        "pinning": pinning,
        "plan": plan,
        "runs": runs,
        "bubble": {
            "ops": args.bubble_ops.split(","),
            "heads": heads,
            "runs": bubble_runs,
        },
        "mode_order": "as listed on even repeats, reversed on odd repeats",
        "complete": False,
        "failed": None,
    }

    def save():
        # Write then rename, so an interrupted write never leaves a truncated results.json.
        tmp = out / "results.json.tmp"
        tmp.write_text(json.dumps(result, indent=1))
        os.replace(tmp, out / "results.json")

    terminated = []

    def fail(tag, cmd, reason, stderr=""):
        if terminated and not reason.startswith("terminated"):
            reason = f"terminated (SIGTERM; {reason})"
        result["failed"] = {
            "process": tag,
            "reason": reason,
            "cmd": cmd,
            "stderr": stderr[-3000:],
        }
        save()
        sys.exit(
            f"bench {reason}: {' '.join(cmd)}\n{stderr[-3000:]}\n"
            f"runs finished so far are in {out / 'results.json'}"
        )

    current = [None]
    # SIGTERM (kill, timeout(1), a job scheduler) takes the Ctrl-C path, which saves and stops.

    def on_term(signum, frame):
        terminated.append(signum)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, on_term)

    def bench(tag, args_):
        # Everything finished so far is on disk before the next process starts.
        save()
        current[0] = tag
        raw = out / "raw" / f"{tag}.json"
        cmd = prefix + [
            sys.executable,
            str(HERE / "bench.py"),
            "--device-type",
            device_type,
        ]
        cmd += args_ + ["--out", str(raw)]
        t = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                env=child_env,
                capture_output=True,
                text=True,
                timeout=args.process_timeout * 60,
            )
        except subprocess.TimeoutExpired as e:
            # TimeoutExpired keeps the output as bytes even with text=True.
            o, err = (
                x.decode(errors="replace") if isinstance(x, bytes) else ""
                for x in (e.stdout, e.stderr)
            )
            (out / "logs" / f"{tag}.log").write_text(o + err)
            fail(tag, cmd, f"timed out after {args.process_timeout:g} min", err)
        except KeyboardInterrupt:
            fail(tag, cmd, "terminated (SIGTERM)" if terminated else "interrupted")
        (out / "logs" / f"{tag}.log").write_text(proc.stdout + proc.stderr)
        if proc.returncode != 0:
            fail(tag, cmd, f"failed with exit code {proc.returncode}", proc.stderr)
        print(f"{tag}: {time.perf_counter() - t:.0f}s")
        return json.loads(raw.read_text())

    try:
        for r in range(args.repeats):
            for name, pf in plan.items():
                if not pf["scenarios"]:
                    continue
                for mode in MODES if r % 2 == 0 else MODES[::-1]:
                    sizes = [
                        f"--size={c}={s['knob']}"
                        for c, s in pf["sizes"].items()
                        if s["status"] == "ok"
                    ]
                    runs[name][mode].append(
                        bench(
                            f"{name}_{mode}_r{r}",
                            ["--mode", mode, "--op", name, "--dtype", pf["dtype"]]
                            + ["--scenarios", ",".join(pf["scenarios"])]
                            + ["--schedule", ",".join(map(str, schedule)), *sizes],
                        )
                    )
            for v in variants:
                for b in bursts:
                    for mode in BUBBLE_MODES if r % 2 == 0 else BUBBLE_MODES[::-1]:
                        bubble_runs[v][str(b)][mode].append(
                            bench(
                                f"bubble_{v}{b}_{mode}_r{r}",
                                [
                                    "--mode",
                                    mode,
                                    "--bubble",
                                    str(b),
                                    "--bubble-ops",
                                    args.bubble_ops,
                                ]
                                + ["--schedule", ",".join(map(str, bubble_schedule(b)))]
                                + (
                                    [
                                        "--queued",
                                        "--head-m",
                                        str(heads[str(b)]["gemm"]),
                                        "--heads",
                                        str(heads[str(b)]["calls"]),
                                    ]
                                    if v == "queued"
                                    else []
                                ),
                            )
                        )
            save()
    except SystemExit:
        raise
    except BaseException as e:
        reason = (
            ("terminated (SIGTERM)" if terminated else "interrupted")
            if isinstance(e, KeyboardInterrupt)
            else f"{type(e).__name__}: {e}"
        )
        result["failed"] = {
            "process": current[0],
            "reason": reason[:500],
            "cmd": None,
            "stderr": "",
        }
        save()
        sys.exit(
            f"run stopped ({reason}); runs finished so far are in {out / 'results.json'}"
        )

    result["complete"] = True
    save()
    print(f"wrote {out / 'results.json'}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ["calibrate", "run"]:
        s = sub.add_parser(name)
        s.add_argument(
            "--device-type",
            choices=list(BACKENDS),
            default="xpu"
            if hasattr(torch, "xpu") and torch.xpu.is_available()
            else "cuda",
        )
        s.add_argument("--ops", default=",".join(OPS))
        s.add_argument(
            "--mem-fraction",
            type=float,
            default=0.25,
            help="max fraction of free device / host memory per op",
        )
        s.add_argument("--out", required=True)
    r = sub.choices["run"]
    r.add_argument(
        "--shapes", help="shapes.json from calibrate (required unless --match time)"
    )
    r.add_argument("--match", choices=["shape", "time"], default="shape")
    r.add_argument("--repeats", type=int, default=5)
    r.add_argument(
        "--quick",
        action="store_true",
        help=f"active={QUICK_SCHEDULE[3]} instead of {FULL_SCHEDULE[3]}",
    )
    r.add_argument("--cpus", default="0-7", help="taskset core list, or 'none'")
    r.add_argument("--max-call-us", type=float, default=2000)
    r.add_argument("--time-budget", type=float, default=30, help="minutes")
    r.add_argument("--step-down", action="store_true")
    r.add_argument(
        "--process-timeout",
        type=float,
        default=30,
        help="minutes one bench process may run before the run stops",
    )
    r.add_argument(
        "--bubble",
        default="100,1000",
        help="kernel bubble scenario: launches per step, comma separated, or 'none'",
    )
    r.add_argument(
        "--bubble-ops",
        default=BUBBLE_OPS,
        help="ops cycled through in a burst, each at its smallest size",
    )
    r.add_argument(
        "--bubble-variants",
        default=BUBBLE_VARIANTS,
        help="launch (kernels wait for the host) and/or queued (host runs ahead)",
    )
    r.add_argument(
        "--head-us-per-kernel",
        type=float,
        default=HEAD_US_PER_KERNEL,
        help="queued: head GEMM device time per burst kernel; must exceed the launch cost",
    )
    args = p.parse_args()
    unknown = set(args.ops.split(",")) - set(OPS)
    lists = {"--ops": args.ops}
    if not 0 < args.mem_fraction <= 1:
        p.error("--mem-fraction must be in (0, 1]")
    if args.cmd == "run" and not args.cpus.strip():
        p.error("--cpus takes a core list (e.g. 0-7) or 'none'")
    if args.cmd == "run":
        lists.update(
            {"--bubble": args.bubble, "--bubble-variants": args.bubble_variants}
        )
        for opt in (
            "repeats",
            "process_timeout",
            "head_us_per_kernel",
            "time_budget",
            "max_call_us",
        ):
            if getattr(args, opt) <= 0:
                p.error(f"--{opt.replace('_', '-')} must be > 0")
    for opt, val in lists.items():
        items = val.split(",")
        if len(set(items)) != len(items):
            p.error(f"duplicate values in {opt} {val}")
    if args.cmd == "run":
        bad_ops = set(args.bubble_ops.split(",")) - set(OPS)
        if bad_ops:
            p.error(f"unknown --bubble-ops {sorted(bad_ops)}; choose from {list(OPS)}")
        multi = [n for n in args.bubble_ops.split(",") if not OPS[n].one_kernel]
        if multi and args.bubble != "none":
            p.error(f"--bubble-ops {multi} do not launch exactly one kernel per call")
        bad = set(args.bubble_variants.split(",")) - {"launch", "queued"}
        if bad:
            p.error(f"unknown --bubble-variants {sorted(bad)}; choose launch, queued")
        if args.bubble != "none" and any(
            not b.isdigit() or int(b) < 2 for b in args.bubble.split(",")
        ):
            p.error("--bubble takes launch counts >= 2, comma separated, or 'none'")
    if unknown:
        p.error(f"unknown --ops {sorted(unknown)}; choose from {list(OPS)}")

    if args.cmd == "calibrate":
        shapes = calibrate(args.device_type, args.ops.split(","), args.mem_fraction)
        Path(args.out).write_text(json.dumps(shapes, indent=1))
        print(f"wrote {args.out}")
    else:
        if args.match == "shape" and not args.shapes:
            p.error("--shapes is required unless --match time")
        run(args)


if __name__ == "__main__":
    main()
