# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

"""One process = one (backend, mode, op) run over all scenarios; writes one JSON.

Usually launched by runner.py. Each scenario is its own profiler session. A
scenario is a string of size letters run in order in every step, e.g. "s" or "sml".

Every step syncs the device after its calls, outside the op ranges. Without it the
launch queue fills up on long kernels, the launch blocks inside the op range and
hides the profiler cost; on XPU the kernel-to-op correlation is also lost for part
of the calls when the device runs far behind the host.

With --bubble N the process runs the kernel bubble scenario instead: every step
launches N tiny kernels back-to-back (cycling through --bubble-ops), then syncs.
Device events around each burst time it without relying on the profiler, so the
"off" mode (no profiler) gives the baseline gap between kernels. With --queued a
long head GEMM runs first in every step, so the host has enqueued the whole burst
before the device reaches it and only device-side gaps remain.

Bubble metrics (n kernels per burst, medians over steps):
- span: device events recorded right after the first and the last launch, i.e. from the
  end of the first kernel to the end of the last. slot = span / (n - 1) is kernel plus
  gap per kernel and uses no profiler timestamps. In the launch variant the events
  complete when the host submits them, so the span edges move by up to one launch; this
  cancels in slot differences. The start event is recorded between the first two
  launches, so the first gap also holds its cost (small at n=100, negligible at 1000).
- real gap = (span - kernel time) / (n - 1), with kernel time taken from the device-mode
  trace of the same repeat; it assumes the profiler does not change kernel durations.
- trace gap = start of a kernel minus end of the previous one in the device-mode trace.
- trace error = (span - span of the same kernels in the trace) / (n - 1), queued only.
- Only Kineto kernel activities count. Each kernel belongs to the step in which the host
  launched it (runtime or driver launch event with the same correlation id), and every
  step must hold exactly the expected kernels.
"""

import argparse
import bisect
import ctypes
import json
import math
import os
import statistics
import sys
import time
from contextlib import nullcontext

import torch
from backends import BACKENDS
from ops import first_working_dtype, OPS
from torch.autograd import DeviceType
from torch.profiler import profile, ProfilerActivity, schedule


def run_scenario(fns, scenario, acts, sched, sync):
    """One profiler session; returns the profiler and wall-clock timings of the active steps."""
    skip_first, wait, warmup, active = sched
    first = skip_first + wait + warmup
    last = first + active - 1
    calls = [fns[c] for c in scenario]
    with profile(
        activities=acts,
        schedule=schedule(
            skip_first=skip_first, wait=wait, warmup=warmup, active=active, repeat=1
        ),
    ) as prof:
        for i in range(last + 1):
            if i == first:
                t0 = time.perf_counter()
            for f in calls:
                f()
            sync()
            if i == last:
                t1 = time.perf_counter()
            # The step leaving the active phase stops the trace and flushes it.
            prof.step()
        t2 = time.perf_counter()
    t3 = time.perf_counter()
    return prof, {
        "wall_per_step_us": (t1 - t0) * 1e6 / active,
        "flush_ms": (t2 - t1) * 1e3,
        "exit_ms": (t3 - t2) * 1e3,
    }


def summarize(prof, op, scenario, mode, active):
    """Per-size host and device time per call of the target op."""
    # Post-processing is timed for the runtime estimate only, never counted as overhead.
    t = time.perf_counter()
    ka = prof.key_averages()
    key_averages_s = time.perf_counter() - t
    # cpu_only must not record device events, device mode must.
    has_device = any(e.device_type != DeviceType.CPU for e in ka)
    if has_device != (mode == "device"):
        raise RuntimeError(
            f"sanity check failed: mode={mode} but device events present={has_device}"
        )
    total = sum(e.count for e in ka if e.key == op.key)
    events = sorted(
        (e for e in prof.events() if e.name == op.key), key=lambda e: e.time_range.start
    )
    if total != len(events) or len(events) != active * len(scenario):
        raise RuntimeError(
            f"{op.key}: expected {active * len(scenario)} calls, key_averages={total} events={len(events)}"
        )
    # Every step calls the sizes in scenario order, so the i-th call maps to scenario[i % len].
    per_size = {}
    for c in dict.fromkeys(scenario):
        evs = [e for i, e in enumerate(events) if scenario[i % len(scenario)] == c]
        # Calls whose kernel was not correlated to the op would dilute the average.
        dev = [e.self_device_time_total for e in evs if e.self_device_time_total > 0]
        per_size[c] = {
            "count": len(evs),
            "host_total_us": sum(e.cpu_time_total for e in evs) / len(evs),
            "device_us": sum(dev) / len(dev) if dev else None,
            "device_correlated": len(dev) / len(evs),
        }
    return {"per_size": per_size, "key_averages_s": key_averages_s}


def run_bubble(fns, burst, acts, sched, sync, event, head=None, heads=0):
    """Steps of `burst` back-to-back launches and one sync; acts=None runs without a profiler.

    When the host is ahead (queued), the device span runs from the end of the burst's first
    kernel to the end of its last, so it holds the burst's other kernels and the n-1 gaps
    between them; the start event itself sits in the first gap. When the device waits for the
    host (launch), each event completes when the host submits it, so the span edges move by
    up to one launch. Launch cost per kernel includes the one start.record() call. With `heads`
    calls of `head` first, the host can enqueue the burst while the device runs the head.
    """
    skip_first, wait, warmup, active = sched
    first = skip_first + wait + warmup
    head_start, start, end = (event(enable_timing=True) for _ in range(3))
    spans, launches, queued = [], [], []
    ctx = (
        profile(
            activities=acts,
            schedule=schedule(
                skip_first=skip_first, wait=wait, warmup=warmup, active=active, repeat=1
            ),
        )
        if acts
        else nullcontext()
    )
    with ctx as prof:
        for i in range(first + active):
            if heads:
                head_start.record()
            t_head = time.perf_counter()
            for _ in range(heads):
                head()
            t = time.perf_counter()
            fns[0]()
            start.record()
            for k in range(1, burst):
                fns[k % len(fns)]()
            t_end = time.perf_counter()
            end.record()
            sync()
            if i >= first:
                spans.append(start.elapsed_time(end) * 1e3)
                launches.append((t_end - t) * 1e6 / burst)
                # Queued if the host launched heads and burst before the device got through
                # the head and the burst's first kernel; steps that weren't are only flagged.
                if heads:
                    queued.append(
                        (t_end - t_head) * 1e3 < head_start.elapsed_time(start)
                    )
            if prof is not None:
                prof.step()
    return prof, spans, launches, queued


# The queued head is one GEMM sized for the needed time (a long queue of small GEMMs
# can fill the launch queue and block the host); 4096 is the size it is timed at first.
HEAD_GEMM_BASE = 4096
HEAD_MEM_FRACTION = 0.25


def head_time_us(head, sync, event, iters=5):
    """Median device time of one head GEMM, from device events."""
    start, end = event(enable_timing=True), event(enable_timing=True)
    head()
    ts = []
    for _ in range(iters):
        start.record()
        head()
        end.record()
        sync()
        ts.append(start.elapsed_time(end) * 1e3)
    return statistics.median(ts)


def size_head(device, target_us, mem_fraction=HEAD_MEM_FRACTION):
    """Size and call count of the queued head GEMM so it takes at least target_us on the device."""
    gemm = OPS["gemm"]
    dtype_name = first_working_dtype(gemm, gemm.dtypes, device)
    if dtype_name is None:
        raise RuntimeError("queued: no supported dtype for the head GEMM")
    dt = getattr(torch, dtype_name)
    mod = torch.get_device_module(device.type)
    mod.empty_cache()
    sync, event = mod.synchronize, mod.Event
    base_us = head_time_us(gemm.setup(HEAD_GEMM_BASE, dt, device), sync, event)
    # GEMM time grows with M^3; stay within a fraction of free device memory.
    m_max = int((mem_fraction * mod.mem_get_info()[0] / gemm.nbytes(1, dt)[0]) ** 0.5)
    if m_max < 256:
        raise RuntimeError(
            f"queued: --mem-fraction {mem_fraction} is too small for the head GEMM"
        )
    m = min(m_max, int(HEAD_GEMM_BASE * (target_us / base_us) ** (1 / 3)))
    m = max(256, m // 64 * 64)
    call_us = head_time_us(gemm.setup(m, dt, device), sync, event)
    mod.empty_cache()
    return {
        "gemm": m,
        "dtype": dtype_name,
        "calls": math.ceil(target_us / call_us),
        "call_us": call_us,
    }


def summarize_bubble(prof, mode, active, spans, launches, queued, heads, burst):
    """Burst span and launch cost per kernel; in device mode also the gaps the trace shows."""

    def pct(xs, q):
        # Nearest rank.
        xs = sorted(xs)
        return xs[max(0, math.ceil(q * len(xs)) - 1)]

    # Queued variant: only steps where the host got ahead count (all if none did, flagged).
    use = list(range(len(spans)))
    if heads:
        use = [i for i, q in enumerate(queued) if q] or use
    res = {
        "steps": len(spans),
        "steps_used": len(use),
        "span_us": statistics.median(spans[i] for i in use),
        "span_p90_us": pct([spans[i] for i in use], 0.9),
        "launch_us": statistics.median(launches[i] for i in use),
        "queued_frac": sum(queued) / len(queued) if heads else None,
    }
    if prof is None:
        return res
    # Raw Kineto events: only these tell kernels apart from sync records and step annotations.
    events = prof.profiler.kineto_results.events()
    kernels = [e for e in events if e.activity_type() == "kernel"]
    if bool(kernels) != (mode == "device"):
        raise RuntimeError(
            f"sanity check failed: mode={mode} but {len(kernels)} device events"
        )
    if mode != "device":
        return res
    # A kernel belongs to the profiler step (host range) in which it was launched; the
    # launch is the runtime or driver API event with the same correlation id.
    launch_ns = {}
    for e in events:
        if e.activity_type().endswith(("_runtime", "_driver")):
            c = e.correlation_id()
            launch_ns[c] = min(launch_ns.get(c, e.start_ns()), e.start_ns())
    step_ranges = sorted(
        (e.start_ns(), e.end_ns())
        for e in events
        if e.device_type() == DeviceType.CPU and e.name().startswith("ProfilerStep#")
    )
    if len(step_ranges) != active:
        raise RuntimeError(
            f"{len(step_ranges)} profiler steps in the trace, expected {active}"
        )
    starts = [a for a, _ in step_ranges]
    per_step = [[] for _ in step_ranges]
    for k in kernels:
        t = launch_ns.get(k.correlation_id())
        i = bisect.bisect_right(starts, t) - 1 if t is not None else -1
        if i < 0 or t > step_ranges[i][1]:
            raise RuntimeError(
                f"kernel {k.name()[:60]} not launched inside a profiler step"
            )
        per_step[i].append(k)
    bad = [len(ks) for ks in per_step if len(ks) != heads + burst]
    if bad:
        raise RuntimeError(
            f"steps with {sorted(set(bad))} kernels, expected {heads + burst}: "
            "every bubble op and the head GEMM must launch exactly one kernel"
        )
    busy, gaps, tiny, step_gap, error = [], [], [], [], []
    # Steps and spans are both in step order.
    for ks, span in ((per_step[i], spans[i]) for i in use):
        # Each step starts with the head kernels; only the burst counts.
        ks = sorted(ks, key=lambda e: e.start_ns())[heads:]
        tiny += ks
        # The device span starts at the end of the first burst kernel (see run_bubble).
        b = sum(k.duration_ns() for k in ks[1:]) / 1e3
        trace_span = (ks[-1].end_ns() - ks[0].end_ns()) / 1e3
        busy.append(b)
        gaps += [(y.start_ns() - x.end_ns()) / 1e3 for x, y in zip(ks, ks[1:])]
        step_gap.append((trace_span - b) / (burst - 1))
        # How much longer the device events say the burst took than the trace does, per gap.
        error.append((span - trace_span) / (burst - 1))
    res["trace"] = {
        "kernels_per_step": burst,
        "busy_us": statistics.median(busy),
        "gap_step_us": statistics.median(step_gap),
        "error_us": statistics.median(error),
        "kernel_us": statistics.median(k.duration_ns() / 1e3 for k in tiny),
        "gap_mean_us": statistics.fmean(gaps),
        "gap_us": statistics.median(gaps),
        "gap_p90_us": pct(gaps, 0.9),
        "gap_p99_us": pct(gaps, 0.99),
    }
    return res


def loaded_profiler_libs(prefixes):
    """Paths of the profiling libraries this process actually loaded (not just installed)."""
    try:
        with open("/proc/self/maps") as f:
            return sorted(
                {
                    line.split()[-1]
                    for line in f
                    if line.rsplit("/", 1)[-1].startswith(prefixes)
                }
            )
    except OSError:
        return []


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--device-type", choices=list(BACKENDS), required=True)
    p.add_argument("--mode", choices=["off", "cpu_only", "device"], required=True)
    p.add_argument("--op", choices=list(OPS))
    p.add_argument("--dtype")
    p.add_argument("--size", action="append", help="letter=knob, e.g. s=1024")
    p.add_argument("--scenarios", help="comma separated, e.g. s,m,l,sm")
    p.add_argument(
        "--bubble", type=int, help="kernel bubble scenario: launches per step"
    )
    p.add_argument(
        "--bubble-ops",
        default="add,gemm,fill",
        help="ops cycled in a burst, smallest size",
    )
    p.add_argument(
        "--queued",
        action="store_true",
        help="bubble: run a long head GEMM before each burst",
    )
    p.add_argument(
        "--head-m", type=int, help="queued: head GEMM size (default: sized here)"
    )
    p.add_argument(
        "--heads", type=int, default=1, help="queued: head GEMM calls with --head-m"
    )
    p.add_argument(
        "--head-us-per-kernel",
        type=float,
        default=60.0,
        help="queued: head device time per burst kernel; must exceed the launch cost",
    )
    p.add_argument("--schedule", required=True, help="skip_first,wait,warmup,active")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if args.bubble is None:
        bubble_only = [
            "--queued",
            "--head-m",
            "--heads",
            "--head-us-per-kernel",
            "--bubble-ops",
        ]
        given = [
            f
            for f in bubble_only
            if any(a == f or a.startswith(f + "=") for a in sys.argv[1:])
        ]
        if given:
            p.error(f"{', '.join(given)}: valid only with --bubble")
    elif not args.queued and (args.head_m is not None or args.heads != 1):
        p.error("--head-m and --heads are valid only with --queued")
    elif args.heads != 1 and args.head_m is None:
        p.error("--heads is valid only with --head-m")
    if args.bubble is not None and args.bubble < 2:
        p.error("--bubble needs at least 2 launches per step")
    if args.bubble is not None:
        names = args.bubble_ops.split(",")
        unknown = [n for n in names if n not in OPS]
        if unknown:
            p.error(f"unknown --bubble-ops {unknown}; choose from {list(OPS)}")
        multi = [n for n in names if not OPS[n].one_kernel]
        if multi:
            p.error(f"--bubble-ops {multi} do not launch exactly one kernel per call")
        if args.head_us_per_kernel <= 0:
            p.error("--head-us-per-kernel must be > 0")
        if args.head_m is not None and (args.head_m < 1 or args.heads < 1):
            p.error("--head-m and --heads must be >= 1")
    if args.bubble is None and (
        args.mode == "off" or None in (args.op, args.dtype, args.size, args.scenarios)
    ):
        p.error(
            "without --bubble: --op, --dtype, --size, --scenarios needed; no mode off"
        )

    try:
        sched = [int(x) for x in args.schedule.split(",")]
    except ValueError:
        sched = []
    if len(sched) != 4 or min(sched) < 0 or sched[3] < 1:
        p.error(
            "--schedule takes skip_first,wait,warmup,active: integers >= 0, active >= 1"
        )
    device = torch.device(args.device_type, 0)
    sync = torch.get_device_module(args.device_type).synchronize
    backend = BACKENDS[args.device_type]
    acts = None if args.mode == "off" else [ProfilerActivity.CPU]
    if args.mode == "device":
        acts.append(backend.activity)

    if args.bubble is not None:
        ops = [OPS[n] for n in names]
        dtypes = {op.name: first_working_dtype(op, op.dtypes, device) for op in ops}
        missing = [n for n, dt in dtypes.items() if dt is None]
        if missing:
            raise RuntimeError(f"no supported dtype on this device for {missing}")
        fns = [
            op.setup(op.knob_min, getattr(torch, dtypes[op.name]), device) for op in ops
        ]
        for _ in range(20):
            for f in fns:
                f()
        sync()
        event = torch.get_device_module(args.device_type).Event
        head, heads, head_info = (
            None,
            0,
            {"gemm": None, "dtype": None, "calls": 0, "call_us": None},
        )
        if args.queued:
            gemm = OPS["gemm"]
            if args.head_m:
                # Sized once by runner.py, so every mode runs the same head.
                dt_name = first_working_dtype(gemm, gemm.dtypes, device)
                if dt_name is None:
                    raise RuntimeError("queued: no supported dtype for the head GEMM")
                head = gemm.setup(args.head_m, getattr(torch, dt_name), device)
                head_info = {
                    "gemm": args.head_m,
                    "dtype": dt_name,
                    "calls": args.heads,
                    "call_us": head_time_us(head, sync, event),
                }
            else:
                head_info = size_head(device, args.bubble * args.head_us_per_kernel)
                head = gemm.setup(
                    head_info["gemm"], getattr(torch, head_info["dtype"]), device
                )
            heads = head_info["calls"]
        if acts:
            run_bubble(fns, args.bubble, acts, (0, 0, 2, 5), sync, event, head, heads)
        prof, *timing = run_bubble(
            fns, args.bubble, acts, sched, sync, event, head, heads
        )
        out = {
            "bubble": args.bubble,
            # 2: span from the end of the first kernel; queued check includes the head launches.
            "bubble_version": 2,
            "variant": "queued" if args.queued else "launch",
            "ops": {
                op.name: {"knob": op.knob_min, "dtype": dtypes[op.name]} for op in ops
            },
            "head": head_info,
            **summarize_bubble(prof, args.mode, sched[3], *timing, heads, args.bubble),
        }
    else:
        out = run_ops(args, sched, device, sync, acts)
    out.update(
        mode=args.mode,
        device_type=args.device_type,
        schedule=dict(zip(["skip_first", "wait", "warmup", "active"], sched)),
    )
    # Read after the sessions, when the profiler has loaded its device library (PTI on XPU).
    libs = loaded_profiler_libs(backend.profiler_libs)
    version_lib = next(
        (p for p in libs if os.path.basename(p).startswith(backend.version_lib)), None
    )
    try:
        version = backend.lib_version(ctypes.CDLL(version_lib)) if version_lib else None
    except (OSError, AttributeError) as e:
        version = f"unknown ({e})"
    out.update(
        profiler_libs=libs,
        profiler_version=version,
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        torch=torch.__version__,
        torch_git=torch.version.git_version,
    )
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)


def run_ops(args, sched, device, sync, acts):
    """The kernel-based scenarios of one op; returns the per-scenario results."""
    op = OPS[args.op]
    dtype = getattr(torch, args.dtype)
    scenarios = args.scenarios.split(",")
    knobs = {c: int(k) for c, k in (s.split("=") for s in args.size)}

    # Allocate inputs and warm up the kernels before any profiling.
    fns = {c: op.setup(k, dtype, device) for c, k in knobs.items()}
    for _ in range(20):
        for f in fns.values():
            f()
    sync()
    # Kineto/PTI initialize on the first session; keep that out of scenario 1.
    run_scenario(fns, "".join(knobs), acts, (0, 0, 5, 50), sync)

    results = {}
    for scen in scenarios:
        prof, timing = run_scenario(fns, scen, acts, sched, sync)
        results[scen] = {**timing, **summarize(prof, op, scen, args.mode, sched[3])}
        del prof
    return {
        "op": op.name,
        "key": op.key,
        "dtype": args.dtype,
        "sizes": {c: {"knob": knobs[c], "shape": op.shape(knobs[c])} for c in knobs},
        "scenarios": results,
    }


if __name__ == "__main__":
    main()
