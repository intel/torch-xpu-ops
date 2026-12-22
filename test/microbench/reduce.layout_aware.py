# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

"""Reusable microbenchmark for the unified layout-aware XPU reduction framework.

Supports:
  - Comparing individual schedules independently of automatic dispatch via
    TORCH_XPU_REDUCE_SCHEDULE (+ TORCH_XPU_REDUCE_SCHEDULE_DYNAMIC=1).
  - Hot-cache and cold-cache (rotating buffer working set > device LLC) timing.
  - Device execution time (XPU events), E2E latency, effective memory bandwidth,
    bandwidth efficiency (against empirically measured DRAM copy peak), and
    speedup ratios.
  - M/R/K sweeps, special layouts (contiguous, permuted, transposed output,
    sliced, broadcasted, multi-dim reductions), FP16/BF16/FP32/FP64, and all
    original PR #6561 (22 resnest SplitAttn) & PR #6587 (10 short-inner) cases.
  - Exporting JSON results and generating schedule-winner heatmaps.
"""

import argparse
import json
import math
import os
import statistics
import time
from pathlib import Path

import torch

DTYPE_MAP = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
    "fp64": torch.float64,
}

# All 22 original resnest SplitAttn NHWC sum(dim=1) workloads from PR #6561.
PR6561_CASES = [
    ("oob15_eval_resnest101e", "fp16", (512, 2, 512, 8, 8)),
    ("oob16_eval_resnest101e", "fp16", (512, 2, 64, 64, 64)),
    ("oob17_eval_resnest101e", "fp16", (512, 2, 128, 64, 64)),
    ("oob18_eval_resnest101e", "fp16", (512, 2, 128, 32, 32)),
    ("oob19_eval_resnest101e", "fp16", (512, 2, 256, 32, 32)),
    ("oob20_eval_resnest101e", "fp16", (512, 2, 256, 16, 16)),
    ("oob21_eval_resnest101e", "fp16", (512, 2, 512, 16, 16)),
    ("oob22_eval_timm_resnest", "fp16", (1024, 2, 64, 56, 56)),
    ("oob23_eval_timm_resnest", "fp16", (1024, 2, 128, 56, 56)),
    ("oob24_eval_timm_resnest", "fp16", (1024, 2, 256, 28, 28)),
    ("oob25_eval_timm_resnest", "fp16", (1024, 2, 512, 14, 14)),
    ("oob506_train_resnest101e", "bf16", (64, 2, 512, 8, 8)),
    ("oob511_train_resnest101e", "bf16", (64, 2, 64, 64, 64)),
    ("oob516_train_resnest101e", "bf16", (64, 2, 128, 64, 64)),
    ("oob517_train_resnest101e", "bf16", (64, 2, 128, 32, 32)),
    ("oob518_train_resnest101e", "bf16", (64, 2, 256, 32, 32)),
    ("oob519_train_resnest101e", "bf16", (64, 2, 256, 16, 16)),
    ("oob520_train_resnest101e", "bf16", (64, 2, 512, 16, 16)),
    ("oob621_train_timm_resnest", "bf16", (256, 2, 64, 56, 56)),
    ("oob622_train_timm_resnest", "bf16", (256, 2, 128, 56, 56)),
    ("oob623_train_timm_resnest", "bf16", (256, 2, 256, 28, 28)),
    ("oob624_train_timm_resnest", "bf16", (256, 2, 512, 14, 14)),
]

# All 10 original short-inner workloads from PR #6587.
PR6587_CASES = [
    ("oob213_perm_r8", "bf16", "perm5d", (512, 8, 8, 8, 8)),
    ("oob214_perm_r16", "bf16", "perm5d", (512, 16, 16, 16, 16)),
    ("oob297_perm_r12", "bf16", "perm5d", (1024, 8, 12, 8, 12)),
    ("oob298_perm_r12", "bf16", "perm5d", (4096, 4, 12, 4, 12)),
    ("oob299_perm_r12", "bf16", "perm5d", (4096, 8, 12, 8, 12)),
    ("oob547_perm_r32", "bf16", "perm5d", (512, 32, 32, 32, 32)),
    ("oob306_dense_r49", "bf16", "dense_inner", (256 * 1024, 49)),
    ("oob372_dense_r128", "bf16", "dense_inner", (64 * 12 * 64 * 64, 128)),
    ("oob509_dense_r256", "bf16", "dense_inner", (64 * 2 * 512, 256)),
    ("oob617_dense_r196", "bf16", "dense_inner", (256 * 2 * 512, 196)),
]


def measure_peak_dram_bw_gbps(device: str = "xpu") -> float:
    """Measure empirical device DRAM bandwidth via cold-cache large copy_."""
    # 256 MB read + 256 MB write = 512 MB >> 18 MB B60 LLC.
    # Use incompressible random bits so Xe2 lossless compression (Flat CCS)
    # does not inflate apparent bandwidth.
    numel = (256 * 1024 * 1024) // 4
    src = torch.randn(numel, dtype=torch.float32, device=device)
    dst = torch.empty(numel, dtype=torch.float32, device=device)
    for _ in range(5):
        dst.copy_(src)
    torch.xpu.synchronize()

    times_ms = []
    for _ in range(15):
        ev0 = torch.xpu.Event(enable_timing=True)
        ev1 = torch.xpu.Event(enable_timing=True)
        ev0.record()
        dst.copy_(src)
        ev1.record()
        torch.xpu.synchronize()
        times_ms.append(ev0.elapsed_time(ev1))
    med_s = statistics.median(times_ms) * 1e-3
    bw_gbps = (2.0 * numel * 4) / med_s / 1e9
    del src, dst
    torch.xpu.empty_cache()
    return bw_gbps


def make_case_tensors(kind: str, params: dict, dtype: torch.dtype, device: str):
    """Return (tensor_factory, dim, keepdim, logical_io_bytes, slot_bytes)."""
    elem = torch.empty((), dtype=dtype).element_size()

    if kind == "inner":
        M, R = params["M"], params["R"]
        dim, keepdim = 1, False
        in_bytes = M * R * elem
        out_bytes = M * elem

        def factory():
            return torch.randn((M, R), dtype=dtype, device=device)

        return factory, dim, keepdim, in_bytes + out_bytes, in_bytes + out_bytes

    if kind == "inner_sliced":
        M, R, pitch = params["M"], params["R"], params["pitch"]
        dim, keepdim = 1, False
        in_bytes = M * R * elem
        out_bytes = M * elem
        slot_bytes = M * pitch * elem + out_bytes

        def factory():
            return torch.randn((M, pitch), dtype=dtype, device=device)[:, :R]

        return factory, dim, keepdim, in_bytes + out_bytes, slot_bytes

    if kind == "inner_perm5d":
        N, A, R, B, C = params["shape"]
        dim, keepdim = 2, True
        in_bytes = N * A * R * B * C * elem
        out_bytes = N * A * B * C * elem

        def factory():
            phys = torch.randn((N, B, A, C, R), dtype=dtype, device=device)
            return phys.permute(0, 2, 4, 1, 3)

        return factory, dim, keepdim, in_bytes + out_bytes, in_bytes + out_bytes

    if kind == "outer_aligned":
        M, R, K = params["M"], params["R"], params["K"]
        dim, keepdim = 1, False
        in_bytes = M * R * K * elem
        out_bytes = M * K * elem

        def factory():
            return torch.randn((M, R, K), dtype=dtype, device=device)

        return factory, dim, keepdim, in_bytes + out_bytes, in_bytes + out_bytes

    if kind == "outer_transposed":
        B, R, K, M = params["B"], params["R"], params["K"], params["M"]
        dim, keepdim = 1, False
        # Physical [B, R, M, K] -> logical [B, R, K, M], sum(dim=1) -> dense [B, K, M]
        in_bytes = B * R * M * K * elem
        out_bytes = B * K * M * elem

        def factory():
            phys = torch.randn((B, R, M, K), dtype=dtype, device=device)
            return phys.permute(0, 1, 3, 2)

        return factory, dim, keepdim, in_bytes + out_bytes, in_bytes + out_bytes

    if kind == "resnest":
        N, R, C, H, W = params["shape"]
        dim, keepdim = 1, False
        in_bytes = N * R * C * H * W * elem
        out_bytes = N * C * H * W * elem

        def factory():
            phys = torch.randn((N, R, H, W, C), dtype=dtype, device=device)
            return phys.permute(0, 1, 4, 2, 3)

        return factory, dim, keepdim, in_bytes + out_bytes, in_bytes + out_bytes

    if kind == "broadcast_reduce":
        M, R, K = params["M"], params["R"], params["K"]
        dim, keepdim = 1, False
        in_bytes = M * R * K * elem
        out_bytes = M * K * elem
        slot_bytes = M * K * elem + out_bytes

        def factory():
            base = torch.randn((M, 1, K), dtype=dtype, device=device)
            return base.expand((M, R, K))

        return factory, dim, keepdim, in_bytes + out_bytes, slot_bytes

    if kind == "broadcast_parallel":
        M, R = params["M"], params["R"]
        dim, keepdim = 1, False
        in_bytes = M * R * elem
        out_bytes = M * elem
        slot_bytes = R * elem + out_bytes

        def factory():
            base = torch.randn((1, R), dtype=dtype, device=device)
            return base.expand((M, R))

        return factory, dim, keepdim, in_bytes + out_bytes, slot_bytes

    if kind == "multi_reduce_contig":
        M, R1, R2, K = params["M"], params["R1"], params["R2"], params["K"]
        dim, keepdim = (1, 2), False
        in_bytes = M * R1 * R2 * K * elem
        out_bytes = M * K * elem

        def factory():
            return torch.randn((M, R1, R2, K), dtype=dtype, device=device)

        return factory, dim, keepdim, in_bytes + out_bytes, in_bytes + out_bytes

    if kind == "multi_reduce_noncontig":
        R1, M, R2, K = params["R1"], params["M"], params["R2"], params["K"]
        dim, keepdim = (0, 2), False
        in_bytes = R1 * M * R2 * K * elem
        out_bytes = M * K * elem

        def factory():
            return torch.randn((R1, M, R2, K), dtype=dtype, device=device)

        return factory, dim, keepdim, in_bytes + out_bytes, in_bytes + out_bytes

    raise ValueError(f"Unknown case kind: {kind}")


def bench_one_case(
    kind: str,
    params: dict,
    dtype_name: str,
    schedules: list[str],
    peak_bw_gbps: float,
    cache_mode: str = "cold",
    iters: int = 15,
    warmup: int = 5,
    cold_ws_mb: int = 96,
    op_name: str = "sum",
    device: str = "xpu",
) -> dict:
    dtype = DTYPE_MAP[dtype_name]
    factory, dim, keepdim, io_bytes, slot_bytes = make_case_tensors(
        kind, params, dtype, device
    )

    # Rotate enough independent input+output buffers to exceed device LLC.
    if cache_mode == "cold":
        target_bytes = cold_ws_mb * 1024 * 1024
        max_vram_bytes = 2 * 1024 * 1024 * 1024  # cap at 2 GB per case
        n_slots = max(2, math.ceil(target_bytes / max(slot_bytes, 1)))
        n_slots = min(n_slots, max(1, max_vram_bytes // max(slot_bytes, 1)), 256)
    else:
        n_slots = 1

    inputs = [factory() for _ in range(n_slots)]

    def run_op(x):
        if op_name == "sum":
            return torch.sum(x, dim=dim, keepdim=keepdim)
        if op_name == "argmax":
            d = dim if isinstance(dim, int) else dim[0]
            return torch.argmax(x, dim=d, keepdim=keepdim)
        if op_name == "amax":
            return torch.amax(x, dim=dim, keepdim=keepdim)
        if op_name == "mean":
            return torch.mean(x, dim=dim, keepdim=keepdim)
        raise ValueError(f"Unsupported op: {op_name}")

    # Pre-allocate matching output buffers for out= measurement (avoids measuring
    # caching-allocator churn inside kernel device time, while also timing E2E).
    sample_out = run_op(inputs[0])
    outputs = [torch.empty_like(sample_out) for _ in range(n_slots)]
    del sample_out

    def run_op_out(x, out):
        if op_name == "sum":
            return torch.sum(x, dim=dim, keepdim=keepdim, out=out)
        if op_name == "argmax":
            d = dim if isinstance(dim, int) else dim[0]
            return torch.argmax(x, dim=d, keepdim=keepdim, out=out)
        if op_name == "amax":
            return torch.amax(x, dim=dim, keepdim=keepdim, out=out)
        if op_name == "mean":
            return torch.mean(x, dim=dim, keepdim=keepdim, out=out)
        raise ValueError(f"Unsupported op: {op_name}")

    # Pre-populate a cold-flush tensor when a single slot is already small and
    # n_slots hit the 256 cap (e.g., tiny shapes where 256 * slot_bytes < 96 MB).
    flush_buf = None
    if cache_mode == "cold" and n_slots * slot_bytes < cold_ws_mb * 1024 * 1024:
        flush_numel = (32 * 1024 * 1024) // 4  # 32 MB > 18 MB B60 LLC
        flush_buf = torch.empty(flush_numel, dtype=torch.float32, device=device)

    per_sched = {}
    for sched in schedules:
        os.environ["TORCH_XPU_REDUCE_SCHEDULE"] = sched
        for i in range(warmup):
            s = i % n_slots
            run_op_out(inputs[s], outputs[s])
        torch.xpu.synchronize()

        dev_us_list = []
        e2e_us_list = []
        for i in range(iters):
            s = i % n_slots
            if flush_buf is not None:
                flush_buf.fill_(float(i & 7))
                torch.xpu.synchronize()
            ev0 = torch.xpu.Event(enable_timing=True)
            ev1 = torch.xpu.Event(enable_timing=True)
            t0 = time.perf_counter()
            ev0.record()
            run_op_out(inputs[s], outputs[s])
            ev1.record()
            torch.xpu.synchronize()
            t1 = time.perf_counter()
            dev_us_list.append(ev0.elapsed_time(ev1) * 1e3)
            e2e_us_list.append((t1 - t0) * 1e6)

        dev_us = statistics.median(dev_us_list)
        e2e_us = statistics.median(e2e_us_list)
        bw_gbps = (io_bytes / (dev_us * 1e-6)) / 1e9 if dev_us > 0 else 0.0
        bw_eff = bw_gbps / peak_bw_gbps if peak_bw_gbps > 0 else 0.0
        per_sched[sched] = {
            "dev_us": round(dev_us, 3),
            "e2e_us": round(e2e_us, 3),
            "bw_gbps": round(bw_gbps, 2),
            "bw_eff": round(bw_eff, 4),
        }

    del inputs, outputs, flush_buf
    torch.xpu.empty_cache()

    gen_us = per_sched.get("generic", {}).get("dev_us")
    if gen_us:
        for v in per_sched.values():
            v["speedup_vs_generic"] = (
                round(gen_us / v["dev_us"], 3) if v["dev_us"] > 0 else 0.0
            )

    return {
        "kind": kind,
        "params": params,
        "dtype": dtype_name,
        "op": op_name,
        "cache": cache_mode,
        "io_bytes": io_bytes,
        "n_slots": n_slots,
        "results": per_sched,
    }


def run_suite(args) -> dict:
    os.environ["TORCH_XPU_REDUCE_SCHEDULE_DYNAMIC"] = "1"
    props = torch.xpu.get_device_properties(0)
    peak_bw = measure_peak_dram_bw_gbps()
    print(
        f"Device: {props.name} | EUs={props.gpu_eu_count} | "
        f"SLM={props.local_mem_size // 1024}KB | "
        f"LLC={props.last_level_cache_size // 1024}KB | "
        f"Empirical peak DRAM BW = {peak_bw:.1f} GB/s",
        flush=True,
    )

    records = []
    cache_modes = args.cache.split(",")

    if "inner_sweep" in args.suites:
        M_vals = [1, 8, 16, 31, 32, 33, 64, 128, 256, 1024, 4096, 16384]
        R_vals = [1, 2, 4, 8, 15, 16, 17, 31, 32, 33, 64, 128, 256, 1024]
        scheds = ["generic", "inner_slm", "inner_sg", "auto"]
        for dtype_name in args.dtypes.split(","):
            for cm in cache_modes:
                for M in M_vals:
                    for R in R_vals:
                        rec = bench_one_case(
                            "inner",
                            {"M": M, "R": R},
                            dtype_name,
                            scheds,
                            peak_bw,
                            cache_mode=cm,
                            iters=args.iters,
                            warmup=args.warmup,
                        )
                        records.append(rec)
                print(
                    f"  [inner_sweep] dtype={dtype_name} cache={cm} done ({len(M_vals) * len(R_vals)} pts)",
                    flush=True,
                )

    if "outer_aligned_sweep" in args.suites:
        # Representative (M, K) x R matrix covering all prompt M/K/R values.
        MK_vals = [
            (1, 32),
            (1, 64),
            (1, 128),
            (1, 256),
            (1, 1024),
            (8, 32),
            (8, 128),
            (8, 1024),
            (16, 16),
            (16, 64),
            (16, 256),
            (16, 1024),
            (31, 31),
            (32, 32),
            (33, 33),
            (64, 32),
            (64, 64),
            (64, 256),
            (64, 1024),
            (128, 128),
            (128, 1024),
            (256, 32),
            (256, 64),
            (256, 256),
            (256, 1024),
            (1024, 8),
            (1024, 16),
            (1024, 31),
            (1024, 32),
            (1024, 33),
            (1024, 64),
            (1024, 128),
            (1024, 256),
            (1024, 1024),
        ]
        R_vals = [1, 2, 4, 8, 15, 16, 17, 32, 64, 128, 256, 1024]
        scheds = ["generic", "outer_aligned_v1", "outer_aligned_v4", "auto"]
        for dtype_name in args.dtypes.split(","):
            for cm in cache_modes:
                for M, K in MK_vals:
                    for R in R_vals:
                        if M * R * K * 4 > 256 * 1024 * 1024:
                            continue
                        rec = bench_one_case(
                            "outer_aligned",
                            {"M": M, "R": R, "K": K},
                            dtype_name,
                            scheds,
                            peak_bw,
                            cache_mode=cm,
                            iters=args.iters,
                            warmup=args.warmup,
                        )
                        records.append(rec)
                print(
                    f"  [outer_aligned_sweep] dtype={dtype_name} cache={cm} done",
                    flush=True,
                )

    if "outer_transposed_sweep" in args.suites:
        # Investigate M, K, R, tile_utilization, and total_tiles thresholds!
        M_vals = [8, 16, 31, 32, 33, 64, 128, 256, 1024]
        K_vals = [8, 16, 31, 32, 33, 64, 128, 256, 1024]
        R_vals = [2, 4, 8, 15, 16, 17, 32, 64, 128, 256]
        scheds = ["generic", "outer_transposed_slm", "auto"]
        for dtype_name in args.dtypes.split(","):
            for cm in cache_modes:
                # 1) Full M x K heatmap at R=4 and R=16 with B chosen so
                #    total_tiles >= 256 (saturated GPU) and B=1 (small-grid check)
                for R in [4, 16]:
                    for M in M_vals:
                        for K in K_vals:
                            rt = math.ceil(M / 32)
                            ct = math.ceil(K / 32)
                            B = max(1, math.ceil(256 / (rt * ct)))
                            if B * R * M * K * 4 > 256 * 1024 * 1024:
                                B = max(1, (128 * 1024 * 1024) // (R * M * K * 4))
                            rec = bench_one_case(
                                "outer_transposed",
                                {"B": B, "R": R, "K": K, "M": M},
                                dtype_name,
                                scheds,
                                peak_bw,
                                cache_mode=cm,
                                iters=args.iters,
                                warmup=args.warmup,
                            )
                            records.append(rec)
                # 2) R sweep (2..256) at representative (B, M, K) + tile-count sweep
                for B, M, K in [
                    (1, 32, 32),
                    (8, 32, 32),
                    (32, 32, 32),
                    (64, 32, 32),
                    (128, 32, 32),
                    (64, 64, 64),
                    (64, 256, 128),
                    (16, 1024, 128),
                    (128, 16, 16),
                    (64, 16, 64),
                    (64, 8, 64),
                    (64, 31, 33),
                ]:
                    for R in R_vals:
                        if B * R * M * K * 4 > 256 * 1024 * 1024:
                            continue
                        rec = bench_one_case(
                            "outer_transposed",
                            {"B": B, "R": R, "K": K, "M": M},
                            dtype_name,
                            scheds,
                            peak_bw,
                            cache_mode=cm,
                            iters=args.iters,
                            warmup=args.warmup,
                        )
                        records.append(rec)
                print(
                    f"  [outer_transposed_sweep] dtype={dtype_name} cache={cm} done",
                    flush=True,
                )

    if "special_layouts" in args.suites:
        special_cases = [
            (
                "inner_sliced",
                {"M": 16384, "R": 12, "pitch": 64},
                ["generic", "inner_sg", "auto"],
            ),
            (
                "inner_sliced",
                {"M": 16384, "R": 64, "pitch": 96},
                ["generic", "inner_sg", "auto"],
            ),
            (
                "broadcast_reduce",
                {"M": 256, "R": 16, "K": 256},
                ["generic", "outer_aligned_v1", "outer_aligned_v4", "auto"],
            ),
            (
                "broadcast_parallel",
                {"M": 16384, "R": 16},
                ["generic", "inner_sg", "auto"],
            ),
            (
                "multi_reduce_contig",
                {"M": 256, "R1": 4, "R2": 4, "K": 256},
                ["generic", "outer_aligned_v1", "outer_aligned_v4", "auto"],
            ),
            (
                "multi_reduce_noncontig",
                {"R1": 4, "M": 256, "R2": 4, "K": 256},
                ["generic", "auto"],
            ),
        ]
        for dtype_name in ["fp16", "bf16", "fp32", "fp64"]:
            for cm in cache_modes:
                for kind, params, scheds in special_cases:
                    rec = bench_one_case(
                        kind,
                        params,
                        dtype_name,
                        scheds,
                        peak_bw,
                        cache_mode=cm,
                        iters=args.iters,
                        warmup=args.warmup,
                    )
                    records.append(rec)
        print("  [special_layouts] done", flush=True)

    if "pr_workloads" in args.suites:
        scheds = args.pr_schedules.split(",")
        for cm in cache_modes:
            for name, dt, shape in PR6561_CASES:
                rec = bench_one_case(
                    "resnest",
                    {"name": name, "shape": list(shape)},
                    dt,
                    scheds,
                    peak_bw,
                    cache_mode=cm,
                    iters=args.iters,
                    warmup=args.warmup,
                )
                records.append(rec)
            for name, dt, subkind, shape in PR6587_CASES:
                if subkind == "perm5d":
                    kind, params = "inner_perm5d", {"name": name, "shape": list(shape)}
                else:
                    kind, params = "inner", {"name": name, "M": shape[0], "R": shape[1]}
                rec = bench_one_case(
                    kind,
                    params,
                    dt,
                    scheds,
                    peak_bw,
                    cache_mode=cm,
                    iters=args.iters,
                    warmup=args.warmup,
                )
                records.append(rec)
            print(f"  [pr_workloads] cache={cm} done (32 cases)", flush=True)

    return {
        "device": {
            "name": props.name,
            "eu_count": props.gpu_eu_count,
            "subslice_count": props.gpu_subslice_count,
            "local_mem_size": props.local_mem_size,
            "last_level_cache_size": props.last_level_cache_size,
            "empirical_peak_dram_bw_gbps": round(peak_bw, 2),
        },
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--suites",
        nargs="+",
        default=["pr_workloads"],
        choices=[
            "inner_sweep",
            "outer_aligned_sweep",
            "outer_transposed_sweep",
            "special_layouts",
            "pr_workloads",
        ],
    )
    parser.add_argument("--dtypes", default="bf16,fp32")
    parser.add_argument("--cache", default="cold,hot")
    parser.add_argument("--iters", type=int, default=11)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--pr-schedules", default="auto")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    data = run_suite(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2))
    print(f"Wrote {len(data['records'])} benchmark records to {args.out}")


if __name__ == "__main__":
    main()
