# XPU Component Acceptance Test Scopes

This directory holds single-tier component acceptance scopes (`ut.yml`, `e2e.yaml`, and `README.md` per component) for qualifying Intel XPU software stack upgrades within a **6-hour wall-clock budget on 1x Intel Arc Pro B60 GPU** (`ZE_AFFINITY_MASK=0`).

## Component Hierarchy

1. **Framework Operator & Compiler Libraries (`3` scopes)**
   - `onednn/`: Eager & Inductor convolutions, GEMM/GroupedMM, FP8 `scaled_mm`, INT8/INT4 WoQ, LSTM, oneDNN SDPA, freezing, and `mkldnn` post-op fusions.
   - `sycltla/`: CUTLASS/CuTe SYCL Xe FMHA FlashAttention forward/backward, XPU SDPA backend dispatch, and Dynamo/Inductor/AOT compilation.
   - `triton-xpu/`: `@triton.jit` kernels/heuristics/codegen, FP8 dots, `grouped_mm` autotune, FlexAttention/FlexDecoding, combo/cooperative reductions, and OpInfo properties.
2. **Driver Sub-Components & Overall Union (`4` scopes)**
   - `neo/`: Compute Runtime UMD command batching, BCS/CCS copy engine & alignment, and USM residency.
   - `igc/`: Intel Graphics Compiler SPIR-V to vISA/Xe2 codegen, GRF register allocation, SWSB scheduling, DPAS/Triton/SYCL JIT, and ZEBIN AOT loading.
   - `l0/`: Level Zero command lists, XPU Command Graphs, expandable `MemPool`, multi-stream sync, DLPack, and Sysman queries.
   - `driver/`: Exact deduplicated union of `neo ∪ igc ∪ l0`.
3. **OMIX Sub-Components & Overall Union (`5` scopes)**
   - `driver/`: Overall Driver scope above (`neo ∪ igc ∪ l0`).
   - `compiler/`: oneAPI DPC++/SYCL compiler (`icpx`), `libsycl`/`libur`, AOTInductor packaging/custom ops, C++ JIT/AOT extensions, and native SYCL ATen kernels.
   - `onemkl/`: oneMKL GPU DFT/FFT, LAPACK (`lu_factor`/`lu_solve`, `solve_triangular`, `orgqr`), complex/vector BLAS, and SPBLAS CSR/BSR sparse ops.
   - `oneccl/`: oneCCL / XCCL v2 collectives, communicator split/coalescing, multi-stream event dependencies, and distributed FSDP/DTensor/TP/Pipelining (`>= 2` GPUs).
   - `pti/`: Profiling Tools Interface (`pti-gpu` / `libpti_view`) & Kineto `XPUPTI` kernel/runtime activity tracing, SYCL Graph correlation IDs, overlapping kernel timing, `MetricsScope` hardware telemetry, and C++ `libkineto/test/xpupti` GTests.
   - `omix/`: Exact deduplicated union of `driver ∪ compiler ∪ onemkl ∪ oneccl ∪ pti`.

## Design & Invariant Rules

1. **Zero pure-CPU leakage**: Only XPU/GPU classes (`*XPU`, `*Gpu*`) are selected; pure-CPU test files and `*CPU*` classes are excluded.
2. **Hierarchical deduplication**: `driver` is the exact deduplicated union of `neo`, `igc`, and `l0`; `omix` is the exact deduplicated union of `driver`, `compiler`, `onemkl`, `oneccl`, and `pti`.
3. **Contained in PyTorch `p0` (including `key_models`)**: Every E2E model (including the six `key_models` policies) and active UT selection across all 12 component acceptance scopes is included in `.ci/benchmarks/p0/`, except the `upstream_distributed` / `upstream_inductor` UT files tracked in `p1`/`p2` (modulo repository known-failure deselections and CPU-only class exclusions).
4. **Key models included**: All 12 component E2E scopes include the six `key_models` LeRobot VLA policies (`bfloat16` inference, 12 tasks per scope).

## How to Run

```bash
# Run both UT and E2E for any component on 1 GPU (generates scope_summary.md + scope_report.html)
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope <component> \
  --pytorch-root /path/to/pytorch

# Run UT only
ZE_AFFINITY_MASK=0 python .ci/benchmarks/run_scope.py \
  --test-scope <component> \
  --target ut \
  --pytorch-root /path/to/pytorch

# Run E2E only (accuracy + performance)
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope <component> \
  --target e2e \
  --pytorch-root /path/to/pytorch

# Preview resolved UT files and E2E task counts without executing
python .ci/benchmarks/run_scope.py \
  --test-scope <component> \
  --dry-run \
  --pytorch-root /path/to/pytorch
```
