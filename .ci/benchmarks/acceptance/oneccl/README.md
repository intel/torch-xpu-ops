# `oneccl` — oneCCL (XCCL) Acceptance Test Scope

Validates Intel oneAPI Collective Communications Library (oneCCL / `ProcessGroupXCCL` v2) on multi-GPU XPU hosts (`>= 2` GPUs; budgeted on `4x Intel Arc Pro B60 GPUs` so 2-rank and 4-rank split/pipelining collectives execute without skipping): collective primitives (`allreduce`, `allgather`, `reduce_scatter`, `alltoall`, `broadcast`), communicator split/coalescing, multi-stream event dependencies, and distributed FSDP1/FSDP2, DTensor, Tensor Parallel, Pipeline Parallel, and ZeRO, plus E2E Inductor integration sanity.

## Budget & Coverage Overview (4x Intel Arc Pro B60 GPUs (`NUM_GPUS>=2` required for XCCL collectives))

| Dimension | Configuration | Volume | Est. 4-GPU Time |
|---|---|---:|---:|
| **Unit Tests (`ut.yml`)** | 1 group(s), XPU-only | 20 files / ~788 cases | 31.7 min (0.53 h) |
| **E2E Benchmarks (`e2e.yaml`)** | `bfloat16` inference + `amp_fp16` training (`accuracy` & `performance`) | 22 inf + 13 trn = 70 tasks | 90.0 min (1.50 h) |
| **Total Scope** | Fits within `<= 6.0 h` multi-GPU collective acceptance cap | 20 UT files + 70 E2E tasks | **121.7 min (2.03 h)** |

> The `key_models` rows add 6 inference models (12 tasks) at `bfloat16`; the ~79 min estimate is based on the measured B60 key-models run.

## How to Test

```bash
# Run full oneccl acceptance scope (UT + E2E) and generate Markdown/HTML reports
ZE_AFFINITY_MASK=0,1,2,3 NUM_GPUS=4 python .ci/benchmarks/run_scope.py \
  --test-scope oneccl \
  --pytorch-root /path/to/pytorch

# Run Unit Tests only
ZE_AFFINITY_MASK=0,1,2,3 NUM_GPUS=4 python .ci/benchmarks/run_scope.py \
  --test-scope oneccl \
  --target ut \
  --pytorch-root /path/to/pytorch

# Run E2E Benchmarks only (optionally filter with --suite / --scenario / --model-only)
ZE_AFFINITY_MASK=0,1,2,3 NUM_GPUS=4 python .ci/benchmarks/run_scope.py \
  --test-scope oneccl \
  --target e2e \
  --pytorch-root /path/to/pytorch

# Dry-run to inspect resolved UT files and E2E tasks without executing
python .ci/benchmarks/run_scope.py --test-scope oneccl --dry-run --pytorch-root /path/to/pytorch
```

Outputs are written to `scope_results/<scope>/` (`scope_summary.json`, `scope_summary.md`, and interactive `scope_report.html`).

## Unit Test Cases (`ut.yml`)

### Group Summary

| Group | Files | Est. Cases | Est. 4-GPU Time |
|---|---:|---:|---:|
| `oneccl-xccl` | 20 | 788 | 31.7 min |

Per-file selectors (`select` / `filter` / `exclude` / `skip`) and estimated case counts (`# ~N cases` comments) are maintained inline in [`ut.yml`](ut.yml); E2E model lists are in [`e2e.yaml`](e2e.yaml).

## E2E Benchmark Cases (`e2e.yaml`)

| Suite | Inference (`bfloat16`) | Training (`amp_fp16`) | Tasks (`accuracy` + `performance`) |
|---|---:|---:|---:|
| `torchbench` | 7 models | 6 models | 26 |
| `timm_models` | 3 models | 3 models | 12 |
| `huggingface` | 6 models | 4 models | 20 |
| `key_models` | 6 models | — | 12 |
| **Total** | **22 models** | **13 models** | **70** |
