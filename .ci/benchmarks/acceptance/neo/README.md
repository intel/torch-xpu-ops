# `neo` — NEO (Compute Runtime UMD) Acceptance Test Scope

Validates Intel Graphics Compute Runtime (NEO UMD) command-queue/command-list batching and recycling, BCS/CCS copy-engine host/device transfers and alignment, USM virtual-memory, `expandable_segments`, and IPC multiprocessing residency (`test/test_xpu.py`, `test/test_xpu_expandable_segments.py`, `test/test_multiprocessing.py`), stream/event synchronization, and Inductor memory planning.

## Budget & Coverage Overview (1x Intel Arc Pro B60 GPU)

| Dimension | Configuration | Volume | Est. 1-GPU Time |
|---|---|---:|---:|
| **Unit Tests (`ut.yml`)** | 1 group(s), XPU-only | 16 files / ~851 cases | 10.2 min (0.17 h) |
| **E2E Benchmarks (`e2e.yaml`)** | `bfloat16` inference + `amp_fp16` training (`accuracy` & `performance`) | 32 inf + 21 trn = 106 tasks | 157.5 min (2.62 h) |
| **Total Scope** | Fits within `<= 6.0 h` single-GPU acceptance cap | 16 UT files + 106 E2E tasks | **167.7 min (2.79 h)** |

> The `key_models` rows add 6 inference models (12 tasks) at `bfloat16`; the ~79 min estimate is based on the measured B60 key-models run.

## How to Test

```bash
# Run full neo acceptance scope (UT + E2E) and generate Markdown/HTML reports
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope neo \
  --pytorch-root /path/to/pytorch

# Run Unit Tests only
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope neo \
  --target ut \
  --pytorch-root /path/to/pytorch

# Run E2E Benchmarks only (optionally filter with --suite / --scenario / --model-only)
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope neo \
  --target e2e \
  --pytorch-root /path/to/pytorch

# Dry-run to inspect resolved UT files and E2E tasks without executing
python .ci/benchmarks/run_scope.py --test-scope neo --dry-run --pytorch-root /path/to/pytorch
```

Outputs are written to `scope_results/<scope>/` (`scope_summary.json`, `scope_summary.md`, and interactive `scope_report.html`).

## Unit Test Cases (`ut.yml`)

### Group Summary

| Group | Files | Est. Cases | Est. 1-GPU Time |
|---|---:|---:|---:|
| `neo-umd` | 16 | 851 | 10.2 min |

Per-file selectors (`select` / `filter` / `exclude` / `skip`) and estimated case counts (`# ~N cases` comments) are maintained inline in [`ut.yml`](ut.yml); E2E model lists are in [`e2e.yaml`](e2e.yaml).

## E2E Benchmark Cases (`e2e.yaml`)

| Suite | Inference (`bfloat16`) | Training (`amp_fp16`) | Tasks (`accuracy` + `performance`) |
|---|---:|---:|---:|
| `torchbench` | 14 models | 12 models | 52 |
| `timm_models` | 5 models | 5 models | 20 |
| `huggingface` | 7 models | 4 models | 22 |
| `key_models` | 6 models | — | 12 |
| **Total** | **32 models** | **21 models** | **106** |
