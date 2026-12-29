# `compiler` — oneAPI DPC++/SYCL Compiler Acceptance Test Scope

Validates the oneAPI DPC++/SYCL compiler (`icpx`), SYCL runtime (`libsycl`), and Unified Runtime (`libur`), covering AOTInductor packaging and custom ops, C++ JIT/AOT XPU extensions, XPU runtime/allocator/IPC (`test/test_xpu.py`, `test/test_xpu_expandable_segments.py`, `test/test_multiprocessing.py`), native SYCL ATen operator kernels, and all 75 XPU regression + 4 repro suites.

## Budget & Coverage Overview (1x Intel Arc Pro B60 GPU)

| Dimension | Configuration | Volume | Est. 1-GPU Time |
|---|---|---:|---:|
| **Unit Tests (`ut.yml`)** | 2 group(s), XPU-only | 107 files / ~30,326 cases | 99.6 min (1.66 h) |
| **E2E Benchmarks (`e2e.yaml`)** | `bfloat16` inference + `amp_fp16` training (`accuracy` & `performance`) | 39 inf + 27 trn = 132 tasks | 186.5 min (3.11 h) |
| **Total Scope** | Fits within `<= 6.0 h` single-GPU acceptance cap | 107 UT files + 132 E2E tasks | **286.0 min (4.77 h)** |

> The `key_models` rows add 6 inference models (12 tasks) at `bfloat16`; the ~79 min estimate is based on the measured B60 key-models run.

## How to Test

```bash
# Run full compiler acceptance scope (UT + E2E) and generate Markdown/HTML reports
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope compiler \
  --pytorch-root /path/to/pytorch

# Run Unit Tests only
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope compiler \
  --target ut \
  --pytorch-root /path/to/pytorch

# Run E2E Benchmarks only (optionally filter with --suite / --scenario / --model-only)
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope compiler \
  --target e2e \
  --pytorch-root /path/to/pytorch

# Dry-run to inspect resolved UT files and E2E tasks without executing
python .ci/benchmarks/run_scope.py --test-scope compiler --dry-run --pytorch-root /path/to/pytorch
```

Outputs are written to `scope_results/<scope>/` (`scope_summary.json`, `scope_summary.md`, and interactive `scope_report.html`).

## Unit Test Cases (`ut.yml`)

### Group Summary

| Group | Files | Est. Cases | Est. 1-GPU Time |
|---|---:|---:|---:|
| `compiler-sycl-aot` | 6 | 470 | 36.6 min |
| `compiler-sycl-kernels` | 101 | 29,856 | 63.0 min |

Per-file selectors (`select` / `filter` / `exclude` / `skip`) and estimated case counts (`# ~N cases` comments) are maintained inline in [`ut.yml`](ut.yml); E2E model lists are in [`e2e.yaml`](e2e.yaml).

## E2E Benchmark Cases (`e2e.yaml`)

| Suite | Inference (`bfloat16`) | Training (`amp_fp16`) | Tasks (`accuracy` + `performance`) |
|---|---:|---:|---:|
| `torchbench` | 16 models | 13 models | 58 |
| `timm_models` | 8 models | 8 models | 32 |
| `huggingface` | 9 models | 6 models | 30 |
| `key_models` | 6 models | — | 12 |
| **Total** | **39 models** | **27 models** | **132** |
