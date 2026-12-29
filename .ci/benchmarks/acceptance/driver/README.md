# `driver` — Driver (neo + igc + l0) Acceptance Test Scope

Overall GPU Driver acceptance scope formed as the exact deduplicated union of `neo` (Compute Runtime UMD), `igc` (Intel Graphics Compiler), and `l0` (Level Zero Runtime & Loader).

## Budget & Coverage Overview (1x Intel Arc Pro B60 GPU)

| Dimension | Configuration | Volume | Est. 1-GPU Time |
|---|---|---:|---:|
| **Unit Tests (`ut.yml`)** | 3 group(s), XPU-only | 101 files / ~2,842 cases | 87.1 min (1.45 h) |
| **E2E Benchmarks (`e2e.yaml`)** | `bfloat16` inference + `amp_fp16` training (`accuracy` & `performance`) | 42 inf + 29 trn = 142 tasks | 185.2 min (3.09 h) |
| **Total Scope** | Fits within `<= 6.0 h` single-GPU acceptance cap | 101 UT files + 142 E2E tasks | **272.3 min (4.54 h)** |

> The `key_models` rows add 6 inference models (12 tasks) at `bfloat16`; the ~79 min estimate is based on the measured B60 key-models run.

## How to Test

```bash
# Run full driver acceptance scope (UT + E2E) and generate Markdown/HTML reports
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope driver \
  --pytorch-root /path/to/pytorch

# Run Unit Tests only
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope driver \
  --target ut \
  --pytorch-root /path/to/pytorch

# Run E2E Benchmarks only (optionally filter with --suite / --scenario / --model-only)
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope driver \
  --target e2e \
  --pytorch-root /path/to/pytorch

# Dry-run to inspect resolved UT files and E2E tasks without executing
python .ci/benchmarks/run_scope.py --test-scope driver --dry-run --pytorch-root /path/to/pytorch
```

Outputs are written to `scope_results/<scope>/` (`scope_summary.json`, `scope_summary.md`, and interactive `scope_report.html`).

## Unit Test Cases (`ut.yml`)

### Group Summary

| Group | Files | Est. Cases | Est. 1-GPU Time |
|---|---:|---:|---:|
| `neo-umd` | 16 | 851 | 10.2 min |
| `igc-codegen` | 80 | 1,811 | 74.7 min |
| `l0-runtime` | 5 | 180 | 2.2 min |

Per-file selectors (`select` / `filter` / `exclude` / `skip`) and estimated case counts (`# ~N cases` comments) are maintained inline in [`ut.yml`](ut.yml); E2E model lists are in [`e2e.yaml`](e2e.yaml).

## E2E Benchmark Cases (`e2e.yaml`)

| Suite | Inference (`bfloat16`) | Training (`amp_fp16`) | Tasks (`accuracy` + `performance`) |
|---|---:|---:|---:|
| `torchbench` | 21 models | 17 models | 76 |
| `timm_models` | 6 models | 6 models | 24 |
| `huggingface` | 9 models | 6 models | 30 |
| `key_models` | 6 models | — | 12 |
| **Total** | **42 models** | **29 models** | **142** |
