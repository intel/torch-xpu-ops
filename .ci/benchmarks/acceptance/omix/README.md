# `omix` — OMIX (driver + compiler + onemkl + oneccl + pti) Acceptance Test Scope

Overall OMIX bundle acceptance scope formed as the exact deduplicated union of `driver` (`neo ∪ igc ∪ l0`), `compiler`, `onemkl`, `oneccl`, and `pti`.

## Budget & Coverage Overview (1x Intel Arc Pro B60 GPU)

| Dimension | Configuration | Volume | Est. 1-GPU Time |
|---|---|---:|---:|
| **Unit Tests (`ut.yml`)** | 8 group(s), XPU-only | 163 files / ~34,589 cases | 215.4 min (3.59 h) |
| **E2E Benchmarks (`e2e.yaml`)** | `bfloat16` inference + `amp_fp16` training (`accuracy` & `performance`) | 51 inf + 37 trn = 176 tasks | 211.7 min (3.53 h) |
| **Total Scope** | Exceeds `<= 6.0 h` single-GPU acceptance cap by ~1.12 h with `key_models` | 163 UT files + 176 E2E tasks | **427.1 min (7.12 h)** |

> The `key_models` rows add 6 inference models (12 tasks) at `bfloat16`; the ~79 min estimate is based on the measured B60 key-models run.

## How to Test

```bash
# Run full omix acceptance scope (UT + E2E) and generate Markdown/HTML reports
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope omix \
  --pytorch-root /path/to/pytorch

# Run Unit Tests only
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope omix \
  --target ut \
  --pytorch-root /path/to/pytorch

# Run E2E Benchmarks only (optionally filter with --suite / --scenario / --model-only)
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope omix \
  --target e2e \
  --pytorch-root /path/to/pytorch

# Dry-run to inspect resolved UT files and E2E tasks without executing
python .ci/benchmarks/run_scope.py --test-scope omix --dry-run --pytorch-root /path/to/pytorch
```

Outputs are written to `scope_results/<scope>/` (`scope_summary.json`, `scope_summary.md`, and interactive `scope_report.html`).

## Unit Test Cases (`ut.yml`)

### Group Summary

| Group | Files | Est. Cases | Est. 1-GPU Time |
|---|---:|---:|---:|
| `neo-umd` | 16 | 810 | 10.8 min |
| `igc-codegen` | 80 | 1,805 | 89.2 min |
| `l0-runtime` | 5 | 180 | 2.2 min |
| `compiler-sycl-aot` | 5 | 72 | 12.6 min |
| `compiler-sycl-kernels` | 23 | 29,009 | 51.8 min |
| `onemkl-dft-lapack-spblas` | 4 | 1,840 | 14.4 min |
| `oneccl-xccl` | 20 | 788 | 31.7 min |
| `pti-profiling` | 10 | 85 | 2.7 min |

Per-file selectors (`select` / `filter` / `exclude` / `skip`) and estimated case counts (`# ~N cases` comments) are maintained inline in [`ut.yml`](ut.yml); E2E model lists are in [`e2e.yaml`](e2e.yaml).

## E2E Benchmark Cases (`e2e.yaml`)

| Suite | Inference (`bfloat16`) | Training (`amp_fp16`) | Tasks (`accuracy` + `performance`) |
|---|---:|---:|---:|
| `torchbench` | 26 models | 21 models | 94 |
| `timm_models` | 9 models | 9 models | 36 |
| `huggingface` | 10 models | 7 models | 34 |
| `key_models` | 6 models | — | 12 |
| **Total** | **51 models** | **37 models** | **176** |
