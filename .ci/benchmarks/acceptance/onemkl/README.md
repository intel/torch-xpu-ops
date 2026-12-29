# `onemkl` — oneMKL Acceptance Test Scope

Validates Intel oneAPI Math Kernel Library (oneMKL) GPU domains: DFT/FFT (`_fft_c2c`/`_fft_r2c`/`_fft_c2r`, STFT/iSTFT), LAPACK (`lu_factor`/`lu_solve`, `solve_triangular`, `orgqr`/`householder_product`), complex/vector BLAS (`complex64`/`complex128` GEMM, `dot`/`vdot`), and SPBLAS CSR/BSR/CSC sparse linear algebra.

## Budget & Coverage Overview (1x Intel Arc Pro B60 GPU)

| Dimension | Configuration | Volume | Est. 1-GPU Time |
|---|---|---:|---:|
| **Unit Tests (`ut.yml`)** | 1 group(s), XPU-only | 10 files / ~2,204 cases | 17.6 min (0.29 h) |
| **E2E Benchmarks (`e2e.yaml`)** | `bfloat16` inference + `amp_fp16` training (`accuracy` & `performance`) | 26 inf + 15 trn = 82 tasks | 131.7 min (2.19 h) |
| **Total Scope** | Fits within `<= 6.0 h` single-GPU acceptance cap | 10 UT files + 82 E2E tasks | **149.3 min (2.49 h)** |

> The `key_models` rows add 6 inference models (12 tasks) at `bfloat16`; the ~79 min estimate is based on the measured B60 key-models run.

## How to Test

```bash
# Run full onemkl acceptance scope (UT + E2E) and generate Markdown/HTML reports
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope onemkl \
  --pytorch-root /path/to/pytorch

# Run Unit Tests only
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope onemkl \
  --target ut \
  --pytorch-root /path/to/pytorch

# Run E2E Benchmarks only (optionally filter with --suite / --scenario / --model-only)
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope onemkl \
  --target e2e \
  --pytorch-root /path/to/pytorch

# Dry-run to inspect resolved UT files and E2E tasks without executing
python .ci/benchmarks/run_scope.py --test-scope onemkl --dry-run --pytorch-root /path/to/pytorch
```

Outputs are written to `scope_results/<scope>/` (`scope_summary.json`, `scope_summary.md`, and interactive `scope_report.html`).

## Unit Test Cases (`ut.yml`)

### Group Summary

| Group | Files | Est. Cases | Est. 1-GPU Time |
|---|---:|---:|---:|
| `onemkl-dft-lapack-spblas` | 10 | 2,204 | 17.6 min |

Per-file selectors (`select` / `filter` / `exclude` / `skip`) and estimated case counts (`# ~N cases` comments) are maintained inline in [`ut.yml`](ut.yml); E2E model lists are in [`e2e.yaml`](e2e.yaml).

## E2E Benchmark Cases (`e2e.yaml`)

| Suite | Inference (`bfloat16`) | Training (`amp_fp16`) | Tasks (`accuracy` + `performance`) |
|---|---:|---:|---:|
| `torchbench` | 11 models | 9 models | 40 |
| `timm_models` | 3 models | 3 models | 12 |
| `huggingface` | 6 models | 3 models | 18 |
| `key_models` | 6 models | — | 12 |
| **Total** | **26 models** | **15 models** | **82** |
