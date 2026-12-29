# `sycltla` — SYCLTLA Acceptance Test Scope

Validates CUTLASS/CuTe SYCL Xe FMHA FlashAttention forward/backward templates (head dims 32..256, causal/custom masks, GQA, variable-length sequences, dropout), XPU SDPA backend dispatch (`test/test_transformers.py -k xpu`), Dynamo/Inductor/AOTInductor compilation, and TorchInductor CUTLASS/SYCL-TLA backend & EVT suites (`test_cutlass_backend.py`, `test_cutlass_evt.py`).

## Budget & Coverage Overview (1x Intel Arc Pro B60 GPU)

| Dimension | Configuration | Volume | Est. 1-GPU Time |
|---|---|---:|---:|
| **Unit Tests (`ut.yml`)** | 2 group(s), XPU-only | 12 files / ~50,454 cases | 18.2 min (0.30 h) |
| **E2E Benchmarks (`e2e.yaml`)** | `bfloat16` inference + `amp_fp16` training (`accuracy` & `performance`) | 38 inf + 23 trn = 122 tasks | 184.3 min (3.07 h) |
| **Total Scope** | Fits within `<= 6.0 h` single-GPU acceptance cap | 12 UT files + 122 E2E tasks | **202.6 min (3.38 h)** |

> The `key_models` rows add 6 inference models (12 tasks) at `bfloat16`; the ~79 min estimate is based on the measured B60 key-models run.

## How to Test

```bash
# Run full sycltla acceptance scope (UT + E2E) and generate Markdown/HTML reports
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope sycltla \
  --pytorch-root /path/to/pytorch

# Run Unit Tests only
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope sycltla \
  --target ut \
  --pytorch-root /path/to/pytorch

# Run E2E Benchmarks only (optionally filter with --suite / --scenario / --model-only)
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope sycltla \
  --target e2e \
  --pytorch-root /path/to/pytorch

# Dry-run to inspect resolved UT files and E2E tasks without executing
python .ci/benchmarks/run_scope.py --test-scope sycltla --dry-run --pytorch-root /path/to/pytorch
```

Outputs are written to `scope_results/<scope>/` (`scope_summary.json`, `scope_summary.md`, and interactive `scope_report.html`).

## Unit Test Cases (`ut.yml`)

### Group Summary

| Group | Files | Est. Cases | Est. 1-GPU Time |
|---|---:|---:|---:|
| `sycltla-flash-attn` | 6 | 50,350 | 15.2 min |
| `sycltla-compile` | 6 | 104 | 3.1 min |

Per-file selectors (`select` / `filter` / `exclude` / `skip`) and estimated case counts (`# ~N cases` comments) are maintained inline in [`ut.yml`](ut.yml); E2E model lists are in [`e2e.yaml`](e2e.yaml).

## E2E Benchmark Cases (`e2e.yaml`)

| Suite | Inference (`bfloat16`) | Training (`amp_fp16`) | Tasks (`accuracy` + `performance`) |
|---|---:|---:|---:|
| `torchbench` | 9 models | 4 models | 26 |
| `timm_models` | 6 models | 6 models | 24 |
| `huggingface` | 17 models | 13 models | 60 |
| `key_models` | 6 models | — | 12 |
| **Total** | **38 models** | **23 models** | **122** |
