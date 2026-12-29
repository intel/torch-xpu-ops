# `triton-xpu` — Triton-XPU Acceptance Test Scope

Validates Intel XPU Backend for Triton codegen and TorchInductor lowering, including `@triton.jit` kernels/heuristics/wrappers, static Triton launcher, combo kernels, cooperative/persistent reductions, FP8 dot ops, `grouped_mm` autotuning, FlexAttention/FlexDecoding, compressed sparse Triton kernels, and OpInfo properties.

## Budget & Coverage Overview (1x Intel Arc Pro B60 GPU)

| Dimension | Configuration | Volume | Est. 1-GPU Time |
|---|---|---:|---:|
| **Unit Tests (`ut.yml`)** | 2 group(s), XPU-only | 32 files / ~5,093 cases | 195.7 min (3.26 h) |
| **E2E Benchmarks (`e2e.yaml`)** | `bfloat16` inference + `amp_fp16` training (`accuracy` & `performance`) | 53 inf + 36 trn = 178 tasks | 220.4 min (3.67 h) |
| **Total Scope** | Exceeds `<= 6.0 h` single-GPU acceptance cap by ~0.94 h with `key_models` | 32 UT files + 178 E2E tasks | **416.1 min (6.94 h)** |

> The `key_models` rows add 6 inference models (12 tasks) at `bfloat16`; the ~79 min estimate is based on the measured B60 key-models run.

## How to Test

```bash
# Run full triton-xpu acceptance scope (UT + E2E) and generate Markdown/HTML reports
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope triton-xpu \
  --pytorch-root /path/to/pytorch

# Run Unit Tests only
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope triton-xpu \
  --target ut \
  --pytorch-root /path/to/pytorch

# Run E2E Benchmarks only (optionally filter with --suite / --scenario / --model-only)
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope triton-xpu \
  --target e2e \
  --pytorch-root /path/to/pytorch

# Dry-run to inspect resolved UT files and E2E tasks without executing
python .ci/benchmarks/run_scope.py --test-scope triton-xpu --dry-run --pytorch-root /path/to/pytorch
```

Outputs are written to `scope_results/<scope>/` (`scope_summary.json`, `scope_summary.md`, and interactive `scope_report.html`).

## Unit Test Cases (`ut.yml`)

### Group Summary

| Group | Files | Est. Cases | Est. 1-GPU Time |
|---|---:|---:|---:|
| `triton-core` | 17 | 1,817 | 72.3 min |
| `triton-inductor` | 15 | 3,276 | 123.4 min |

Per-file selectors (`select` / `filter` / `exclude` / `skip`) and estimated case counts (`# ~N cases` comments) are maintained inline in [`ut.yml`](ut.yml); E2E model lists are in [`e2e.yaml`](e2e.yaml).

## E2E Benchmark Cases (`e2e.yaml`)

| Suite | Inference (`bfloat16`) | Training (`amp_fp16`) | Tasks (`accuracy` + `performance`) |
|---|---:|---:|---:|
| `torchbench` | 26 models | 19 models | 90 |
| `timm_models` | 8 models | 8 models | 32 |
| `huggingface` | 13 models | 9 models | 44 |
| `key_models` | 6 models | — | 12 |
| **Total** | **53 models** | **36 models** | **178** |
