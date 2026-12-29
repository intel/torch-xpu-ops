# `onednn` — oneDNN Acceptance Test Scope

Validates Intel oneDNN GPU primitives across eager ATen operators and TorchInductor `mkldnn` fusions, including convolutions, GEMM/`grouped_mm`, FP8 `scaled_mm`, INT8/INT4 weight-only quantized matmul, RNN/LSTM, oneDNN SDPA, graph freezing, and post-op epilogue fusions.

## Budget & Coverage Overview (1x Intel Arc Pro B60 GPU)

| Dimension | Configuration | Volume | Est. 1-GPU Time |
|---|---|---:|---:|
| **Unit Tests (`ut.yml`)** | 2 group(s), XPU-only | 31 files / ~5,616 cases | 99.9 min (1.67 h) |
| **E2E Benchmarks (`e2e.yaml`)** | `bfloat16` inference + `amp_fp16` training (`accuracy` & `performance`) | 65 inf + 49 trn = 228 tasks | 286.7 min (4.78 h) |
| **Total Scope** | Exceeds `<= 6.0 h` single-GPU acceptance cap by ~0.44 h with `key_models` | 31 UT files + 228 E2E tasks | **386.6 min (6.44 h)** |

> The `key_models` rows add 6 inference models (12 tasks) at `bfloat16`; the ~79 min estimate is based on the measured B60 key-models run.

## How to Test

```bash
# Run full onednn acceptance scope (UT + E2E) and generate Markdown/HTML reports
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope onednn \
  --pytorch-root /path/to/pytorch

# Run Unit Tests only
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope onednn \
  --target ut \
  --pytorch-root /path/to/pytorch

# Run E2E Benchmarks only (optionally filter with --suite / --scenario / --model-only)
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope onednn \
  --target e2e \
  --pytorch-root /path/to/pytorch

# Dry-run to inspect resolved UT files and E2E tasks without executing
python .ci/benchmarks/run_scope.py --test-scope onednn --dry-run --pytorch-root /path/to/pytorch
```

Outputs are written to `scope_results/<scope>/` (`scope_summary.json`, `scope_summary.md`, and interactive `scope_report.html`).

## Unit Test Cases (`ut.yml`)

### Group Summary

| Group | Files | Est. Cases | Est. 1-GPU Time |
|---|---:|---:|---:|
| `onednn-eager` | 18 | 4,684 | 16.2 min |
| `onednn-inductor` | 13 | 932 | 83.7 min |

Per-file selectors (`select` / `filter` / `exclude` / `skip`) and estimated case counts (`# ~N cases` comments) are maintained inline in [`ut.yml`](ut.yml); E2E model lists are in [`e2e.yaml`](e2e.yaml).

## E2E Benchmark Cases (`e2e.yaml`)

| Suite | Inference (`bfloat16`) | Training (`amp_fp16`) | Tasks (`accuracy` + `performance`) |
|---|---:|---:|---:|
| `torchbench` | 28 models | 23 models | 102 |
| `timm_models` | 14 models | 13 models | 54 |
| `huggingface` | 17 models | 13 models | 60 |
| `key_models` | 6 models | — | 12 |
| **Total** | **65 models** | **49 models** | **228** |
