# `p1` — PyTorch XPU p1 Nightly Priority Test Scope

- **Target Cadence & Budget:** < 12.0 h per category/job on 8x Intel Arc Pro B60 GPUs
- **Disjoint Partition Invariant:** `p0` and `p1` are pairwise disjoint across UT cases, and `p0`, `p1`, and `p2` are pairwise disjoint across E2E `(suite, mode, dtype, model)` tasks.

## How to Test

```bash
# Run full p1 scope (UT + E2E) and generate Markdown/HTML reports
python .ci/benchmarks/run_scope.py --test-scope p1 --pytorch-root /path/to/pytorch

# Run Unit Tests only (all 5 categories or a single category)
python .ci/benchmarks/run_scope.py --test-scope p1 --target ut --pytorch-root /path/to/pytorch
python .ci/benchmarks/run_scope.py --test-scope p1 --target ut --ut-groups op_ut --pytorch-root /path/to/pytorch

# Run E2E Benchmarks only (optionally filter by --suite / --scenario / --dtype / --mode)
python .ci/benchmarks/run_scope.py --test-scope p1 --target e2e --suite huggingface --scenario accuracy --pytorch-root /path/to/pytorch

# Dry-run to inspect resolved UT files and E2E tasks
python .ci/benchmarks/run_scope.py --test-scope p1 --dry-run --pytorch-root /path/to/pytorch
```

## Unit Test Categories (`ut.yml`)

| Category | Repo | Files | Est. Cases | Est. 8x B60 Wall Time |
|---|---|---:|---:|---:|
| `op_ut` | `xpu_ops` | 10 | 73,976 | ~48.1 min (0.80 h) |
| `basic` | `xpu_ops` | 1 | 1 | ~0.0 min (0.00 h) |
| `upstream_distributed` | `pytorch` | 111 | 2,512 | ~114.8 min (1.91 h) |
| `upstream_inductor` | `pytorch` | 105 | 13,765 | ~71.7 min (1.20 h) |
| `upstream_default` | `pytorch` | 66 | 32,735 | ~19.4 min (0.32 h) |
| **Total** | — | **293** | **122,989** | — |

Per-file selectors (`select` / `filter` / `exclude` / `skip`) and estimated case counts (`# ~N cases` comments) are maintained inline in [`ut.yml`](ut.yml); E2E model lists are in [`e2e.yaml`](e2e.yaml).

## E2E Benchmark Scope (`e2e.yaml`)

### Execution Groups

| Group | Mode | Dtypes | Backends | Scenarios | Suites |
|---|---|---|---|---|---|
| `group1` | `training` | `float32`, `bfloat16`, `float16`, `amp_bf16` | `default` | `accuracy`, `performance` | `huggingface`, `timm_models`, `torchbench` |
| `group2` | `inference` | `float32`, `float16`, `amp_fp16`, `amp_bf16` | `default` | `accuracy`, `performance` | `huggingface`, `timm_models`, `torchbench` |

### Model Inventory by Suite

| Suite | Inference Models | Training Models |
|---|---:|---:|
| `torchbench` | 57 | 44 |
| `timm_models` | 18 | 18 |
| `huggingface` | 31 | 26 |
