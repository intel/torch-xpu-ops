# `p2` — PyTorch XPU p2 Weekly Broad Test Scope

- **Target Cadence & Budget:** Weekly broad coverage & pure-CPU/host isolation (`full = p0 + p1 + p2`)
- **Disjoint Partition Invariant:** `p0`, `p1`, and `p2` are pairwise disjoint across both UT cases and E2E `(suite, mode, dtype, model)` tasks (`full = p0 + p1 + p2`).

## How to Test

```bash
# Run full p2 scope (UT + E2E) and generate Markdown/HTML reports
python .ci/benchmarks/run_scope.py --test-scope p2 --pytorch-root /path/to/pytorch

# Run Unit Tests only (all 4 categories or a single category)
python .ci/benchmarks/run_scope.py --test-scope p2 --target ut --pytorch-root /path/to/pytorch
python .ci/benchmarks/run_scope.py --test-scope p2 --target ut --ut-groups op_ut --pytorch-root /path/to/pytorch

# Run E2E Benchmarks only (optionally filter by --suite / --scenario / --dtype / --mode)
python .ci/benchmarks/run_scope.py --test-scope p2 --target e2e --suite huggingface --scenario accuracy --pytorch-root /path/to/pytorch

# Dry-run to inspect resolved UT files and E2E tasks
python .ci/benchmarks/run_scope.py --test-scope p2 --dry-run --pytorch-root /path/to/pytorch
```

## Unit Test Categories (`ut.yml`)

| Category | Repo | Files | Est. Cases | Est. 8x B60 Wall Time |
|---|---|---:|---:|---:|
| `op_ut` | `xpu_ops` | 1 | 9 | ~0.0 min (0.00 h) |
| `upstream_distributed` | `pytorch` | 82 | 1,049 | ~34.8 min (0.58 h) |
| `upstream_inductor` | `pytorch` | 20 | 932 | ~4.5 min (0.08 h) |
| `upstream_default` | `pytorch` | 231 | 6,192 | ~9.9 min (0.17 h) |
| **Total** | — | **334** | **8,182** | — |

Per-file selectors (`select` / `filter` / `exclude` / `skip`) and estimated case counts (`# ~N cases` comments) are maintained inline in [`ut.yml`](ut.yml); E2E model lists are in [`e2e.yaml`](e2e.yaml).

## E2E Benchmark Scope (`e2e.yaml`)

### Execution Groups

| Group | Mode | Dtypes | Backends | Scenarios | Suites |
|---|---|---|---|---|---|
| `group1` | `['training', 'inference']` | `float32`, `float16`, `bfloat16`, `amp_fp16`, `amp_bf16` | `default` | `accuracy`, `performance` | `huggingface`, `timm_models`, `torchbench` |

### Model Inventory by Suite

| Suite | Inference Models | Training Models |
|---|---:|---:|
| `torchbench` | 44 | 34 |
| `timm_models` | 47 | 47 |
| `huggingface` | 23 | 28 |
