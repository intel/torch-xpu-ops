# `p0` — PyTorch XPU p0 Priority Test Scope (containing all 12 component scopes)

- **Target Cadence & Budget:** < 2.0 h per category/job on 8x Intel Arc Pro B60 GPUs
- **Tier Partition:** `p0`, `p1`, and `p2` are pairwise disjoint across both UT cases and E2E `(suite, mode, dtype, model)` tasks (`full = p0 + p1 + p2`).
- **Component Scope Containment:** `p0` contains 100% of the E2E models (including the six `key_models` policies) and active Unit Test selections from all 12 component acceptance scopes (`onednn`, `sycltla`, `triton-xpu`, `neo`, `igc`, `l0`, `driver`, `compiler`, `onemkl`, `oneccl`, `pti`, `omix`), modulo repository known-failure deselections (`skip`/`exclude`) and CPU-only class exclusions tracked in `p2`.
- **PR CI Subset (`pull.yml`):** `p0` retains all 6 UT categories (`distributed`, `op_ut`, `basic`, `upstream_distributed`, `upstream_inductor`, `upstream_default`); only PR CI (`scope_defs.py ci`) excludes `upstream_inductor` and `upstream_distributed`, which run in Nightly (`p0,p1`) and Weekly (`full`).
- **Tier Placement Notes (vs. legacy `p0/ut.yml`):** `test/profiling/test_llama_profiling.py` (requires an extra `transformers>=5.19` install) is placed in `p1` (`basic`), and device-independent FX/composable contract checks `test/distributed/_composable/test_contract.py` and `test/distributed/fsdp/test_fsdp_fx.py` are placed in `p2` (`upstream_distributed`).

## How to Test

```bash
# Run full p0 scope (UT + E2E) and generate Markdown/HTML reports
python .ci/benchmarks/run_scope.py --test-scope p0 --pytorch-root /path/to/pytorch

# Run Unit Tests only (all 6 categories or a single category)
python .ci/benchmarks/run_scope.py --test-scope p0 --target ut --pytorch-root /path/to/pytorch
python .ci/benchmarks/run_scope.py --test-scope p0 --target ut --ut-groups op_ut --pytorch-root /path/to/pytorch

# Run E2E Benchmarks only (optionally filter by --suite / --scenario / --dtype / --mode)
python .ci/benchmarks/run_scope.py --test-scope p0 --target e2e --suite huggingface --scenario accuracy --pytorch-root /path/to/pytorch

# Dry-run to inspect resolved UT files and E2E tasks
python .ci/benchmarks/run_scope.py --test-scope p0 --dry-run --pytorch-root /path/to/pytorch
```

## Unit Test Categories (`ut.yml`)

| Category | Repo | Files | Est. Cases | Est. 8x B60 Wall Time |
|---|---|---:|---:|---:|
| `distributed` | `xpu_ops` | 2 | 97 | ~8.4 min (0.14 h) |
| `op_ut` | `xpu_ops` | 28 | 22,232 | ~19.0 min (0.32 h) |
| `basic` | `xpu_ops` | 90 | 696 | ~3.4 min (0.06 h) |
| `upstream_distributed` | `pytorch` | 58 | 1,634 | ~76.0 min (1.27 h) |
| `upstream_inductor` | `pytorch` | 52 | 8,516 | ~54.3 min (0.90 h) |
| `upstream_default` | `pytorch` | 137 | 101,602 | ~38.1 min (0.64 h) |
| **Total** | — | **367** | **134,777** | — |

Per-file selectors (`select` / `filter` / `exclude` / `skip`) and estimated case counts (`# ~N cases` comments) are maintained inline in [`ut.yml`](ut.yml); E2E model lists are in [`e2e.yaml`](e2e.yaml).

## E2E Benchmark Scope (`e2e.yaml`)

### Execution Groups

| Group | Mode | Dtypes | Backends | Scenarios | Suites |
|---|---|---|---|---|---|
| `group1` | `training` | `amp_fp16` | `default` | `accuracy`, `performance` | `huggingface`, `timm_models`, `torchbench` |
| `group2` | `inference` | `bfloat16` | `default` | `accuracy`, `performance` | `huggingface`, `timm_models`, `torchbench`, `key_models` |

### Model Inventory by Suite

| Suite | Inference Models | Training Models |
|---|---:|---:|
| `torchbench` | 57 | 44 |
| `timm_models` | 18 | 18 |
| `huggingface` | 31 | 26 |
| `key_models` | 6 | — |

`key_models` is inference-only and runs the `group2` `bfloat16` dtype.
