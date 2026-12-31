# XPU Test Scopes (UT & E2E)

This directory defines named **Unit Test (`ut.yml`)** and **E2E Benchmark (`e2e.yaml`)** scopes for Intel XPU CI and component acceptance qualification, together with the unified launcher ([run_scope.py](run_scope.py)), shared scope definitions ([scope_defs.py](scope_defs.py)), and scope report generator ([scope_report.py](scope_report.py)).

## Scope Layout

- **PyTorch XPU CI Priority Tiers (`p0/`, `p1/`, `p2/`)**:
  - `p0`: Fast regression gate (`< 2.0h` per UT category and `< 2.0h` per E2E job on 8x Intel Arc Pro B60 GPUs), containing primary PyTorch XPU tests across all 6 UT categories, the six `key_models` policies plus HUD parity E2E models (`inference: bfloat16`, `training: amp_fp16`), and the union of all 12 component acceptance scopes (modulo repository known-failure deselections and CPU-only class exclusions); PR CI (`pull.yml`) excludes only `upstream_inductor` and `upstream_distributed`.
  - `p1`: Nightly coverage (`< 12.0h` per UT category on 8x B60 GPUs; `Nightly = p0,p1`), extending `p0` models across the remaining 4 precisions per mode and covering all remaining XPU and core GPU UT suites disjoint from `p0`.
  - `p2`: Weekly broad coverage (`full = p0 + p1 + p2`), covering legacy/extended E2E models across all 5 precisions and isolating generic/host/pure-CPU UT suites.
- **Component Acceptance Scopes (`acceptance/<component>/`)**:
  - Single-tier UT + E2E scopes (`<= 6.0h` on 1x Intel Arc Pro B60 GPU, or 4x B60 GPUs for `oneccl`) for qualifying individual stack upgrades:
    - Framework operator & compiler libraries: `onednn`, `sycltla`, `triton-xpu`
    - Driver components & overall union: `neo`, `igc`, `l0`, and `driver` (`neo ∪ igc ∪ l0`)
    - OMIX components & overall union: `driver`, `compiler`, `onemkl`, `oneccl`, `pti`, and `omix` (`driver ∪ compiler ∪ onemkl ∪ oneccl ∪ pti`)
  - See [acceptance/README.md](acceptance/README.md) and each scope's `README.md` for case inventories and budgets.

## Unified Launch Script (`--test-scope`)

Run any tier or component scope with [run_scope.py](run_scope.py):

```bash
# List all available scopes
python .ci/benchmarks/run_scope.py --list-scopes

# Run both UT and E2E for a scope (writes scope_summary.md and scope_report.html)
python .ci/benchmarks/run_scope.py --test-scope p0 --pytorch-root /path/to/pytorch
python .ci/benchmarks/run_scope.py --test-scope onednn --pytorch-root /path/to/pytorch

# Run UT only (optionally filtered by UT category/group)
python .ci/benchmarks/run_scope.py --test-scope p0 --target ut --ut-groups op_ut --pytorch-root /path/to/pytorch
python .ci/benchmarks/run_scope.py --test-scope driver --target ut --pytorch-root /path/to/pytorch

# Run E2E only (optionally filtered by suite, scenario, dtype, mode, or model)
python .ci/benchmarks/run_scope.py --test-scope p0,p1 --target e2e --suite huggingface --scenario accuracy --pytorch-root /path/to/pytorch

# Validate and inspect the resolved execution plan without running tests
python .ci/benchmarks/run_scope.py --test-scope omix --dry-run --pytorch-root /path/to/pytorch
```

## Purpose

The full PyTorch benchmark matrix exceeds the XPU capacity available for every change. The tiers partition the matrix by priority: p0 provides a fast signal on every change, while p1 and p2 extend coverage as capacity allows, surfacing failures that p0 does not exercise.

## Basis of each tier

- **p0 (CUDA parity)**: the models and modes tracked for CUDA by the stock PyTorch performance dashboard (HUD), using the suite lists in `pytorch/benchmarks/dynamo/`, plus the six `key_models` LeRobot VLA policies (inference only). XPU results can be compared directly with the corresponding CUDA results.
- **p1 (current PyTorch coverage)**: the same models as p0, evaluated across the precisions exercised by current PyTorch benchmarking (float32, float16, bfloat16, amp_fp16, amp_bf16); the `key_models` suite runs its remaining four precisions here. Coverage is extended along the dtype axis without increasing the model set.
- **p2 (legacy PyTorch coverage)**: the models from the legacy PyTorch lists that p0 and p1 do not include (for example `detectron2_*`, `hf_*`, `timm_*`, and quantized QAT models), evaluated with all five precisions per mode.

The tiers are ordered by cost and diagnostic yield. p0 is the lowest-cost parity check. p1 isolates precision-specific failures on the p0 models. p2 isolates model-specific failures that are unlikely to surface within p0 or p1.

## Purpose of each tier

| Tier | Purpose | Schedule |
|---|---|---|
| p0 | Regression gate with CUDA parity | PR CI and acceptance |
| p1 | Precision coverage on the p0 models | Nightly (with p0) |
| p2 | Broad coverage of additional models and dtypes | Weekly (`full` = p0 + p1 + p2) |

On-demand runs use `full`, narrowed by the requested suite, dtype, mode, scenario, and model.


## Tiers

- `p0`, `p1`, `p2` are independent selections. They differ in backend and precision; p0 and p1 share the same model lists, including the six `key_models` inference models. Each file defines the backends, precisions, suites, scenarios, and models.
- Only the `default` backend is active. Commented backends (`dynamic`, `cpp_wrapper`, `freezing`, `aot_inductor`, `inductor_deterministic_perf`) are not executed unless uncommented; the full backend set will be added later.

| Tier | Backends (active) | Precisions per mode | Models (inference / training) | Cases |
|---|---|---|---|---|
| p0 | 1 (default) | 1 (inference: bfloat16, training: amp_fp16) | 112 / 88 | 400 |
| p1 | 1 (default) | 4 per mode | 112 / 88 | 1600 |
| p2 | 1 (default) | 5 per mode (all dtypes) | 114 / 109 | 2230 |

A case is one (backend, scenario, precision, model) combination per mode. Scenarios are `accuracy` and `performance`; for example, p0 comprises $1 \times 2 \times 1 \times 112 + 1 \times 2 \times 1 \times 88 = 400$ cases.

## Time cost

Wall time scales with the number of cases:

$$
T_{\text{tier}} \approx N_{\text{cases}} \times \bar{t}_{\text{case}}
$$

where $\bar{t}_{\text{case}}$ is the mean time per case, including model load and compilation, and varies by suite and dtype.

| Tier | Cases (configured / active) | Relative wall time | Measured dynamo wall time (8x B60, sum of 6 jobs) |
|---|---|---|---|
| p0 | 400 / 396 | 1× (baseline) | **54.7 min (0.91 h)** |
| p1 | 1600 / 1584 | 2.85× p0 | **155.9 min (2.60 h)** |
| p2 | 2230 / 1890 | ~4.1× p0 | ~225 min (~3.75 h, derived) |

The E2E job is capped at 3600 minutes (`timeout-minutes` in `_linux_e2e.yml`). Every dynamo `p0` job finishes under 20 minutes and every dynamo `p1` job finishes under 38 minutes on an 8x Intel Arc Pro B60 test machine. The `key_models` suite adds one `accuracy` and one `performance` job per scope: in `p0` (`bfloat16`, PR protocol) they take about 38–41 minutes each (measured total ~79 minutes); `p1` runs the remaining four dtypes, and component acceptance scopes run `bfloat16` with the long protocol.

## Batch size

- Batch sizes are not set in the tier files. They come from the root suite files (`huggingface.yaml`, `timm_models.yaml`, `torchbench.yaml`), which are kept aligned with PyTorch `benchmarks/dynamo/`.
- Legacy models (p2 and any model without a PyTorch entry) use the batch sizes stored in the root suite files.

## Config structure

- `configs`: named entries, each with `mode` (string or list), `dtype` (string or list), `backends`, `suite`, and `scenario`. An entry without `mode` runs in both modes.
- `models`: nested as `suite -> mode -> [model names]`. Modes are `inference` and `training`.

## Case count

$$
\text{cases} = \sum_{\text{mode}} \left( |\text{backends}| \times |\text{scenario}| \times |\text{precision}_{\text{mode}}| \times |\text{models}_{\text{mode}}| \right)
$$

where $|\text{models}_{\text{mode}}|$ is the sum of model-list lengths across suites for that mode.

## Editing and verification

1. Edit the tier file and keep the `# N models` comment on each mode line consistent with the list length.
2. Use model names exactly as the suite defines them (for example, `hf_Bert` or `timm_vision_transformer`).
3. Update the case table whenever backends, precisions, or model counts change.
4. Before adding a model to a tier, confirm that the same suite and mode is not already listed in another tier, so that each tier remains distinct.

## Scope selection & reporting

The `.ci/benchmarks/` tree is copied to `./benchmarks/dynamo/` inside the PyTorch checkout before E2E runs. Workflows and `run_scope.py` select scopes through `--test-scope` / `test_scope`:

- `p0`, `p1`, `p2`: read `.ci/benchmarks/<tier>/{ut.yml,e2e.yaml}` (`./benchmarks/dynamo/<tier>/e2e.yaml` when staged for E2E; legacy `--task-file .../config.yaml` paths fall back to `e2e.yaml`).
- `<component>` or `acceptance/<component>`: read `.ci/benchmarks/acceptance/<component>/{ut.yml,e2e.yaml}` (see [acceptance/README.md](acceptance/README.md)).
- `full`: the union of `p0`, `p1`, and `p2` in order (`p0,p1,p2`).
- `key_models`: resolved from each scope's `e2e.yaml` by `scope_defs.py key-models --test-scope <scope>` (`p0`/components: `bfloat16`; `p1`: other four dtypes; `p0,p1`/`full`: all five) and executed separately by `run_scope.py` and the `key-models` action.
- **Workflow mapping (`scope_defs.py`)**: PR CI (`pull.yml`) runs `scope_defs.py ci` (`p0` UT excluding `upstream_inductor` and `upstream_distributed`, plus `p0` E2E & `key_models`); `nightly_ondemand.yml` schedules run `p0,p1` on weekday Nightly and `full` (`p0,p1,p2`) on weekend Weekly; `acceptance_ondemand.yml` currently exposes `onednn` and `triton` (`acceptance/onednn` and `acceptance/triton-xpu`).

After execution, `scope_report.py` validates completion and generates `scope_summary.json`, `scope_summary.md`, and an interactive `scope_report.html`. In CI, `ut_results.py` maps scoped JUnit XMLs to canonical issue categories for known-failure filtering, and `.github/scripts/acceptance-report/gen_report.py` renders Target vs Baseline comparison gates.

## Key models

`key_models/` holds the `key_models` suite: six LeRobot VLA policies (MolmoAct2, Pi0.5, SmolVLA, ACT, GR00T, Cosmos) pinned by `key_models/requirements.txt` and listed in `key_models/models.yaml`. It runs through the same E2E workflow as the dynamo suites, inference only, on BMG, for both scenarios, and is listed in every scope's `e2e.yaml` (`bfloat16` in `p0` and component scopes, the other four dtypes in `p1`):

- `performance`: each model is timed in eager and Inductor mode, each in its own process. One iteration is one fresh `predict_action_chunk` call on the model's first recorded observation (`observations` in `models.yaml`, e.g. LIBERO frames for Pi0.5) or, without one, on a synthetic observation built from the checkpoint's input features; `eager_latency` and `abs_latency` are the median ms per action chunk and `speedup` is their ratio.
- `accuracy`: eager and Inductor outputs are both compared with a float32 eager golden under the same seeds (Inductor `fallback_random`), after checking that two eager runs agree. The check follows `same()` in the PyTorch dynamo benchmarks: `allclose` with eager first, else the Inductor RMSE to the golden must stay within 3x the eager RMSE plus `tol / 10` (2x for float32 outputs of 1000 elements or more). Every recorded observation and 5 seeds must pass. References are in `.github/ci_expected_accuracy/bmg/inductor_key_models_inference.csv`.

The dtypes follow the test scopes: `p0` and component acceptance scopes run `bfloat16`; `p1` runs the other four dtypes (`float32`, `float16`, `amp_bf16`, `amp_fp16`); `p0,p1` (nightly) and `full` (weekly) run all five. Only `p0` (including PR CI) uses the short protocol (warmup 3, repeats 20); other scopes use warmup 10, repeats 100; on-demand runs use the requested `dt`. Results are written as `inductor-key_models-<dtype>-inference-xpu-<scenario>.csv` under `inductor_log/key_models/`, in the same format as the dynamo suites, so the E2E summary, the reference comparison and the E2E database handle them unchanged.

```bash
python .ci/benchmarks/key_models/run_key_models.py --models pi05,act --dtypes bfloat16,amp_bf16 \
    --scenario accuracy,performance --output-dir /tmp/key
```
