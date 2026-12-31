# XPU Component Acceptance Test Scopes

This directory holds per-component acceptance test scopes under `.ci/benchmarks/acceptance/<component>/` for qualifying Intel XPU software stack upgrades via [run_scope.py](../run_scope.py) and [acceptance_ondemand.yml](../../../.github/workflows/acceptance_ondemand.yml).

## Directory Convention

Each populated component directory `<component>/` (canonical names in [scope_defs.py](../scope_defs.py): `onednn`, `sycltla`, `triton-xpu`, `neo`, `igc`, `l0`, `driver`, `compiler`, `onemkl`, `oneccl`, `pti`, `omix`) may contain:

- `ut.yml`: Unit-test scope executed by `.ci/benchmarks/p0/run_ut.py --test-scope acceptance/<component>`.
- `e2e.yaml`: Optional E2E Inductor benchmark scope executed by `run_e2e --test-scope acceptance/<component>` (omitted for UT-only components).
- `README.md`: Scope rationale, case inventory, and wall-clock budget.

When a component directory is not yet populated on the checked-out ref, `acceptance_ondemand.yml` resolves through `scope_defs.py acceptance` and falls back to `xpu_p0` (UT) and `p0` (E2E).

## `ut.yml` Schema

All test file paths in `ut.yml` are relative to the repository root (`pytorch` or `xpu_ops`) under `test/`, and `run_ut.py` runs pytest from `<repo_root>/test`:

- `{}`: run the entire file with no extra filters or deselections.
- `select`: list of `ClassName` or `ClassName::test_name` targets appended to the file path (`file.py::ClassName`).
- `filter`: pytest `-k` keyword/substring expression narrowing the selected targets.
- `exclude`: list of pytest `-k` `not <pattern>` substring expressions combined with `filter`.
- `skip`: list of exact pytest `--deselect=test/.../file.py::<Class::test_name>` node IDs.
- `env`: per-group or per-file environment variables exported for the test subprocess.
- `allow_empty`: boolean (`false` by default); unless `true`, a file that executes zero tests (all skipped or deselected) is recorded as failed.

## How to Run

```bash
# List populated scopes on the current checkout
python .ci/benchmarks/run_scope.py --list-scopes

# Preview the resolved UT and E2E plan for a populated component scope
python .ci/benchmarks/run_scope.py \
  --test-scope <component> \
  --dry-run \
  --pytorch-root /path/to/pytorch

# Execute UT + E2E on 1 GPU (generates scope_summary.md + scope_report.html)
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope <component> \
  --pytorch-root /path/to/pytorch
```
