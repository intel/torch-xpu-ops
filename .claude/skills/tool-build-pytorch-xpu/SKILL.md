---
name: tool-build-pytorch-xpu
description: Build PyTorch from source with Intel XPU (GPU) support. Use when the user asks to build PyTorch, set up the XPU build environment, rebuild after code changes, install PyTorch for XPU, or configure oneAPI. Handles prerequisites check, build_pytorch.env setup, build verification, and torch-xpu-ops development pin override.
---

# Build PyTorch with XPU Support

The only build command is `pip install -e . -v --no-build-isolation`. Never use any other command.

The `## Build` section of `AGENTS.md` covers the baseline: the build command, the
`BUILD_SEPARATE_OPS` flag, and the xpu.txt commit-pin override for local development.
This skill extends that with XPU-specific prerequisites (oneAPI) and a step-by-step
verification workflow.

## Instructions

In Bot Fix runs, use the workflow's `$VENV_ROOT` for both the editable build
and tests. It already contains the build and test dependencies. Do not create
a separate build environment or reinstall the requirements during submodule setup.

Always check local memory for build configuration (env vars, paths, incremental-build shortcuts)
before running the build. Apply what you find; if nothing applicable is in memory, ask the user.

### 1. Verify prerequisites

```bash
# Confirm in PyTorch root (xpu.txt is unique to this repo)
test -f third_party/xpu.txt || echo "ERROR: Not in PyTorch root"
```

For oneAPI root discovery, per-component sourcing, and optional GPU device
selection (`ZE_AFFINITY_MASK`), use the `tool-xpu-env` skill.

### 2. Configure `build_pytorch.env`

Create in PyTorch root. Adjust `<oneapi_root>` to the installation root found
via `tool-xpu-env` (commonly `$HOME/intel/oneapi` or `/opt/intel/oneapi`):

```bash
# Target hardware: pvc (Data Center GPU Max), dg2 (Arc GPU), etc.
# Omitting targets all supported architectures — safe default.
# export TORCH_XPU_ARCH_LIST=pvc

export USE_XPU=1
export USE_CUDA=0

# Source oneAPI components individually (do not use setvars.sh; see tool-xpu-env)
source <oneapi_root>/compiler/latest/env/vars.sh
# Optional PTI support: source <oneapi_root>/pti/latest/env/vars.sh
```

### 3. Build

Always redirect build output to a log file so failures can be diagnosed:

```bash
source build_pytorch.env
pip install -e . -v --no-build-isolation 2>&1 | tee /tmp/pytorch_build_$(date +%Y%m%d_%H%M%S).log
echo "Build log saved to /tmp/pytorch_build_*.log"
```

### 4. Verify

```bash
source build_pytorch.env
python -c "import torch; print('XPU available:', torch.xpu.is_available())"
```

Expected: `XPU available: True`

## Best practices

- **Never skip sourcing `build_pytorch.env`** before running tests — XPU ops are unavailable without the oneAPI runtime.
- **Always rebuild after `git rebase` or `git checkout`** — stale C++ extensions produce unreliable or silently wrong test results.
- **Faster iteration builds**: set `BUILD_SEPARATE_OPS=1` to shrink translation unit scope. Debug/RelWithDebInfo builds enable this automatically.
  ```bash
  BUILD_SEPARATE_OPS=1 pip install -e . -v --no-build-isolation 2>&1 | tee /tmp/pytorch_build_$(date +%Y%m%d_%H%M%S).log
  ```
- **After editing a C++ header**: manually copy to `torch/include/` — editable installs serve C++ headers from the installed path, not source.
- **After modifying inductor headers**: delete the PCH cache before rebuilding:
  ```bash
  rm -rf /tmp/torchinductor_$USER/precompiled_headers/
  ```
- **Leave `TORCH_XPU_ARCH_LIST` commented out** unless you know your target hardware — setting `pvc` on an Arc GPU produces a silently incorrect build.

## Requirements

- Intel oneAPI Base Toolkit installed (provides `icpx`, `libsycl`, DPC++ runtime)
- PyTorch cloned from source with `third_party/torch-xpu-ops` populated
- Python environment with build dependencies (`ninja`, `cmake`, `pyyaml`, `typing_extensions`)

## Advanced usage

For developing `torch-xpu-ops` locally (commit pin override so CMake does not overwrite
your changes on every build), see [reference.md](reference.md).
