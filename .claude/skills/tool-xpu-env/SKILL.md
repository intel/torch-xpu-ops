---
name: tool-xpu-env
description: >
  Source the Intel oneAPI environment (compiler, pti, umf, ccl, mpi) and select
  a target Intel GPU device via ZE_AFFINITY_MASK when multiple Level Zero GPUs
  are present. Use when setting up oneAPI, configuring icpx/sycl-ls, replacing
  setvars.sh, distinguishing dGPU vs iGPU, or selecting an Intel XPU device
  before running workloads.
---

# Intel XPU Environment Setup

Initialize the Intel oneAPI toolchain and optionally select a single Intel GPU
device via `ZE_AFFINITY_MASK`.

- **Part 1 (oneAPI)**: Source oneAPI components individually; do **not** use
  `setvars.sh` (it pulls in unrelated toolkits and can override non-GPU tool
  paths, whereas per-component sourcing tolerates missing optional components).
- **Part 2 (GPU selection)**: Run when targeting a specific GPU or when
  multiple Level Zero GPUs are present. If `sycl-ls` is not yet available, run
  Part 1 first.

## Part 1: Source Intel oneAPI Environment

```bash
source <oneapi_root>/compiler/latest/env/vars.sh
source <oneapi_root>/pti/latest/env/vars.sh
source <oneapi_root>/umf/latest/env/vars.sh
source <oneapi_root>/ccl/latest/env/vars.sh
source <oneapi_root>/mpi/latest/env/vars.sh
```

### Step 1: Check if already sourced

```bash
which icpx 2>/dev/null && echo "${CMPLR_ROOT:-}"
```

If `CMPLR_ROOT` is set and `icpx` is found, the environment is already
initialized. Skip to Step 4.

### Step 2: Find the oneAPI installation root

Check candidates in this order. Use the first one where
`compiler/latest/env/vars.sh` exists:

1. `$HOME/intel/oneapi`
2. `$HOME/oneapi`
3. Other paths under `$HOME`:
   ```bash
   find "$HOME" -maxdepth 4 -type f -path "*/oneapi/compiler/latest/env/vars.sh" 2>/dev/null | sed 's|/compiler/latest/env/vars.sh||' | sort
   ```
4. `/opt/intel/oneapi`
5. Other paths under `/opt`:
   ```bash
   find /opt -maxdepth 4 -type f -path "*/oneapi/compiler/latest/env/vars.sh" 2>/dev/null | sed 's|/compiler/latest/env/vars.sh||' | sort
   ```

If **no** valid root is found, stop and ask the user for the path.

If **multiple** roots are found at the same priority level, ask the user to
choose.

Do NOT fall through to `/opt` if a valid root exists under `$HOME`.

### Step 3: Source components

```bash
source <oneapi_root>/compiler/latest/env/vars.sh
source <oneapi_root>/pti/latest/env/vars.sh
source <oneapi_root>/umf/latest/env/vars.sh
source <oneapi_root>/ccl/latest/env/vars.sh
source <oneapi_root>/mpi/latest/env/vars.sh
```

Skip any component whose `env/vars.sh` does not exist. Report skipped
components to the user.

### Step 4: Verify

```bash
which icpx && which sycl-ls && echo "${CMPLR_ROOT:-}"
```

If `sycl-ls` is not found, stop and report: "sycl-ls not found. Check whether
the oneAPI DPC++/Compiler component is installed."

Run all subsequent commands in the same shell session. Environment variables do
not persist across sessions.

## Part 2: Select Target Intel GPU Device (Optional)

Select a single Intel GPU device via `ZE_AFFINITY_MASK` when multiple Level
Zero GPU devices are present.

This skill does NOT set `ZE_FLAT_DEVICE_HIERARCHY`. On PVC, the default is
`FLAT` (each tile is a separate device). On other platforms, the default is
`COMPOSITE` (tiles merged into one device). If the user needs to override this,
they must set it explicitly before running this skill.

### Step 5: Detect Level Zero GPU devices

```bash
sycl-ls | grep -i level_zero
```

If `sycl-ls` is not available, complete Part 1 first.

Only consider lines matching `[level_zero:gpu][level_zero:<index>]`.

### Step 6: Select the target device

- **0 devices found**: Stop. Report: "No Level Zero GPU device was found. Check
  GPU driver, Level Zero runtime, and oneAPI environment."
- **1 device found**: Use its index. Proceed to Step 7.
- **Multiple devices found**: If the list contains both discrete and integrated
  GPUs, select the discrete GPU by default. If there are multiple discrete
  GPUs, ask the user to select. Do NOT proceed until a valid index is
  determined.

To distinguish dGPU from iGPU, run the bundled helper script
[scripts/l0_igpu_check.py](scripts/l0_igpu_check.py) relative to this skill's
directory:

```bash
python3 scripts/l0_igpu_check.py
```

Output labels each GPU as `iGPU` or `dGPU` based on the Level Zero
`ZE_DEVICE_PROPERTY_FLAG_INTEGRATED` flag.

Prompt format when user selection is needed:

```text
Multiple Level Zero GPU devices found:
<device list from sycl-ls>

Which device should be used? Enter the device index (e.g., 0):
```

### Step 7: Set `ZE_AFFINITY_MASK`

```bash
export ZE_AFFINITY_MASK=<selected index>
```
