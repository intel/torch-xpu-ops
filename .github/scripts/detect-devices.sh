#!/usr/bin/env bash
set -euo pipefail

# need pytest-timeout for timeout options
# and pytest-rerunfailures for rerun options
# and pytest-xdist for dist options, worksteal is used to minimize idle time of workers when some tests are slower than others
# Worker restarts are bounded by the pytest XPU plugin: each case is rerun at most
# XPU_PATTERN_RERUNS times and a crash-looping GPU is taken offline (XPU_GPU_MAX_CRASHES),
# so the xdist-wide cap is not the guard.
readonly DEFAULT_PYTEST_ADDOPTS=' --timeout 600 --timeout_method=thread --max-worker-restart 1000000 --dist worksteal '

env_file="${GITHUB_ENV:-}"
output_file="${GITHUB_OUTPUT:-}"
PYTEST_BASE_ARGS="${PYTEST_BASE_ARGS:-${DEFAULT_PYTEST_ADDOPTS}}"
pytest_others_args=""
DETECTED_GPU_COUNT=0
DETECTED_DEVICE_NAMES=""

log() {
  printf '%s\n' "$*" >&2
}

usage() {
  cat <<'EOF'
Usage: detect-devices.sh [options]

Detect online XPU devices and produce pytest sharding environment variables.

Options:
  --pytest-others-args S     Extra PYTEST_ADDOPTS suffix to customize pytest behavior (e.g. for different workflows)
  --help                   Show this message

Environment overrides:
  GITHUB_ENV
  GITHUB_OUTPUT
  NUM_GPUS
  PYTEST_BASE_ARGS

Outputs:
  ZE_AFFINITY_MASK
  NUMACTL_ARGS
  PYTEST_EXTRA_ARGS
  PYTEST_ADDOPTS
  XPU_CPU_COUNT
  XPU_TOTAL_COUNT
  NUM_GPUS
EOF
}

require_command() {
  local cmd="$1"
  local package="$2"
  if command -v "$cmd" >/dev/null 2>&1; then
    return 0
  fi
  local sudo_prefix=()
  if [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1; then
    sudo_prefix=(sudo -E)
  fi
  "${sudo_prefix[@]}" apt-get update -qq
  "${sudo_prefix[@]}" apt-get install -y -qq "${package}"
  if ! command -v "$cmd" >/dev/null 2>&1; then
    log "[Error] Missing required command: ${cmd}"
    exit 1
  fi
}

parse_args() {
  while (($# > 0)); do
    case "$1" in
      --pytest-others-args)
        pytest_others_args="$2"
        shift 2
        ;;
      --help|-h)
        usage
        exit 0
        ;;
      *)
        log "[Error] Unknown argument: $1"
        usage
        exit 1
        ;;
    esac
  done
}

detect_cpu_count() {
  local cores_per_socket
  local sockets

  cores_per_socket="$(lscpu | awk -F: '/Core\(s\) per socket/ {gsub(/ /, "", $2); print $2}')"
  sockets="$(lscpu | awk -F: '/Socket\(s\)/ {gsub(/ /, "", $2); print $2}')"

  if [ -z "${cores_per_socket}" ] || [ -z "${sockets}" ]; then
    log "[Error] Failed to determine CPU topology from lscpu"
    exit 1
  fi

  printf '%d' "$((cores_per_socket * sockets))"
}

get_device_rows() {
  lspci -nn | grep -Ei 'VGA|DISPLAY' | grep -v 'UHD' | grep '8086:' || true
}

detect_device_info() {
  local device_rows="$1"
  local row
  local total_count=0
  local tile_count
  local device_names=()
  local device_name
  local joined_names=""

  if [ -n "${NUM_GPUS:-}" ]; then
    DETECTED_GPU_COUNT="${NUM_GPUS}"
    DETECTED_DEVICE_NAMES=""
    return
  fi

  while IFS= read -r row; do
    [ -z "${row}" ] && continue
    tile_count=1
    if [[ "${row}" =~ \(([0-9]+)[[:space:]]Tile\) ]]; then
      tile_count="${BASH_REMATCH[1]}"
    fi
    total_count=$((total_count + tile_count))
    device_name="$(sed -E 's/^[^]]*\]:[[:space:]]*//; s/[[:space:]]*\[[^]]+\]$//' <<< "${row}")"
    device_names+=("${device_name}")
  done <<< "${device_rows}"

  if ((${#device_names[@]} > 0)); then
    printf -v joined_names '%s; ' "${device_names[@]}"
    joined_names="${joined_names%; }"
  fi

  DETECTED_GPU_COUNT="${total_count}"
  DETECTED_DEVICE_NAMES="${joined_names}"
}

# Tiles per card from the lspci name, e.g. "Ponte Vecchio XT (2 Tile)"; 1 when not stated.
detect_tiles_per_card() {
  local device_rows="$1"

  if [[ "${device_rows}" =~ \(([0-9]+)[[:space:]]Tile\) ]]; then
    printf '%s' "${BASH_REMATCH[1]}"
  else
    printf '1'
  fi
}

detect_available_gpu_ids() {
  local total_count="$1"
  local gpu_ids=()
  local gpu_id
  local probe_output
  local joined_ids=""

  for ((gpu_id = 0; gpu_id < total_count; gpu_id++)); do
    probe_output="$(timeout 30 env ZE_AFFINITY_MASK=${gpu_id} clinfo --list 2>/dev/null | grep 'Graphics' || true)"
    if [ -n "${probe_output}" ] && [[ "${probe_output}" != *" UHD "* ]]; then
      gpu_ids+=("${gpu_id}")
    fi
  done

  if ((${#gpu_ids[@]} > 0)); then
    printf -v joined_ids '%s,' "${gpu_ids[@]}"
    joined_ids="${joined_ids%,}"
  fi

  printf '%s' "${joined_ids}"
}

count_csv_items() {
  local value="$1"

  if [ -z "${value}" ]; then
    printf '0'
  else
    awk -F, '{print NF}' <<< "${value}"
  fi
}

# Resolve NUMA-local physical CPU core slice for each GPU index (falls back to sequential slicing).
compute_gpu_cpu_ranges() {
  local gpu_list="$1"
  local cpus_per_gpu="$2"
  python3 - "${gpu_list}" "${cpus_per_gpu}" "${TILES_PER_CARD:-1}" <<'PY' 2>/dev/null || true
import glob, os, subprocess, sys

gpu_ids = [int(x) for x in sys.argv[1].split(",") if x.strip().isdigit()]
cpus_per_gpu = max(1, int(sys.argv[2]))
tiles_per_card = max(1, int(sys.argv[3]))
if not gpu_ids:
    raise SystemExit(0)

# Map NUMA node -> sorted physical core first-thread CPU IDs
numa_cpus: dict[int, list[int]] = {}
seen = set()
for line in subprocess.check_output(["lscpu", "--parse=CPU,NODE,CORE"], text=True).splitlines():
    if not line or line.startswith("#"):
        continue
    p = line.split(",")
    if len(p) >= 3 and p[0].isdigit() and p[1].isdigit() and p[2].isdigit():
        cpu, node, core = int(p[0]), int(p[1]), int(p[2])
        if (node, core) not in seen:
            seen.add((node, core))
            numa_cpus.setdefault(node, []).append(cpu)

# Map bound discrete Intel renderD* devices (PCI BDF order == ZE_AFFINITY_MASK order) -> NUMA node
render_records = []
for r in glob.glob("/sys/class/drm/renderD*"):
    dev_dir = os.path.realpath(os.path.join(r, "device"))
    bdf = os.path.basename(dev_dir).lower()
    if bdf == "0000:00:02.0" or not os.path.exists(os.path.join(dev_dir, "driver")):
        continue
    vid_f = os.path.join(dev_dir, "vendor")
    numa_f = os.path.join(dev_dir, "numa_node")
    try:
        if open(vid_f).read().strip().lower() != "0x8086":
            continue
    except OSError:
        continue
    try:
        numa = int(open(numa_f).read().strip())
    except (OSError, ValueError):
        numa = -1
    render_records.append((bdf, numa))

render_nodes = [numa for _, numa in sorted(render_records)]
if not numa_cpus or not render_nodes or max(gpu_ids) >= len(render_nodes) * tiles_per_card:
    raise SystemExit(1)
if any(render_nodes[g // tiles_per_card] not in numa_cpus for g in gpu_ids):
    raise SystemExit(1)

def to_range(cores: list[int]) -> str:
    cores = sorted(cores)
    out = []
    s = p = cores[0]
    for c in cores[1:]:
        if c == p + 1:
            p = c
        else:
            out.append(f"{s}-{p}" if s != p else str(s))
            s = p = c
    out.append(f"{s}-{p}" if s != p else str(s))
    return ",".join(out)

by_numa: dict[int, list[int]] = {}
for g in gpu_ids:
    by_numa.setdefault(render_nodes[g // tiles_per_card], []).append(g)

assigned: dict[int, tuple[int, str, int]] = {}
for numa, g_on_node in by_numa.items():
    pool = sorted(numa_cpus[numa])
    per = max(1, len(pool) // len(g_on_node))
    for i, g in enumerate(g_on_node):
        chunk = pool[i * per : (i + 1) * per] or pool[-1:]
        assigned[g] = (numa, to_range(chunk), len(chunk))

for g in gpu_ids:
    numa, rng, cnt = assigned[g]
    print(f"{g}\t{numa}\t{rng}\t{cnt}")
PY
}

build_numactl_args() {
  local gpu_list="$1"
  local cpus_per_gpu="$2"
  local gpu_ids=()
  local index
  local gpu_id
  local cpu_start
  local cpu_end
  local numactl_args=""
  local numa_map

  if [ -z "${gpu_list}" ]; then
    printf ' numactl -l '
    return
  fi

  IFS=',' read -r -a gpu_ids <<< "${gpu_list}"
  if ((${#gpu_ids[@]} <= 1)); then
    printf ' numactl -l '
    return
  fi

  numa_map="$(compute_gpu_cpu_ranges "${gpu_list}" "${cpus_per_gpu}")"
  if [ -n "${numa_map}" ]; then
    while IFS=$'\t' read -r gpu_id _ cpu_range cnt; do
      [ -z "${gpu_id}" ] && continue
      numactl_args+=" ZE_AFFINITY_MASK=${gpu_id} OMP_NUM_THREADS=${cnt} numactl -l -C ${cpu_range} ;"
    done <<< "${numa_map}"
    printf '%s' "${numactl_args}"
    return
  fi

  for index in "${!gpu_ids[@]}"; do
    gpu_id="${gpu_ids[index]}"
    cpu_start=$((index * cpus_per_gpu))
    cpu_end=$((((index + 1) * cpus_per_gpu) - 1))
    numactl_args+=" ZE_AFFINITY_MASK=${gpu_id} OMP_NUM_THREADS=${cpus_per_gpu} numactl -l -C ${cpu_start}-${cpu_end} ;"
  done

  printf '%s' "${numactl_args}"
}

build_pytest_extra_args() {
  local gpu_list="$1"
  local cpus_per_gpu="$2"
  local gpu_ids=()
  local index
  local gpu_id
  local cpu_start
  local cpu_end
  local pytest_args=""
  local numa_map

  if [ -z "${gpu_list}" ]; then
    printf ' -n 1 '
    return
  fi

  IFS=',' read -r -a gpu_ids <<< "${gpu_list}"
  if ((${#gpu_ids[@]} <= 1)); then
    printf ' -n 1 '
    return
  fi

  numa_map="$(compute_gpu_cpu_ranges "${gpu_list}" "${cpus_per_gpu}")"
  if [ -n "${numa_map}" ]; then
    while IFS=$'\t' read -r gpu_id _ cpu_range cnt; do
      [ -z "${gpu_id}" ] && continue
      pytest_args+=" --tx popen//env:ZE_AFFINITY_MASK=${gpu_id}//env:OMP_NUM_THREADS=${cnt}//python=\"numactl -l -C ${cpu_range} python\""
    done <<< "${numa_map}"
    printf '%s' "${pytest_args}"
    return
  fi

  for index in "${!gpu_ids[@]}"; do
    gpu_id="${gpu_ids[index]}"
    cpu_start=$((index * cpus_per_gpu))
    cpu_end=$((((index + 1) * cpus_per_gpu) - 1))
    pytest_args+=" --tx popen//env:ZE_AFFINITY_MASK=${gpu_id}//env:OMP_NUM_THREADS=${cpus_per_gpu}//python=\"numactl -l -C ${cpu_start}-${cpu_end} python\""
  done

  printf '%s' "${pytest_args}"
}

emit_var() {
  local key="$1"
  local value="$2"

  if [ -n "${env_file}" ]; then
    printf '%s=%s\n' "${key}" "${value}" >> "${env_file}"
  fi
  if [ -n "${output_file}" ]; then
    printf '%s=%s\n' "${key}" "${value}" >> "${output_file}"
  fi
  if [ -z "${env_file}" ] && [ -z "${output_file}" ]; then
    printf '%s=%s\n' "${key}" "${value}"
  fi
}

print_summary() {
  local cpu_count="$1"
  local total_xpu_count="$2"
  local online_xpu_count="$3"
  local ze_affinity_mask="$4"
  local cpus_per_xpu="$5"
  local device_names_str="$6"
  local availability_status='OK'
  local formatted_device_names='<none>'

  if [ "${online_xpu_count}" -lt "${total_xpu_count}" ]; then
    availability_status='WARNING: available < detected'
  fi

  if [ -n "${device_names_str}" ]; then
    formatted_device_names="$(printf '%s' "${device_names_str}" | sed 's/; /\n                       - /g')"
    formatted_device_names="- ${formatted_device_names}"
  fi

  {
    printf '[Summary] Device detection completed\n'
    printf '  %-20s %s\n' 'Status:' "${availability_status}"
    printf '  %-20s %s\n' 'CPUs:' "${cpu_count}"
    printf '  %-20s %s\n' 'Detected GPUs:' "${total_xpu_count}"
    printf '  %-20s %s\n' 'Available GPUs:' "${online_xpu_count}"
    printf '  %-20s %s\n' 'CPUs per GPU:' "${cpus_per_xpu}"
    printf '  %-20s %s\n' 'ZE_AFFINITY_MASK:' "${ze_affinity_mask:-<none>}"
    printf '  %-20s %s\n' 'Device names:' "${formatted_device_names}"
  } >&2
}

main() {
  local cpu_count
  local device_rows
  local total_xpu_count
  local online_xpu_count
  local ze_affinity_mask
  local cpus_per_xpu
  local pytest_extra_args
  local pytest_addopts
  local numactl_args
  local device_names

  parse_args "$@"

  require_command clinfo  clinfo
  require_command lspci   pciutils
  require_command numactl numactl

  cpu_count="$(detect_cpu_count)"
  device_rows="$(get_device_rows)"
  detect_device_info "${device_rows}"
  TILES_PER_CARD="$(detect_tiles_per_card "${device_rows}")"
  total_xpu_count="${DETECTED_GPU_COUNT}"
  device_names="${DETECTED_DEVICE_NAMES}"
  ze_affinity_mask="$(detect_available_gpu_ids "${total_xpu_count}")"
  online_xpu_count="$(count_csv_items "${ze_affinity_mask}")"

  if [ "${online_xpu_count}" -lt "${total_xpu_count}" ]; then
    log "[Warning] Available GPUs are fewer than detected GPUs: available=${online_xpu_count}, detected=${total_xpu_count}"
  fi

  if [ "${total_xpu_count}" -gt 0 ]; then
    cpus_per_xpu="$((cpu_count / total_xpu_count))"
    if [ "${cpus_per_xpu}" -lt 1 ]; then
      cpus_per_xpu=1
    fi
  else
    cpus_per_xpu=1
  fi

  pytest_extra_args="$(build_pytest_extra_args "${ze_affinity_mask}" "${cpus_per_xpu}")"
  numactl_args="$(build_numactl_args "${ze_affinity_mask}" "${cpus_per_xpu}")"
  pytest_addopts="${PYTEST_ADDOPTS:-}"
  if [ -z "${pytest_addopts}" ]; then
    pytest_addopts="${PYTEST_BASE_ARGS} ${pytest_others_args} ${pytest_extra_args}"
  fi

  emit_var ZE_AFFINITY_MASK "${ze_affinity_mask}"
  emit_var NUMACTL_ARGS "${numactl_args}"
  emit_var PYTEST_EXTRA_ARGS "${pytest_extra_args}"
  emit_var PYTEST_ADDOPTS "${pytest_addopts}"
  emit_var XPU_CPU_COUNT "${cpu_count}"
  emit_var XPU_TOTAL_COUNT "${total_xpu_count}"
  emit_var NUM_GPUS "${online_xpu_count}"

  print_summary "${cpu_count}" "${total_xpu_count}" "${online_xpu_count}" "${ze_affinity_mask}" "${cpus_per_xpu}" "${device_names}"
}

main "$@"
