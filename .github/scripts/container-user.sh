#!/usr/bin/env bash
# Run CI test steps in a Linux GPU container as the host runner user instead of root.
#
# Usage: container-user.sh setup | restore
#
#   setup    Create the test user with the host runner UID:GID, give the container's render/video
#            groups the host GPU node GIDs, trust every git checkout, and put ci-as-user on PATH.
#            Idempotent. Prints "<user> (<uid>:<gid>)".
#   restore  Hand /__w, /github and the shared dataset back to the host runner user (job cleanup).
#
# The host runner user owns the runner's bind mounts (/__e, /__w, $GITHUB_WORKSPACE) and, from
# setup on, the shared host cache and dataset mounts, so root and test-user steps can both write
# them. Outside a container, or when not root, setup only installs ci-as-user, which then runs
# commands unchanged.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly SCRIPT_DIR
readonly USER_ENV="${CI_USER_ENV:-/etc/ci-runner-user.env}"
readonly HOME_DIR=/github/home
readonly SHARED_CACHE=/github/home/.cache
readonly SHARED_DATASET=/opt/_dataset
# pip running as root (install steps) ignores a cache it does not own, so this one stays root's.
readonly ROOT_PIP_CACHE="${SHARED_CACHE}/pip"

log() {
  printf '[container-user] %s\n' "$*" >&2
}

die() {
  log "error: $*"
  exit 1
}

in_container_as_root() {
  [ -f /.dockerenv ] && [ "$(id -u)" -eq 0 ]
}

# UID:GID of the host runner user. A root-owned mount is only used when no other one is readable.
runner_owner() {
  local mount candidate owner=''
  for mount in /__e /__w "${GITHUB_WORKSPACE:-}"; do
    [ -n "${mount}" ] || continue
    candidate="$(stat -c '%u:%g' "${mount}" 2>/dev/null)" || continue
    owner="${candidate}"
    [[ "${owner}" == 0:* ]] || break
  done
  [ -n "${owner}" ] || die "cannot read the host runner UID:GID from /__e, /__w or GITHUB_WORKSPACE"
  printf '%s\n' "${owner}"
}

install_wrapper() {
  local bin_dir="${RUNNER_TEMP:-/tmp}/ci-bin"
  mkdir -p "${bin_dir}"
  install -m 0755 "${SCRIPT_DIR}/ci-as-user" "${bin_dir}/ci-as-user"
  if [ -n "${GITHUB_PATH:-}" ] && ! grep -qxF "${bin_dir}" "${GITHUB_PATH}" 2>/dev/null; then
    printf '%s\n' "${bin_dir}" >> "${GITHUB_PATH}"
  fi
}

# Prints the name of the user with uid $1 and primary gid $2, creating both if needed.
ensure_user() {
  local uid="$1" gid="$2" name=ciuser
  if ! getent group "${gid}" >/dev/null; then
    getent group "${name}" >/dev/null && name="ciuser${gid}"
    groupadd -g "${gid}" "${name}"
  fi
  if ! getent passwd "${uid}" >/dev/null; then
    name=ciuser
    getent passwd "${name}" >/dev/null && name="ciuser${uid}"
    useradd -M -d "${HOME_DIR}" -u "${uid}" -g "${gid}" -s /bin/bash "${name}"
  fi
  id -nu "${uid}"
}

# GPU nodes keep the host's group IDs: name them render/video in the container and add the user.
join_gpu_groups() {
  local user="$1" node gid group
  for node in /dev/dri/renderD* /dev/dri/card*; do
    [ -e "${node}" ] || continue
    gid="$(stat -c '%g' "${node}")"
    (( gid != 0 )) || continue
    group="$(getent group "${gid}" | cut -d: -f1)" || group=''
    if [ -z "${group}" ]; then
      if [[ "${node}" == */renderD* ]]; then group=render; else group=video; fi
      if getent group "${group}" >/dev/null; then
        groupmod -g "${gid}" "${group}"
      else
        groupadd -g "${gid}" "${group}"
      fi
    fi
    usermod -aG "${group}" "${user}"
  done
}

# chown everything under the given paths that is not owned by $1 (uid:gid); symlinks are not
# followed. The root pip cache is skipped.
hand_over() {
  local owner="$1" path targets=()
  shift
  for path in "$@"; do
    [ -e "${path}" ] && targets+=("${path}")
  done
  (( ${#targets[@]} > 0 )) || return 0
  find "${targets[@]}" -path "${ROOT_PIP_CACHE}" -prune -o \
    \( ! -user "${owner%%:*}" -o ! -group "${owner##*:}" \) -exec chown -h "${owner}" {} +
}

# Give the pip cache back to root; earlier jobs handed it to the runner user.
claim_pip_cache() {
  [ -d "${ROOT_PIP_CACHE}" ] || return 0
  find "${ROOT_PIP_CACHE}" \( ! -user 0 -o ! -group 0 \) -exec chown -h 0:0 {} +
}

prepare_dirs() {
  local uid="$1" gid="$2"
  mkdir -p "${HOME_DIR}"
  chown "${uid}:${gid}" /github "${HOME_DIR}"
  # Earlier root jobs leave root-owned entries in the shared mounts.
  hand_over "${uid}:${gid}" "${SHARED_CACHE}" "${SHARED_DATASET}" \
    || log "warning: could not hand ${SHARED_CACHE} / ${SHARED_DATASET} to ${uid}:${gid}"
  claim_pip_cache || log "warning: could not give ${ROOT_PIP_CACHE} to root"
}

cmd_setup() {
  local owner uid gid user
  install_wrapper
  if ! in_container_as_root; then
    user="$(id -un)" uid="$(id -u)" gid="$(id -g)"
  else
    # The workspace changes hands between root steps and the test user.
    if command -v git >/dev/null; then
      git config --system --get-all safe.directory 2>/dev/null | grep -qxF '*' \
        || git config --system --add safe.directory '*'
    fi
    owner="$(runner_owner)"
    uid="${owner%%:*}" gid="${owner##*:}"
    if (( uid == 0 )); then
      user=root
    else
      user="$(ensure_user "${uid}" "${gid}")"
      join_gpu_groups "${user}"
      prepare_dirs "${uid}" "${gid}"
    fi
    # Single source of truth for ci-as-user.
    printf 'CI_UID=%s\nCI_GID=%s\nCI_USER=%s\nCI_HOME=%s\n' \
      "${uid}" "${gid}" "${user}" "${HOME_DIR}" > "${USER_ENV}"
    chmod 0644 "${USER_ENV}"
  fi
  printf '%s (%s:%s)\n' "${user}" "${uid}" "${gid}"
}

cmd_restore() {
  in_container_as_root || return 0
  # /github includes the shared cache.
  hand_over "$(runner_owner)" /__w /github "${SHARED_DATASET}"
}

main() {
  case "${1:-}" in
    setup) cmd_setup ;;
    restore) cmd_restore ;;
    *) die "usage: $(basename "$0") setup | restore" ;;
  esac
}

main "$@"
