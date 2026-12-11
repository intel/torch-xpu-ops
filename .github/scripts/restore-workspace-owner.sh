#!/usr/bin/env bash
# Hand files a container job created back to the host runner user, the owner of the runner's bind mounts.
set -euo pipefail

owner=''
for mount in /__e /__w "${GITHUB_WORKSPACE:-}"; do
  [ -n "${mount}" ] || continue
  candidate="$(stat -c '%u:%g' "${mount}" 2>/dev/null)" || continue
  owner="${candidate}"
  [[ "${owner}" == 0:* ]] || break
done
: "${owner:?Cannot determine runner owner}"

targets=()
for dir in /__w /github; do
  [ -d "${dir}" ] && targets+=("${dir}")
done
[ "${#targets[@]}" -gt 0 ] || exit 0
# The shared cache bind mount keeps its own ownership.
find "${targets[@]}" -path /github/home/.cache -prune -o \
  \( ! -user "${owner%%:*}" -o ! -group "${owner##*:}" \) -exec chown -h "${owner}" {} +
