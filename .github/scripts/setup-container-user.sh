#!/usr/bin/env bash
# Prepare a non-root user matching the host runner UID:GID inside Docker
# containers (after apt/base setup completes) and install `ci-as-user` to drop
# root privileges via `setpriv` (preserving LD_LIBRARY_PATH for oneAPI/venv).

set -euo pipefail

BIN_DIR="${RUNNER_TEMP:-/tmp}/ci-bin"
mkdir -p "${BIN_DIR}"
if [[ -n "${GITHUB_PATH:-}" ]]; then
    echo "${BIN_DIR}" >> "${GITHUB_PATH}"
fi

# Baremetal or already non-root: install a zero-overhead pass-through wrapper.
if [[ ! -f /.dockerenv ]] || [[ "$(id -u)" -ne 0 ]]; then
    cat > "${BIN_DIR}/ci-as-user" <<'EOF'
#!/usr/bin/env bash
exec "$@"
EOF
    chmod 0755 "${BIN_DIR}/ci-as-user"
    exit 0
fi

owner="1000:1000"
for ref in /__e "${GITHUB_WORKSPACE:-}"; do
    if [[ -n "${ref}" && -e "${ref}" ]]; then
        cand=$(stat -c '%u:%g' "${ref}" 2>/dev/null || true)
        if [[ -n "${cand}" && "${cand}" != "0:0" ]]; then
            owner="${cand}"
            break
        fi
    fi
done

ci_uid="${owner%%:*}"
ci_gid="${owner##*:}"
if [[ ! "${ci_uid}" =~ ^[0-9]+$ ]] || (( ci_uid == 0 )); then ci_uid=1000; fi
if [[ ! "${ci_gid}" =~ ^[0-9]+$ ]] || (( ci_gid == 0 )); then ci_gid=1000; fi

if ! getent group "${ci_gid}" >/dev/null 2>&1; then
    groupadd -g "${ci_gid}" ciuser
fi
if ! getent passwd "${ci_uid}" >/dev/null 2>&1; then
    useradd -M -d /github/home -u "${ci_uid}" -g "${ci_gid}" -s /bin/bash ciuser
fi
ci_user="$(id -nu "${ci_uid}")"

if [[ -d /etc/sudoers.d ]]; then
    echo "ALL ALL=(ALL:ALL) NOPASSWD: ALL" > /etc/sudoers.d/ci-nopasswd
    chmod 0440 /etc/sudoers.d/ci-nopasswd
fi

mkdir -p /github/home
chown "${ci_uid}:${ci_gid}" /github /github/home 2>/dev/null || true
for shared_dir in /github/home/.cache /opt/_dataset; do
    if [[ -d "${shared_dir}" ]]; then
        chmod a+rwX "${shared_dir}" 2>/dev/null || true
        find "${shared_dir}" -maxdepth 2 -type d -exec chmod a+rwX {} + 2>/dev/null || true
    fi
done

cat > /etc/ci-runner-user.env <<EOF
CI_UID=${ci_uid}
CI_GID=${ci_gid}
CI_USER=${ci_user}
EOF
chmod 0644 /etc/ci-runner-user.env

cat > /usr/local/bin/ci-as-user <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

if [[ ! -f /.dockerenv ]] || [[ "$(id -u)" -ne 0 ]]; then
    exec "$@"
fi

# shellcheck disable=SC1091
source /etc/ci-runner-user.env

for dir in "${GITHUB_WORKSPACE:-}" /__w/_temp /__w/_tool /github/home "${VENV_ROOT:-}"; do
    if [[ -n "${dir}" && -d "${dir}" ]]; then
        find "${dir}" -xdev -user 0 -exec chown -h "${CI_UID}:${CI_GID}" {} + 2>/dev/null || true
    fi
done

exec setpriv --reuid="${CI_UID}" --regid="${CI_GID}" --init-groups \
    env USER="${CI_USER}" LOGNAME="${CI_USER}" HOME="${HOME:-/github/home}" "$@"
EOF

chmod 0755 /usr/local/bin/ci-as-user
cp -f /usr/local/bin/ci-as-user "${BIN_DIR}/ci-as-user"
echo "Configured container non-root user: ${ci_user} (${ci_uid}:${ci_gid})"
