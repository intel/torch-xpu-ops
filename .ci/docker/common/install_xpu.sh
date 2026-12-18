#!/bin/bash
set -xeuo pipefail
# Install Intel GPU user-space drivers in Ubuntu test containers.
#   rolling: client GPU (Ubuntu 24.04 / 26.04), from the intel-graphics PPA
#     https://dgpu-docs.intel.com/legacy/installation-guides/installing-packages-from-the-intel-ppa.html
#   lts2:    Data Center GPU Max/Flex (Ubuntu 24.04), LTS 2523 from repositories.intel.com
#     https://dgpu-docs.intel.com/legacy/installation-guides/max-and-flex/installation.html#ubuntu

readonly RED='\033[0;31m'
readonly GREEN='\033[0;32m'
readonly NC='\033[0m'

log_info() {
    echo -e "${GREEN}[INFO]${NC} $*"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $*" >&2
}

trap 'log_error "Script failed at line $LINENO. Command: $BASH_COMMAND"; exit 1' ERR

XPU_DRIVER_TYPE="${XPU_DRIVER_TYPE:-rolling}"
XPU_DRIVER_TYPE="${XPU_DRIVER_TYPE,,}"

apt_install() {
    apt-get install -y --no-install-recommends "$@"
}

check_supported() {
    local -r supported=("$@")
    if [[ " ${supported[*]} " != *" ${VERSION_CODENAME} "* ]]; then
        log_error "Ubuntu ${VERSION_CODENAME} with ${XPU_DRIVER_TYPE} not supported"
        log_error "Supported versions for ${XPU_DRIVER_TYPE}: ${supported[*]}"
        exit 1
    fi
}

install_rolling() {
    check_supported noble resolute

    apt-get update -y
    apt_install ca-certificates gpg gpg-agent software-properties-common
    add-apt-repository -y ppa:kobuk-team/intel-graphics
    apt-get update -y

    # Compute
    apt_install libze-intel-gpu1 libze1 intel-metrics-discovery intel-opencl-icd clinfo intel-gsc
    # Media
    apt_install intel-media-va-driver-non-free libmfx-gen1.2 libvpl2 libvpl-tools libva-glx2 va-driver-all vainfo
    # AOT compilation and tools
    apt_install libze-dev intel-ocloc xpu-smi
}

install_lts2() {
    check_supported noble

    apt-get update -y
    apt_install ca-certificates gnupg wget

    local -r keyring_path="/usr/share/keyrings/intel-graphics.gpg"
    wget -qO - https://repositories.intel.com/gpu/intel-graphics.key \
        | gpg --yes --dearmor --output "${keyring_path}"
    echo "deb [arch=amd64 signed-by=${keyring_path}] https://repositories.intel.com/gpu/ubuntu ${VERSION_CODENAME}/lts/2523 unified" \
        | tee "/etc/apt/sources.list.d/intel-gpu-${VERSION_CODENAME}.list"
    apt-get update -y

    # Compute and media runtimes
    apt_install \
        intel-opencl-icd libze-intel-gpu1 libze1 \
        intel-media-va-driver-non-free libmfx-gen1 libvpl2 \
        libegl-mesa0 libegl1-mesa-dev libgbm1 libgl1-mesa-dev libgl1-mesa-dri \
        libglapi-mesa libgles2-mesa-dev libglx-mesa0 libigdgmm12 libxatracker2 mesa-va-drivers \
        mesa-vdpau-drivers mesa-vulkan-drivers va-driver-all vainfo hwinfo clinfo \
        intel-ocloc xpu-smi
    # Development packages
    apt_install libigc-dev intel-igc-cm libigdfcl-dev libigfxcmrt-dev libze-dev
}

cleanup() {
    rm -f /etc/apt/sources.list.d/intel-gpu-*.list /etc/apt/sources.list.d/*kobuk*
    rm -f /usr/share/keyrings/intel-graphics.gpg
    apt-get clean -y
    rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/* /var/log/apt/*
}

main() {
    # shellcheck source=/dev/null
    . /etc/os-release
    if [[ "${ID}" != "ubuntu" ]]; then
        log_error "Unsupported OS: ${ID}. Only Ubuntu is supported"
        exit 1
    fi

    log_info "Installing Intel GPU drivers for Ubuntu ${VERSION_ID} (${XPU_DRIVER_TYPE})"
    case "${XPU_DRIVER_TYPE}" in
        rolling) install_rolling ;;
        lts2) install_lts2 ;;
        *)
            log_error "Invalid XPU_DRIVER_TYPE: ${XPU_DRIVER_TYPE}. Must be 'rolling' or 'lts2'"
            exit 1
            ;;
    esac

    cleanup
    xpu-smi --version || true
    log_info "Intel GPU driver installation completed successfully"
}

main "$@"
