#!/bin/bash
set -xeuo pipefail
# Install minimal system packages (including the distro's default gcc/g++)
# for Linux XPU test containers

export DEBIAN_FRONTEND=noninteractive

apt-get update
if [ "${APT_UPGRADE:-0}" == "1" ]; then
    apt-get upgrade -y --no-install-recommends
fi

packages=(
    # Core utilities & runner tools
    ca-certificates curl wget git sudo rsync
    # Device topology & affinity (detect-devices.sh, benchmark workers)
    numactl pciutils clinfo
    # Compiler toolchain for Inductor / Triton / C++ extensions (distro default)
    make gcc g++
    # Triton locates the dpclang SYCL runtime via pkg-config (sycl-dpcpp-N.pc)
    pkg-config
    # Runtime shared libraries for OpenCV in UT/E2E
    libgl1 libglib2.0-0
)
apt-get install -y --no-install-recommends "${packages[@]}"

gcc -v && g++ -v && gcov -v

rm -rf /var/lib/apt/lists/*
