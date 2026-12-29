# Docker images for GitHub CI and CD

This directory contains everything needed to build the Docker images
that are used in our CI tests.

## Docker CI builds

* `pytorch/manylinux2_28-builder:xpu-main` -- can use pytorch CICD image directly

## Docker CI tests

If also use this for build, need install Intel® Deep Learning Essentials,
refer to [Intel® Deep Learning Essentials](https://www.intel.com/content/www/us/en/developer/tools/oneapi/base-toolkit-download.html?packages=dl-essentials&dl-essentials-os=linux&dl-lin=offline)
```bash
# Build a specific image for tests
# Client GPU (default): XPU_DRIVER_TYPE=rolling with UBUNTU_VERSION=26.04 or 24.04
# PVC: XPU_DRIVER_TYPE=lts2 with UBUNTU_VERSION=24.04
docker build --build-arg UBUNTU_VERSION=26.04 --file ubuntu/Dockerfile --build-arg XPU_DRIVER_TYPE=rolling  .
```
