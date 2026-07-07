# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# torch-xpu-ops: XPU implementation for PyTorch ATen

# inputs:
#
#  TORCH_XPU_OPS_INCLUDE_DIRS
#  -- As a PyTorch "submodule", need configure the variable to inform
#     PyTorch includes.
#
#  PYTORCH_INSTALL_DIR
#  -- In "standalone" build mode, need input the variable for deducing PyTorch
#     compilation flags and includes.

# outputs:
#
#  TORCH_XPU_OPS_FOUND
#  -- The flag to indicate whether ATen XPU impl are included successfully or not.
#
#  torch_xpu_ops
#  -- Static archive library target

cmake_minimum_required(VERSION 3.27 FATAL_ERROR)

# Avoid SYCL compiler error
if(NOT WIN32)
  if("$ENV{IS_XPU_CI}" STREQUAL "1")
    string(APPEND CMAKE_CXX_FLAGS " -Werror=unused-variable")
  endif()
endif()

project(torch-xpu-ops VERSION 2.14.0 LANGUAGES C CXX)

set(TORCH_XPU_OPS_FOUND FALSE)

set(TORCH_XPU_OPS_ROOT ${PROJECT_SOURCE_DIR})
list(APPEND CMAKE_MODULE_PATH ${TORCH_XPU_OPS_ROOT}/cmake/Modules)

include(${TORCH_XPU_OPS_ROOT}/cmake/SYCL.cmake)
include(${TORCH_XPU_OPS_ROOT}/cmake/ONEMKL.cmake)
include(${TORCH_XPU_OPS_ROOT}/cmake/BuildFlags.cmake)

set_build_flags()

# -- [ Re-generate the macros file for https://github.com/pytorch/pytorch/pull/147161
macro(update_caffe2_macros_file)
  configure_file(
    ${TORCH_ROOT}/caffe2/core/macros.h.in
    ${CMAKE_BINARY_DIR}/caffe2/core/macros.h)
endmacro()

if(USE_XCCL)
  include(${TORCH_XPU_OPS_ROOT}/cmake/XCCL.cmake)
  if(NOT PYTORCH_FOUND_XCCL)
    # Propagate the option to PyTorch
    caffe2_update_option(USE_XCCL OFF)
    caffe2_update_option(USE_C10D_XCCL OFF)
    update_caffe2_macros_file()
  endif()
endif()

# Intel SHMEM (ISHMEM) backed symmetric memory. Opt-in: enabled automatically
# when ISHMEM_ROOT is set in the environment, and requires the XCCL backend.
if(NOT DEFINED USE_ISHMEM)
  if(USE_XCCL AND DEFINED ENV{ISHMEM_ROOT})
    set(USE_ISHMEM ON)
  else()
    set(USE_ISHMEM OFF)
  endif()
endif()
if(USE_ISHMEM)
  include(${TORCH_XPU_OPS_ROOT}/cmake/ISHMEM.cmake)
  if(NOT PYTORCH_FOUND_ISHMEM)
    set(USE_ISHMEM OFF)
  endif()
endif()

option(USE_SYCLTLA "Build with SYCL-TLA support" ON)
if(WIN32 OR
   (CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 13.0) OR
   (CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 19.0) OR
   NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  set(USE_SYCLTLA OFF CACHE BOOL "Build with SYCL-TLA support" FORCE)
  message(WARNING "SYCL-TLA is not built as it only supports GCC >= 13.0 or Clang >= 19.0 as CXX Compiler on Linux Platform!")
elseif(CMAKE_BUILD_TYPE MATCHES "Debug|RelWithDebInfo")
  # Before the include below, so SYCLTLA.cmake is skipped in debug builds.
  set(USE_SYCLTLA OFF CACHE BOOL "Build with SYCL-TLA support" FORCE)
  message(STATUS "SYCL-TLA disabled in ${CMAKE_BUILD_TYPE} build (excessive memory usage with debug info)")
endif()

if(USE_SYCLTLA)
  include(${TORCH_XPU_OPS_ROOT}/cmake/SYCLTLA.cmake)
endif()

if(BUILD_TEST)
  add_subdirectory(${TORCH_XPU_OPS_ROOT}/test/sycl ${CMAKE_BINARY_DIR}/test_sycl)
endif()

if(NOT TORCH_ROOT)
  message("Can NOT find TORCH_ROOT, please integrate torch-xpu-ops in PyTorch correctly ...")
  return()
endif()

if(NOT TORCH_XPU_OPS_INCLUDE_DIRS)
  message("Can NOT find TORCH_XPU_OPS_INCLUDE_DIRS, require PyTorch includes ...")
  return()
endif()

if(TORCH_XPU_OPS_PYTORCH_DEPS)
  sycl_include_external_dependencies(${TORCH_XPU_OPS_PYTORCH_DEPS})
endif()

# Only for debugging. Save building time by shrinking translation unit scope.
# Keys off CMAKE_BUILD_TYPE (pytorch's multi-config VS flow exports it).
set(BUILD_SEPARATE_OPS $ENV{BUILD_SEPARATE_OPS})
if(CMAKE_BUILD_TYPE MATCHES "Debug|RelWithDebInfo")
  set(BUILD_SEPARATE_OPS TRUE)
endif()
add_subdirectory(${TORCH_XPU_OPS_ROOT}/src)

set(TORCH_XPU_OPS_FOUND TRUE)
