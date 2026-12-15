# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# SYCL compiler and runtime setup
if(NOT SYCLTOOLKIT_FOUND)
  # Avoid package conflict introduced in PyTorch cmake
  # find_package(SYCLToolkit REQUIRED)
  include(${TORCH_XPU_OPS_ROOT}/cmake/Modules/FindSYCLToolkit.cmake)
  if(NOT SYCLTOOLKIT_FOUND)
    message("Can NOT find SYCL compiler tool kit!")
    return()
  endif()
endif()

# SYCL kernels are compiled with the native CMake SYCL language (experimental
# in CMake 4.5). PyTorch enables it from its top-level directory, so that
# targets linking torch-xpu-ops libraries see the SYCL toolchain.
get_property(_torch_xpu_ops_languages GLOBAL PROPERTY ENABLED_LANGUAGES)
if(NOT "SYCL" IN_LIST _torch_xpu_ops_languages)
  message(FATAL_ERROR
    "torch-xpu-ops requires the SYCL language to be enabled by the parent "
    "project (PyTorch, with CMake >= 4.5).")
endif()
unset(_torch_xpu_ops_languages)

if(NOT CMAKE_SYCL_COMPILER_ID MATCHES "^(IntelLLVM|DPClang)$")
  message(FATAL_ERROR
    "torch-xpu-ops requires the DPC++ SYCL compiler (icpx/icx or dpclang++), "
    "found ${CMAKE_SYCL_COMPILER_ID} (${CMAKE_SYCL_COMPILER}).")
endif()

# Workaround for a compiler driver bug,
# https://github.com/intel/llvm/issues/23445: with the default (old) offload
# driver, "icpx/dpclang++ -fsycl-link" fails with "cannot specify -o when
# generating multiple output files" if any library is among its inputs. The
# CMake device link rules append <LINK_LIBRARIES>, which always holds at least
# the SYCL runtime library, so every device link fails (CMake hits the same
# bug in https://gitlab.kitware.com/cmake/cmake/-/issues/28156). Device code of
# torch-xpu-ops comes only from the target's own objects, so drop the libraries
# from the rules CMake defined. Remove this once the minimum supported
# compilers include the fix, https://github.com/intel/llvm/pull/23421 (not in
# icpx 2026.2.1 or dpclang++ 7.2.1; expected in Intel DPC++ 2026.3).
foreach(_sycl_device_link_rule
    CMAKE_SYCL_DEVICE_LINK_LIBRARY CMAKE_SYCL_DEVICE_LINK_EXECUTABLE)
  if(NOT ${_sycl_device_link_rule} MATCHES "-fsycl-link")
    message(FATAL_ERROR "Unexpected ${_sycl_device_link_rule}: "
      "'${${_sycl_device_link_rule}}'. Expected a \"-fsycl-link\" rule.")
  endif()
  string(REPLACE "<LINK_LIBRARIES>" "" ${_sycl_device_link_rule}
    "${${_sycl_device_link_rule}}")
endforeach()
unset(_sycl_device_link_rule)

# ccache versions before 4.11 do not support DPC++ (icx) compiler. Additionally,
# versions before 4.12.1 do not correctly pass -Xarch_host flags (used for
# per-config host flags, see BuildFlags.cmake) to LLVM compilers family in
# general: they can strip "-Xarch_host <flag>". ccache 4.12.1 includes the fix
# for that, see:
#
# * https://github.com/ccache/ccache/issues/1632
#
# The launcher applies to both SYCL object compilation and SYCL device link,
# so disable it for SYCL entirely if ccache is too old.
if(CMAKE_SYCL_COMPILER_LAUNCHER)
  list(GET CMAKE_SYCL_COMPILER_LAUNCHER 0 _sycl_launcher)
  get_filename_component(_sycl_launcher_name "${_sycl_launcher}" NAME)
  if(_sycl_launcher_name MATCHES "^[Cc][Cc]ache")
    execute_process(
      COMMAND ${_sycl_launcher} --version
      OUTPUT_VARIABLE _sycl_launcher_version
      ERROR_QUIET
      OUTPUT_STRIP_TRAILING_WHITESPACE
      TIMEOUT 5
    )
    if(_sycl_launcher_version MATCHES "ccache version ([0-9]+\\.[0-9]+(\\.[0-9]+)?)")
      set(_sycl_ccache_version "${CMAKE_MATCH_1}")
      if(_sycl_ccache_version VERSION_GREATER_EQUAL "4.12.1")
        message(STATUS "Found compatible ccache ${_sycl_ccache_version} for SYCL compilation")
      else()
        message(WARNING
          "ccache launcher '${CMAKE_SYCL_COMPILER_LAUNCHER}' has version "
          "'${_sycl_ccache_version}' which is older than 4.12.1; "
          "disabling it for SYCL compilation. Upgrade to ccache >= 4.12.1.")
        # Shadows the cache entry for torch-xpu-ops targets only.
        set(CMAKE_SYCL_COMPILER_LAUNCHER "")
      endif()
    else()
      message(WARNING "Found ccache but could not parse its version string.")
    endif()
  endif()
  unset(_sycl_launcher)
  unset(_sycl_launcher_name)
  unset(_sycl_launcher_version)
  unset(_sycl_ccache_version)
endif()
