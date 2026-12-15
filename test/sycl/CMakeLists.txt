# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

set(TEST_SYCL_ROOT ${TORCH_XPU_OPS_ROOT}/test/sycl)
set(TEST_SYCL_SYCL_SRCS ${TEST_SYCL_ROOT}/simple_kernel.cpp)
set(TEST_SYCL_CXX_SRCS ${TEST_SYCL_ROOT}/main.cpp)

# test building executable
add_executable(
  test_sycl_build_standalone
  ${TEST_SYCL_CXX_SRCS})
torch_xpu_ops_add_sycl_sources(test_sycl_build_standalone ${TEST_SYCL_SYCL_SRCS})

if(INSTALL_TEST)
  install(TARGETS test_sycl_build_standalone DESTINATION bin)
endif()

# test building archive static library
add_library(sycl_simple_kernel_test STATIC)
torch_xpu_ops_add_sycl_sources(sycl_simple_kernel_test ${TEST_SYCL_SYCL_SRCS})

# CMake workaround: the archive carries its linked device code
# (SYCL_RESOLVE_DEVICE_SYMBOLS), so the executable must be linked by the host
# C++ linker. CMake still selects the SYCL driver, because the SYCL linker
# preference propagates from static libraries, and the driver would link the
# device code again. Reported in
# https://gitlab.kitware.com/cmake/cmake/-/work_items/28156#note_1889919.
# Remove once CMake links C++ consumers of such archives with the host linker.
add_executable(
  test_sycl_build_archive
  ${TEST_SYCL_CXX_SRCS})
# DPC++ workaround: the linked device code is in an archive member that no host
# object references, so the linker would drop it without whole-archive linking,
# https://github.com/intel/llvm/issues/23194. CMake 4.5 links SYCL archives with
# whole-archive on its own; this keeps it explicit. Fixed for the new offload
# model; the fix for the old model, which CMake uses, is pending in
# https://github.com/intel/llvm/pull/24051.
target_link_libraries(test_sycl_build_archive
  $<LINK_LIBRARY:WHOLE_ARCHIVE,sycl_simple_kernel_test>
  ${SYCL_LIBRARY})
set_target_properties(test_sycl_build_archive PROPERTIES LINKER_LANGUAGE CXX)

if(INSTALL_TEST)
  install(TARGETS test_sycl_build_archive DESTINATION bin)
endif()
