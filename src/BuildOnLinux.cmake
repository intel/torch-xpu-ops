# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Build on Linux

set(TORCH_XPU_OPS_LIBRARIES)
set(SYCL_LINK_LIBRARIES_KEYWORD PRIVATE)

macro(setup_common_libraries)
  add_library(
    torch_xpu_ops
    STATIC
    ${ATen_XPU_MKL_SRCS}
    ${ATen_XPU_NATIVE_CPP_SRCS}
    ${ATen_XPU_XCCL_SRCS})

  if(USE_C10D_XCCL)
    target_compile_definitions(torch_xpu_ops PRIVATE USE_C10D_XCCL)
    target_link_libraries(torch_xpu_ops PUBLIC torch::xccl)
    target_link_libraries(torch_xpu_ops PUBLIC fmt::fmt-header-only)
  endif()

  if(USE_SYCLTLA)
    target_compile_definitions(torch_xpu_ops PRIVATE USE_SYCLTLA)
  endif()
  list(APPEND TORCH_XPU_OPS_LIBRARIES torch_xpu_ops)
endmacro()

if(BUILD_SEPARATE_OPS)
  setup_common_libraries()
  # torch-xpu-ops-sycl-Comm-kernels includes SYCL kernels shared in different other SYCL kernels.
  # SYCL free func: These SYCL kernels are moved from headers into torch-xpu-ops-sycl-Comm-kernels to resolve 'redefinition issue'.
  sycl_add_library(
      torch-xpu-ops-sycl-Comm-kernels
      SHARED
      SYCL_SOURCES ${ATen_XPU_SYCL_COMM_SRCS})
  list(APPEND TORCH_XPU_OPS_LIBRARIES torch-xpu-ops-sycl-Comm-kernels)
  # Decouple with PyTorch cmake definition.
  install(TARGETS torch-xpu-ops-sycl-Comm-kernels DESTINATION "${TORCH_INSTALL_LIB_DIR}")

  foreach(sycl_src ${ATen_XPU_SYCL_SRCS})
    cmake_path(GET sycl_src STEM LAST_ONLY name)
    set(sycl_lib torch-xpu-ops-sycl-${name})
    sycl_add_library(
      ${sycl_lib}
      SHARED
      SYCL_SOURCES ${sycl_src})
    target_link_libraries(torch_xpu_ops PUBLIC ${sycl_lib})
    target_link_libraries(${sycl_lib} PUBLIC torch-xpu-ops-sycl-Comm-kernels)
    list(APPEND TORCH_XPU_OPS_LIBRARIES ${sycl_lib})

    # Decouple with PyTorch cmake definition.
    install(TARGETS ${sycl_lib} DESTINATION "${TORCH_INSTALL_LIB_DIR}")
  endforeach()
else()
  sycl_add_library(
    torch_xpu_ops
    STATIC
    CXX_SOURCES  ${ATen_XPU_MKL_SRCS} ${ATen_XPU_NATIVE_CPP_SRCS} ${ATen_XPU_XCCL_SRCS}
    SYCL_SOURCES ${ATen_XPU_SYCL_SRCS} ${ATen_XPU_SYCL_COMM_SRCS})
  if(USE_C10D_XCCL)
    target_compile_definitions(torch_xpu_ops PRIVATE USE_C10D_XCCL)
    target_link_libraries(torch_xpu_ops  PUBLIC torch::xccl)
    target_link_libraries(torch_xpu_ops PUBLIC fmt::fmt-header-only)
  endif()

  if(USE_SYCLTLA)
    target_compile_definitions(torch_xpu_ops PRIVATE USE_SYCLTLA)
  endif()

  install(TARGETS torch_xpu_ops DESTINATION "${TORCH_INSTALL_LIB_DIR}")
  list(APPEND TORCH_XPU_OPS_LIBRARIES torch_xpu_ops)
endif()

if(USE_SYCLTLA)
  set(REPLACE_FLAGS_FOR_SYCLTLA TRUE)
  set_build_flags()

  set(sycl_lib torch-xpu-ops-sycltla)
  sycl_add_library(
    ${sycl_lib}
    SHARED
    SYCL_SOURCES ${ATen_XPU_SYCLTLA_SRCS})
  target_link_libraries(torch_xpu_ops PUBLIC ${sycl_lib})
  list(APPEND TORCH_XPU_OPS_LIBRARIES ${sycl_lib})

  install(TARGETS ${sycl_lib} DESTINATION "${TORCH_INSTALL_LIB_DIR}")

  # Set Compile options for sycltla kernels
  target_compile_definitions(${sycl_lib} PRIVATE ${SYCLTLA_COMPILE_DEFINITIONS})
  target_include_directories(${sycl_lib} PRIVATE ${SYCLTLA_INCLUDE_DIRS})
  target_include_directories(${sycl_lib} PRIVATE ${ATen_XPU_FLASH_ATTN_DIRS})

  set(pool_block_lib torch-xpu-ops-sycltla-MaxPool2d)
  sycl_add_library(${pool_block_lib} SHARED SYCL_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/ATen/native/xpu/sycltla/MaxPool2dBlockKernels.cpp)
  target_compile_definitions(${pool_block_lib} PRIVATE ${SYCLTLA_COMPILE_DEFINITIONS})
  target_include_directories(${pool_block_lib} PRIVATE ${SYCLTLA_INCLUDE_DIRS})
  if(BUILD_SEPARATE_OPS)
    set(pool_caller torch-xpu-ops-sycl-DilatedMaxPool2d)
  else()
    set(pool_caller torch_xpu_ops)
  endif()
  target_link_libraries(${pool_caller} PRIVATE ${pool_block_lib})
  target_compile_definitions(${pool_caller} PRIVATE XPU_MAX_POOL2D_HAS_BLOCK_KERNELS)
  list(APPEND TORCH_XPU_OPS_LIBRARIES ${pool_block_lib})
  install(TARGETS ${pool_block_lib} DESTINATION "${TORCH_INSTALL_LIB_DIR}")

  set(REPLACE_FLAGS_FOR_SYCLTLA FALSE)
  set_build_flags()
endif()

set(REPLACE_FLAGS_FOR_SLEEP TRUE)
set_build_flags()
set(sycl_lib torch-xpu-ops-sycl-Sleep)
sycl_add_library(
  ${sycl_lib}
  STATIC
  SYCL_SOURCES ${ATen_XPU_SLEEP_SRCS})
target_link_libraries(torch_xpu_ops PUBLIC "$<LINK_LIBRARY:WHOLE_ARCHIVE,${sycl_lib}>")
list(APPEND TORCH_XPU_OPS_LIBRARIES ${sycl_lib})
set(REPLACE_FLAGS_FOR_SLEEP FALSE)
set_build_flags()

set(SYCL_LINK_LIBRARIES_KEYWORD)

torch_xpu_ops_finalize_targets()
