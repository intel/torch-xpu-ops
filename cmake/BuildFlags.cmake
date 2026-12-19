# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Setup building flags for SYCL device and host codes.

function(CHECK_SYCL_FLAG FLAG VARIABLE_NAME)
  set(TEMP_DIR "${CMAKE_BINARY_DIR}/temp")
  file(MAKE_DIRECTORY ${TEMP_DIR})
  set(TEST_SRC_FILE "${TEMP_DIR}/check_options.cpp")
  set(TEST_EXE_FILE "${TEMP_DIR}/check_options.out")
  file(WRITE ${TEST_SRC_FILE} "#include <iostream>\nint main() { std::cout << \"Checking compiler options ...\" << std::endl; return 0; }\n")
  execute_process(
      COMMAND ${SYCL_COMPILER} -fsycl ${TEST_SRC_FILE} -o ${TEST_EXE_FILE} ${FLAG}
      WORKING_DIRECTORY ${TEMP_DIR}
      OUTPUT_VARIABLE output
      ERROR_VARIABLE output
      RESULT_VARIABLE result
      TIMEOUT 60
  )
  if(result EQUAL 0)
      set(${VARIABLE_NAME} TRUE PARENT_SCOPE)
  else()
      set(${VARIABLE_NAME} FALSE PARENT_SCOPE)
  endif()
  file(REMOVE_RECURSE ${TEMP_DIR})
endfunction()

macro(set_build_flags)
 set(_TORCH_XPU_OPS_SUPPORTED_COMPILERS "GNU" "Clang" "MSVC")
  if(NOT CMAKE_CXX_COMPILER_ID IN_LIST _TORCH_XPU_OPS_SUPPORTED_COMPILERS)
    message(WARNING "Not compiling with XPU. Currently only support GCC/Clang compiler on Linux and MSVC compiler on Windows as CXX compiler.")
    return()
  endif()
  set(SYCL_HOST_FLAGS)
  set(SYCL_HOST_FLAGS_DIRECT_TO_SYCL)
  set(SYCL_HOST_FLAGS_EXCLUDED_FROM_SYCL)
  set(SYCL_HOST_FLAGS_ONLY_FOR_SYCL)
  set(SYCL_DEVICE_COMPILE_DEFINITIONS)
  set(SYCL_HOST_PER_CONFIG_FLAGS)
  set(SYCL_COMPILE_FLAGS ${SYCL_FLAGS})
  set(SYCL_DEVICE_LINK_FLAGS ${SYCL_LINK_FLAGS})
  set(SYCL_OFFLINE_COMPILER_AOT_OPTIONS)
  set(SYCL_OFFLINE_COMPILER_CG_OPTIONS)
  set(SYCL_OFFLINE_COMPILER_FLAGS)

  # Definitions that must reach the SYCL device compiler only, not the
  # host C++ compilation. Consumed by SYCL_WRAP_SRCS in FindSYCL.cmake.
  if(NOT DEFINED SYCL_COMPILER_VERSION OR NOT DEFINED USE_XPU)
    message(FATAL_ERROR "SYCL_COMPILER_VERSION and USE_XPU must be defined. "
      "Ensure SYCLToolkit is found before building torch-xpu-ops.")
  endif()
  list(APPEND SYCL_DEVICE_COMPILE_DEFINITIONS SYCL_COMPILER_VERSION=${SYCL_COMPILER_VERSION})
  # Keep the bare spelling: it must match PyTorch's add_compile_definitions(USE_XPU)
  # so FindSYCL's exact-string dedup drops it instead of redefining the macro.
  list(APPEND SYCL_DEVICE_COMPILE_DEFINITIONS USE_XPU)

  set(CPP_STD c++20)
  # -- Host flags (SYCL_CXX_FLAGS)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    list(APPEND SYCL_HOST_FLAGS /std:${CPP_STD})
    list(APPEND SYCL_HOST_FLAGS /MD)
    list(APPEND SYCL_HOST_FLAGS /EHsc) # exception handling
    # SYCL headers warnings
    list(APPEND SYCL_HOST_FLAGS /wd4996) # allow usage of deprecated functions
    list(APPEND SYCL_HOST_FLAGS /wd4018) # allow signed and unsigned comparison

    # -fsycl-host-compiler-options never sees CMAKE_CXX_FLAGS_<CONFIG>, so spell
    # per-config flags here via $<CONFIG:>. /Z7 (not /Zi) avoids PDB contention.
    set(SYCL_HOST_PER_CONFIG_FLAGS
      $<$<CONFIG:Debug>:/Od;/Z7>
      $<$<CONFIG:RelWithDebInfo>:/O2;/Z7>)
  elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    list(APPEND SYCL_HOST_FLAGS -fPIC)
    list(APPEND SYCL_HOST_FLAGS -std=${CPP_STD})
    if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
      # This is a driver option and cannot be forwarded with -Xarch_host.
      list(APPEND SYCL_HOST_FLAGS_DIRECT_TO_SYCL -Qunused-arguments)
    endif()
    # These GCC warning options remain available to regular host compilation,
    # but are not supported by the Intel SYCL/Clang host frontend.
    list(APPEND SYCL_HOST_FLAGS_EXCLUDED_FROM_SYCL
      -Wno-stringop-overflow
      -Wno-dangling-reference
      -Wno-error=dangling-reference
      -Wno-interference-size)
    CHECK_SYCL_FLAG("-Wno-maybe-uninitialized;-Werror=unknown-warning-option" SUPPORTS_NO_MAYBE_UNINITIALIZED)
    if(NOT SUPPORTS_NO_MAYBE_UNINITIALIZED)
      list(APPEND SYCL_HOST_FLAGS_EXCLUDED_FROM_SYCL -Wno-maybe-uninitialized)
    endif()
    # Excluding warnings which flood the compilation output
    # TODO: fix warnings in the source code and then reenable them in compilation
    list(APPEND SYCL_HOST_FLAGS -Wno-sign-compare)

    # PyTorch forces -O2 into the base CMAKE_CXX_FLAGS this path inherits, so
    # Debug must override it back to -O0; RelWithDebInfo only adds debug info.
    set(SYCL_HOST_PER_CONFIG_FLAGS
      $<$<CONFIG:Debug>:-g;-fno-omit-frame-pointer;-O0>
      $<$<CONFIG:RelWithDebInfo>:-g>)
  endif()

  if(USE_PER_OPERATOR_HEADERS)
    list(APPEND SYCL_HOST_FLAGS -DAT_PER_OPERATOR_HEADERS)
  endif()
  # -- Common SYCL compile flags (SYCL_COMPILE_FLAGS)
  # The fast-math will be enabled by default in SYCL compiler.
  # Refer to [https://clang.llvm.org/docs/UsersManual.html#cmdoption-fno-fast-math]
  # 1. We enable below flags here to be warn about NaN and Infinity,
  # which will be hidden by fast-math by default.
  # 2. The associative-math in fast-math allows floating point
  # operations to be reassociated, which will lead to non-deterministic
  # results compared with CUDA backend.
  # 3. The approx-func allows certain math function calls (such as log, sqrt, pow, etc)
  # to be replaced with an approximately equivalent set of instructions or
  # alternative math function calls, which have great errors.
  #
  # PSEUDO of the default Linux pure icpx build (BUILD_SEPARATE_OPS disabled).
  # 1. Kernel source compilation (icpx handles both host and device code):
  # icpx ${SYCL_COMPILE_FLAGS} -Xarch_host '${CMAKE_HOST_FLAGS}' kernel.cpp -o kernel.o
  # 2. Device code linkage:
  # icpx -fsycl -fsycl-target=${SYCL_TARGETS_OPTION} -fsycl-link ${SYCL_DEVICE_LINK_FLAGS} -Xs '${SYCL_OFFLINE_COMPILER_FLAGS}' kernel.o -o device-code.o
  # 3. Host only source compilation:
  # gcc ${CMAKE_HOST_FLAGS} host.cpp -o host.o
  # 4. Archive torch-xpu-ops objects:
  # ar rcs libtorch_xpu_ops.a host.o kernel.o device-code.o
  # 5. Link the final PyTorch XPU shared library:
  # gcc -shared -Wl,--whole-archive libtorch_xpu_ops.a -Wl,--no-whole-archive -o libtorch_xpu.so
  list(APPEND SYCL_COMPILE_FLAGS -fno-sycl-unnamed-lambda)
  list(APPEND SYCL_COMPILE_FLAGS -fno-sycl-id-queries-fit-in-int)
  list(APPEND SYCL_COMPILE_FLAGS -sycl-std=2020)
  list(APPEND SYCL_COMPILE_FLAGS -foffload-fp32-prec-div)
  list(APPEND SYCL_COMPILE_FLAGS -foffload-fp32-prec-sqrt)

  # SYCL defaults fast-math ON, which strips the inf/NaN our kernels check.
  # Probe the compiler for the strict-FP flag and fail if it is rejected. Keep
  # it before /Qfma and -ffp-contract=fast, which re-add the FMA we do want.
  if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    set(_sycl_strict_fp_flag /fp:strict)
  else()
    set(_sycl_strict_fp_flag -fno-fast-math)
  endif()
  CHECK_SYCL_FLAG("${_sycl_strict_fp_flag}" _supports_strict_fp)
  if(NOT _supports_strict_fp)
    message(FATAL_ERROR
      "SYCL compiler ${SYCL_COMPILER} rejects ${_sycl_strict_fp_flag}; its "
      "default fast-math would silently break kernel inf/NaN semantics.")
  endif()
  list(APPEND SYCL_COMPILE_FLAGS ${_sycl_strict_fp_flag})

  if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    # On Windows icx uses the clang-cl driver, which ignores -std= with
    # only a warning; spell it as -Qstd= so device code is really C++20.
    list(APPEND SYCL_COMPILE_FLAGS -Qstd=${CPP_STD})
    list(APPEND SYCL_COMPILE_FLAGS /Qfma)
    list(APPEND SYCL_COMPILE_FLAGS /Qftz-)
    # Suppress warnings about dllexport.
    list(APPEND SYCL_COMPILE_FLAGS -Wno-ignored-attributes)
  elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    list(APPEND SYCL_COMPILE_FLAGS -std=${CPP_STD})
    list(APPEND SYCL_COMPILE_FLAGS -Wno-absolute-value)
    # -fma which we used before is an alias used for -ffp-contract=fast for compatibility reasons
    # with very old version of the ICX compiler. The -ffp-contract=fast is supported by both closed
    # source and open source DPC++ compiler versions.
    list(APPEND SYCL_COMPILE_FLAGS -ffp-contract=fast)
    # -no-ftz is supported only by ICX compiler shipped with oneAPI Toolkits. For the
    # DPCLANG open source compiler that's the default mode and no option is needed.
    CHECK_SYCL_FLAG("-no-ftz" SUPPORTS_NO_FTZ)
    if(SUPPORTS_NO_FTZ)
      list(APPEND SYCL_COMPILE_FLAGS -no-ftz)
    endif()
  endif()

  if(WIN32)
    list(APPEND _sycl_intel_lib_libirc_flag "/Qno-intel-lib:libirc")
  else()
    list(APPEND _sycl_intel_lib_libirc_flag "-no-intel-lib=libirc")
  endif()

  CHECK_SYCL_FLAG("${_sycl_intel_lib_libirc_flag}" SUPPORTS_INTEL_LIB_LIBIRC_FLAG)
  if(SUPPORTS_INTEL_LIB_LIBIRC_FLAG)
    list(APPEND SYCL_COMPILE_FLAGS ${_sycl_intel_lib_libirc_flag})
  endif()

  # -- Device debug flags (aligned with CUDA behavior)
  # XPU_DEVICE_DEBUG=1: full device debug, disables optimization (like CUDA's -g -G)
  #   Orthogonal to build type, always forces device debug.
  # DEBUG_XPU=1: line-table-only debug info (like CUDA's -lineinfo)
  #   Only effective in Debug/RelWithDebInfo builds.
  # DEBUG=1 alone: does NOT affect device code (same as CUDA).
  if(DEFINED ENV{XPU_DEVICE_DEBUG} AND "$ENV{XPU_DEVICE_DEBUG}" STREQUAL "1")
    list(APPEND SYCL_COMPILE_FLAGS -g -O0 -Rno-debug-disables-optimization)
  elseif(DEFINED ENV{DEBUG_XPU} AND "$ENV{DEBUG_XPU}" STREQUAL "1")
    list(APPEND SYCL_COMPILE_FLAGS
      $<$<CONFIG:Debug,RelWithDebInfo>:-gline-tables-only;-O2>)
  endif()

  CHECK_SYCL_FLAG("-fsycl-fp64-conv-emu" SUPPORTS_FP64_CONV_EMU)
  if(NOT SUPPORTS_FP64_CONV_EMU)
    message(WARNING "The compiler does not support the '-fsycl-fp64-conv-emu' flag, \
    will disable it. On some platforms that don't support FP64, \
    running operations with the FP64 datatype will raise a Runtime error: Required aspect fp64 is not supported on the device \
    or a Native API failed error.")
  endif()

  # TORCH_XPU_OPS_FLAGS stays config-agnostic: its target_compile_options
  # consumers already get PyTorch's per-config host flags via
  # CMAKE_CXX_FLAGS_<CONFIG> (which carries -fno-omit-frame-pointer/-O0 in
  # Debug, and /Z7 in place of /Zi through MSVC_Z7_OVERRIDE). The genexes below
  # feed only SYCL_host_arch_flags.
  set(TORCH_XPU_OPS_FLAGS ${SYCL_HOST_FLAGS})
  list(APPEND SYCL_HOST_FLAGS ${SYCL_HOST_PER_CONFIG_FLAGS})

  # -- SYCL device object linkage flags
  include(ProcessorCount)
  ProcessorCount(proc_cnt)
  if((DEFINED ENV{MAX_JOBS}) AND ("$ENV{MAX_JOBS}" LESS_EQUAL ${proc_cnt}))
    set(SYCL_MAX_PARALLEL_LINK_JOBS $ENV{MAX_JOBS})
  else()
    set(SYCL_MAX_PARALLEL_LINK_JOBS ${proc_cnt})
  endif()
  list(APPEND SYCL_DEVICE_LINK_FLAGS -fsycl-max-parallel-link-jobs=${SYCL_MAX_PARALLEL_LINK_JOBS})
  list(APPEND SYCL_DEVICE_LINK_FLAGS --offload-compress)
  list(APPEND SYCL_DEVICE_LINK_FLAGS -foffload-fp32-prec-sqrt)
  list(APPEND SYCL_DEVICE_LINK_FLAGS -foffload-fp32-prec-div)
  list(APPEND SYCL_DEVICE_LINK_FLAGS -fno-sycl-id-queries-fit-in-int)

  string(APPEND SYCL_OFFLINE_COMPILER_CG_OPTIONS " -options -cl-poison-unsupported-fp64-kernels")
  string(APPEND SYCL_OFFLINE_COMPILER_CG_OPTIONS " -options -cl-intel-enable-auto-large-GRF-mode")
  string(APPEND SYCL_OFFLINE_COMPILER_CG_OPTIONS " -options -cl-intel-greater-than-4GB-buffer-required")

  if(REPLACE_FLAGS_FOR_SYCLTLA)
    set(SYCL_TARGETS_OPTION -fsycl-targets=spir64_gen)
    # FlashAttention's softmax subtracts a rounded row maximum from s * scale.
    # Contracting those into an FMA leaves the product unrounded, so the
    # largest element no longer cancels to zero; the residual is ~ulp(s*scale)
    # and exp2 turns it into inf for large inputs, which poisons the output
    # with NaN. See pytorch/pytorch#121558, which CUDA addresses via its
    # UNFUSE_FMA macro. This must stay after the -ffp-contract=fast set above;
    # the last setting wins.
    if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
      set(_sycltla_no_fma_flag /Qfma-)
    else()
      set(_sycltla_no_fma_flag -ffp-contract=off)
    endif()
    CHECK_SYCL_FLAG("${_sycltla_no_fma_flag}" _supports_no_fma)
    if(NOT _supports_no_fma)
      message(FATAL_ERROR
        "SYCL compiler ${SYCL_COMPILER} rejects ${_sycltla_no_fma_flag}; FMA "
        "contraction would make FlashAttention return NaN for large inputs.")
    endif()
    list(APPEND SYCL_COMPILE_FLAGS ${_sycltla_no_fma_flag})
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
      # Keep third-party SYCL-TLA diagnostics visible without making them
      # errors in WERROR builds. This flag set is captured only by the
      # torch-xpu-ops-sycltla target.
      list(APPEND SYCL_HOST_FLAGS_ONLY_FOR_SYCL
        -Wno-error=logical-op-parentheses
        -Wno-error=deprecated-copy-with-user-provided-copy
        -Wno-error=unused-but-set-variable
        -Wno-error=uninitialized)
    endif()
    list(APPEND SYCL_COMPILE_FLAGS ${SYCL_TARGETS_OPTION})
    list(APPEND SYCL_DEVICE_LINK_FLAGS ${SYCL_TARGETS_OPTION})
    list(APPEND SYCL_DEVICE_LINK_FLAGS "-Xspirv-translator;-spirv-ext=+SPV_INTEL_split_barrier,+SPV_INTEL_2d_block_io,+SPV_INTEL_subgroup_matrix_multiply_accumulate")
    if(TORCH_XPU_ARCH_LIST STREQUAL "cri")
      set(SYCL_OFFLINE_COMPILER_AOT_OPTIONS "-device cri")
    else()
      # SYCL-TLA requires IGC >= 2.27.10 on PVC; older versions produce
      # inaccurate flash attention results. The IGC version is taken from the
      # libigc file name.
      set(SYCLTLA_PVC_MIN_IGC_VERSION 2.27.10)
      find_library(IGC_LIBRARY NAMES libigc.so.2 igc HINTS ENV LD_LIBRARY_PATH)
      set(IGC_VERSION "")
      if(IGC_LIBRARY)
        file(REAL_PATH ${IGC_LIBRARY} _igc_real_path)
        get_filename_component(_igc_name ${_igc_real_path} NAME)
        string(REGEX MATCH "[0-9]+\\.[0-9]+\\.[0-9]+" IGC_VERSION "${_igc_name}")
      endif()
      if(NOT IGC_VERSION)
        message(STATUS "Could not determine the IGC version (libigc: ${IGC_LIBRARY}); "
          "skipping the IGC >= ${SYCLTLA_PVC_MIN_IGC_VERSION} check for PVC flash attention.")
      endif()
      if(IGC_VERSION AND IGC_VERSION VERSION_LESS SYCLTLA_PVC_MIN_IGC_VERSION
         AND NOT USE_SYCLTLA_PVC_WITH_OLD_IGC)
        message(WARNING "IGC ${IGC_VERSION} (${IGC_LIBRARY}) is older than "
          "${SYCLTLA_PVC_MIN_IGC_VERSION}, which SYCL-TLA requires on PVC, and "
          "has known accuracy issues with flash attention, so SYCL-TLA kernels "
          "are not built for PVC and SDPA on PVC falls back to other backends. "
          "Upgrade IGC, or set USE_SYCLTLA_PVC_WITH_OLD_IGC=1 to build them anyway.")
        add_compile_definitions(SYCLTLA_NO_PVC)
        set(SYCL_OFFLINE_COMPILER_AOT_OPTIONS "-device bmg")
      else()
        set(SYCL_OFFLINE_COMPILER_AOT_OPTIONS "-device pvc,bmg")
      endif()
    endif()
  else()
    if(WIN32)
      set(AOT_TARGETS "mtl,mtl-h,bmg,dg2,arl-h,lnl-m,ptl")
    else()
      set(AOT_TARGETS "pvc,bmg,dg2,arl-h,mtl-h,lnl-m,ptl-h,ptl-u,nvl-s,cri")
    endif()
    if(TORCH_XPU_ARCH_LIST)
      set(AOT_TARGETS "${TORCH_XPU_ARCH_LIST}")
    endif()
    if(REPLACE_FLAGS_FOR_SLEEP)
      # The sleep kernel fails to AOT-compile on PVC for any AOT target due to old driver.
      set(AOT_TARGETS "none")
    endif()
    if(AOT_TARGETS STREQUAL "none")
      set(TORCH_XPU_ARCH_LIST "" PARENT_SCOPE)
    else()
      if(SUPPORTS_FP64_CONV_EMU)
        string(FIND "${AOT_TARGETS}" "dg2" _dg2_index)
        string(FIND "${AOT_TARGETS}" "ats-m" _atsm_index)
        if(_dg2_index GREATER_EQUAL 0 OR _atsm_index GREATER_EQUAL 0)
          list(APPEND SYCL_COMPILE_FLAGS -fsycl-fp64-conv-emu)
          list(APPEND SYCL_DEVICE_LINK_FLAGS -fsycl-fp64-conv-emu)
        endif()
      endif()
      set(SYCL_TARGETS_OPTION -fsycl-targets=spir64_gen,spir64)
      list(APPEND SYCL_COMPILE_FLAGS ${SYCL_TARGETS_OPTION})
      list(APPEND SYCL_DEVICE_LINK_FLAGS ${SYCL_TARGETS_OPTION})
      set(SYCL_OFFLINE_COMPILER_AOT_OPTIONS "-device ${AOT_TARGETS}")
      set(TORCH_XPU_ARCH_LIST ${AOT_TARGETS} PARENT_SCOPE)
    endif()
    message(STATUS "Compile Intel GPU AOT Targets for ${AOT_TARGETS}")
  endif()

  set(SYCL_OFFLINE_COMPILER_FLAGS "${SYCL_OFFLINE_COMPILER_AOT_OPTIONS}${SYCL_OFFLINE_COMPILER_CG_OPTIONS}")
endmacro()

# Shared options/includes/links for every torch_xpu_ops target.
# ARGN = extra PUBLIC libs (Windows: c10_xpu torch_cpu).
function(torch_xpu_ops_finalize_targets)
  foreach(lib ${TORCH_XPU_OPS_LIBRARIES})
    # Align with PyTorch compile options PYTORCH_SRC_DIR/cmake/public/utils.cmake
    torch_compile_options(${lib})
    target_compile_options_if_supported(${lib} "-Wno-deprecated-copy")
    target_compile_options(${lib} PRIVATE ${TORCH_XPU_OPS_FLAGS})

    target_include_directories(${lib} PUBLIC
        ${TORCH_XPU_OPS_INCLUDE_DIRS} ${ATen_XPU_INCLUDE_DIRS} ${SYCL_INCLUDE_DIR})

    target_link_libraries(${lib}
        PUBLIC  ${SYCL_LIBRARY} ${ARGN}
        PRIVATE ATEN_XPU_FILES_GEN_LIB)
  endforeach()
endfunction()
