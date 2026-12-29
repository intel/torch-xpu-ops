/*
 * Copyright 2020-2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 */

// Splitting the different head dimensions to different files to speed up
// compilation. This file is auto-generated. See "generate_kernels.py"

#define TORCH_ASSERT_ONLY_METHOD_OPERATORS

#include <sycltla/mha_fwd_launch.h>

namespace sycltla::detail {

template <>
void run_mha_fwd_<cute::half_t, 128, false, false>(
    sycl::queue& queue,
    FLASH_FWD_params& params) {
  run_mha_fwd_hdim128<cute::half_t, false, false>(queue, params);
}

template <>
void run_mha_fwd_<cute::half_t, 128, true, false>(
    sycl::queue& queue,
    FLASH_FWD_params& params) {
  run_mha_fwd_hdim128<cute::half_t, true, false>(queue, params);
}

template <>
void run_mha_fwd_<cute::bfloat16_t, 128, false, false>(
    sycl::queue& queue,
    FLASH_FWD_params& params) {
  run_mha_fwd_hdim128<cute::bfloat16_t, false, false>(queue, params);
}

template <>
void run_mha_fwd_<cute::bfloat16_t, 128, true, false>(
    sycl::queue& queue,
    FLASH_FWD_params& params) {
  run_mha_fwd_hdim128<cute::bfloat16_t, true, false>(queue, params);
}

} // namespace sycltla::detail
