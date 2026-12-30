/*
 * Copyright 2020-2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 */

#pragma once

#include <ATen/ceil_div.h>
#include <ATen/xpu/XPUContext.h>
#include <algorithm>
#include <cstdint>
#include <limits>

#define XPU_KERNEL_LOOP_TYPE(item, i, n, index_type)                      \
  int64_t _i_n_d_e_x =                                                    \
      item.get_group(0) * item.get_local_range(0) + item.get_local_id(0); \
  for (index_type i = _i_n_d_e_x; _i_n_d_e_x < (n);                       \
       _i_n_d_e_x += item.get_local_range(0) * item.get_group_range(0),   \
                  i = _i_n_d_e_x)

#define XPU_KERNEL_LOOP(item, i, n) XPU_KERNEL_LOOP_TYPE(item, i, n, int)

// Returns the number of work groups needed to cover `nelem` elements with the
// given work-group size, capped so grid-strided loop kernels (XPU_KERNEL_LOOP)
// do not launch more work items than the device can keep resident. The default
// cap is at::xpu::getDeviceMaxWorkItems(); pass a custom `candidate` to
// override.
inline int64_t xpuKernelLoopGroupRange(
    int64_t nelem,
    int64_t group_size = at::xpu::getDeviceMaxWorkGroupSize(),
    int64_t candidate = at::xpu::getDeviceMaxWorkItems()) {
  int64_t work_items = std::min(nelem, candidate);
  return at::ceil_div(work_items, group_size);
}

// Checks whether a grid-stride loop can safely use int32 indices:
//
//   for (index_t i = item.get_global_linear_id(); i < n;
//        i += global_range * unroll)
//
// The final increment is bounded by (n - 1) + global_range * unroll,
// which also bounds i + lane * global_range for 0 <= lane < unroll.
// Use the actual launch range, including padding.
// Tensor offsets must be checked separately.
constexpr int64_t kInt32Max = std::numeric_limits<int32_t>::max();

constexpr bool canUseInt32ForGridStrideLoop(
    int64_t n,
    int64_t global_range,
    int64_t unroll = 1) {
  // Divide the remaining headroom so the check itself cannot overflow.
  return n > 0 && n <= kInt32Max && global_range > 0 && unroll > 0 &&
      global_range <= (kInt32Max - (n - 1)) / unroll;
}

static_assert(canUseInt32ForGridStrideLoop(kInt32Max, 1));
static_assert(canUseInt32ForGridStrideLoop(kInt32Max - 1023, 256, 4));
static_assert(!canUseInt32ForGridStrideLoop(kInt32Max - 1022, 256, 4));
