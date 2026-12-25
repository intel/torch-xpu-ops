/*
 * Copyright 2020-2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * http://www.apache.org/licenses/LICENSE-2.0
 */

#pragma once

#include <ATen/native/TensorIterator.h>
#include <ATen/native/xpu/sycl/MemoryAccessUtils.h>
#include <ATen/ops/empty.h>
#include <ATen/xpu/XPUContext.h>
#include <comm/SYCLContext.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace at::native::xpu::detail {

// 2-pass Split-K outer reduction for contiguous [K, C] -> [C] reductions
// when the output columns alone do not saturate the device's XVEs.
// Stage 1: each subgroup owns one (split, 128-col tile) with unit-stride
//          coalesced loads (no SLM barrier, no device-scope atomics/semaphore).
// Stage 2: each work-group (8 subgroups) reduces the split partials for 32
//          output columns in SLM and writes the projected output.
inline constexpr uint32_t kOuterSplitKSubGroupSize = 32;
inline constexpr uint32_t kOuterSplitKColsPerLane = 4;
inline constexpr uint32_t kOuterSplitKTileCols =
    kOuterSplitKSubGroupSize * kOuterSplitKColsPerLane;
inline constexpr uint32_t kOuterSplitKStage1SubGroupsPerWG = 4;
inline constexpr uint32_t kOuterSplitKStage1WorkItems =
    kOuterSplitKStage1SubGroupsPerWG * kOuterSplitKSubGroupSize;
inline constexpr uint32_t kOuterSplitKStage2SubGroupsPerWG = 8;
inline constexpr uint32_t kOuterSplitKStage2WorkItems =
    kOuterSplitKStage2SubGroupsPerWG * kOuterSplitKSubGroupSize;

template <typename index_t>
struct OuterSplitKLayout {
  index_t rows;
  index_t cols;
  index_t out_stride;
  uint32_t splits;
  index_t rows_per_split;
  uint32_t col_tiles;
};

template <typename scalar_t, typename acc_t, typename index_t, typename ops_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY(
    (syclexp::sub_group_size<kOuterSplitKSubGroupSize>))
void outer_splitk_partials_kernel(
    OuterSplitKLayout<index_t> layout,
    const scalar_t* input,
    acc_t* partials,
    const ops_t ops,
    acc_t ident) {
  const auto item = syclext::this_work_item::get_nd_item<1>();
  const auto sg = item.get_sub_group();
  const uint32_t lane = sg.get_local_linear_id();
  const uint32_t global_sg =
      item.get_group(0) * kOuterSplitKStage1SubGroupsPerWG +
      sg.get_group_linear_id();

  const uint32_t split_id = global_sg / layout.col_tiles;
  const uint32_t col_tile = global_sg % layout.col_tiles;
  if (split_id >= layout.splits) {
    return;
  }

  const index_t row_begin =
      static_cast<index_t>(split_id) * layout.rows_per_split;
  if (row_begin >= layout.rows) {
    return;
  }
  const index_t row_end = row_begin + layout.rows_per_split < layout.rows
      ? row_begin + layout.rows_per_split
      : layout.rows;

  const index_t col_base =
      static_cast<index_t>(col_tile) * kOuterSplitKTileCols;
  const bool full_tile = col_base + kOuterSplitKTileCols <= layout.cols;

  acc_t acc[kOuterSplitKColsPerLane];
#pragma unroll
  for (uint32_t i = 0; i < kOuterSplitKColsPerLane; ++i) {
    acc[i] = ident;
  }

  if (full_tile) {
    const scalar_t* row_ptr = input + row_begin * layout.cols + col_base + lane;
    for (index_t r = row_begin; r < row_end; ++r) {
#pragma unroll
      for (uint32_t i = 0; i < kOuterSplitKColsPerLane; ++i) {
        acc[i] = ops.reduce(
            acc[i], c10::load(row_ptr + i * kOuterSplitKSubGroupSize), r);
      }
      row_ptr += layout.cols;
    }
    acc_t* dst = partials + static_cast<index_t>(split_id) * layout.cols +
        col_base + lane;
#pragma unroll
    for (uint32_t i = 0; i < kOuterSplitKColsPerLane; ++i) {
      dst[i * kOuterSplitKSubGroupSize] = acc[i];
    }
  } else {
    const scalar_t* row_ptr = input + row_begin * layout.cols + col_base + lane;
    for (index_t r = row_begin; r < row_end; ++r) {
#pragma unroll
      for (uint32_t i = 0; i < kOuterSplitKColsPerLane; ++i) {
        if (col_base + lane + i * kOuterSplitKSubGroupSize < layout.cols) {
          acc[i] = ops.reduce(
              acc[i], c10::load(row_ptr + i * kOuterSplitKSubGroupSize), r);
        }
      }
      row_ptr += layout.cols;
    }
    acc_t* dst = partials + static_cast<index_t>(split_id) * layout.cols +
        col_base + lane;
#pragma unroll
    for (uint32_t i = 0; i < kOuterSplitKColsPerLane; ++i) {
      if (col_base + lane + i * kOuterSplitKSubGroupSize < layout.cols) {
        dst[i * kOuterSplitKSubGroupSize] = acc[i];
      }
    }
  }
}

template <typename out_t, typename acc_t, typename index_t, typename ops_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY(
    (syclexp::sub_group_size<kOuterSplitKSubGroupSize>))
void outer_splitk_finalize_kernel(
    OuterSplitKLayout<index_t> layout,
    const acc_t* partials,
    out_t* output,
    const ops_t ops,
    acc_t ident) {
  const auto item = syclext::this_work_item::get_nd_item<1>();
  const auto sg = item.get_sub_group();
  const uint32_t lane = sg.get_local_linear_id();
  const uint32_t sg_id = sg.get_group_linear_id();
  const index_t col =
      static_cast<index_t>(item.get_group(0)) * kOuterSplitKSubGroupSize + lane;

  acc_t acc = ident;
  if (col < layout.cols) {
    for (uint32_t s = sg_id; s < layout.splits;
         s += kOuterSplitKStage2SubGroupsPerWG) {
      acc = ops.combine(
          acc, partials[static_cast<index_t>(s) * layout.cols + col]);
    }
  }

  auto* slm = static_cast<acc_t*>(syclexp::get_work_group_scratch_memory());
  slm[sg_id * kOuterSplitKSubGroupSize + lane] = acc;
  sycl::group_barrier(item.get_group());

  if (sg_id == 0 && col < layout.cols) {
    const uint32_t active_sgs = layout.splits < kOuterSplitKStage2SubGroupsPerWG
        ? layout.splits
        : kOuterSplitKStage2SubGroupsPerWG;
    for (uint32_t s = 1; s < active_sgs; ++s) {
      acc = ops.combine(acc, slm[s * kOuterSplitKSubGroupSize + lane]);
    }
    output[col * layout.out_stride] = ops.project(acc);
  }
}

template <typename scalar_t, typename out_t, typename acc_t, typename ops_t>
bool try_outer_splitk_reduce(
    const TensorIterator& iter,
    const ops_t& ops,
    acc_t ident,
    bool can_use_32bit_indexing) {
  if constexpr (!std::is_assignable_v<
                    out_t&,
                    decltype(ops.project(std::declval<acc_t>()))>) {
    return false;
  } else {
    if (!can_use_32bit_indexing || iter.should_accumulate() ||
        !iter.is_final_output() || iter.noutputs() != 1 || iter.ndim() < 2 ||
        iter.num_reduce_dims() <= 0 || iter.num_reduce_dims() >= iter.ndim()) {
      return false;
    }

    const int nred = iter.num_reduce_dims();
    const int ndim = iter.ndim();
    const auto shape = iter.shape();
    const auto in_strides = iter.strides(1);
    const auto out_strides = iter.strides(0);

    // Output dims [nred, ndim) must form a single contiguous block of `cols`
    // in input (stride = sizeof(scalar_t)) and a uniform-stride block in
    // output.
    int64_t cols = 1;
    int64_t expected_in_stride = sizeof(scalar_t);
    int64_t out_elem_stride = 0;
    for (int d = nred; d < ndim; ++d) {
      if (shape[d] <= 1) {
        continue;
      }
      if (in_strides[d] != expected_in_stride) {
        return false;
      }
      if (out_elem_stride == 0) {
        if (out_strides[d] <= 0 || out_strides[d] % sizeof(out_t) != 0) {
          return false;
        }
        out_elem_stride = out_strides[d] / sizeof(out_t);
      } else if (out_strides[d] != out_elem_stride * cols * sizeof(out_t)) {
        return false;
      }
      expected_in_stride *= shape[d];
      cols *= shape[d];
    }
    if (cols < kOuterSplitKTileCols) {
      return false;
    }

    // Reduction dims [0, nred) must form a single contiguous block of `rows`
    // directly above `cols` in input.
    int64_t rows = 1;
    for (int d = 0; d < nred; ++d) {
      if (shape[d] <= 1) {
        continue;
      }
      if (in_strides[d] != expected_in_stride) {
        return false;
      }
      expected_in_stride *= shape[d];
      rows *= shape[d];
    }

    // XVE-occupancy guard:
    // The default 1-pass outer kernel launches `col_tiles * 8` subgroups
    // (`group_height = 8`, 128 cols/tile). When `col_tiles * 8 < hw_sgs / 5`
    // (< 20% of max resident subgroups, i.e. < 1.6 subgroups/XVE on Xe2), XVEs
    // are under-occupied and 2-pass Split-K improves DRAM bandwidth
    // utilization.
    // Require at least 4 col_tiles so Stage 1 reaches high occupancy without
    // exceeding kMaxSplits, and cap rows at kMaxRows where the default kernel's
    // 1-pass semaphore Split-K already saturates DRAM bandwidth.
    constexpr int64_t kMinColTiles = 4;
    constexpr int64_t kDefaultOuterSubGroupsPerTile = 8;
    constexpr int64_t kMinRowsPerSplit = 16;
    constexpr int64_t kMaxSplits = 128;
    constexpr int64_t kMaxRows = 8192;
    if (rows > kMaxRows) {
      return false;
    }
    const int64_t col_tiles =
        (cols + kOuterSplitKTileCols - 1) / kOuterSplitKTileCols;
    const int64_t hw_sgs =
        at::xpu::getDeviceMaxWorkItems() / kOuterSplitKSubGroupSize;
    const int64_t min_saturated_sgs = std::max<int64_t>(hw_sgs / 5, 1);

    if (col_tiles < kMinColTiles ||
        col_tiles * kDefaultOuterSubGroupsPerTile >= min_saturated_sgs) {
      return false;
    }

    const int64_t splits_for_occ = (hw_sgs + col_tiles - 1) / col_tiles;
    const int64_t splits_by_work = rows / kMinRowsPerSplit;
    const int64_t splits =
        std::min({splits_for_occ, splits_by_work, kMaxSplits});
    if (splits < 2) {
      return false;
    }

    const int64_t rows_per_split = (rows + splits - 1) / splits;
    const int64_t active_splits = (rows + rows_per_split - 1) / rows_per_split;

    Tensor partials = at::empty(
        {active_splits * cols * static_cast<int64_t>(sizeof(acc_t))},
        at::TensorOptions().dtype(kChar).device(kXPU));

    const OuterSplitKLayout<uint32_t> layout{
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(cols),
        static_cast<uint32_t>(out_elem_stride == 0 ? 1 : out_elem_stride),
        static_cast<uint32_t>(active_splits),
        static_cast<uint32_t>(rows_per_split),
        static_cast<uint32_t>(col_tiles)};

    const size_t stage1_sgs = static_cast<size_t>(active_splits) * col_tiles;
    const size_t stage1_wgs =
        (stage1_sgs + kOuterSplitKStage1SubGroupsPerWG - 1) /
        kOuterSplitKStage1SubGroupsPerWG;
    sycl_kernel_submit<
        outer_splitk_partials_kernel<scalar_t, acc_t, uint32_t, ops_t>>(
        sycl::range<1>{stage1_wgs * kOuterSplitKStage1WorkItems},
        sycl::range<1>{kOuterSplitKStage1WorkItems},
        getCurrentXPUStream(),
        size_t{0},
        layout,
        static_cast<const scalar_t*>(iter.data_ptr(1)),
        static_cast<acc_t*>(partials.data_ptr()),
        ops,
        ident);

    const size_t stage2_wgs =
        (static_cast<size_t>(cols) + kOuterSplitKSubGroupSize - 1) /
        kOuterSplitKSubGroupSize;
    const size_t stage2_slm = kOuterSplitKStage2WorkItems * sizeof(acc_t);
    sycl_kernel_submit<
        outer_splitk_finalize_kernel<out_t, acc_t, uint32_t, ops_t>>(
        sycl::range<1>{stage2_wgs * kOuterSplitKStage2WorkItems},
        sycl::range<1>{kOuterSplitKStage2WorkItems},
        getCurrentXPUStream(),
        stage2_slm,
        layout,
        static_cast<const acc_t*>(partials.data_ptr()),
        static_cast<out_t*>(iter.data_ptr(0)),
        ops,
        ident);
    return true;
  }
}

} // namespace at::native::xpu::detail
