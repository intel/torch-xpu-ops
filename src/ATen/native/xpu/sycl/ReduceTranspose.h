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
#include <ATen/native/xpu/sycl/OffsetCalculator.h>
#include <c10/util/Load.h>
#include <comm/SYCLContext.h>

#include <cstdint>
#include <type_traits>
#include <utility>

namespace at::native::xpu::detail {

inline constexpr uint32_t kSimd = 32;
inline constexpr uint32_t kElementsPerSubGroup = kSimd;
inline constexpr uint32_t kSLMPadding = 1;
inline constexpr uint32_t kTransposePitch = kElementsPerSubGroup + kSLMPadding;
// Magic number; to be tuned.
inline constexpr uint32_t kTransposeWorkItems = 128;

template <typename index_t>
struct TransposeReduceLayout {
  index_t rows, cols;
  uint32_t reduction;
  index_t in_row_stride, in_reduce_stride, out_col_stride;
  OffsetCalculator<2, index_t> batch_offsets;
};

template <
    typename scalar_t,
    typename out_t,
    typename acc_t,
    typename index_t,
    typename ops_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<3>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::sub_group_size<kSimd>))
void transpose_reduce_kernel(
    TransposeReduceLayout<index_t> layout,
    const scalar_t* input,
    out_t* output,
    const ops_t ops,
    acc_t ident) {
  constexpr uint32_t kSubGroupNum = kTransposeWorkItems / kSimd;
  const auto item = syclext::this_work_item::get_nd_item<3>();
  auto* tile = static_cast<acc_t*>(syclexp::get_work_group_scratch_memory());
  const auto sg = item.get_sub_group();
  const uint32_t local_row = sg.get_group_linear_id();
  const uint32_t local_col = sg.get_local_linear_id();
  const index_t row_base = item.get_group(1) * kElementsPerSubGroup;
  const index_t col_base = item.get_group(2) * kElementsPerSubGroup;
  const auto batch = layout.batch_offsets.get(item.get_group(0));

  // Read along the input's contiguous axis, then exchange results in SLM.
  const index_t col = col_base + local_col;
  if (col < layout.cols) {
    const index_t row_end = row_base + kElementsPerSubGroup < layout.rows
        ? row_base + kElementsPerSubGroup
        : layout.rows;
    for (index_t global_row = row_base + local_row; global_row < row_end;
         global_row += kSubGroupNum) {
      const auto* src =
          input + batch[0] + global_row * layout.in_row_stride + col;
      acc_t val = ident;
      for (uint32_t r = 0; r < layout.reduction; ++r) {
        val = ops.reduce(val, c10::load(src + r * layout.in_reduce_stride), r);
      }
      tile[(global_row - row_base) * kTransposePitch + local_col] = val;
    }
  }
  sycl::group_barrier(item.get_group());

  // Swap the local axes so adjacent work-items write contiguous output.
  if (row_base + local_col < layout.rows) {
    auto* dst = output + batch[1] + row_base + local_col;
    const index_t col_end = col_base + kElementsPerSubGroup < layout.cols
        ? col_base + kElementsPerSubGroup
        : layout.cols;
    for (index_t global_col = col_base + local_row; global_col < col_end;
         global_col += kSubGroupNum) {
      dst[global_col * layout.out_col_stride] = ops.project(
          tile[local_col * kTransposePitch + (global_col - col_base)]);
    }
  }
}

template <typename scalar_t, typename out_t, typename acc_t, typename ops_t>
bool try_transpose_reduce(
    const TensorIterator& iter,
    const ops_t& ops,
    acc_t ident,
    bool can_use_32bit_indexing) {
  if constexpr (!std::is_assignable_v<
                    out_t&,
                    decltype(ops.project(std::declval<acc_t>()))>) {
    return false;
  } else {
    constexpr int64_t kMaxSerialReduction = 16;
    constexpr size_t kMinTiles = 128;
    const int ndim = iter.ndim();
    const auto shape = iter.shape();
    if (iter.should_accumulate() || !iter.is_final_output() ||
        iter.noutputs() != 1 || ndim < 3 || ndim > MAX_DIMS + 3 ||
        shape[0] > kMaxSerialReduction || iter.num_reduce_dims() != 1) {
      return false;
    }
    const auto in_strides = iter.strides(1);
    const auto out_strides = iter.strides(0);
    if (in_strides[0] <= 0) {
      return false;
    }

    int row_dim = -1, col_dim = -1;
    for (int d = 1; d < ndim; ++d) {
      if (shape[d] > 1) {
        if (in_strides[d] == sizeof(scalar_t)) {
          col_dim = d;
        }
        if (out_strides[d] == sizeof(out_t)) {
          row_dim = d;
        }
      }
    }
    if (row_dim < 0 || col_dim < 0 || row_dim == col_dim ||
        shape[row_dim] < kElementsPerSubGroup / 2 ||
        shape[col_dim] < kElementsPerSubGroup / 2) {
      return false;
    }
    const auto rows = shape[row_dim];
    const auto cols = shape[col_dim];
    const size_t row_tiles =
        (rows + kElementsPerSubGroup - 1) / kElementsPerSubGroup;
    const size_t col_tiles =
        (cols + kElementsPerSubGroup - 1) / kElementsPerSubGroup;
    const size_t batches = iter.numel() / (shape[0] * rows * cols);
    if (batches * row_tiles * col_tiles < kMinTiles) {
      return false;
    }

    int64_t batch_sizes[MAX_DIMS];
    int64_t batch_in_strides[MAX_DIMS];
    int64_t batch_out_strides[MAX_DIMS];
    int batch_dims = 0;
    for (int d = 1; d < ndim; ++d) {
      if (d != row_dim && d != col_dim && shape[d] > 1) {
        batch_sizes[batch_dims] = shape[d];
        batch_in_strides[batch_dims] = in_strides[d];
        batch_out_strides[batch_dims++] = out_strides[d];
      }
    }
    const int64_t* batch_strides[] = {batch_in_strides, batch_out_strides};
    const int64_t element_sizes[] = {sizeof(scalar_t), sizeof(out_t)};

    const auto launch = [&](auto index) {
      using index_t = decltype(index);
      const TransposeReduceLayout<index_t> layout{
          static_cast<index_t>(rows),
          static_cast<index_t>(cols),
          static_cast<uint32_t>(shape[0]),
          static_cast<index_t>(in_strides[row_dim] / sizeof(scalar_t)),
          static_cast<index_t>(in_strides[0] / sizeof(scalar_t)),
          static_cast<index_t>(out_strides[col_dim] / sizeof(out_t)),
          OffsetCalculator<2, index_t>(
              batch_dims, batch_sizes, batch_strides, element_sizes)};
      sycl_kernel_submit<
          transpose_reduce_kernel<scalar_t, out_t, acc_t, index_t, ops_t>>(
          sycl::range<3>{batches, row_tiles, col_tiles * kTransposeWorkItems},
          sycl::range<3>{1, 1, kTransposeWorkItems},
          getCurrentXPUStream(),
          kElementsPerSubGroup * kTransposePitch * sizeof(acc_t),
          layout,
          static_cast<const scalar_t*>(iter.data_ptr(1)),
          static_cast<out_t*>(iter.data_ptr(0)),
          ops,
          ident);
    };
    if (can_use_32bit_indexing) {
      launch(uint32_t{});
    } else {
      launch(uint64_t{});
    }
    return true;
  }
}

} // namespace at::native::xpu::detail
