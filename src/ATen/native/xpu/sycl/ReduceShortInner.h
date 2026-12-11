/*
 * Copyright 2020-2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * http://www.apache.org/licenses/LICENSE-2.0
 */

#pragma once

#include <ATen/core/Array.h>
#include <ATen/native/TensorIterator.h>
#include <ATen/native/xpu/sycl/OffsetCalculator.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/util/Load.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace at::native::xpu::detail {

inline constexpr uint32_t kShortInnerSubGroupSize = 32;
// Magic numbers; to be tuned.
inline constexpr uint32_t kShortInnerWorkItems = 128;
inline constexpr uint32_t kShortInnerRowsPerGroup = 64;
inline constexpr uint32_t kShortInnerSlmMaxReduction = 32;

template <typename index_t>
struct ShortInnerReduceLayout {
  index_t num_rows;
  uint32_t reduction;
  OffsetCalculator<1, index_t> out_offsets;
};

// Stage 32 contiguous rows per subgroup (subgroup size 32; 128 rows per
// work-group) through SLM (Shared Local Memory) so both global reads along R
// and global writes across 32 rows are coalesced.
template <
    typename scalar_t,
    typename out_t,
    typename acc_t,
    typename index_t,
    typename ops_t,
    bool kContiguousOut>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY(
    (syclexp::sub_group_size<kShortInnerSubGroupSize>))
void short_inner_slm_reduce_kernel(
    ShortInnerReduceLayout<index_t> layout,
    const scalar_t* input,
    out_t* output,
    const ops_t ops,
    acc_t ident) {
  const auto item = syclext::this_work_item::get_nd_item<1>();
  const auto sg = item.get_sub_group();
  const uint32_t sg_id = sg.get_group_linear_id();
  const uint32_t lane = sg.get_local_linear_id();

  const index_t row_base =
      static_cast<index_t>(item.get_group(0)) * kShortInnerWorkItems +
      sg_id * kShortInnerSubGroupSize;
  if (row_base >= layout.num_rows) {
    return;
  }
  const uint32_t rows_in_sg =
      layout.num_rows - row_base < kShortInnerSubGroupSize
      ? static_cast<uint32_t>(layout.num_rows - row_base)
      : kShortInnerSubGroupSize;
  const uint32_t R = layout.reduction;
  const uint32_t total_elems = rows_in_sg * R;
  const uint32_t sg_slm_stride = (kShortInnerSubGroupSize + 1) * R;
  auto* slm = static_cast<scalar_t*>(syclexp::get_work_group_scratch_memory()) +
      sg_id * sg_slm_stride;

  const auto* src = input + row_base * R;
  for (uint32_t i = lane; i < total_elems; i += kShortInnerSubGroupSize) {
    slm[i + (i >> 5)] = c10::load(src + i);
  }
  sycl::group_barrier(sg);

  if (lane < rows_in_sg) {
    const uint32_t base = lane * R;
    acc_t val = ident;
    for (uint32_t r = 0; r < R; ++r) {
      const uint32_t idx = base + r;
      val = ops.reduce(val, slm[idx + (idx >> 5)], r);
    }
    const index_t row = row_base + lane;
    if constexpr (kContiguousOut) {
      output[row] = ops.project(val);
    } else {
      output[layout.out_offsets.get(row)[0]] = ops.project(val);
    }
  }
}

// Subgroup reduction for medium-short inner rows (32 < R <= 256) or wide
// elements (sizeof(scalar_t) > 8): each subgroup (subgroup size 32) reduces
// one row at a time with coalesced 32-element loads and subgroup_tree_reduce.
template <
    typename scalar_t,
    typename out_t,
    typename acc_t,
    typename index_t,
    typename ops_t,
    bool kContiguousOut>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY(
    (syclexp::sub_group_size<kShortInnerSubGroupSize>))
void short_inner_sg_reduce_kernel(
    ShortInnerReduceLayout<index_t> layout,
    const scalar_t* input,
    out_t* output,
    const ops_t ops,
    acc_t ident) {
  constexpr uint32_t kSubGroupNum =
      kShortInnerWorkItems / kShortInnerSubGroupSize;

  const auto item = syclext::this_work_item::get_nd_item<1>();
  const auto sg = item.get_sub_group();
  const uint32_t sg_id = sg.get_group_linear_id();
  const uint32_t lane = sg.get_local_linear_id();

  const index_t row_base =
      static_cast<index_t>(item.get_group(0)) * kShortInnerRowsPerGroup;
  const index_t row_end = row_base + kShortInnerRowsPerGroup < layout.num_rows
      ? row_base + kShortInnerRowsPerGroup
      : layout.num_rows;

  auto combine = [&](acc_t a, acc_t b) { return ops.combine(a, b); };

  for (index_t row = row_base + sg_id; row < row_end; row += kSubGroupNum) {
    acc_t val = ident;
    if (lane < layout.reduction) {
      const auto* src = input + row * layout.reduction;
      val = ops.reduce(ident, c10::load(src + lane), lane);
      for (uint32_t r = lane + kShortInnerSubGroupSize; r < layout.reduction;
           r += kShortInnerSubGroupSize) {
        val = ops.reduce(val, c10::load(src + r), r);
      }
    }
    at::detail::Array<acc_t, 1> val_arr{val};
    subgroup_tree_reduce<acc_t, decltype(combine), native_sycl_op_t<ops_t>, 1>(
        sg, val_arr, combine);
    if (lane == 0) {
      if constexpr (kContiguousOut) {
        output[row] = ops.project(val_arr[0]);
      } else {
        output[layout.out_offsets.get(row)[0]] = ops.project(val_arr[0]);
      }
    }
  }
}

template <typename scalar_t, typename out_t, typename acc_t, typename ops_t>
bool try_short_inner_reduce(
    const TensorIterator& iter,
    const ops_t& ops,
    acc_t ident,
    bool can_use_32bit_indexing) {
  if constexpr (!std::is_assignable_v<
                    out_t&,
                    decltype(ops.project(std::declval<acc_t>()))>) {
    return false;
  } else {
    constexpr int64_t kMaxShortInnerReduction = 256;
    constexpr size_t kMinShortInnerGroups = 128;
    const int ndim = iter.ndim();
    const auto shape = iter.shape();
    if (iter.should_accumulate() || !iter.is_final_output() ||
        iter.noutputs() != 1 || ndim < 2 || iter.num_reduce_dims() != 1 ||
        shape[0] < 2 || shape[0] > kMaxShortInnerReduction) {
      return false;
    }
    if (at::xpu::getDeviceMaxSubGroupSize() < kShortInnerSubGroupSize) {
      return false;
    }

    const auto in_strides = iter.strides(1);
    const auto out_strides_iter = iter.strides(0);
    if (in_strides[0] != sizeof(scalar_t)) {
      return false;
    }

    // Collect non-trivial outer dimensions and sort by ascending input stride
    // to verify that the input is physically contiguous as [num_rows, R].
    int perm[MAX_DIMS];
    int outer_dims = 0;
    for (int d = 1; d < ndim; ++d) {
      if (shape[d] > 1) {
        if (out_strides_iter[d] < 0) {
          return false;
        }
        perm[outer_dims++] = d;
      }
    }
    std::sort(perm, perm + outer_dims, [&](int a, int b) {
      return in_strides[a] < in_strides[b];
    });

    int64_t expected_in_stride =
        shape[0] * static_cast<int64_t>(sizeof(scalar_t));
    int64_t out_sizes[MAX_DIMS];
    int64_t out_strides[MAX_DIMS];
    int coalesced_dims = 0;
    for (int i = 0; i < outer_dims; ++i) {
      const int d = perm[i];
      if (in_strides[d] != expected_in_stride) {
        return false;
      }
      expected_in_stride *= shape[d];
      const int64_t sz = shape[d];
      const int64_t st = out_strides_iter[d];
      if (coalesced_dims > 0 &&
          st ==
              out_strides[coalesced_dims - 1] * out_sizes[coalesced_dims - 1]) {
        out_sizes[coalesced_dims - 1] *= sz;
      } else {
        out_sizes[coalesced_dims] = sz;
        out_strides[coalesced_dims] = st;
        ++coalesced_dims;
      }
    }

    const bool use_slm =
        shape[0] <= kShortInnerSlmMaxReduction && sizeof(scalar_t) <= 8;
    const size_t rows_per_group =
        use_slm ? kShortInnerWorkItems : kShortInnerRowsPerGroup;
    const int64_t num_rows = iter.numel() / shape[0];
    const size_t num_groups =
        (static_cast<size_t>(num_rows) + rows_per_group - 1) / rows_per_group;
    if (num_groups < kMinShortInnerGroups) {
      return false;
    }

    const bool contiguous_out = (coalesced_dims == 0) ||
        (coalesced_dims == 1 && out_strides[0] == sizeof(out_t));
    const int64_t* out_strides_ptr[] = {out_strides};
    const int64_t element_sizes[] = {sizeof(out_t)};
    const size_t slm_bytes = use_slm
        ? (kShortInnerWorkItems / kShortInnerSubGroupSize) *
            (kShortInnerSubGroupSize + 1) * static_cast<size_t>(shape[0]) *
            sizeof(scalar_t)
        : 0;

    const auto launch_impl = [&](auto index, auto contig_tag) {
      using index_t = decltype(index);
      constexpr bool kContiguousOut = decltype(contig_tag)::value;
      const ShortInnerReduceLayout<index_t> layout{
          static_cast<index_t>(num_rows),
          static_cast<uint32_t>(shape[0]),
          OffsetCalculator<1, index_t>(
              kContiguousOut ? 0 : coalesced_dims,
              out_sizes,
              out_strides_ptr,
              element_sizes)};
      if (use_slm) {
        sycl_kernel_submit<short_inner_slm_reduce_kernel<
            scalar_t,
            out_t,
            acc_t,
            index_t,
            ops_t,
            kContiguousOut>>(
            sycl::range<1>{num_groups * kShortInnerWorkItems},
            sycl::range<1>{kShortInnerWorkItems},
            getCurrentXPUStream(),
            slm_bytes,
            layout,
            static_cast<const scalar_t*>(iter.data_ptr(1)),
            static_cast<out_t*>(iter.data_ptr(0)),
            ops,
            ident);
      } else {
        sycl_kernel_submit<short_inner_sg_reduce_kernel<
            scalar_t,
            out_t,
            acc_t,
            index_t,
            ops_t,
            kContiguousOut>>(
            sycl::range<1>{num_groups * kShortInnerWorkItems},
            sycl::range<1>{kShortInnerWorkItems},
            getCurrentXPUStream(),
            0,
            layout,
            static_cast<const scalar_t*>(iter.data_ptr(1)),
            static_cast<out_t*>(iter.data_ptr(0)),
            ops,
            ident);
      }
    };

    const auto launch = [&](auto index) {
      if (contiguous_out) {
        launch_impl(index, std::true_type{});
      } else {
        launch_impl(index, std::false_type{});
      }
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
