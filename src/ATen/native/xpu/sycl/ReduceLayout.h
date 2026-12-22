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

#include <ATen/native/TensorIterator.h>
#include <ATen/native/xpu/sycl/OffsetCalculator.h>
#include <ATen/xpu/XPUContext.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <type_traits>

namespace at::native::xpu::detail {

inline constexpr uint32_t kReduceSubGroupSize = 32;
inline constexpr uint32_t kInnerSlmWorkItems = 128;
inline constexpr uint32_t kInnerSgWorkItems = 128;
inline constexpr uint32_t kInnerSgRowsPerGroup = 64;
inline constexpr uint32_t kOuterAlignedWorkItems = 128;
inline constexpr uint32_t kTransposeTileM = 32;
inline constexpr uint32_t kTransposeTileK = 32;
inline constexpr uint32_t kTransposeSlmPadding = 1;
inline constexpr uint32_t kTransposeSlmPitch =
    kTransposeTileK + kTransposeSlmPadding;
inline constexpr uint32_t kTransposeWorkItems = 128;

// Physical memory layout class extracted from normalized TensorIterator
// metadata. Regular layouts are represented as:
//   Input:  [batch..., M, R, K] -> batch_in  + m * Sm + r * Sr + k * Sk
//   Output: [batch..., M, K]    -> batch_out + m * Tm + k * Tk
// (with m_out_dims carrying permuted output strides when InnerContiguous input
// is physically packed as [M, R] while output axes are permuted).
enum class ReductionLayoutKind : uint8_t {
  InnerContiguous, // single coalesced R with input_stride_r == 1
  OuterAligned, // input_stride_k == 1 && output_stride_k == 1
  OuterTransposed, // input_stride_k == 1 && output_stride_m == 1 (distinct M,K)
  GeneralStrided, // generic fallback
};

enum class ReductionSchedule : uint8_t {
  Generic,
  InnerRowSLM,
  InnerRowSubgroup,
  OuterAlignedV1,
  OuterAlignedV4,
  OuterTransposedSLM,
};

struct ReductionDim {
  int64_t size = 1;
  int64_t in_stride = 0; // in input elements
  int64_t out_stride = 0; // in output elements (0 for reduction dims)
  bool is_reduce = false;
};

struct ReductionDeviceInfo {
  size_t max_sub_group_size = 32;
  size_t min_sub_group_size = 16;
  size_t local_mem_size = 64 * 1024;
  size_t max_work_group_size = 1024;
  size_t max_work_items = 160 * 8 * 32;
  size_t eu_count = 160;
  size_t subslice_count = 20;

  // Approximate number of concurrently resident size-32 subgroups on device.
  size_t resident_subgroups() const {
    return max_work_items / kReduceSubGroupSize;
  }
};

inline ReductionDeviceInfo query_reduction_device_info() {
  ReductionDeviceInfo info;
  const auto* prop = at::xpu::getCurrentDeviceProperties();
  info.max_sub_group_size = at::xpu::getDeviceMaxSubGroupSize();
  info.min_sub_group_size = at::xpu::getDeviceMinSubGroupSize();
  info.local_mem_size = prop->local_mem_size;
  info.max_work_group_size = prop->max_work_group_size;
  info.max_work_items = at::xpu::getDeviceMaxWorkItems();
  info.eu_count = prop->gpu_eu_count;
  info.subslice_count =
      prop->gpu_eu_count / std::max<size_t>(1, prop->gpu_eu_count_per_subslice);
  return info;
}

struct ReductionProblem {
  int64_t M = 1;
  int64_t R = 1;
  int64_t K = 1;
  int64_t num_outputs = 1;
  int64_t reduction_size = 1;
  int64_t num_batches = 1;

  int64_t input_stride_m = 0;
  int64_t input_stride_r = 0;
  int64_t input_stride_k = 0;

  int64_t output_stride_m = 0;
  int64_t output_stride_k = 0;

  int num_batch_dims = 0;
  ReductionDim batch_dims[MAX_DIMS];

  // For InnerContiguous with packed [M, R] input and permuted output:
  // when m_out_dims_count == 0, output offset is linear (m * output_stride_m).
  int m_out_dims_count = 0;
  ReductionDim m_out_dims[MAX_DIMS];

  int num_reduce_dims = 0;
  ReductionDim reduce_dims[MAX_DIMS];

  ReductionLayoutKind layout_kind = ReductionLayoutKind::GeneralStrided;
  bool input_is_packed_2d = false;
  bool has_single_reduce_axis = false;
  bool has_negative_stride = false;
  bool has_unaligned_stride = false;
  bool has_broadcast_reduce = false;
  bool has_broadcast_parallel = false;
  bool exceeds_max_dims = false;
  bool is_empty = false;

  int noutputs = 1;
  size_t in_elem_size = 0;
  size_t out_elem_size = 0;
  size_t acc_elem_size = 0;
  uintptr_t in_ptr_addr = 0;
  uintptr_t out_ptr_addr = 0;
  bool can_use_32bit_indexing = false;
  bool should_accumulate = false;
  bool is_final_output = true;
  bool can_assign_project = false;
  bool is_single_accumulator = false;

  bool has_linear_m_output() const {
    return m_out_dims_count == 0;
  }

  double transpose_tile_utilization(
      int64_t tile_m = kTransposeTileM,
      int64_t tile_k = kTransposeTileK) const {
    if (M <= 0 || K <= 0 || tile_m <= 0 || tile_k <= 0) {
      return 0.0;
    }
    const int64_t padded_m = ((M + tile_m - 1) / tile_m) * tile_m;
    const int64_t padded_k = ((K + tile_k - 1) / tile_k) * tile_k;
    return static_cast<double>(M) * static_cast<double>(K) /
        (static_cast<double>(padded_m) * static_cast<double>(padded_k));
  }

  bool can_vectorize_k(int vec_size) const {
    if (vec_size <= 1) {
      return true;
    }
    if (layout_kind != ReductionLayoutKind::OuterAligned) {
      return false;
    }
    if (K < vec_size || (K % vec_size) != 0) {
      return false;
    }
    const size_t in_vec_bytes = in_elem_size * static_cast<size_t>(vec_size);
    const size_t out_vec_bytes = out_elem_size * static_cast<size_t>(vec_size);
    // Cap explicit vector width at 16 bytes (128-bit load/store messages on
    // Intel Xe2) so wide types like fp64 stay on scalar OuterAlignedV1 instead
    // of spilling registers with 32-byte vectors.
    if (in_vec_bytes == 0 || out_vec_bytes == 0 || in_vec_bytes > 16 ||
        out_vec_bytes > 16 || acc_elem_size > 16) {
      return false;
    }
    if ((in_ptr_addr % in_vec_bytes) != 0 ||
        (out_ptr_addr % out_vec_bytes) != 0) {
      return false;
    }
    if ((input_stride_r % vec_size) != 0) {
      return false;
    }
    if (M > 1 &&
        ((input_stride_m % vec_size) != 0 ||
         (output_stride_m % vec_size) != 0)) {
      return false;
    }
    for (int i = 0; i < num_batch_dims; ++i) {
      if ((batch_dims[i].in_stride % vec_size) != 0 ||
          (batch_dims[i].out_stride % vec_size) != 0) {
        return false;
      }
    }
    return true;
  }
};

struct ReductionKernelConfig {
  ReductionSchedule schedule = ReductionSchedule::Generic;
  uint32_t wg_size = 128;
  uint32_t num_groups = 0;
  uint32_t rows_per_group = 0;
  uint32_t tile_m = 0;
  uint32_t tile_k = 0;
  uint32_t row_tiles = 0;
  uint32_t col_tiles = 0;
  uint32_t vec_size = 1;
  uint32_t slm_stride_elems = 0;
  uint32_t slm_swizzle_mask = 0;
  size_t slm_bytes = 0;
};

// Pure host-side metadata normalization (zero tensor copies, zero allocations).
inline ReductionProblem analyze_reduction_metadata(
    int ndim,
    const int64_t* shape,
    const int64_t* in_strides_bytes,
    const int64_t* out_strides_bytes,
    int noutputs,
    size_t in_elem_size,
    size_t out_elem_size,
    size_t acc_elem_size,
    uintptr_t in_ptr_addr,
    uintptr_t out_ptr_addr,
    bool can_use_32bit_indexing,
    bool should_accumulate,
    bool is_final_output,
    bool can_assign_project,
    bool is_single_accumulator) {
  ReductionProblem prob;
  prob.noutputs = noutputs;
  prob.in_elem_size = in_elem_size;
  prob.out_elem_size = out_elem_size;
  prob.acc_elem_size = acc_elem_size;
  prob.in_ptr_addr = in_ptr_addr;
  prob.out_ptr_addr = out_ptr_addr;
  prob.can_use_32bit_indexing = can_use_32bit_indexing;
  prob.should_accumulate = should_accumulate;
  prob.is_final_output = is_final_output;
  prob.can_assign_project = can_assign_project;
  prob.is_single_accumulator = is_single_accumulator;

  if (in_elem_size == 0 || out_elem_size == 0) {
    prob.is_empty = true;
    return prob;
  }

  // Step 1 & 2: Drop singleton dims, validate strides, partition into
  // reduction vs parallel dims.
  ReductionDim reduce[MAX_DIMS];
  ReductionDim parallel[MAX_DIMS];
  int n_reduce = 0;
  int n_parallel = 0;
  int64_t total_outputs = 1;
  int64_t total_reduce = 1;

  for (int d = 0; d < ndim; ++d) {
    const int64_t sz = shape[d];
    if (sz == 0) {
      prob.is_empty = true;
      prob.num_outputs = 0;
      prob.reduction_size = 0;
      return prob;
    }
    if (sz == 1) {
      continue;
    }
    const int64_t in_sb = in_strides_bytes[d];
    const int64_t out_sb = out_strides_bytes[d];
    if (in_sb < 0 || out_sb < 0) {
      prob.has_negative_stride = true;
    }
    if ((in_sb % static_cast<int64_t>(in_elem_size)) != 0 ||
        (out_sb % static_cast<int64_t>(out_elem_size)) != 0) {
      prob.has_unaligned_stride = true;
    }
    const int64_t in_s = in_sb / static_cast<int64_t>(in_elem_size);
    const int64_t out_s = out_sb / static_cast<int64_t>(out_elem_size);

    if (out_sb == 0) {
      total_reduce *= sz;
      if (in_sb == 0) {
        prob.has_broadcast_reduce = true;
      }
      if (n_reduce >= MAX_DIMS) {
        prob.exceeds_max_dims = true;
        continue;
      }
      reduce[n_reduce++] = {sz, in_s, 0, true};
    } else {
      total_outputs *= sz;
      if (in_sb == 0) {
        prob.has_broadcast_parallel = true;
      }
      if (n_parallel >= MAX_DIMS) {
        prob.exceeds_max_dims = true;
        continue;
      }
      parallel[n_parallel++] = {sz, in_s, out_s, false};
    }
  }

  prob.num_outputs = total_outputs;
  prob.reduction_size = total_reduce;
  prob.R = total_reduce;

  if (prob.has_negative_stride || prob.has_unaligned_stride ||
      prob.exceeds_max_dims) {
    prob.layout_kind = ReductionLayoutKind::GeneralStrided;
    return prob;
  }

  // Step 3: Sort reduction dims by ascending input stride and coalesce
  // compatible adjacent reduction dims.
  std::sort(
      reduce,
      reduce + n_reduce,
      [](const ReductionDim& a, const ReductionDim& b) {
        if (a.in_stride != b.in_stride) {
          return a.in_stride < b.in_stride;
        }
        return a.size < b.size;
      });
  int coalesced_r = 0;
  for (int i = 0; i < n_reduce; ++i) {
    if (coalesced_r > 0 &&
        reduce[i].in_stride ==
            prob.reduce_dims[coalesced_r - 1].size *
                prob.reduce_dims[coalesced_r - 1].in_stride) {
      prob.reduce_dims[coalesced_r - 1].size *= reduce[i].size;
    } else {
      prob.reduce_dims[coalesced_r++] = reduce[i];
    }
  }
  prob.num_reduce_dims = coalesced_r;
  prob.has_single_reduce_axis = (coalesced_r == 1);
  if (coalesced_r >= 1) {
    prob.input_stride_r = prob.reduce_dims[0].in_stride;
  }

  // Step 4: Sort parallel dims in physical input memory order and jointly
  // coalesce compatible adjacent dims (preserving both input & output strides).
  std::sort(
      parallel,
      parallel + n_parallel,
      [](const ReductionDim& a, const ReductionDim& b) {
        if (a.in_stride != b.in_stride) {
          return a.in_stride < b.in_stride;
        }
        if (a.out_stride != b.out_stride) {
          return a.out_stride < b.out_stride;
        }
        return a.size < b.size;
      });
  ReductionDim pdims[MAX_DIMS];
  int np = 0;
  for (int i = 0; i < n_parallel; ++i) {
    if (np > 0 &&
        parallel[i].in_stride == pdims[np - 1].size * pdims[np - 1].in_stride &&
        parallel[i].out_stride ==
            pdims[np - 1].size * pdims[np - 1].out_stride) {
      pdims[np - 1].size *= parallel[i].size;
    } else {
      pdims[np++] = parallel[i];
    }
  }

  // Require a single coalesced reduction axis with R >= 2 for regular layout
  // classification; otherwise keep as GeneralStrided.
  if (!prob.has_single_reduce_axis || prob.R < 2) {
    prob.layout_kind = ReductionLayoutKind::GeneralStrided;
    return prob;
  }

  // Step 5 & 6: Classify physical access pattern and extract [M, R, K] +
  // batch_dims (and m_out_dims if packed inner input has permuted output).
  if (prob.input_stride_r == 1) {
    // Class A: Inner reduction (contiguous reduction axis).
    prob.layout_kind = ReductionLayoutKind::InnerContiguous;
    prob.K = 1;
    prob.input_stride_k = 0;
    prob.output_stride_k = 0;

    int64_t expected_in_stride = prob.R;
    bool all_packed = true;
    for (int i = 0; i < np; ++i) {
      if (pdims[i].in_stride != expected_in_stride) {
        all_packed = false;
        break;
      }
      expected_in_stride *= pdims[i].size;
    }

    if (all_packed) {
      prob.M = prob.num_outputs;
      prob.input_stride_m = prob.R;
      prob.input_is_packed_2d = true;
      prob.num_batch_dims = 0;
      prob.num_batches = 1;

      if (np == 0) {
        prob.output_stride_m = 0;
        prob.m_out_dims_count = 0;
      } else {
        int out_n = 0;
        for (int i = 0; i < np; ++i) {
          if (out_n > 0 &&
              pdims[i].out_stride ==
                  prob.m_out_dims[out_n - 1].out_stride *
                      prob.m_out_dims[out_n - 1].size) {
            prob.m_out_dims[out_n - 1].size *= pdims[i].size;
          } else {
            prob.m_out_dims[out_n++] = {
                pdims[i].size, 0, pdims[i].out_stride, false};
          }
        }
        if (out_n == 1) {
          prob.output_stride_m = prob.m_out_dims[0].out_stride;
          prob.m_out_dims_count = 0;
        } else {
          prob.output_stride_m = 0;
          prob.m_out_dims_count = out_n;
        }
      }
    } else {
      // Strided-row or batched inner reduction: extract innermost parallel
      // axis as M and preserve remaining dims in batch_dims.
      prob.input_is_packed_2d = false;
      prob.M = pdims[0].size;
      prob.input_stride_m = pdims[0].in_stride;
      prob.output_stride_m = pdims[0].out_stride;
      prob.m_out_dims_count = 0;
      prob.num_batch_dims = 0;
      prob.num_batches = 1;
      for (int i = 1; i < np; ++i) {
        prob.batch_dims[prob.num_batch_dims++] = pdims[i];
        prob.num_batches *= pdims[i].size;
      }
    }
    return prob;
  }

  // Non-inner reduction: search for a unit-input-stride parallel axis K.
  int k_idx = -1;
  for (int i = 0; i < np; ++i) {
    if (pdims[i].in_stride == 1) {
      if (k_idx < 0 ||
          (pdims[i].out_stride == 1 && pdims[k_idx].out_stride != 1) ||
          (pdims[i].out_stride == pdims[k_idx].out_stride &&
           pdims[i].size > pdims[k_idx].size)) {
        k_idx = i;
      }
    }
  }

  if (k_idx < 0) {
    prob.layout_kind = ReductionLayoutKind::GeneralStrided;
    return prob;
  }

  if (pdims[k_idx].out_stride == 1) {
    // Class B: Outer reduction with aligned input/output unit-stride axis K.
    prob.layout_kind = ReductionLayoutKind::OuterAligned;
    prob.K = pdims[k_idx].size;
    prob.input_stride_k = 1;
    prob.output_stride_k = 1;
    prob.M = 1;
    prob.input_stride_m = 0;
    prob.output_stride_m = 0;
    prob.num_batch_dims = 0;
    prob.num_batches = 1;

    bool have_m = false;
    for (int i = 0; i < np; ++i) {
      if (i == k_idx) {
        continue;
      }
      if (!have_m) {
        prob.M = pdims[i].size;
        prob.input_stride_m = pdims[i].in_stride;
        prob.output_stride_m = pdims[i].out_stride;
        have_m = true;
      } else {
        prob.batch_dims[prob.num_batch_dims++] = pdims[i];
        prob.num_batches *= pdims[i].size;
      }
    }
    return prob;
  }

  // Class C: Check for distinct unit-output-stride parallel axis M.
  int m_idx = -1;
  for (int i = 0; i < np; ++i) {
    if (i == k_idx) {
      continue;
    }
    if (pdims[i].out_stride == 1) {
      if (m_idx < 0 || pdims[i].size > pdims[m_idx].size) {
        m_idx = i;
      }
    }
  }

  if (m_idx >= 0) {
    prob.layout_kind = ReductionLayoutKind::OuterTransposed;
    prob.K = pdims[k_idx].size;
    prob.input_stride_k = 1;
    prob.output_stride_k = pdims[k_idx].out_stride;
    prob.M = pdims[m_idx].size;
    prob.input_stride_m = pdims[m_idx].in_stride;
    prob.output_stride_m = 1;
    prob.num_batch_dims = 0;
    prob.num_batches = 1;
    for (int i = 0; i < np; ++i) {
      if (i == k_idx || i == m_idx) {
        continue;
      }
      prob.batch_dims[prob.num_batch_dims++] = pdims[i];
      prob.num_batches *= pdims[i].size;
    }
    return prob;
  }

  // Unit input stride on K, but no unit output stride axis -> GeneralStrided.
  prob.layout_kind = ReductionLayoutKind::GeneralStrided;
  return prob;
}

inline ReductionProblem analyze_reduction(
    const at::TensorIteratorBase& iter,
    size_t scalar_size,
    size_t out_size,
    size_t acc_size,
    bool can_assign_project,
    bool is_single_accumulator) {
  const int in_arg = iter.ntensors() - 1;
  const bool elem_sizes_match =
      static_cast<size_t>(iter.element_size(in_arg)) == scalar_size &&
      static_cast<size_t>(iter.element_size(0)) == out_size;
  auto prob = analyze_reduction_metadata(
      iter.ndim(),
      iter.shape().data(),
      iter.strides(in_arg).data(),
      iter.strides(0).data(),
      iter.noutputs(),
      scalar_size,
      out_size,
      acc_size,
      reinterpret_cast<uintptr_t>(iter.data_ptr(in_arg)),
      reinterpret_cast<uintptr_t>(iter.data_ptr(0)),
      iter.can_use_32bit_indexing(),
      iter.should_accumulate(),
      iter.is_final_output(),
      can_assign_project && elem_sizes_match,
      is_single_accumulator);
  return prob;
}

// Element-space 128-byte block XOR swizzle parameters for InnerRowSLM.
// Intel Xe2 SLM has 32 banks of 4 bytes (128B per full bank cycle). For even R,
// XORing the 4-byte bank bits with the 128B-block index yields a bijection
// within each 128B block that eliminates bank conflicts for all power-of-2 R
// (2,4,8,16,32). For odd R, gcd(R, 32) == 1 so mask = 0 (identity) is already
// conflict-free (avoiding the 31-way conflict of `idx + (idx >> 5)` at R = 31).
inline uint32_t inner_slm_block_elems(size_t elem_size) {
  switch (elem_size) {
    case 1:
      return 128;
    case 2:
      return 64;
    case 4:
      return 32;
    case 8:
      return 16;
    case 16:
      return 8;
    default:
      return 1;
  }
}

inline uint32_t inner_slm_swizzle_mask(int64_t R, size_t elem_size) {
  if ((R & 1) != 0) {
    return 0;
  }
  switch (elem_size) {
    case 1:
    case 2:
    case 4:
      return 31;
    case 8:
      return 15;
    case 16:
      return 7;
    default:
      return 0;
  }
}

inline size_t inner_slm_sg_stride_elems(const ReductionProblem& prob) {
  const size_t block = inner_slm_block_elems(prob.in_elem_size);
  const size_t raw =
      static_cast<size_t>(kReduceSubGroupSize) * static_cast<size_t>(prob.R);
  return ((raw + block - 1) / block) * block;
}

inline size_t inner_slm_bytes(const ReductionProblem& prob) {
  constexpr uint32_t kNumSubGroups = kInnerSlmWorkItems / kReduceSubGroupSize;
  return kNumSubGroups * inner_slm_sg_stride_elems(prob) * prob.in_elem_size;
}

inline size_t transpose_slm_bytes(const ReductionProblem& prob) {
  return static_cast<size_t>(kTransposeTileM) *
      static_cast<size_t>(kTransposeSlmPitch) * prob.acc_elem_size;
}

// Step 2 of Phase 4: Pure algorithm eligibility (correctness & HW capability
// only -- no performance heuristics here).
inline bool is_schedule_eligible(
    const ReductionProblem& prob,
    ReductionSchedule schedule,
    const ReductionDeviceInfo& device) {
  if (schedule == ReductionSchedule::Generic) {
    return true;
  }

  // Common correctness invariants for all specialized 32-bit single-output
  // schedules.
  if (prob.is_empty || prob.noutputs != 1 || prob.should_accumulate ||
      !prob.is_final_output || !prob.can_assign_project ||
      !prob.can_use_32bit_indexing || !prob.has_single_reduce_axis ||
      prob.R < 2 || prob.has_negative_stride || prob.has_unaligned_stride ||
      prob.exceeds_max_dims) {
    return false;
  }

  // All specialized kernels request subgroup size 32.
  if (device.max_sub_group_size < kReduceSubGroupSize ||
      device.max_work_group_size < kReduceSubGroupSize) {
    return false;
  }

  switch (schedule) {
    case ReductionSchedule::InnerRowSLM: {
      if (prob.layout_kind != ReductionLayoutKind::InnerContiguous ||
          !prob.input_is_packed_2d || prob.num_batch_dims != 0 ||
          prob.m_out_dims_count > MAX_DIMS) {
        return false;
      }
      if (device.max_work_group_size < kInnerSlmWorkItems) {
        return false;
      }
      // Intel Xe2 reports 128 KB per-Xe-core SLM, while hardware caps a
      // single work-group's SLM allocation at 64 KB.
      const size_t max_wg_slm =
          std::min<size_t>(device.local_mem_size, 64 * 1024);
      const size_t slm = inner_slm_bytes(prob);
      return slm > 0 && slm <= max_wg_slm;
    }

    case ReductionSchedule::InnerRowSubgroup: {
      if (prob.layout_kind != ReductionLayoutKind::InnerContiguous ||
          prob.num_batch_dims > MAX_DIMS || prob.m_out_dims_count > MAX_DIMS) {
        return false;
      }
      // When batch_dims is non-empty, output along M is guaranteed linear.
      if (prob.num_batch_dims > 0 && prob.m_out_dims_count > 0) {
        return false;
      }
      return device.max_work_group_size >= kInnerSgWorkItems;
    }

    case ReductionSchedule::OuterAlignedV1: {
      if (prob.layout_kind != ReductionLayoutKind::OuterAligned ||
          prob.num_batch_dims > MAX_DIMS) {
        return false;
      }
      return device.max_work_group_size >= kOuterAlignedWorkItems;
    }

    case ReductionSchedule::OuterAlignedV4: {
      if (prob.layout_kind != ReductionLayoutKind::OuterAligned ||
          prob.num_batch_dims > MAX_DIMS || !prob.can_vectorize_k(4)) {
        return false;
      }
      return device.max_work_group_size >= kOuterAlignedWorkItems;
    }

    case ReductionSchedule::OuterTransposedSLM: {
      if (prob.layout_kind != ReductionLayoutKind::OuterTransposed ||
          prob.M < 1 || prob.K < 1 || prob.num_batch_dims > MAX_DIMS) {
        return false;
      }
      if (device.max_work_group_size < kTransposeWorkItems) {
        return false;
      }
      // Native 3D nd_range dispatch maps (batch, row_tile, col_tile) directly
      // to work-group axes without IntDivider; guard against 16-bit backend
      // per-dimension group-count limits.
      const uint64_t row_tiles = static_cast<uint64_t>(
          (prob.M + kTransposeTileM - 1) / kTransposeTileM);
      const uint64_t col_tiles = static_cast<uint64_t>(
          (prob.K + kTransposeTileK - 1) / kTransposeTileK);
      constexpr uint64_t kMaxGroupCountDim = 65535;
      if (static_cast<uint64_t>(prob.num_batches) > kMaxGroupCountDim ||
          row_tiles > kMaxGroupCountDim || col_tiles > kMaxGroupCountDim) {
        return false;
      }
      const size_t max_wg_slm =
          std::min<size_t>(device.local_mem_size, 64 * 1024);
      const size_t slm = transpose_slm_bytes(prob);
      return slm > 0 && slm <= max_wg_slm;
    }

    case ReductionSchedule::Generic:
      return true;
  }
  return false;
}

// Optional schedule override for reusable microbenchmarks & schedule tests:
//   TORCH_XPU_REDUCE_SCHEDULE = auto | generic | inner_slm | inner_sg |
//                               outer_aligned_v1 | outer_aligned_v4 |
//                               outer_transposed_slm
// Cached at first call (zero per-call overhead in normal production runs).
// Set TORCH_XPU_REDUCE_SCHEDULE_DYNAMIC=1 to re-read per call in test
// harnesses.
inline int parse_schedule_override_str(const char* env) {
  if (env == nullptr || env[0] == '\0') {
    return -1;
  }
  std::string_view sv(env);
  if (sv == "auto") {
    return -1;
  }
  if (sv == "generic") {
    return static_cast<int>(ReductionSchedule::Generic);
  }
  if (sv == "inner_slm") {
    return static_cast<int>(ReductionSchedule::InnerRowSLM);
  }
  if (sv == "inner_sg") {
    return static_cast<int>(ReductionSchedule::InnerRowSubgroup);
  }
  if (sv == "outer_aligned_v1") {
    return static_cast<int>(ReductionSchedule::OuterAlignedV1);
  }
  if (sv == "outer_aligned_v4") {
    return static_cast<int>(ReductionSchedule::OuterAlignedV4);
  }
  if (sv == "outer_transposed_slm") {
    return static_cast<int>(ReductionSchedule::OuterTransposedSLM);
  }
  return -1;
}

inline int get_schedule_override() {
  static const bool dynamic =
      std::getenv("TORCH_XPU_REDUCE_SCHEDULE_DYNAMIC") != nullptr;
  if (dynamic) {
    return parse_schedule_override_str(
        std::getenv("TORCH_XPU_REDUCE_SCHEDULE"));
  }
  static const int cached =
      parse_schedule_override_str(std::getenv("TORCH_XPU_REDUCE_SCHEDULE"));
  return cached;
}

// Step 3 of Phase 4: Performance heuristics (separated from eligibility).
// Initial principled defaults based on device subgroup capacity, SLM occupancy,
// and tile utilization; refined by Phase 6 B60 measurements.
inline ReductionSchedule select_schedule(
    const ReductionProblem& prob,
    const ReductionDeviceInfo& device) {
  const int forced = get_schedule_override();
  if (forced >= 0) {
    const auto sched = static_cast<ReductionSchedule>(forced);
    return is_schedule_eligible(prob, sched, device)
        ? sched
        : ReductionSchedule::Generic;
  }

  // Minimum subgroup target scaled to device execution units
  // (e.g., on 160-EU / 20-Xe-core B60, resident_sgs = 1280, min_sgs_quarter =
  // 320, min_sgs_half = 640).
  const size_t resident_sgs = device.resident_subgroups();
  const size_t min_sgs_quarter = std::max<size_t>(64, resident_sgs / 4);
  const size_t min_sgs_half = std::max<size_t>(128, resident_sgs / 2);

  switch (prob.layout_kind) {
    case ReductionLayoutKind::InnerContiguous: {
      // SLM row-staging path: keeps all 32 lanes active on short R <= 32 when
      // input is packed [M, R] and SLM stays within the Xe-core occupancy
      // budget. For R > 16, tighten the SLM budget to 12 KB so wide dtypes
      // (fp32 R=25..32 at 16 KB, fp64 R=17..32 at 24..32 KB) switch to
      // zero-SLM InnerRowSubgroup where SIMD lane utilization is already high.
      if (prob.R <= 32 &&
          is_schedule_eligible(prob, ReductionSchedule::InnerRowSLM, device)) {
        const size_t slm_cap = (prob.R <= 16) ? (16 * 1024) : (12 * 1024);
        const size_t slm_budget =
            std::min<size_t>(slm_cap, device.local_mem_size / 8);
        const size_t sgs = static_cast<size_t>(
            (prob.M + kReduceSubGroupSize - 1) / kReduceSubGroupSize);
        if (inner_slm_bytes(prob) <= slm_budget && sgs >= min_sgs_quarter) {
          return ReductionSchedule::InnerRowSLM;
        }
      }

      // Subgroup-per-row path: zero SLM, coalesced 32-element loads for
      // short-to-medium inner reductions (8 <= R <= 256, >= 25% lane
      // utilization on loads) when enough rows exist to saturate subgroups.
      if (prob.R >= 8 && prob.R <= 256 &&
          is_schedule_eligible(
              prob, ReductionSchedule::InnerRowSubgroup, device)) {
        const size_t total_rows = static_cast<size_t>(prob.num_outputs);
        if (total_rows >= min_sgs_quarter) {
          return ReductionSchedule::InnerRowSubgroup;
        }
      }
      return ReductionSchedule::Generic;
    }

    case ReductionLayoutKind::OuterAligned: {
      // Direct register-accumulation outer reduction avoids unused SLM,
      // multi-dim OffsetCalculator divmods, and vt0=4 register/combine bloat.
      // When V4 is eligible (elem_size <= 4 and aligned K), Generic also
      // vectorizes output_vec_size=4, so never fall through from V4 to scalar
      // V1 when subgroup count is too small for V4 (fall back to Generic so
      // group_y_reduce can split R).
      const int64_t total_outputs = prob.num_outputs;
      if (is_schedule_eligible(
              prob, ReductionSchedule::OuterAlignedV4, device)) {
        const size_t sgs_v4 = static_cast<size_t>(
            (total_outputs + 4 * kReduceSubGroupSize - 1) /
            (4 * kReduceSubGroupSize));
        const int64_t max_r_v4 = (sgs_v4 >= min_sgs_half) ? 64 : 32;
        if (prob.R <= max_r_v4 && sgs_v4 >= min_sgs_quarter) {
          return ReductionSchedule::OuterAlignedV4;
        }
        return ReductionSchedule::Generic;
      }

      if (is_schedule_eligible(
              prob, ReductionSchedule::OuterAlignedV1, device)) {
        const size_t sgs_v1 = static_cast<size_t>(
            (total_outputs + kReduceSubGroupSize - 1) / kReduceSubGroupSize);
        const int64_t max_r_v1 = (prob.in_elem_size >= 8)
            ? ((sgs_v1 >= min_sgs_half) ? 256 : 64)
            : ((sgs_v1 >= min_sgs_half) ? 128 : 32);
        if (prob.R <= max_r_v1 && sgs_v1 >= min_sgs_quarter) {
          return ReductionSchedule::OuterAlignedV1;
        }
      }
      return ReductionSchedule::Generic;
    }

    case ReductionLayoutKind::OuterTransposed: {
      if (!is_schedule_eligible(
              prob, ReductionSchedule::OuterTransposedSLM, device)) {
        return ReductionSchedule::Generic;
      }
      // Coalescing both input reads along K and output writes along M via SLM
      // pays off when tiles are well-utilized (avoiding half-empty edge tiles
      // such as M=33 or K=33 where tile_util ~ 0.50) and provide enough tiles
      // to saturate device subgroups (with adaptive wg_size 256 for moderate
      // tile counts and 128 for large tile counts).
      const uint64_t row_tiles = static_cast<uint64_t>(
          (prob.M + kTransposeTileM - 1) / kTransposeTileM);
      const uint64_t col_tiles = static_cast<uint64_t>(
          (prob.K + kTransposeTileK - 1) / kTransposeTileK);
      const uint64_t total_tiles =
          static_cast<uint64_t>(prob.num_batches) * row_tiles * col_tiles;
      const double tile_util = prob.transpose_tile_utilization();

      if (prob.acc_elem_size <= 4) {
        const uint64_t min_tiles = std::max<uint64_t>(128, resident_sgs / 10);
        if (prob.R <= 64 && tile_util >= 0.60 && total_tiles >= min_tiles) {
          return ReductionSchedule::OuterTransposedSLM;
        }
      } else {
        // Wide accumulators (e.g., fp64 / int64) double SLM traffic and suffer
        // less write amplification on generic scatter, so only transpose for
        // very short R with high tile utilization and wide output scatter.
        const uint64_t min_tiles_wide =
            std::max<uint64_t>(256, resident_sgs / 5);
        if (prob.R <= 4 && tile_util >= 0.75 && total_tiles >= min_tiles_wide &&
            prob.output_stride_k >= 64) {
          return ReductionSchedule::OuterTransposedSLM;
        }
      }
      return ReductionSchedule::Generic;
    }

    case ReductionLayoutKind::GeneralStrided:
      return ReductionSchedule::Generic;
  }
  return ReductionSchedule::Generic;
}

// Step 4 of Phase 4: Kernel configuration.
inline ReductionKernelConfig configure_kernel(
    const ReductionProblem& prob,
    ReductionSchedule schedule,
    const ReductionDeviceInfo& device) {
  ReductionKernelConfig cfg;
  cfg.schedule = schedule;

  switch (schedule) {
    case ReductionSchedule::InnerRowSLM: {
      cfg.wg_size = kInnerSlmWorkItems;
      cfg.rows_per_group = kInnerSlmWorkItems;
      cfg.num_groups = static_cast<uint32_t>(
          (prob.M + cfg.rows_per_group - 1) / cfg.rows_per_group);
      cfg.slm_stride_elems =
          static_cast<uint32_t>(inner_slm_sg_stride_elems(prob));
      cfg.slm_swizzle_mask = inner_slm_swizzle_mask(prob.R, prob.in_elem_size);
      cfg.slm_bytes = inner_slm_bytes(prob);
      break;
    }

    case ReductionSchedule::InnerRowSubgroup: {
      cfg.wg_size = kInnerSgWorkItems;
      // Scale rows_per_group down when total_rows is moderate so we keep high
      // work-group parallelism across Xe-cores instead of concentrating rows
      // in too few groups.
      const uint64_t total_rows = static_cast<uint64_t>(prob.num_outputs);
      constexpr uint32_t kSgsPerWg = kInnerSgWorkItems / kReduceSubGroupSize;
      cfg.rows_per_group =
          (total_rows >= static_cast<uint64_t>(kInnerSgRowsPerGroup) * 128)
          ? kInnerSgRowsPerGroup
          : kSgsPerWg;
      cfg.num_groups = static_cast<uint32_t>(
          (total_rows + cfg.rows_per_group - 1) / cfg.rows_per_group);
      cfg.slm_bytes = 0;
      break;
    }

    case ReductionSchedule::OuterAlignedV1:
    case ReductionSchedule::OuterAlignedV4: {
      cfg.vec_size = (schedule == ReductionSchedule::OuterAlignedV4) ? 4 : 1;
      cfg.wg_size = kOuterAlignedWorkItems;
      const uint64_t k_vecs = static_cast<uint64_t>(prob.K / cfg.vec_size);
      const uint64_t total_vecs = static_cast<uint64_t>(prob.num_batches) *
          static_cast<uint64_t>(prob.M) * k_vecs;
      cfg.num_groups =
          static_cast<uint32_t>((total_vecs + cfg.wg_size - 1) / cfg.wg_size);
      cfg.slm_bytes = 0;
      break;
    }

    case ReductionSchedule::OuterTransposedSLM: {
      cfg.tile_m = kTransposeTileM;
      cfg.tile_k = kTransposeTileK;
      cfg.row_tiles = static_cast<uint32_t>(
          (prob.M + kTransposeTileM - 1) / kTransposeTileM);
      cfg.col_tiles = static_cast<uint32_t>(
          (prob.K + kTransposeTileK - 1) / kTransposeTileK);
      const uint64_t total_tiles = static_cast<uint64_t>(prob.num_batches) *
          cfg.row_tiles * cfg.col_tiles;
      cfg.num_groups = static_cast<uint32_t>(total_tiles);
      // Use 8 subgroups (256 WIs) per tile when 4 subgroups would under-fill
      // device resident subgroups, and 4 subgroups (128 WIs) when tiles already
      // saturate the device (smaller barrier footprint and better WG overlap).
      constexpr uint32_t kBaseSubGroups =
          kTransposeWorkItems / kReduceSubGroupSize;
      const bool use_256 =
          (total_tiles * kBaseSubGroups < device.resident_subgroups()) &&
          (device.max_work_group_size >= 256);
      cfg.wg_size = use_256 ? 256u : kTransposeWorkItems;
      cfg.slm_bytes = transpose_slm_bytes(prob);
      break;
    }

    case ReductionSchedule::Generic:
      break;
  }
  return cfg;
}

} // namespace at::native::xpu::detail
