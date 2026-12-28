/*
 * Copyright 2020-2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 */

#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/AccumulateType.h>
#include <ATen/Dispatch.h>
#include <ATen/NumericUtils.h>
#include <ATen/ceil_div.h>
#include <ATen/native/CanUse32BitIndexMath.h>
#include <ATen/native/TensorIterator.h>
#include <ATen/native/xpu/sycl/IntegerDivider.h>
#include <ATen/native/xpu/sycl/KernelUtils.h>
#include <ATen/native/xpu/sycl/Loops.h>
#include <ATen/native/xpu/sycl/MemoryAccessUtils.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/util/accumulate.h>
#include <comm/SYCLContext.h>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/_softmax_backward_data.h>
#include <ATen/ops/empty_like.h>
#include <ATen/ops/empty_like_native.h>
#include <ATen/ops/softmax.h>
#endif

#include <ATen/native/xpu/sycl/SoftMaxKernels.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace at {
namespace native {
namespace xpu {

namespace impl {

#define MIN_WG_NUM 32768
#define SIMD32 32
#define SIMD16 16

template <
    int SIMD,
    typename accscalar_t,
    typename reduce_op,
    typename item_t,
    typename local_shared_t>
static inline void softmax_group_reduce(
    item_t item,
    int lid_row,
    int sub_group_num,
    accscalar_t& val,
    accscalar_t init,
    const local_shared_t& local_data,
    reduce_op bin_op) {
  auto sg = item.get_sub_group();

  // dynamic get SIMD width result in big performance drop
  // uint32_t SIMD = sg.get_local_range()[0];
#pragma unroll
  for (int i = 1; i < SIMD; i <<= 1) {
    val = bin_op(
        val, static_cast<accscalar_t>(sycl::shift_group_left(sg, val, i)));
  }
  if (sub_group_num == 1) {
    val = sycl::group_broadcast(sg, val, 0);
    return;
  }
  uint32_t sg_local_id = sg.get_local_linear_id();
  uint32_t sg_id = sg.get_group_linear_id();
  // reduce internal each subgroup, each subgroup will generate one result
  // there are WGroupSize/subGroupSize elements after this step
  int idx = sg_id - (lid_row * sub_group_num);
  if (sg_local_id == 0) {
    local_data[lid_row][idx] = val;
  }
  sycl::group_barrier(item.get_group());

  // use one subgroup to reduce WGroupSize/subGroupSize elements
  // into the final result
  if (idx == 0) {
    val = init;
    if (sg_local_id < sub_group_num) {
      val = accscalar_t(local_data[lid_row][sg_local_id]);
    }
    for (int i = sg_local_id + SIMD; i < sub_group_num; i += SIMD) {
      val = bin_op(val, static_cast<accscalar_t>(local_data[lid_row][i]));
    }
#pragma unroll
    for (int i = 1; i < SIMD; i <<= 1) {
      val = bin_op(
          val, static_cast<accscalar_t>(sycl::shift_group_left(sg, val, i)));
      if (i >= ((sub_group_num + 1) >> 1))
        break;
    }

    // the 0th WI (the 0th WI in the 0th sub_group) generate the final result
    if (sg_local_id == 0) {
      local_data[lid_row][0] = val;
    }
  }

  sycl::group_barrier(item.get_group());
  val = local_data[lid_row][0];
}

template <
    int vec_size,
    typename accscalar_t,
    typename reduce_op,
    typename item_t,
    typename local_shared_t>
static inline void softmax_group_reduce_spatial(
    item_t item,
    accscalar_t input[vec_size],
    const local_shared_t& local_data,
    int block_row,
    reduce_op bin_op) {
  auto local_row_id = item.get_local_id(1);
  auto local_col_id = item.get_local_id(2);

#pragma unroll(vec_size)
  for (int j = 0; j < vec_size; ++j) {
    local_data[local_row_id][local_col_id][j] = input[j];
  }
  sycl::group_barrier(item.get_group());

  int k = 1;
  while (k < block_row) {
    if (local_row_id % (k << 1) == 0 && local_row_id + k < block_row)
#pragma unroll(vec_size)
      for (int j = 0; j < vec_size; ++j) {
        local_data[local_row_id][local_col_id][j] = bin_op(
            local_data[local_row_id][local_col_id][j],
            local_data[local_row_id + k][local_col_id][j]);
      }
    k *= 2;
    sycl::group_barrier(item.get_group());
  }
}

template <int SIMD, int vec_size, int NUM, class KernelClass>
static inline int get_wgroup_size(
    uint64_t dim_size,
    int outer_size,
    int& sub_group_num,
    int& range,
    int& global_size_row,
    int& local_size_row,
    int& local_size_col) {
  int maxWGSize = at::xpu::getKernelMaxWorkGroupSize<KernelClass>();

  int local_size = (dim_size + NUM * vec_size - 1) / (NUM * vec_size);
  local_size = std::min(local_size, maxWGSize);
  // select the local_size_col to cover the dim_size
  sub_group_num = (local_size + SIMD - 1) / SIMD;
  local_size_col = sub_group_num * SIMD;
  // if one workitem [NUM][vec_size] can cover the dim_size number of elements
  // local_size_col will be 1
  if (dim_size <= vec_size * NUM) {
    local_size_col = 1;
    local_size_row = SIMD;
    global_size_row = (outer_size + local_size_row - 1) / local_size_row;
    return maxWGSize;
  }

  // if outer_size is too large and local_size_col is small,
  // then use one workgroup to handle multi rows (dim_size)
  local_size_row = 1;
  global_size_row = outer_size;
  while ((global_size_row >> 1) > MIN_WG_NUM &&
         (local_size_row << 1) * local_size_col <= maxWGSize &&
         !(global_size_row % 2)) {
    global_size_row = global_size_row >> 1;
    local_size_row = local_size_row << 1;
  }

  // compute the reduce range
  range = SIMD;
  while (sub_group_num <= (range >> 1)) {
    range = range >> 1;
  }

  return maxWGSize;
}

// this method help to divide the computation resource for spatial_softmax
template <int vec_size, class KernelClass>
static inline void get_wgroup_size_spatial(
    int64_t bs,
    int64_t dim_size,
    int64_t inner_size,
    int& GroupSize,
    int& GroupRow) {
  int maxWGSize = at::xpu::getKernelMaxWorkGroupSize<KernelClass>();
  int total_resource = at::xpu::getDeviceMaxWorkItems();

  // set the GroupSize smaller to ensure larger group number
  // smaller GroupSize is friendly to the tail case
  int64_t group_size = at::ceil_div<int64_t>(inner_size, vec_size);
  GroupSize = static_cast<int>(std::min<int64_t>(group_size, SIMD32));
  auto local_group_num = (inner_size + GroupSize - 1) / GroupSize;

  // enlarge the GroupRow to occupy all the computation resource
  GroupRow = 1;
  while (bs * GroupRow * local_group_num * GroupSize <
         total_resource * vec_size) {
    GroupRow = GroupRow << 1;
    if (GroupRow * SIMD32 == maxWGSize)
      break;
  }
  GroupRow = static_cast<int>(std::min<int64_t>(GroupRow, dim_size));
}

template <
    int INNER_LOOP,
    int vec_size,
    int SIMD,
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    typename IndexType,
    bool LogSoftMax,
    int outer_loop,
    bool is_masked,
    typename calc_t,
    typename vec_t,
    bool is_safe_softmax,
    bool is_same_dtype>
struct DispatchSoftmaxForwardKernelFunctor
    : public __SYCL_KER_CONFIG_CONVENTION__ {
  SYCL_REQD_SUB_GROUP_SIZE(SIMD) void operator()(sycl::nd_item<1> item) const {
    if (local_size_ == 1 && item.get_global_id(0) >= outer_size_)
      return;

    uint32_t lid_row = 0;
    uint32_t lid_col = item.get_local_id(0);
    uint32_t group_offset = item.get_group(0) * dim_size_;
    if (local_size_row_ != 1) {
      lid_row = item.get_local_id(0) / local_size_;
      lid_col = item.get_local_id(0) % local_size_;
      group_offset =
          (item.get_group(0) * local_size_row_ + lid_row) * dim_size_;
    }
    vec_t reg_in[outer_loop];
    vec_t reg_mask[outer_loop];
    auto lid_offset = lid_col * vec_size;
    auto local_stride = local_size_ * vec_size;

    // load data and get max value
    accscalar_t max_value = std::numeric_limits<accscalar_t>::lowest();
#pragma unroll(outer_loop)
    for (int i = 0; i < outer_loop; ++i) {
      auto index = i * local_stride + lid_offset;
      if (index >= dim_size_)
        break;

      reg_in[i] =
          *(reinterpret_cast<const vec_t*>(in_data_ + group_offset + index));
      if constexpr (is_masked) {
        auto vec_offset = group_offset + index;
#pragma unroll(vec_size)
        for (int j = 0; j < vec_size; ++j) {
          auto linear_idx = vec_offset + j;
          auto mask_offset = input_calc_.get(linear_idx)[1];
          reg_mask[i][j] = mask_data_[mask_offset];
        }
      }
#pragma unroll(vec_size)
      for (int j = 0; j < vec_size; ++j) {
        if constexpr (is_masked) {
          if (reg_mask[i][j]) {
            reg_in[i][j] = neginf_;
          }
        }
        max_value = std::max(max_value, accscalar_t(reg_in[i][j]));
      }
    }
    if (local_size_ > 1) {
      softmax_group_reduce<SIMD, accscalar_t>(
          item,
          lid_row,
          sub_group_num_,
          max_value,
          std::numeric_limits<accscalar_t>::lowest(),
          local_max_,
          [](accscalar_t a, accscalar_t b) { return std::max(a, b); });
    }

    // get sum value
    accscalar_t sum_value = 0;
#pragma unroll(outer_loop)
    for (int i = 0;
         i < outer_loop && ((i * local_stride + lid_offset) < dim_size_);
         ++i) {
#pragma unroll(vec_size)
      for (int j = 0; j < vec_size; ++j) {
        sum_value += sycl::exp(reg_in[i][j] - max_value);
      }
    }
    if (local_size_ > 1) {
      softmax_group_reduce<SIMD, accscalar_t>(
          item,
          lid_row,
          sub_group_num_,
          sum_value,
          accscalar_t(0),
          local_sum_,
          [](accscalar_t a, accscalar_t b) { return a + b; });
    }
    if constexpr (LogSoftMax)
      sum_value = sycl::log(sum_value);
    else if (sum_value != 0)
      sum_value = accscalar_t(1) / sum_value;

      // The max reduce can drop a NaN, so max_value == lowest() alone does not
      // mean the row was fully masked; sum_value still carries the NaN.

      // update result
#pragma unroll(outer_loop)
    for (int i = 0; i < outer_loop; ++i) {
      auto index = i * local_stride + lid_offset;
      if (index >= dim_size_)
        break;
      outscalar_t* out_data_point = out_data_ + group_offset + index;

#pragma unroll(vec_size)
      for (int j = 0; j < vec_size; ++j) {
        if constexpr (is_same_dtype) {
          if constexpr (LogSoftMax) {
            reg_in[i][j] =
                static_cast<outscalar_t>(reg_in[i][j] - max_value - sum_value);
          } else if (
              is_safe_softmax &&
              max_value == std::numeric_limits<accscalar_t>::lowest() &&
              !at::_isnan(sum_value)) {
            reg_in[i][j] = static_cast<outscalar_t>(0);
          } else if (sum_value == 0) {
            reg_in[i][j] = nan_;
          } else {
            reg_in[i][j] = static_cast<outscalar_t>(
                sycl::exp(reg_in[i][j] - max_value) * sum_value);
          }
        } else {
          if constexpr (LogSoftMax) {
            out_data_point[j] =
                static_cast<outscalar_t>(reg_in[i][j] - max_value - sum_value);
          } else if (
              is_safe_softmax &&
              max_value == std::numeric_limits<accscalar_t>::lowest() &&
              !at::_isnan(sum_value)) {
            out_data_point[j] = static_cast<outscalar_t>(0);
          } else if (sum_value == 0) {
            out_data_point[j] = static_cast<outscalar_t>(nan_);
          } else {
            out_data_point[j] = static_cast<outscalar_t>(
                sycl::exp(reg_in[i][j] - max_value) * sum_value);
          }
        }
      }
      if constexpr (is_same_dtype)
        *(reinterpret_cast<vec_t*>(out_data_ + group_offset + index)) =
            reg_in[i];
    }
  }

  void sycl_ker_config_convention(sycl::handler& cgh) {
    local_max_ = sycl_local_acc_t<accscalar_t, 2>(
        sycl::range<2>{(size_t)local_size_row_, (size_t)sub_group_num_}, cgh);
    local_sum_ = sycl_local_acc_t<accscalar_t, 2>(
        sycl::range<2>{(size_t)local_size_row_, (size_t)sub_group_num_}, cgh);
  }

  DispatchSoftmaxForwardKernelFunctor(
      const inscalar_t* in_data,
      outscalar_t* out_data,
      int dim_size,
      int outer_size,
      const bool* mask_data,
      calc_t input_calc,
      int sub_group_num,
      int global_size_row,
      int local_size_row,
      int range,
      int local_size,
      accscalar_t neginf,
      accscalar_t nan)
      : in_data_(in_data),
        out_data_(out_data),
        dim_size_(dim_size),
        outer_size_(outer_size),
        mask_data_(mask_data),
        input_calc_(input_calc),
        sub_group_num_(sub_group_num),
        global_size_row_(global_size_row),
        local_size_row_(local_size_row),
        range_(range),
        local_size_(local_size),
        neginf_(neginf),
        nan_(nan) {}

 private:
  const inscalar_t* in_data_;
  outscalar_t* out_data_;
  int dim_size_;
  int outer_size_;
  const bool* mask_data_;
  calc_t input_calc_;
  int sub_group_num_;
  int global_size_row_;
  int local_size_row_;
  int range_;
  int local_size_;
  accscalar_t neginf_;
  accscalar_t nan_;
  sycl_local_acc_t<accscalar_t, 2> local_max_;
  sycl_local_acc_t<accscalar_t, 2> local_sum_;
};

// replace std::nullptr_t to avoid kernel name in std namespace
struct DummyFunctor {};

template <
    int INNER_LOOP,
    int vec_size,
    int SIMD,
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    typename IndexType,
    bool LogSoftMax,
    int outer_loop,
    bool is_masked = false,
    typename calc_t = decltype(nullptr),
    bool is_safe_softmax = false,
    bool is_same_dtype = false>
bool dispatch_softmax_forward_kernel(
    const inscalar_t* in_data,
    outscalar_t* out_data,
    int dim_size,
    int outer_size,
    const bool* mask_data = nullptr,
    calc_t input_calc = nullptr) {
  using vec_t = at::native::memory::aligned_vector<inscalar_t, vec_size>;

  accscalar_t neginf = -std::numeric_limits<accscalar_t>::infinity();
  accscalar_t nan = std::numeric_limits<accscalar_t>::quiet_NaN();

  if constexpr (is_masked) {
    using KernelClass = DispatchSoftmaxForwardKernelFunctor<
        INNER_LOOP,
        vec_size,
        SIMD,
        inscalar_t,
        outscalar_t,
        accscalar_t,
        IndexType,
        LogSoftMax,
        outer_loop,
        is_masked,
        calc_t,
        vec_t,
        /*is_safe_softmax = */ false,
        is_same_dtype>;

    int sub_group_num, global_size_row, local_size_row, range, local_size;
    int max_group_size =
        get_wgroup_size<SIMD, vec_size, outer_loop, KernelClass>(
            dim_size,
            outer_size,
            sub_group_num,
            range,
            global_size_row,
            local_size_row,
            local_size);

    if (max_group_size * INNER_LOOP < dim_size) {
      return false;
    }

    int64_t local_range{local_size_row * local_size};
    int64_t global_range{global_size_row * local_size_row * local_size};

    auto kfn = KernelClass(
        in_data,
        out_data,
        dim_size,
        outer_size,
        mask_data,
        input_calc,
        sub_group_num,
        global_size_row,
        local_size_row,
        range,
        local_size,
        neginf,
        nan);
    sycl_kernel_submit(global_range, local_range, getCurrentXPUStream(), kfn);
  } else {
    DummyFunctor dummy;
    using KernelClass = DispatchSoftmaxForwardKernelFunctor<
        INNER_LOOP,
        vec_size,
        SIMD,
        inscalar_t,
        outscalar_t,
        accscalar_t,
        IndexType,
        LogSoftMax,
        outer_loop,
        is_masked,
        DummyFunctor,
        vec_t,
        is_safe_softmax,
        is_same_dtype>;
    int sub_group_num, global_size_row, local_size_row, range, local_size;
    int max_group_size =
        get_wgroup_size<SIMD, vec_size, outer_loop, KernelClass>(
            dim_size,
            outer_size,
            sub_group_num,
            range,
            global_size_row,
            local_size_row,
            local_size);

    if (max_group_size * INNER_LOOP < dim_size) {
      return false;
    }

    int64_t local_range{local_size_row * local_size};
    int64_t global_range{global_size_row * local_size_row * local_size};

    auto kfn = KernelClass(
        in_data,
        out_data,
        dim_size,
        outer_size,
        mask_data,
        dummy,
        sub_group_num,
        global_size_row,
        local_size_row,
        range,
        local_size,
        neginf,
        nan);
    sycl_kernel_submit(global_range, local_range, getCurrentXPUStream(), kfn);
  }
  return true;
}

template <
    int vec_size,
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    typename IndexType,
    bool LogSoftMax,
    typename vec_t,
    int align_bytes,
    bool is_safe_softmax>
struct SoftmaxForwardKernelFunctor {
  void operator()(sycl::nd_item<1> item) const {
    IndexType local_id = item.get_local_id(0);
    auto group_offset = item.get_group(0) * dim_size_;
    int start = ((uint64_t)(in_data_ + group_offset)) % align_bytes /
        sizeof(inscalar_t);
    IndexType loops_end = (dim_size_ + start + vec_size - 1) / vec_size;

    // get max value
    auto max_value = std::numeric_limits<accscalar_t>::lowest();
    for (int i = local_id; i < loops_end; i += local_size_) {
      vec_t in_val = *(reinterpret_cast<const vec_t*>(
          in_data_ + group_offset - start + i * vec_size));
#pragma unroll(vec_size)
      for (IndexType j = 0; j < vec_size; ++j) {
        IndexType linear_idx = i * vec_size + j - start;
        if (linear_idx >= 0 && linear_idx < dim_size_) {
          inscalar_t in_value = in_val[j];
          max_value = std::max(accscalar_t(in_value), max_value);
        }
      }
    }
    max_value = sycl::reduce_over_group(
        item.get_group(), max_value, sycl::maximum<accscalar_t>());

    // get sum value
    auto sum_value = accscalar_t(0);
    for (IndexType i = local_id; i < loops_end; i += local_size_) {
      vec_t in_val = *(reinterpret_cast<const vec_t*>(
          in_data_ + group_offset - start + i * vec_size));
#pragma unroll(vec_size)
      for (int j = 0; j < vec_size; ++j) {
        IndexType linear_idx = i * vec_size + j - start;
        if (linear_idx >= 0 && linear_idx < dim_size_)
          sum_value += sycl::exp(accscalar_t(in_val[j]) - max_value);
      }
    }
    sum_value = sycl::reduce_over_group(
        item.get_group(), sum_value, sycl::plus<accscalar_t>());
    if constexpr (LogSoftMax)
      sum_value = sycl::log(sum_value);
    else
      sum_value = accscalar_t(1) / sum_value;

    // The max reduce can drop a NaN, so max_value == lowest() alone does not
    // mean the row was fully masked; sum_value still carries the NaN.

    // update result
    constexpr int out_vec_size = align_bytes / sizeof(outscalar_t);
    using out_vec_t =
        at::native::memory::aligned_vector<outscalar_t, out_vec_size>;
    constexpr int store_rounds = vec_size / out_vec_size;
    static_assert(
        store_rounds >= 1 && vec_size == out_vec_size * store_rounds,
        "vec_size must be a multiple of out_vec_size");
    bool can_vec_store =
        ((uint64_t)(out_data_ + group_offset - start)) % align_bytes == 0;

    for (IndexType i = local_id; i < loops_end; i += local_size_) {
      auto remaining = dim_size_ + start - i * vec_size;
      if ((start > 0 && i == 0) || (remaining < vec_size)) {
#pragma unroll(vec_size)
        for (int j = 0; j < vec_size; ++j) {
          IndexType linear_idx = i * vec_size + j - start;
          if (linear_idx >= 0 && linear_idx < dim_size_) {
            if constexpr (LogSoftMax)
              out_data_[group_offset + linear_idx] = static_cast<outscalar_t>(
                  in_data_[group_offset + linear_idx] - max_value - sum_value);
            else if (
                is_safe_softmax &&
                max_value == std::numeric_limits<accscalar_t>::lowest() &&
                !at::_isnan(sum_value))
              out_data_[group_offset + linear_idx] =
                  static_cast<outscalar_t>(0);
            else
              out_data_[group_offset + linear_idx] = static_cast<outscalar_t>(
                  sycl::exp(in_data_[group_offset + linear_idx] - max_value) *
                  sum_value);
          }
        }
      } else {
        vec_t in_val = *(reinterpret_cast<const vec_t*>(
            in_data_ + group_offset - start + i * vec_size));
        outscalar_t results[vec_size];
#pragma unroll(vec_size)
        for (int j = 0; j < vec_size; ++j) {
          if constexpr (LogSoftMax)
            results[j] =
                static_cast<outscalar_t>(in_val[j] - max_value - sum_value);
          else if (
              is_safe_softmax &&
              max_value == std::numeric_limits<accscalar_t>::lowest() &&
              !at::_isnan(sum_value))
            results[j] = static_cast<outscalar_t>(0);
          else
            results[j] = static_cast<outscalar_t>(
                sycl::exp(in_val[j] - max_value) * sum_value);
        }
        if (can_vec_store) {
#pragma unroll(store_rounds)
          for (int r = 0; r < store_rounds; ++r) {
            *(reinterpret_cast<out_vec_t*>(
                out_data_ + group_offset - start + i * vec_size +
                r * out_vec_size)) =
                *(reinterpret_cast<out_vec_t*>(&results[r * out_vec_size]));
          }
        } else {
#pragma unroll(vec_size)
          for (int j = 0; j < vec_size; ++j) {
            out_data_[group_offset + i * vec_size + j - start] = results[j];
          }
        }
      }
    }
  }
  SoftmaxForwardKernelFunctor(
      const inscalar_t* in_data,
      outscalar_t* out_data,
      int dim_size,
      int outer_size,
      int local_size)
      : in_data_(in_data),
        out_data_(out_data),
        dim_size_(dim_size),
        outer_size_(outer_size),
        local_size_(local_size) {}

 private:
  const inscalar_t* in_data_;
  outscalar_t* out_data_;
  int dim_size_;
  int outer_size_;
  int local_size_;
};

template <
    int vec_size,
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    typename IndexType,
    bool LogSoftMax,
    bool is_safe_softmax,
    bool is_same_dtype> // to be supported
void softmax_forward_kernel(
    const inscalar_t* in_data,
    outscalar_t* out_data,
    int dim_size,
    int64_t outer_size) {
  using vec_t = at::native::memory::aligned_vector<inscalar_t, vec_size>;
  constexpr int align_bytes = alignof(vec_t);
  using KernelClass = SoftmaxForwardKernelFunctor<
      vec_size,
      inscalar_t,
      outscalar_t,
      accscalar_t,
      IndexType,
      LogSoftMax,
      vec_t,
      align_bytes,
      is_safe_softmax>;

  int local_size = std::min(
      (dim_size + vec_size - 1) / vec_size,
      int(at::xpu::getKernelMaxWorkGroupSize<KernelClass>()));
  int64_t local_range{local_size};
  int64_t global_range{local_size * outer_size};

  auto kfn = KernelClass(in_data, out_data, dim_size, outer_size, local_size);

  sycl_kernel_submit(global_range, local_range, getCurrentXPUStream(), kfn);
}

template <
    int vec_size,
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    typename IndexType,
    bool LogSoftMax,
    typename vec_t,
    bool is_safe_softmax,
    bool is_same_dtype>
struct SpatialSoftmaxForwardKernelFunctor
    : public __SYCL_KER_CONFIG_CONVENTION__ {
  void operator()(sycl::nd_item<3> item) const {
    IndexType global_col = item.get_global_id(2);
    IndexType local_row_id = item.get_local_id(1);
    IndexType local_col_id = item.get_local_id(2);

    auto group_offset = item.get_global_id(0) * dim_size_ * inner_size_;

    // get max value
    accscalar_t max_value[vec_size];
    auto offset = local_row_id * inner_size_ + global_col * vec_size;
    vec_t value =
        *(reinterpret_cast<const vec_t*>(in_data_ + group_offset + offset));
#pragma unroll(vec_size)
    for (int j = 0; j < vec_size; ++j) {
      max_value[j] = accscalar_t(value[j]);
    }
    for (IndexType i = local_row_id + block_row_; i < dim_size_;
         i += block_row_) {
      offset = i * inner_size_ + global_col * vec_size;
      value =
          *(reinterpret_cast<const vec_t*>(in_data_ + group_offset + offset));
#pragma unroll(vec_size)
      for (int j = 0; j < vec_size; ++j) {
        max_value[j] = std::max(max_value[j], accscalar_t(value[j]));
      }
    }
    if (block_row_ > 1) {
      softmax_group_reduce_spatial<vec_size, accscalar_t>(
          item,
          max_value,
          local_data_,
          block_row_,
          [](accscalar_t a, accscalar_t b) { return std::max(a, b); });
#pragma unroll(vec_size)
      for (int j = 0; j < vec_size; ++j) {
        max_value[j] = local_data_[0][local_col_id][j];
      }
      sycl::group_barrier(item.get_group());
    }

    // get sum value
    accscalar_t sum_value[vec_size];
    offset = local_row_id * inner_size_ + global_col * vec_size;
    value = *(reinterpret_cast<const vec_t*>(in_data_ + group_offset + offset));
#pragma unroll(vec_size)
    for (int j = 0; j < vec_size; ++j) {
      sum_value[j] = sycl::exp(value[j] - max_value[j]);
    }
    for (IndexType i = local_row_id + block_row_; i < dim_size_;
         i += block_row_) {
      offset = i * inner_size_ + global_col * vec_size;
      value =
          *(reinterpret_cast<const vec_t*>(in_data_ + group_offset + offset));
#pragma unroll(vec_size)
      for (int j = 0; j < vec_size; ++j) {
        sum_value[j] += sycl::exp(value[j] - max_value[j]);
      }
    }
    if (block_row_ > 1) {
      softmax_group_reduce_spatial<vec_size, accscalar_t>(
          item,
          sum_value,
          local_data_,
          block_row_,
          [](accscalar_t a, accscalar_t b) { return a + b; });
#pragma unroll(vec_size)
      for (int j = 0; j < vec_size; ++j) {
        if constexpr (LogSoftMax)
          sum_value[j] = sycl::log(local_data_[0][local_col_id][j]);
        else
          sum_value[j] = accscalar_t(1) / local_data_[0][local_col_id][j];
      }
    } else {
#pragma unroll(vec_size)
      for (int j = 0; j < vec_size; ++j) {
        if constexpr (LogSoftMax)
          sum_value[j] = sycl::log(sum_value[j]);
        else
          sum_value[j] = accscalar_t(1) / sum_value[j];
      }
    }

    // update result
    if (global_col * vec_size < inner_size_) {
      for (IndexType i = local_row_id; i < dim_size_; i += block_row_) {
        auto offset = i * inner_size_ + global_col * vec_size;
        vec_t in_val =
            *(reinterpret_cast<const vec_t*>(in_data_ + group_offset + offset));
        outscalar_t* out_data_point = out_data_ + group_offset + offset;
#pragma unroll(vec_size)
        for (int j = 0; j < vec_size; ++j) {
          if constexpr (is_same_dtype) {
            if constexpr (LogSoftMax)
              in_val[j] = static_cast<inscalar_t>(
                  in_val[j] - max_value[j] - sum_value[j]);
            else if (
                is_safe_softmax &&
                max_value[j] == -std::numeric_limits<inscalar_t>::infinity())
              in_val[j] = static_cast<inscalar_t>(0);
            else
              in_val[j] = static_cast<inscalar_t>(
                  sycl::exp(in_val[j] - max_value[j]) * sum_value[j]);
          } else {
            if constexpr (LogSoftMax)
              out_data_point[j] = static_cast<outscalar_t>(
                  in_val[j] - max_value[j] - sum_value[j]);
            else if (
                is_safe_softmax &&
                max_value[j] == -std::numeric_limits<outscalar_t>::infinity())
              out_data_point[j] = static_cast<outscalar_t>(0);
            else
              out_data_point[j] = static_cast<outscalar_t>(
                  sycl::exp(in_val[j] - max_value[j]) * sum_value[j]);
          }
        }
        if constexpr (is_same_dtype)
          *(reinterpret_cast<vec_t*>(out_data_ + group_offset + offset)) =
              in_val;
      }
    }
  }

  void sycl_ker_config_convention(sycl::handler& cgh) {
    local_data_ = sycl_local_acc_t<accscalar_t, 3>(
        sycl::range<3>{
            (size_t)block_row_, (size_t)local_size_, (size_t)vec_size},
        cgh);
  }

  SpatialSoftmaxForwardKernelFunctor(
      const inscalar_t* in_data,
      outscalar_t* out_data,
      IndexType dim_size,
      IndexType inner_size,
      IndexType outer_size,
      int local_size,
      int block_row,
      int64_t group_num)
      : in_data_(in_data),
        out_data_(out_data),
        dim_size_(dim_size),
        inner_size_(inner_size),
        outer_size_(outer_size),
        local_size_(local_size),
        block_row_(block_row),
        group_num_(group_num) {}

 private:
  const inscalar_t* in_data_;
  outscalar_t* out_data_;
  IndexType dim_size_;
  IndexType inner_size_;
  IndexType outer_size_;
  int local_size_;
  int block_row_;
  int64_t group_num_;
  sycl_local_acc_t<accscalar_t, 3> local_data_;
}; // namespace impl

template <
    int vec_size,
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    typename IndexType,
    bool LogSoftMax,
    bool is_safe_softmax,
    bool is_same_dtype>
void spatial_softmax_forward(
    const inscalar_t* in_data,
    outscalar_t* out_data,
    int64_t dim_size,
    int64_t inner_size,
    int64_t outer_size) {
  using vec_t = at::native::memory::aligned_vector<inscalar_t, vec_size>;
  using KernelClass = SpatialSoftmaxForwardKernelFunctor<
      vec_size,
      inscalar_t,
      outscalar_t,
      accscalar_t,
      IndexType,
      LogSoftMax,
      vec_t,
      is_safe_softmax,
      is_same_dtype>;

  int local_size, block_row;
  get_wgroup_size_spatial<vec_size, KernelClass>(
      outer_size, dim_size, inner_size, local_size, block_row);
  int64_t group_num = at::ceil_div<int64_t>(inner_size, local_size * vec_size);
  sycl::range<3> global_range{
      (size_t)outer_size, (size_t)block_row, (size_t)(group_num * local_size)};
  sycl::range<3> local_range{(size_t)1, (size_t)block_row, (size_t)local_size};

  auto kfn = SpatialSoftmaxForwardKernelFunctor<
      vec_size,
      inscalar_t,
      outscalar_t,
      accscalar_t,
      IndexType,
      LogSoftMax,
      vec_t,
      is_safe_softmax,
      is_same_dtype>(
      in_data,
      out_data,
      dim_size,
      inner_size,
      outer_size,
      local_size,
      block_row,
      group_num);
  sycl_kernel_submit(global_range, local_range, getCurrentXPUStream(), kfn);
}

template <
    int INNER_LOOP,
    int vec_size,
    int SIMD,
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    typename IndexType,
    bool LogSoftMax,
    bool is_masked,
    typename calc_t,
    typename vec_t,
    int NUM,
    bool is_same_dtype = false>
struct DispatchSoftmaxBackwardKernelFunctor
    : public __SYCL_KER_CONFIG_CONVENTION__ {
  SYCL_REQD_SUB_GROUP_SIZE(SIMD) void operator()(sycl::nd_item<1> item) const {
    if (local_size_ == 1 && item.get_global_id(0) >= outer_size_)
      return;

    uint32_t lid_row = item.get_local_id(0) / local_size_;
    uint32_t lid_col = item.get_local_id(0) % local_size_;
    uint32_t group_offset =
        (item.get_group(0) * local_size_row_ + lid_row) * dim_size_;

    // load data and get max value
    accscalar_t sum_value = accscalar_t(0);
    vec_t reg_out[NUM];
    vec_t reg_gradout[NUM];
#pragma unroll(NUM)
    for (int i = 0; i < NUM; ++i) {
      auto index = (lid_col + i * local_size_) * vec_size;
      if (index >= dim_size_)
        break;

      reg_out[i] =
          *(reinterpret_cast<const vec_t*>(output_ + group_offset + index));
      reg_gradout[i] =
          *(reinterpret_cast<const vec_t*>(gradOutput_ + group_offset + index));
      if constexpr (is_masked) {
        auto vec_offset = group_offset + index;
#pragma unroll(vec_size)
        for (int j = 0; j < vec_size; ++j) {
          auto linear_idx = vec_offset + j;
          auto mask_offset = input_calc_.get(linear_idx)[1];
          if (mask_data_[mask_offset]) {
            reg_out[i][j] = outscalar_t(0);
          }
        }
      }

#pragma unroll(vec_size)
      for (int j = 0; j < vec_size; ++j) {
        if constexpr (LogSoftMax) {
          sum_value += reg_gradout[i][j];
        } else {
          sum_value += reg_out[i][j] * reg_gradout[i][j];
        }
      }
    }
    if (local_size_ > 1) {
      softmax_group_reduce<SIMD, accscalar_t>(
          item,
          lid_row,
          sub_group_num_,
          sum_value,
          accscalar_t(0),
          local_sum_,
          [](accscalar_t a, accscalar_t b) { return a + b; });
    }
    // update result
#pragma unroll(NUM)
    for (int i = 0; i < NUM; ++i) {
      auto index = (lid_col + i * local_size_) * vec_size;
      if (index >= dim_size_)
        break;
      auto offset = group_offset + index;
#pragma unroll(vec_size)
      for (int j = 0; j < vec_size; ++j) {
        if constexpr (LogSoftMax) {
          auto exp_out = sycl::exp(static_cast<accscalar_t>(reg_out[i][j]));
          if constexpr (is_same_dtype) {
            reg_out[i][j] = static_cast<outscalar_t>(
                reg_gradout[i][j] - exp_out * sum_value);
          } else {
            gradInput_[offset + j] = static_cast<inscalar_t>(
                reg_gradout[i][j] - exp_out * sum_value);
          }
        } else {
          if constexpr (is_same_dtype) {
            reg_out[i][j] = static_cast<outscalar_t>(
                reg_out[i][j] * (reg_gradout[i][j] - sum_value));
          } else {
            gradInput_[offset + j] = static_cast<inscalar_t>(
                reg_out[i][j] * (reg_gradout[i][j] - sum_value));
          }
        }
      }
      if constexpr (is_same_dtype) {
        *(reinterpret_cast<vec_t*>(gradInput_ + group_offset + index)) =
            reg_out[i];
      }
    }
  }

  void sycl_ker_config_convention(sycl::handler& cgh) {
    local_sum_ = sycl_local_acc_t<accscalar_t, 2>(
        sycl::range<2>{(size_t)local_size_row_, (size_t)sub_group_num_}, cgh);
  }

  DispatchSoftmaxBackwardKernelFunctor(
      inscalar_t* gradInput,
      const outscalar_t* output,
      const outscalar_t* gradOutput,
      int dim_size,
      int outer_size,
      const bool* mask_data,
      calc_t input_calc,
      int sub_group_num,
      int global_size_row,
      int local_size_row,
      int range,
      int local_size)
      : gradInput_(gradInput),
        output_(output),
        gradOutput_(gradOutput),
        dim_size_(dim_size),
        outer_size_(outer_size),
        mask_data_(mask_data),
        input_calc_(input_calc),
        sub_group_num_(sub_group_num),
        global_size_row_(global_size_row),
        local_size_row_(local_size_row),
        range_(range),
        local_size_(local_size) {}

 private:
  inscalar_t* gradInput_;
  const outscalar_t* output_;
  const outscalar_t* gradOutput_;
  int dim_size_;
  int outer_size_;
  const bool* mask_data_;
  calc_t input_calc_;
  int sub_group_num_;
  int global_size_row_;
  int local_size_row_;
  int range_;
  int local_size_;
  sycl_local_acc_t<accscalar_t, 2> local_sum_;
};

template <
    int INNER_LOOP,
    int vec_size,
    int SIMD,
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    typename IndexType,
    bool LogSoftMax,
    bool is_masked = false,
    bool is_same_dtype = false,
    typename calc_t = decltype(nullptr)>
bool dispatch_softmax_backward_kernel(
    inscalar_t* gradInput,
    const outscalar_t* output,
    const outscalar_t* gradOutput,
    int dim_size,
    int outer_size,
    const bool* mask_data = nullptr,
    calc_t input_calc = nullptr) {
  using vec_t = at::native::memory::aligned_vector<outscalar_t, vec_size>;
  constexpr int NUM = INNER_LOOP / vec_size * (SIMD32 / SIMD);

  int sub_group_num, global_size_row, local_size_row, range, local_size;
  if constexpr (is_masked) {
    using KernelClass = DispatchSoftmaxBackwardKernelFunctor<
        INNER_LOOP,
        vec_size,
        SIMD,
        inscalar_t,
        outscalar_t,
        accscalar_t,
        IndexType,
        LogSoftMax,
        is_masked,
        calc_t,
        vec_t,
        NUM,
        is_same_dtype>;

    int max_group_size = get_wgroup_size<SIMD, vec_size, NUM, KernelClass>(
        dim_size,
        outer_size,
        sub_group_num,
        range,
        global_size_row,
        local_size_row,
        local_size);

    if (max_group_size * INNER_LOOP < dim_size) {
      return false;
    }

    auto kfn = KernelClass(
        gradInput,
        output,
        gradOutput,
        dim_size,
        outer_size,
        mask_data,
        input_calc,
        sub_group_num,
        global_size_row,
        local_size_row,
        range,
        local_size);

    int64_t local_range{local_size_row * local_size};
    int64_t global_range{global_size_row * local_size_row * local_size};

    sycl_kernel_submit(global_range, local_range, getCurrentXPUStream(), kfn);
  } else {
    DummyFunctor dummy;
    using KernelClass = DispatchSoftmaxBackwardKernelFunctor<
        INNER_LOOP,
        vec_size,
        SIMD,
        inscalar_t,
        outscalar_t,
        accscalar_t,
        IndexType,
        LogSoftMax,
        is_masked,
        DummyFunctor,
        vec_t,
        NUM,
        is_same_dtype>;

    int max_group_size = get_wgroup_size<SIMD, vec_size, NUM, KernelClass>(
        dim_size,
        outer_size,
        sub_group_num,
        range,
        global_size_row,
        local_size_row,
        local_size);

    if (max_group_size * INNER_LOOP < dim_size) {
      return false;
    }

    auto kfn = KernelClass(
        gradInput,
        output,
        gradOutput,
        dim_size,
        outer_size,
        mask_data,
        dummy,
        sub_group_num,
        global_size_row,
        local_size_row,
        range,
        local_size);

    int64_t local_range{local_size_row * local_size};
    int64_t global_range{global_size_row * local_size_row * local_size};

    sycl_kernel_submit(global_range, local_range, getCurrentXPUStream(), kfn);
  }

  return true;
}

template <
    int vec_size,
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    bool LogSoftMax,
    typename vec_t,
    int align_bytes,
    bool is_same_dtype>
struct SoftmaxBackwardKernelFunctor {
  void operator()(sycl::nd_item<1> item) const {
    int local_id = item.get_local_id(0);
    auto group_offset = item.get_group(0) * dim_size_;
    int start = ((uint64_t)(output_ + group_offset)) % align_bytes /
        sizeof(outscalar_t);
    int loops_end = (dim_size_ + start + vec_size - 1) / vec_size;

    vec_t* vec_gradin_data_ptr =
        reinterpret_cast<vec_t*>(gradInput_ + group_offset - start);
    const vec_t* vec_out_data_ptr =
        reinterpret_cast<const vec_t*>(output_ + group_offset - start);
    const vec_t* vec_gradout_data_ptr =
        reinterpret_cast<const vec_t*>(gradOutput_ + group_offset - start);

    // get sum value
    auto sum_value = accscalar_t(0);
    for (int i = local_id; i < loops_end; i += local_size_) {
      auto gradout_val = vec_gradout_data_ptr[i];
      if constexpr (LogSoftMax) {
#pragma unroll(vec_size)
        for (int j = 0; j < vec_size; ++j) {
          int64_t linear_idx = i * vec_size + j - start;
          if (linear_idx >= 0 && linear_idx < dim_size_) {
            sum_value += gradout_val[j];
          }
        }
      } else {
        vec_t out_val = vec_out_data_ptr[i];
#pragma unroll(vec_size)
        for (int j = 0; j < vec_size; ++j) {
          int64_t linear_idx = i * vec_size + j - start;
          if (linear_idx >= 0 && linear_idx < dim_size_) {
            sum_value += out_val[j] * gradout_val[j];
          }
        }
      }
    }
    sum_value = sycl::reduce_over_group(
        item.get_group(), sum_value, sycl::plus<accscalar_t>());

    // update result
    for (int i = local_id; i < loops_end; i += local_size_) {
      // handle the head and tail
      auto remaining = dim_size_ + start - i * vec_size;
      if ((start > 0 && i == 0) || (remaining < vec_size)) {
#pragma unroll(vec_size)
        for (int j = 0; j < vec_size; ++j) {
          auto linear_idx = i * vec_size + j - start;
          if (linear_idx >= 0 && linear_idx < dim_size_) {
            auto offset = group_offset + linear_idx;
            if constexpr (LogSoftMax) {
              auto exp_out =
                  sycl::exp(static_cast<accscalar_t>(output_[offset]));
              gradInput_[offset] = gradOutput_[offset] - exp_out * sum_value;
            } else {
              gradInput_[offset] =
                  output_[offset] * (gradOutput_[offset] - sum_value);
            }
          }
        }
      } else {
        vec_t grad_val = vec_gradout_data_ptr[i];
        vec_t out_val = vec_out_data_ptr[i];
#pragma unroll(vec_size)
        for (int j = 0; j < vec_size; ++j) {
          if constexpr (is_same_dtype) {
            if constexpr (LogSoftMax) {
              auto exp_out = sycl::exp(static_cast<accscalar_t>(out_val[j]));
              out_val[j] = grad_val[j] - exp_out * sum_value;
            } else {
              out_val[j] = out_val[j] * (grad_val[j] - sum_value);
            }
          } else {
            auto offset = group_offset - start + i * vec_size + j;
            if constexpr (LogSoftMax) {
              auto exp_out = sycl::exp(static_cast<accscalar_t>(out_val[j]));
              gradInput_[offset] = grad_val[j] - exp_out * sum_value;
            } else {
              gradInput_[offset] = out_val[j] * (grad_val[j] - sum_value);
            }
          }
        }
        if constexpr (is_same_dtype)
          vec_gradin_data_ptr[i] = out_val;
      }
    }
  }
  SoftmaxBackwardKernelFunctor(
      inscalar_t* gradInput,
      const outscalar_t* output,
      const outscalar_t* gradOutput,
      int dim_size,
      int outer_size,
      int local_size)
      : gradInput_(gradInput),
        output_(output),
        gradOutput_(gradOutput),
        dim_size_(dim_size),
        outer_size_(outer_size),
        local_size_(local_size) {}

 private:
  inscalar_t* gradInput_;
  const outscalar_t* output_;
  const outscalar_t* gradOutput_;
  int dim_size_;
  int outer_size_;
  int local_size_;
};

template <
    int vec_size,
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    bool LogSoftMax,
    bool is_same_dtype>
void softmax_backward_kernel(
    inscalar_t* gradInput,
    const outscalar_t* output,
    const outscalar_t* gradOutput,
    int64_t dim_size,
    int64_t outer_size) {
  using vec_t = at::native::memory::aligned_vector<outscalar_t, vec_size>;
  constexpr int align_bytes = alignof(vec_t);
  using KernelClass = SoftmaxBackwardKernelFunctor<
      vec_size,
      inscalar_t,
      outscalar_t,
      accscalar_t,
      LogSoftMax,
      vec_t,
      align_bytes,
      is_same_dtype>;

  int64_t local_size = std::min(
      (dim_size + vec_size - 1) / vec_size,
      int64_t(at::xpu::getKernelMaxWorkGroupSize<KernelClass>()));
  int64_t local_range{local_size};
  int64_t global_range{local_size * outer_size};

  auto kfn = KernelClass(
      gradInput, output, gradOutput, dim_size, outer_size, local_size);

  sycl_kernel_submit(global_range, local_range, getCurrentXPUStream(), kfn);
}

template <
    int vec_size,
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    typename IndexType,
    bool LogSoftMax,
    typename vec_t,
    bool is_same_dtype>
struct SpatialSoftmaxBackwardKernelFunctor
    : public __SYCL_KER_CONFIG_CONVENTION__ {
  void operator()(sycl::nd_item<3> item) const {
    IndexType global_col = item.get_global_id(2);
    IndexType local_row_id = item.get_local_id(1);
    IndexType local_col_id = item.get_local_id(2);

    IndexType group_offset = item.get_global_id(0) * dim_size_ * inner_size_;
    auto gradin_ptr = gradInput_ + group_offset;
    auto out_ptr = output_ + group_offset;
    auto gradout_ptr = gradOutput_ + group_offset;

    // get sum value
    accscalar_t sum_value[vec_size];
#pragma unroll(vec_size)
    for (int j = 0; j < vec_size; ++j)
      sum_value[j] = accscalar_t(0);

    for (IndexType i = local_row_id; i < dim_size_; i += block_row_) {
      auto offset = i * inner_size_ + global_col * vec_size;
      vec_t gradout_val =
          *(reinterpret_cast<const vec_t*>(gradout_ptr + offset));
      if constexpr (LogSoftMax) {
#pragma unroll(vec_size)
        for (int j = 0; j < vec_size; ++j)
          sum_value[j] += gradout_val[j];
      } else {
        vec_t out_val = *(reinterpret_cast<const vec_t*>(out_ptr + offset));
#pragma unroll(vec_size)
        for (int j = 0; j < vec_size; ++j)
          sum_value[j] += accscalar_t(gradout_val[j]) * out_val[j];
      }
    }
    if (block_row_ > 1) {
      softmax_group_reduce_spatial<vec_size, accscalar_t>(
          item,
          sum_value,
          local_data_,
          block_row_,
          [](accscalar_t a, accscalar_t b) { return a + b; });
#pragma unroll(vec_size)
      for (int j = 0; j < vec_size; ++j) {
        sum_value[j] = local_data_[0][local_col_id][j];
      }
    }

    // update result
    if (global_col * vec_size < inner_size_) {
      for (IndexType i = local_row_id; i < dim_size_; i += block_row_) {
        auto offset = i * inner_size_ + global_col * vec_size;
        vec_t out_val = *(reinterpret_cast<const vec_t*>(out_ptr + offset));
        vec_t gradout_val =
            *(reinterpret_cast<const vec_t*>(gradout_ptr + offset));
#pragma unroll(vec_size)
        for (int j = 0; j < vec_size; ++j) {
          if constexpr (is_same_dtype) {
            if constexpr (LogSoftMax) {
              auto exp_out = sycl::exp(static_cast<accscalar_t>(out_val[j]));
              out_val[j] = static_cast<outscalar_t>(
                  gradout_val[j] - exp_out * sum_value[j]);
            } else {
              out_val[j] = static_cast<outscalar_t>(
                  out_val[j] * (gradout_val[j] - sum_value[j]));
            }
          } else {
            if constexpr (LogSoftMax) {
              auto exp_out = sycl::exp(static_cast<accscalar_t>(out_val[j]));
              gradin_ptr[offset + j] = static_cast<inscalar_t>(
                  gradout_val[j] - exp_out * sum_value[j]);
            } else {
              gradin_ptr[offset + j] = static_cast<inscalar_t>(
                  out_val[j] * (gradout_val[j] - sum_value[j]));
            }
          }
        }
        if constexpr (is_same_dtype)
          *(reinterpret_cast<vec_t*>(gradin_ptr + offset)) = out_val;
      }
    }
  }
  void sycl_ker_config_convention(sycl::handler& cgh) {
    local_data_ = sycl_local_acc_t<accscalar_t, 3>(
        sycl::range<3>{
            (size_t)block_row_, (size_t)local_size_, (size_t)vec_size},
        cgh);
  }

  SpatialSoftmaxBackwardKernelFunctor(
      inscalar_t* gradInput,
      const outscalar_t* output,
      const outscalar_t* gradOutput,
      IndexType dim_size,
      IndexType inner_size,
      IndexType outer_size,
      int local_size,
      int block_row)
      : gradInput_(gradInput),
        output_(output),
        gradOutput_(gradOutput),
        dim_size_(dim_size),
        inner_size_(inner_size),
        outer_size_(outer_size),
        local_size_(local_size),
        block_row_(block_row) {}

 private:
  inscalar_t* gradInput_;
  const outscalar_t* output_;
  const outscalar_t* gradOutput_;
  IndexType dim_size_;
  IndexType inner_size_;
  IndexType outer_size_;
  int local_size_;
  int block_row_;
  sycl_local_acc_t<accscalar_t, 3> local_data_;
};

template <
    int vec_size,
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    typename IndexType,
    bool LogSoftMax,
    bool is_same_dtype>
void spatial_softmax_backward_kernel(
    inscalar_t* gradInput,
    const outscalar_t* output,
    const outscalar_t* gradOutput,
    int64_t dim_size,
    int64_t inner_size,
    int64_t outer_size) {
  using vec_t = at::native::memory::aligned_vector<outscalar_t, vec_size>;
  using KernelClass = SpatialSoftmaxBackwardKernelFunctor<
      vec_size,
      inscalar_t,
      outscalar_t,
      accscalar_t,
      IndexType,
      LogSoftMax,
      vec_t,
      is_same_dtype>;

  int local_size, block_row;
  get_wgroup_size_spatial<vec_size, KernelClass>(
      outer_size, dim_size, inner_size, local_size, block_row);
  int64_t group_num = at::ceil_div<int64_t>(inner_size, local_size * vec_size);
  sycl::range<3> global_range{
      (size_t)outer_size, (size_t)block_row, (size_t)(group_num * local_size)};
  sycl::range<3> local_range{(size_t)1, (size_t)block_row, (size_t)local_size};

  auto kfn = SpatialSoftmaxBackwardKernelFunctor<
      vec_size,
      inscalar_t,
      outscalar_t,
      accscalar_t,
      IndexType,
      LogSoftMax,
      vec_t,
      is_same_dtype>(
      gradInput,
      output,
      gradOutput,
      dim_size,
      inner_size,
      outer_size,
      local_size,
      block_row);

  sycl_kernel_submit(global_range, local_range, getCurrentXPUStream(), kfn);
}

template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    bool LogSoftMax,
    bool is_safe_softmax,
    bool is_same_dtype>
void spatial_softmax_forward(
    const Tensor& output,
    const Tensor& input,
    int dim) {
  auto inner_size = c10::multiply_integers(input.sizes().slice(dim + 1));
  auto dim_size = input.size(dim);
  auto outer_size = c10::multiply_integers(input.sizes().slice(0, dim));

  constexpr int float4_size = sizeof(float) * 4;
  constexpr int max_vec_size = float4_size / sizeof(inscalar_t);
  constexpr int INNER_LOOP = max_vec_size * 2;

  // decide vec_size: max_vec_size or 1
  using vec_t = at::native::memory::aligned_vector<inscalar_t, max_vec_size>;
  constexpr int align_bytes = alignof(vec_t);
  int input_start =
      ((uint64_t)input.const_data_ptr()) % align_bytes / sizeof(inscalar_t);
  int output_start =
      ((uint64_t)output.const_data_ptr()) % align_bytes / sizeof(outscalar_t);

  // decide indexing range: uint32_t (4GB) or uint64_t (>4GB)
  bool can_use_32bit_index =
      canUse32BitIndexMath(input) && canUse32BitIndexMath(output);

  // decide SIMD: SIMD32 or SIMD16
  auto* dev_prop = at::xpu::getCurrentDeviceProperties();
  auto sub_group_size = dev_prop->sub_group_sizes;
  int SIMD = sub_group_size[1];
  if (SIMD == SIMD32) {
    if (dim_size < SIMD16 * INNER_LOOP)
      SIMD = SIMD16;
  }

#define DISPATCH_SOFTMAX_FORWARD_IMPL(vec_size, SIMD, outer_loop) \
  {                                                               \
    use_slow_path = !dispatch_softmax_forward_kernel<             \
        INNER_LOOP,                                               \
        vec_size,                                                 \
        SIMD,                                                     \
        inscalar_t,                                               \
        outscalar_t,                                              \
        accscalar_t,                                              \
        uint32_t,                                                 \
        LogSoftMax,                                               \
        outer_loop,                                               \
        /*is_masked = */ false,                                   \
        /*calc_t = */ decltype(nullptr),                          \
        /*is_safe_softmax = */ is_safe_softmax,                   \
        is_same_dtype>(                                           \
        input.const_data_ptr<inscalar_t>(),                       \
        output.mutable_data_ptr<outscalar_t>(),                   \
        dim_size,                                                 \
        outer_size);                                              \
  }

#define SOFTMAX_FORWARD_IMPL(vec_size, IndexType) \
  {                                               \
    softmax_forward_kernel<                       \
        vec_size,                                 \
        inscalar_t,                               \
        outscalar_t,                              \
        accscalar_t,                              \
        IndexType,                                \
        LogSoftMax,                               \
        is_safe_softmax,                          \
        is_same_dtype>(                           \
        input.const_data_ptr<inscalar_t>(),       \
        output.mutable_data_ptr<outscalar_t>(),   \
        dim_size,                                 \
        outer_size);                              \
  }

#define SPATIAL_SOFTMAX_FORWARD_IMPL(vec_size, IndexType) \
  {                                                       \
    spatial_softmax_forward<                              \
        vec_size,                                         \
        inscalar_t,                                       \
        outscalar_t,                                      \
        accscalar_t,                                      \
        IndexType,                                        \
        LogSoftMax,                                       \
        is_safe_softmax,                                  \
        is_same_dtype>(                                   \
        input.const_data_ptr<inscalar_t>(),               \
        output.mutable_data_ptr<outscalar_t>(),           \
        dim_size,                                         \
        inner_size,                                       \
        outer_size);                                      \
  }

  if (inner_size == 1) {
    // if the element number is smaller than max_work_group_size * INNER_LOOP,
    // the fast path (dispatch_softmax_forward) will be selected.
    // otherwise, the general path (softmax_forward_kernel) will be selected.
    bool use_slow_path = true;
    if (can_use_32bit_index) {
      // it assumes vec_size * outer_loop * work_group_size >= dim_size

      if (SIMD == SIMD32) {
        // Ensure input/output tensor are aligned with max_vec_size
        if (input_start == 0 && output_start == 0 &&
            dim_size % max_vec_size == 0) {
          constexpr int outer_loop = INNER_LOOP / max_vec_size;
          DISPATCH_SOFTMAX_FORWARD_IMPL(
              /*vec_size*/ max_vec_size, /*SIMD*/ SIMD32, outer_loop);
        } else {
          constexpr int outer_loop = INNER_LOOP;
          DISPATCH_SOFTMAX_FORWARD_IMPL(
              /*vec_size*/ 1, /*SIMD*/ SIMD32, outer_loop);
        }
      } else {
        if (input_start == 0 && output_start == 0 &&
            dim_size % max_vec_size == 0) {
          if (max_vec_size >= 4 && dim_size <= 4 * SIMD) {
            // if vec_size >= 4 and dim_size <= 4 * SIMD, take smaller
            // vec_size and 1 outer_loop
            constexpr int outer_loop = 1;
            DISPATCH_SOFTMAX_FORWARD_IMPL(
                /*vec_size*/ 4, /*SIMD*/ SIMD16, outer_loop);
          } else if (dim_size <= max_vec_size * SIMD) {
            // if dim_size <= max_vec_size * SIMD , take 1 outer_loop
            constexpr int outer_loop = 1;
            DISPATCH_SOFTMAX_FORWARD_IMPL(
                /*vec_size*/ max_vec_size, /*SIMD*/ SIMD16, outer_loop);
          } else {
            // SIMD16 will use less register numbers than SIMD32
            // if the SIMD = SIMD16, then outer_loop will be enlarged 2x
            constexpr int outer_loop = INNER_LOOP / max_vec_size * 2;
            DISPATCH_SOFTMAX_FORWARD_IMPL(
                /*vec_size*/ max_vec_size, /*SIMD*/ SIMD16, outer_loop);
          }
        } else {
          constexpr int outer_loop = INNER_LOOP * 2;
          DISPATCH_SOFTMAX_FORWARD_IMPL(
              /*vec_size*/ 1, /*SIMD*/ SIMD16, outer_loop);
        }
      }
    }

    if (use_slow_path) {
      if (can_use_32bit_index) {
        SOFTMAX_FORWARD_IMPL(
            /*vec_size*/ max_vec_size, /*IndexType*/ uint32_t);
      } else {
        SOFTMAX_FORWARD_IMPL(
            /*vec_size*/ max_vec_size, /*IndexType*/ uint64_t);
      }
    }
  } else {
    if (can_use_32bit_index) {
      if (input_start == output_start && inner_size % max_vec_size == 0) {
        SPATIAL_SOFTMAX_FORWARD_IMPL(
            /*vec_size*/ max_vec_size, /*IndexType*/ uint32_t);
      } else {
        SPATIAL_SOFTMAX_FORWARD_IMPL(/*vec_size*/ 1, /*IndexType*/ uint32_t);
      }
    } else {
      if (input_start == output_start && inner_size % max_vec_size == 0) {
        SPATIAL_SOFTMAX_FORWARD_IMPL(
            /*vec_size*/ max_vec_size, /*IndexType*/ uint64_t);
      } else {
        SPATIAL_SOFTMAX_FORWARD_IMPL(/*vec_size*/ 1, /*IndexType*/ uint64_t);
      }
    }
  }
#undef DISPATCH_SOFTMAX_FORWARD_IMPL
#undef SOFTMAX_FORWARD_IMPL
#undef SPATIAL_SOFTMAX_FORWARD_IMPL
}

template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    bool LogSoftMax,
    bool is_same_dtype>
void spatial_softmax_backward(
    const Tensor& gradInput,
    Tensor& output,
    Tensor& gradOutput,
    int dim) {
  auto inner_size = c10::multiply_integers(output.sizes().slice(dim + 1));
  auto dim_size = output.size(dim);
  auto outer_size = c10::multiply_integers(output.sizes().slice(0, dim));

  constexpr int float4_size = sizeof(float) * 4;
  constexpr int max_vec_size = float4_size / sizeof(inscalar_t);
  constexpr int INNER_LOOP = max_vec_size;

  // decide vec_size: max_vec_size or 1
  using vec_t = at::native::memory::aligned_vector<inscalar_t, max_vec_size>;
  constexpr int align_bytes = alignof(vec_t);
  int gradin_start =
      ((uint64_t)gradInput.const_data_ptr()) % align_bytes / sizeof(inscalar_t);
  int output_start =
      ((uint64_t)output.const_data_ptr()) % align_bytes / sizeof(outscalar_t);
  int gradoutput_start = ((uint64_t)gradOutput.const_data_ptr()) % align_bytes /
      sizeof(outscalar_t);

  // decide indexing range: uint32_t (4GB) or uint64_t (>4GB)
  bool can_use_32bit_index = canUse32BitIndexMath(gradInput) &&
      canUse32BitIndexMath(output) && canUse32BitIndexMath(gradOutput);

  // decide SIMD: SIMD32 or SIMD16
  auto* dev_prop = at::xpu::getCurrentDeviceProperties();
  auto sub_group_size = dev_prop->sub_group_sizes;
  int SIMD = sub_group_size[1];
  if (SIMD == SIMD32) {
    if (dim_size < SIMD16 * max_vec_size)
      SIMD = SIMD16;
  }

#define DISPATCH_SOFTMAX_BACKWARD_IMPL(vec_size, SIMD) \
  {                                                    \
    use_slow_path = !dispatch_softmax_backward_kernel< \
        INNER_LOOP,                                    \
        vec_size,                                      \
        SIMD,                                          \
        inscalar_t,                                    \
        outscalar_t,                                   \
        accscalar_t,                                   \
        uint32_t,                                      \
        LogSoftMax,                                    \
        false,                                         \
        is_same_dtype>(                                \
        gradInput.mutable_data_ptr<inscalar_t>(),      \
        output.const_data_ptr<outscalar_t>(),          \
        gradOutput.const_data_ptr<outscalar_t>(),      \
        dim_size,                                      \
        outer_size);                                   \
  }

#define SOFTMAX_BACKWARD_IMPL(vec_size, IndexType) \
  softmax_backward_kernel<                         \
      vec_size,                                    \
      inscalar_t,                                  \
      outscalar_t,                                 \
      accscalar_t,                                 \
      LogSoftMax,                                  \
      is_same_dtype>(                              \
      gradInput.mutable_data_ptr<inscalar_t>(),    \
      output.const_data_ptr<outscalar_t>(),        \
      gradOutput.const_data_ptr<outscalar_t>(),    \
      dim_size,                                    \
      outer_size);

#define SPATIAL_SOFTMAX_BACKWARD_IMPL(vec_size, IndexType) \
  spatial_softmax_backward_kernel<                         \
      vec_size,                                            \
      inscalar_t,                                          \
      outscalar_t,                                         \
      accscalar_t,                                         \
      IndexType,                                           \
      LogSoftMax,                                          \
      is_same_dtype>(                                      \
      gradInput.mutable_data_ptr<inscalar_t>(),            \
      output.const_data_ptr<outscalar_t>(),                \
      gradOutput.const_data_ptr<outscalar_t>(),            \
      dim_size,                                            \
      inner_size,                                          \
      outer_size);

  if (inner_size == 1) {
    // if the element number is smaller than max_work_group_size * INNER_LOOP
    // / 2, (2 indicates reading two tensors: output and gradOutput) the fast
    // path (dispatch_softmax_backward) will be selected. otherwise, the
    // general path (softmax_backward_kernel) will be selected.
    bool use_slow_path = true;
    if (can_use_32bit_index) {
      if (SIMD == SIMD32) {
        if (gradin_start == 0 && output_start == 0 && gradoutput_start == 0 &&
            dim_size % max_vec_size == 0) {
          DISPATCH_SOFTMAX_BACKWARD_IMPL(
              /*vec_size*/ max_vec_size, /*SIMD*/ SIMD32);
        } else {
          DISPATCH_SOFTMAX_BACKWARD_IMPL(/*vec_size*/ 1, /*SIMD*/ SIMD32);
        }
      } else {
        if (gradin_start == 0 && output_start == 0 && gradoutput_start == 0 &&
            dim_size % max_vec_size == 0) {
          DISPATCH_SOFTMAX_BACKWARD_IMPL(
              /*vec_size*/ max_vec_size, /*SIMD*/ SIMD16);
        } else {
          DISPATCH_SOFTMAX_BACKWARD_IMPL(/*vec_size*/ 1, /*SIMD*/ SIMD16);
        }
      }
    }

    if (use_slow_path) {
      if (can_use_32bit_index) {
        if (gradin_start == output_start && gradin_start == gradoutput_start) {
          SOFTMAX_BACKWARD_IMPL(
              /*vec_size*/ max_vec_size, /*IndexType*/ uint32_t);
        } else {
          SOFTMAX_BACKWARD_IMPL(/*vec_size*/ 1, /*IndexType*/ uint32_t);
        }
      } else {
        if (gradin_start == output_start && gradin_start == gradoutput_start) {
          SOFTMAX_BACKWARD_IMPL(
              /*vec_size*/ max_vec_size, /*IndexType*/ uint64_t);
        } else {
          SOFTMAX_BACKWARD_IMPL(/*vec_size*/ 1, /*IndexType*/ uint64_t);
        }
      }
    }
  } else {
    if (can_use_32bit_index) {
      if (gradin_start == output_start && gradin_start == gradoutput_start &&
          inner_size % max_vec_size == 0) {
        SPATIAL_SOFTMAX_BACKWARD_IMPL(
            /*vec_size*/ max_vec_size, /*IndexType*/ uint32_t);
      } else {
        SPATIAL_SOFTMAX_BACKWARD_IMPL(/*vec_size*/ 1, /*IndexType*/ uint32_t);
      }
    } else {
      if (gradin_start == output_start && gradin_start == gradoutput_start &&
          inner_size % max_vec_size == 0) {
        SPATIAL_SOFTMAX_BACKWARD_IMPL(
            /*vec_size*/ max_vec_size, /*IndexType*/ uint64_t);
      } else {
        SPATIAL_SOFTMAX_BACKWARD_IMPL(1, uint64_t);
      }
    }
  }
#undef DISPATCH_SOFTMAX_BACKWARD_IMPL
#undef SOFTMAX_BACKWARD_IMPL
#undef SPATIAL_SOFTMAX_BACKWARD_IMPL
}

template <typename scalar_t, typename accscalar_t, bool LogSoftMax>
Tensor& masked_softmax_forward(
    Tensor& output,
    Tensor& input,
    int dim,
    const Tensor& mask) {
  auto inner_size = input.stride(dim);
  auto dim_size = input.size(dim);
  auto outer_size = input.numel() / (inner_size * dim_size);

  constexpr int float4_size = sizeof(float) * 4;
  constexpr int max_vec_size = float4_size / sizeof(scalar_t);
  constexpr int INNER_LOOP = max_vec_size * 2;

  // decide vec_size: max_vec_size or 1
  using vec_t = at::native::memory::aligned_vector<scalar_t, max_vec_size>;
  constexpr int align_bytes = alignof(vec_t);
  int input_start =
      ((uint64_t)input.const_data_ptr()) % align_bytes / sizeof(scalar_t);
  int output_start =
      ((uint64_t)output.const_data_ptr()) % align_bytes / sizeof(scalar_t);

  // decide indexing range: uint32_t (4GB) or uint64_t (>4GB)
  bool can_use_32bit_index =
      canUse32BitIndexMath(input) && canUse32BitIndexMath(output);

  // decide SIMD: SIMD32 or SIMD16
  auto* dev_prop = at::xpu::getCurrentDeviceProperties();
  auto sub_group_size = dev_prop->sub_group_sizes;
  int SIMD = sub_group_size[1];
  if (SIMD == SIMD32) {
    if (dim_size < SIMD16 * INNER_LOOP)
      SIMD = SIMD16;
  }

#define DISPATCH_MASK_SOFTMAX_FORWARD_IMPL(vec_size, SIMD, outer_loop) \
  {                                                                    \
    use_slow_path = !dispatch_softmax_forward_kernel<                  \
        INNER_LOOP,                                                    \
        vec_size,                                                      \
        SIMD,                                                          \
        scalar_t,                                                      \
        scalar_t,                                                      \
        accscalar_t,                                                   \
        uint32_t,                                                      \
        LogSoftMax,                                                    \
        outer_loop,                                                    \
        true,                                                          \
        decltype(input_calc),                                          \
        /*is_safe_softmax = */ false,                                  \
        true>(                                                         \
        input.const_data_ptr<scalar_t>(),                              \
        output.mutable_data_ptr<scalar_t>(),                           \
        dim_size,                                                      \
        outer_size,                                                    \
        mask.const_data_ptr<bool>(),                                   \
        input_calc);                                                   \
  }

  bool use_slow_path = true;
  if (inner_size == 1 && can_use_32bit_index) {
    // if the element number is smaller than max_work_group_size * INNER_LOOP,
    // the fast path (dispatch_softmax_forward) will be selected.
    // otherwise, the general path (softmax_forward_kernel) will be selected.
    // it assumes vec_size * outer_loop * work_group_size >= dim_size
    auto iter = TensorIterator::binary_op(output, input, mask);
    auto input_calc = make_input_offset_calculator<2>(iter);

    if (SIMD == SIMD32) {
      // Ensure input/output tensor are aligned with max_vec_size
      if (input_start == 0 && output_start == 0 &&
          dim_size % max_vec_size == 0) {
        constexpr int outer_loop = INNER_LOOP / max_vec_size;
        DISPATCH_MASK_SOFTMAX_FORWARD_IMPL(
            /*vec_size*/ max_vec_size, /*SIMD*/ SIMD32, outer_loop);
      } else {
        constexpr int outer_loop = INNER_LOOP;
        DISPATCH_MASK_SOFTMAX_FORWARD_IMPL(
            /*vec_size*/ 1, /*SIMD*/ SIMD32, outer_loop);
      }
    } else {
      if (input_start == 0 && output_start == 0 &&
          dim_size % max_vec_size == 0) {
        if (max_vec_size >= 4 && dim_size <= 4 * SIMD) {
          // if vec_size >= 4 and dim_size <= 4 * SIMD, take smaller vec_size
          // and 1 outer_loop
          constexpr int outer_loop = 1;
          DISPATCH_MASK_SOFTMAX_FORWARD_IMPL(
              /*vec_size*/ 4, /*SIMD*/ SIMD16, outer_loop);
        } else if (dim_size <= max_vec_size * SIMD) {
          // if dim_size <= max_vec_size * SIMD , take 1 outer_loop
          constexpr int outer_loop = 1;
          DISPATCH_MASK_SOFTMAX_FORWARD_IMPL(
              /*vec_size*/ max_vec_size, /*SIMD*/ SIMD16, outer_loop);
        } else {
          // SIMD16 will use less register numbers than SIMD32
          // if the SIMD = SIMD16, then outer_loop will be enlarged 2x
          constexpr int outer_loop = INNER_LOOP / max_vec_size * 2;
          DISPATCH_MASK_SOFTMAX_FORWARD_IMPL(
              /*vec_size*/ max_vec_size, /*SIMD*/ SIMD16, outer_loop);
        }
      } else {
        constexpr int outer_loop = INNER_LOOP * 2;
        DISPATCH_MASK_SOFTMAX_FORWARD_IMPL(
            /*vec_size*/ 1, /*SIMD*/ SIMD16, outer_loop);
      }
    }
  }

  if (use_slow_path) {
    auto mask_expand = mask.expand(input.sizes());
    output = at::softmax_out(
        output,
        input.masked_fill(
            mask_expand, -std::numeric_limits<scalar_t>::infinity()),
        dim);
  }
  return output;
#undef DISPATCH_MASK_SOFTMAX_FORWARD_IMPL
}

template <typename scalar_t, typename accscalar_t, bool LogSoftMax>
void masked_softmax_backward(
    Tensor& gradInput,
    Tensor& output,
    Tensor& gradOutput,
    Tensor& mask,
    int dim) {
  auto inner_size = output.stride(dim);
  auto dim_size = output.size(dim);
  auto outer_size = output.numel() / (dim_size * inner_size);

  constexpr int float4_size = sizeof(float) * 4;
  constexpr int max_vec_size = float4_size / sizeof(scalar_t);
  constexpr int INNER_LOOP = max_vec_size;

  // decide vec_size: max_vec_size or 1
  using vec_t = at::native::memory::aligned_vector<scalar_t, max_vec_size>;
  constexpr int align_bytes = alignof(vec_t);
  int gradin_start =
      ((uint64_t)gradInput.const_data_ptr()) % align_bytes / sizeof(scalar_t);
  int output_start =
      ((uint64_t)output.const_data_ptr()) % align_bytes / sizeof(scalar_t);
  int gradoutput_start =
      ((uint64_t)gradOutput.const_data_ptr()) % align_bytes / sizeof(scalar_t);

  // decide indexing range: uint32_t (4GB) or uint64_t (>4GB)
  bool can_use_32bit_index = canUse32BitIndexMath(gradInput) &&
      canUse32BitIndexMath(output) && canUse32BitIndexMath(gradOutput);

  // decide SIMD: SIMD32 or SIMD16
  auto* dev_prop = at::xpu::getCurrentDeviceProperties();
  auto sub_group_size = dev_prop->sub_group_sizes;
  int SIMD = sub_group_size[1];
  if (SIMD == SIMD32) {
    if (dim_size < SIMD16 * max_vec_size)
      SIMD = SIMD16;
  }

#define DISPATCH_MASK_SOFTMAX_BACKWARD_IMPL(vec_size, SIMD) \
  {                                                         \
    use_slow_path = !dispatch_softmax_backward_kernel<      \
        INNER_LOOP,                                         \
        vec_size,                                           \
        SIMD,                                               \
        scalar_t,                                           \
        scalar_t,                                           \
        accscalar_t,                                        \
        uint32_t,                                           \
        LogSoftMax,                                         \
        true, /*is_masked*/                                 \
        true, /*is_same_dtype */                            \
        decltype(input_calc)>(                              \
        gradInput.mutable_data_ptr<scalar_t>(),             \
        output.const_data_ptr<scalar_t>(),                  \
        gradOutput.const_data_ptr<scalar_t>(),              \
        dim_size,                                           \
        outer_size,                                         \
        mask.const_data_ptr<bool>(),                        \
        input_calc);                                        \
  }

  bool use_slow_path = true;
  if (inner_size == 1 && can_use_32bit_index) {
    auto iter = TensorIterator::binary_op(gradInput, gradOutput, mask);
    auto input_calc = make_input_offset_calculator<2>(iter);
    // if the element number is smaller than max_work_group_size * INNER_LOOP
    // / 2, (2 indicates reading two tensors: output and gradOutput) the fast
    // path (dispatch_softmax_backward) will be selected. otherwise, the
    // general path (softmax_backward_kernel) will be selected.
    if (SIMD == SIMD32) {
      if (gradin_start == 0 && output_start == 0 && gradoutput_start == 0 &&
          dim_size % max_vec_size == 0) {
        DISPATCH_MASK_SOFTMAX_BACKWARD_IMPL(
            /*vec_size*/ max_vec_size, /*SIMD*/ SIMD32);
      } else {
        DISPATCH_MASK_SOFTMAX_BACKWARD_IMPL(/*vec_size*/ 1, /*SIMD*/ SIMD32);
      }
    } else {
      if (gradin_start == 0 && output_start == 0 && gradoutput_start == 0 &&
          dim_size % max_vec_size == 0) {
        DISPATCH_MASK_SOFTMAX_BACKWARD_IMPL(
            /*vec_size*/ max_vec_size, /*SIMD*/ SIMD16);
      } else {
        DISPATCH_MASK_SOFTMAX_BACKWARD_IMPL(/*vec_size*/ 1, /*SIMD*/ SIMD16);
      }
    }
  }
  if (use_slow_path) {
    gradInput = at::_softmax_backward_data_out(
        gradInput,
        gradOutput,
        output.masked_fill(mask, 0),
        dim,
        gradOutput.scalar_type());
  }
#undef DISPATCH_SOFTMAX_BACKWARD_IMPL
}

#undef MIN_WG_NUM
#undef SIMD16
#undef SIMD32
} // namespace impl

template <bool LogSoftMax, bool is_safe_softmax = false>
void host_softmax(
    const Tensor& input_,
    const int64_t dim_,
    const bool half_to_float,
    const Tensor& output) {
  if (half_to_float) {
    TORCH_CHECK(
        input_.scalar_type() == ScalarType::Half,
        "conversion is supported for Half type only");
  }
  static_assert(
      std::is_same_v<acc_type<at::Half, true>, float>,
      "accscalar_t for half should be float");
  TORCH_CHECK(
      input_.is_contiguous(),
      "** host_softmax only supports contiguous input tensor");
  Tensor input = input_;
  if (input.dim() == 0)
    input = input.view(1);
  int64_t dim = maybe_wrap_dim(dim_, input.dim());
  TORCH_CHECK(
      dim >= 0 && dim < input.dim(),
      "** sycl dim must be non-negative and less than input dimensions");

  if (input.numel() > 0) {
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::BFloat16,
        at::ScalarType::Half,
        input.scalar_type(),
        "host_softmax",
        [&] {
          using accscalar_t = acc_type_device<scalar_t, kXPU>;
          if (!half_to_float) {
            impl::spatial_softmax_forward<
                scalar_t, // input dtype
                scalar_t, // output dtype
                accscalar_t, // acc dtype
                LogSoftMax,
                is_safe_softmax,
                true>(output, input, dim);
          } else {
            impl::spatial_softmax_forward<
                scalar_t, // input dtype
                accscalar_t, // output dtype
                accscalar_t, // acc dtype
                LogSoftMax,
                is_safe_softmax,
                false>(output, input, dim);
          }
        });
  }
  // return output;
}

template <bool LogSoftMax>
void host_softmax_backward(
    const Tensor& grad_,
    const Tensor& output_,
    int64_t dim_,
    bool half_to_float,
    const Tensor& gI) {
  static_assert(
      std::is_same_v<acc_type<at::Half, true>, float>,
      "accscalar_t for half should be float");
  TORCH_CHECK(
      grad_.is_contiguous(),
      "** host_softmax_backward only supports contiguous grad tensor");
  TORCH_CHECK(
      output_.is_contiguous(),
      "** host_softmax_backward only supports contiguous output tensor");

  int64_t dim = maybe_wrap_dim(dim_, grad_.dim());
  // if (!gI.defined()) {
  //   gI = at::empty_like(grad_);
  // }

  if (output_.numel() == 0) {
    // return gI;
    return;
  }

  Tensor grad = grad_;
  if (grad.dim() == 0)
    grad = grad.view(1);
  TORCH_CHECK(
      dim >= 0 && dim < grad.dim(),
      "dim must be non-negative and less than input dimensions");
  Tensor output = output_;
  if (output.dim() == 0)
    output = output.view(1);
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::BFloat16,
      at::ScalarType::Half,
      gI.scalar_type(),
      "host_softmax_backward",
      [&] {
        using accscalar_t = acc_type_device<scalar_t, kXPU>;
        if (!half_to_float) {
          impl::spatial_softmax_backward<
              scalar_t,
              scalar_t,
              accscalar_t,
              LogSoftMax,
              true>(gI, output, grad, dim);
        } else {
          impl::spatial_softmax_backward<
              scalar_t,
              accscalar_t,
              accscalar_t,
              LogSoftMax,
              false>(gI, output, grad, dim);
        }
      });
  // return gI;
}

namespace softmax_fwd_opt {

// Fixed subgroup size 32 maximizes single-pass register-cached row width and
// bounds work-group SLM (Shared Local Memory) reduction arrays.
constexpr int kSubgroupSize = 32;
constexpr int kVecBytes = 16;
constexpr int kMaxOuterDims = 5;
constexpr int kMaxSpatialOuterDims = 4;
constexpr int64_t kNhwcMaxWgSize = 512;
constexpr int kNhwcMaxVecsPerItem = 3;
constexpr int kNhwcBankShiftChannel = 8;
constexpr int kNhwcBankShiftVecs = 2;
constexpr int64_t kSubrowMaxWgSize = 256;
constexpr int64_t kStridedSpatialMaxWgSize = 128;
constexpr int kStridedSpatialRegLimit = 8;
// Single-subgroup outer-strided limit: 18 elements/item * 32 = 576 covers
// common attention sequence lengths (e.g., 513 and 24*24 = 576) in 1 pass
// without SLM barriers.
constexpr int kOuterStridedSgMediumMaxItems = 18;
constexpr int64_t kOuterStridedSgMediumMaxDim =
    static_cast<int64_t>(kOuterStridedSgMediumMaxItems) * kSubgroupSize;

inline bool device_supports_subgroup_size(int sg_size) {
  const auto& supported =
      at::xpu::getCurrentDeviceProperties()->sub_group_sizes;
  return std::find(
             supported.begin(),
             supported.end(),
             static_cast<size_t>(sg_size)) != supported.end();
}

template <typename T>
inline T* local_scratch_ptr() {
  auto* raw = static_cast<char*>(syclexp::get_work_group_scratch_memory());
  auto* local = sycl::address_space_cast<
                    sycl::access::address_space::local_space,
                    sycl::access::decorated::no>(raw)
                    .get();
  return reinterpret_cast<T*>(local);
}

template <typename accscalar_t>
inline accscalar_t max_propagate_nan(accscalar_t a, accscalar_t b) {
  if (std::isnan(a)) {
    return a;
  }
  if (std::isnan(b)) {
    return b;
  }
  return a > b ? a : b;
}

template <typename SG, typename accscalar_t>
inline accscalar_t sg_reduce_max_nan(const SG& sg, accscalar_t val) {
  const bool any_nan = sycl::any_of_group(sg, std::isnan(val));
  const accscalar_t clean =
      std::isnan(val) ? -std::numeric_limits<accscalar_t>::infinity() : val;
  const accscalar_t m =
      sycl::reduce_over_group(sg, clean, sycl::maximum<accscalar_t>());
  return any_nan ? std::numeric_limits<accscalar_t>::quiet_NaN() : m;
}

template <typename accscalar_t>
inline accscalar_t exp_diff_safe(accscalar_t x, accscalar_t max_val) {
  if (!std::isfinite(max_val)) {
    return (std::isnan(max_val) || std::isnan(x) || x == max_val)
        ? std::numeric_limits<accscalar_t>::quiet_NaN()
        : accscalar_t(0);
  }
  return std::exp(x - max_val);
}

template <typename accscalar_t>
inline accscalar_t safe_inv_sum(accscalar_t sum_val) {
  return (sum_val == accscalar_t(0) || std::isnan(sum_val))
      ? std::numeric_limits<accscalar_t>::quiet_NaN()
      : (accscalar_t(1) / sum_val);
}

template <typename accscalar_t>
inline void online_update(accscalar_t& m, accscalar_t& s, accscalar_t x) {
  constexpr accscalar_t kInf = std::numeric_limits<accscalar_t>::infinity();
  if (std::isnan(x) || x == kInf || std::isnan(m)) {
    const accscalar_t qnan = std::numeric_limits<accscalar_t>::quiet_NaN();
    m = qnan;
    s = qnan;
  } else if (x > m) {
    s = (s == accscalar_t(0)) ? accscalar_t(1)
                              : (s * std::exp(m - x) + accscalar_t(1));
    m = x;
  } else if (std::isfinite(x)) {
    s += std::exp(x - m);
  }
}

template <typename accscalar_t>
inline void online_combine(
    accscalar_t& m1,
    accscalar_t& s1,
    accscalar_t m2,
    accscalar_t s2) {
  if (std::isnan(m1) || std::isnan(m2) || std::isnan(s1) || std::isnan(s2)) {
    const accscalar_t qnan = std::numeric_limits<accscalar_t>::quiet_NaN();
    m1 = qnan;
    s1 = qnan;
  } else if (s2 == accscalar_t(0)) {
    return;
  } else if (s1 == accscalar_t(0)) {
    m1 = m2;
    s1 = s2;
  } else if (m1 >= m2) {
    s1 += s2 * std::exp(m2 - m1);
  } else {
    s1 = s1 * std::exp(m1 - m2) + s2;
    m1 = m2;
  }
}

template <typename outscalar_t, typename accscalar_t, int kVec>
inline void store_normalized_vec(
    outscalar_t* RESTRICT dst_base,
    int64_t vec_idx,
    const accscalar_t (&rf)[kVec],
    accscalar_t inv_sum) {
  using out_vec_t = memory::aligned_vector<outscalar_t, kVec>;
  out_vec_t out_vec;
#pragma unroll
  for (int k = 0; k < kVec; ++k) {
    out_vec[k] = static_cast<outscalar_t>(rf[k] * inv_sum);
  }
  out_vec_t* RESTRICT dst_vecs = reinterpret_cast<out_vec_t*>(dst_base);
  dst_vecs[vec_idx] = out_vec;
}

struct OuterStrideDesc {
  int ndims;
  bool is_contig;
  bool use_u32;
  int64_t contig_stride;
  int64_t sizes[kMaxOuterDims];
  at::detail::IntDivider<unsigned int> u_divs[kMaxOuterDims];
  int64_t strides[kMaxOuterDims];

  inline int64_t offset(int64_t idx) const {
    if (is_contig) {
      return idx * contig_stride;
    }
    int64_t off = 0;
    if (use_u32) {
      unsigned int u = static_cast<unsigned int>(idx);
      for (int d = ndims - 1; d >= 0; --d) {
        const auto dm = u_divs[d].divmod(u);
        u = dm.div;
        off += static_cast<int64_t>(dm.mod) * strides[d];
      }
      return off;
    }
    for (int d = ndims - 1; d >= 0; --d) {
      const int64_t c = idx % sizes[d];
      idx /= sizes[d];
      off += c * strides[d];
    }
    return off;
  }
};

struct StridedSpatialDesc {
  int ndims_outer;
  bool use_u32;
  int64_t outer_sizes[kMaxSpatialOuterDims];
  at::detail::IntDivider<unsigned int> u_outer_divs[kMaxSpatialOuterDims];
  int64_t in_outer_vstrides[kMaxSpatialOuterDims];
  int64_t out_outer_vstrides[kMaxSpatialOuterDims];
  int64_t inner_vecs;
  at::detail::IntDivider<unsigned int> u_inner_div;
  int64_t dim_size;
  int64_t in_dim_vstride;
  int64_t out_dim_vstride;
  int64_t total_vec_fibers;
};

// The gradient vectors can come from transposed local memory or a packed
// global row. Each lane group owns one independent dot product.
template <int Lanes, int Items, int Vec, typename T, typename SG>
inline void backward_vectors(
    SG sg,
    const T* grad,
    const T* probs,
    T* dst,
    int lane,
    int vectors) {
  using V = memory::aligned_vector<T, Vec>;
  V g[Items], p[Items];
  float dot = 0;
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    const int col = lane + i * Lanes;
    if (col < vectors) {
      g[i] = reinterpret_cast<const V*>(grad)[col];
      p[i] = reinterpret_cast<const V*>(probs)[col];
#pragma unroll
      for (int j = 0; j < Vec; ++j)
        dot += g[i][j] * p[i][j];
    }
  }
#pragma unroll
  for (int mask = 1; mask < Lanes; mask <<= 1)
    dot += sycl::permute_group_by_xor(sg, dot, mask);
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    const int col = lane + i * Lanes;
    if (col < vectors) {
      V v;
#pragma unroll
      for (int j = 0; j < Vec; ++j)
        v[j] = T((float(g[i][j]) - dot) * float(p[i][j]));
      reinterpret_cast<V*>(dst)[col] = v;
    }
  }
}

// Generalized 4D channels-last (NHWC, dim == 3) SLM tile-transpose softmax.
// Handles any C and W divisible by kVec when one (c_tile x W) transpose tile
// fits in SLM and W fits in kMaxVecsPerItem vectors per subgroup work-item.
template <
    typename scalar_t,
    typename accscalar_t,
    int kVec,
    int kMaxVecsPerItem,
    bool Backward>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::sub_group_size<kSubgroupSize>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void softmax_nhwc_tile_kernel(
    const scalar_t* RESTRICT in_ptr,
    scalar_t* RESTRICT out_ptr,
    int channels,
    int height,
    int width,
    int c_tile,
    int slm_row_vecs,
    int64_t stride_n,
    int64_t stride_h,
    const scalar_t* probs) {
  using vec_t = memory::aligned_vector<scalar_t, kVec>;
  constexpr accscalar_t kNegInf = -std::numeric_limits<accscalar_t>::infinity();

  auto item = syclext::this_work_item::get_nd_item<1>();
  auto sg = item.get_sub_group();
  const int lid = static_cast<int>(item.get_local_linear_id());
  const int wg_size = static_cast<int>(item.get_local_range(0));
  const int c_tiles = channels / c_tile;
  const int64_t group_id = static_cast<int64_t>(item.get_group(0));
  const int ct = static_cast<int>(group_id % c_tiles);
  const int64_t nh = group_id / c_tiles;
  const int64_t n = nh / height;
  const int64_t h = nh - n * height;
  const int c_base = ct * c_tile;

  vec_t* slm_vecs = local_scratch_ptr<vec_t>();
  scalar_t* slm_elems = reinterpret_cast<scalar_t*>(slm_vecs);
  const int slm_row_elems = slm_row_vecs * kVec;

  const vec_t* RESTRICT in_tile = reinterpret_cast<const vec_t*>(
      in_ptr + n * stride_n + h * stride_h + c_base);
  const int c_total_vecs = channels / kVec;
  const int c_tile_vecs = c_tile / kVec;
  const int total_in_vecs = width * c_tile_vecs;

  for (int v = lid; v < total_in_vecs; v += wg_size) {
    const int w = v / c_tile_vecs;
    const int cv = v - w * c_tile_vecs;
    const vec_t in_vec = in_tile[w * c_total_vecs + cv];
    const int c_local_base = cv * kVec;
    const int bank_shift = (c_local_base >= kNhwcBankShiftChannel)
        ? (kNhwcBankShiftVecs * kVec)
        : 0;
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
      slm_elems[(c_local_base + k) * slm_row_elems + bank_shift + w] =
          in_vec[k];
    }
  }
  sycl::group_barrier(item.get_group());

  const int c_local = static_cast<int>(sg.get_group_linear_id());
  if (c_local >= c_tile) {
    return;
  }
  const int sg_lid = static_cast<int>(sg.get_local_linear_id());
  const int w_vecs = width / kVec;
  const vec_t* slm_row = slm_vecs + c_local * slm_row_vecs +
      ((c_local >= kNhwcBankShiftChannel) ? kNhwcBankShiftVecs : 0);

  if constexpr (Backward) {
    const int64_t base =
        ((n * channels + c_base + c_local) * height + h) * width;
    backward_vectors<32, kMaxVecsPerItem, kVec>(
        sg,
        reinterpret_cast<const scalar_t*>(slm_row),
        probs + base,
        out_ptr + base,
        sg_lid,
        w_vecs);
    return;
  }
  accscalar_t rf[kMaxVecsPerItem][kVec];
  accscalar_t max_val = kNegInf;
#pragma unroll
  for (int s = 0; s < kMaxVecsPerItem; ++s) {
    const int v = sg_lid + s * kSubgroupSize;
    if (v < w_vecs) {
      const vec_t p = slm_row[v];
#pragma unroll
      for (int k = 0; k < kVec; ++k) {
        const accscalar_t val = static_cast<accscalar_t>(p[k]);
        rf[s][k] = val;
        max_val = max_propagate_nan(max_val, val);
      }
    }
  }
  max_val = sg_reduce_max_nan(sg, max_val);

  accscalar_t sum_val = accscalar_t(0);
#pragma unroll
  for (int s = 0; s < kMaxVecsPerItem; ++s) {
    const int v = sg_lid + s * kSubgroupSize;
    if (v < w_vecs) {
#pragma unroll
      for (int k = 0; k < kVec; ++k) {
        rf[s][k] = exp_diff_safe(rf[s][k], max_val);
        sum_val += rf[s][k];
      }
    }
  }
  sum_val = sycl::reduce_over_group(sg, sum_val, sycl::plus<accscalar_t>());
  const accscalar_t inv_sum = safe_inv_sum(sum_val);

  scalar_t* RESTRICT out_row =
      out_ptr + ((n * channels + (c_base + c_local)) * height + h) * width;
#pragma unroll
  for (int s = 0; s < kMaxVecsPerItem; ++s) {
    const int v = sg_lid + s * kSubgroupSize;
    if (v < w_vecs) {
      store_normalized_vec<scalar_t, accscalar_t, kVec>(
          out_row, v, rf[s], inv_sum);
    }
  }
}

// Sub-subgroup multi-row packed kernel for short aligned contiguous rows
// (num_vecs <= kItemsPerRow <= 16; zero SLM, zero work-group barriers).
template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    int kVec,
    int kItemsPerRow,
    bool Backward>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::sub_group_size<kSubgroupSize>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void softmax_subrow_vec_kernel(
    const inscalar_t* RESTRICT in_ptr,
    outscalar_t* RESTRICT out_ptr,
    int64_t outer_size,
    int num_vecs,
    const inscalar_t* probs) {
  using in_vec_t = memory::aligned_vector<inscalar_t, kVec>;
  constexpr accscalar_t kNegInf = -std::numeric_limits<accscalar_t>::infinity();

  auto item = syclext::this_work_item::get_nd_item<1>();
  auto sg = item.get_sub_group();
  const int wg_size = static_cast<int>(item.get_local_range(0));
  const int rows_per_wg = wg_size / kItemsPerRow;
  const int lid = static_cast<int>(item.get_local_linear_id());
  const int sg_lid = static_cast<int>(sg.get_local_linear_id());
  const int64_t row_idx =
      static_cast<int64_t>(item.get_group(0)) * rows_per_wg +
      (lid / kItemsPerRow);
  const int item_in_row = sg_lid & (kItemsPerRow - 1);
  if constexpr (Backward) {
    const int64_t base = row_idx < outer_size ? row_idx * num_vecs * kVec : 0;
    backward_vectors<kItemsPerRow, 1, kVec>(
        sg,
        in_ptr + base,
        probs + base,
        out_ptr + base,
        item_in_row,
        row_idx < outer_size ? num_vecs : 0);
    return;
  }
  const bool valid = (row_idx < outer_size) && (item_in_row < num_vecs);

  accscalar_t rf[kVec];
  accscalar_t max_val = (row_idx < outer_size) ? kNegInf : accscalar_t(0);
  if (valid) {
    const in_vec_t* RESTRICT in_vecs =
        reinterpret_cast<const in_vec_t*>(in_ptr);
    const in_vec_t p = in_vecs[row_idx * num_vecs + item_in_row];
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
      rf[k] = static_cast<accscalar_t>(p[k]);
      max_val = max_propagate_nan(max_val, rf[k]);
    }
  }
#pragma unroll
  for (int mask = 1; mask < kItemsPerRow; mask <<= 1) {
    max_val = max_propagate_nan(
        max_val, sycl::permute_group_by_xor(sg, max_val, mask));
  }

  accscalar_t sum_val =
      (row_idx < outer_size) ? accscalar_t(0) : accscalar_t(1);
  if (valid) {
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
      rf[k] = exp_diff_safe(rf[k], max_val);
      sum_val += rf[k];
    }
  }
#pragma unroll
  for (int mask = 1; mask < kItemsPerRow; mask <<= 1) {
    sum_val += sycl::permute_group_by_xor(sg, sum_val, mask);
  }

  if (valid) {
    const accscalar_t inv_sum = safe_inv_sum(sum_val);
    store_normalized_vec<outscalar_t, accscalar_t, kVec>(
        out_ptr, row_idx * num_vecs + item_in_row, rf, inv_sum);
  }
}

// Single-subgroup hoisted vector softmax (zero SLM, zero work-group barriers).
// When kAligned is true, handles aligned rows with dim_size % kVec == 0.
// When kAligned is false, peels unaligned head/tail elements per row.
template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    int kVec,
    int kMaxVecs,
    bool kAligned>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::sub_group_size<kSubgroupSize>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void softmax_sg_vec_kernel(
    const inscalar_t* RESTRICT in_ptr,
    outscalar_t* RESTRICT out_ptr,
    int64_t outer_size,
    int dim_size) {
  using in_vec_t = memory::aligned_vector<inscalar_t, kVec>;
  constexpr accscalar_t kNegInf = -std::numeric_limits<accscalar_t>::infinity();

  auto item = syclext::this_work_item::get_nd_item<1>();
  auto sg = item.get_sub_group();
  const int rows_per_wg =
      static_cast<int>(item.get_local_range(0)) / kSubgroupSize;
  const int64_t row = static_cast<int64_t>(item.get_group(0)) * rows_per_wg +
      static_cast<int64_t>(sg.get_group_linear_id());
  if (row >= outer_size) {
    return;
  }
  const int sg_lid = static_cast<int>(sg.get_local_linear_id());
  const int64_t row_off = row * dim_size;
  const inscalar_t* RESTRICT in_row = in_ptr + row_off;
  outscalar_t* RESTRICT out_row = out_ptr + row_off;

  int peel = 0;
  int num_vecs = dim_size / kVec;
  int tail_start = dim_size;
  int tail = 0;
  if constexpr (!kAligned) {
    const int mis = static_cast<int>(row_off & (kVec - 1));
    peel = (mis == 0) ? 0 : (kVec - mis);
    if (peel > dim_size) {
      peel = dim_size;
    }
    num_vecs = (dim_size - peel) / kVec;
    tail_start = peel + num_vecs * kVec;
    tail = dim_size - tail_start;
  }

  accscalar_t head_rf[kAligned ? 1 : kVec];
  accscalar_t tail_rf[kAligned ? 1 : kVec];
  accscalar_t rf[kMaxVecs][kVec];
  accscalar_t max_val = kNegInf;

  if constexpr (!kAligned) {
    if (sg_lid == 0) {
      for (int c = 0; c < peel; ++c) {
        head_rf[c] = static_cast<accscalar_t>(in_row[c]);
        max_val = max_propagate_nan(max_val, head_rf[c]);
      }
      for (int c = 0; c < tail; ++c) {
        tail_rf[c] = static_cast<accscalar_t>(in_row[tail_start + c]);
        max_val = max_propagate_nan(max_val, tail_rf[c]);
      }
    }
  }

  const in_vec_t* RESTRICT in_vecs =
      reinterpret_cast<const in_vec_t*>(in_row + peel);
#pragma unroll
  for (int s = 0; s < kMaxVecs; ++s) {
    const int v = sg_lid + s * kSubgroupSize;
    if (v < num_vecs) {
      const in_vec_t p = in_vecs[v];
#pragma unroll
      for (int k = 0; k < kVec; ++k) {
        rf[s][k] = static_cast<accscalar_t>(p[k]);
        max_val = max_propagate_nan(max_val, rf[s][k]);
      }
    }
  }
  max_val = sg_reduce_max_nan(sg, max_val);

  accscalar_t sum_val = accscalar_t(0);
  if constexpr (!kAligned) {
    if (sg_lid == 0) {
      for (int c = 0; c < peel; ++c) {
        head_rf[c] = exp_diff_safe(head_rf[c], max_val);
        sum_val += head_rf[c];
      }
      for (int c = 0; c < tail; ++c) {
        tail_rf[c] = exp_diff_safe(tail_rf[c], max_val);
        sum_val += tail_rf[c];
      }
    }
  }
#pragma unroll
  for (int s = 0; s < kMaxVecs; ++s) {
    const int v = sg_lid + s * kSubgroupSize;
    if (v < num_vecs) {
#pragma unroll
      for (int k = 0; k < kVec; ++k) {
        rf[s][k] = exp_diff_safe(rf[s][k], max_val);
        sum_val += rf[s][k];
      }
    }
  }
  sum_val = sycl::reduce_over_group(sg, sum_val, sycl::plus<accscalar_t>());
  const accscalar_t inv_sum = safe_inv_sum(sum_val);

  outscalar_t* RESTRICT out_al = out_row + peel;
#pragma unroll
  for (int s = 0; s < kMaxVecs; ++s) {
    const int v = sg_lid + s * kSubgroupSize;
    if (v < num_vecs) {
      store_normalized_vec<outscalar_t, accscalar_t, kVec>(
          out_al, v, rf[s], inv_sum);
    }
  }
  if constexpr (!kAligned) {
    if (sg_lid == 0) {
      for (int c = 0; c < peel; ++c) {
        out_row[c] = static_cast<outscalar_t>(head_rf[c] * inv_sum);
      }
      for (int c = 0; c < tail; ++c) {
        out_row[tail_start + c] =
            static_cast<outscalar_t>(tail_rf[c] * inv_sum);
      }
    }
  }
}

template <
    typename SG,
    typename scalar_t,
    typename accscalar_t,
    int kItemsPerRow,
    int kMaxElemsPerItem>
inline void softmax_subrow_reduce(
    const SG& sg,
    const scalar_t* in_row,
    scalar_t* out_row,
    int dim_size,
    int item_in_row,
    bool valid) {
  constexpr accscalar_t kNegInf = -std::numeric_limits<accscalar_t>::infinity();
  accscalar_t rf[kMaxElemsPerItem];
  accscalar_t max_val = valid ? kNegInf : accscalar_t(0);
  if (valid) {
#pragma unroll
    for (int s = 0; s < kMaxElemsPerItem; ++s) {
      const int c = item_in_row + s * kItemsPerRow;
      if (c < dim_size) {
        rf[s] = static_cast<accscalar_t>(in_row[c]);
        max_val = max_propagate_nan(max_val, rf[s]);
      }
    }
  }
  if constexpr (kItemsPerRow == kSubgroupSize) {
    max_val = sg_reduce_max_nan(sg, max_val);
  } else {
#pragma unroll
    for (int m = 1; m < kItemsPerRow; m <<= 1) {
      max_val = max_propagate_nan(
          max_val, sycl::permute_group_by_xor(sg, max_val, m));
    }
  }

  accscalar_t sum_val = valid ? accscalar_t(0) : accscalar_t(1);
  if (valid) {
#pragma unroll
    for (int s = 0; s < kMaxElemsPerItem; ++s) {
      const int c = item_in_row + s * kItemsPerRow;
      if (c < dim_size) {
        rf[s] = exp_diff_safe(rf[s], max_val);
        sum_val += rf[s];
      }
    }
  }
  if constexpr (kItemsPerRow == kSubgroupSize) {
    sum_val = sycl::reduce_over_group(sg, sum_val, sycl::plus<accscalar_t>());
  } else {
#pragma unroll
    for (int m = 1; m < kItemsPerRow; m <<= 1) {
      sum_val += sycl::permute_group_by_xor(sg, sum_val, m);
    }
  }

  if (valid) {
    const accscalar_t inv_sum = safe_inv_sum(sum_val);
#pragma unroll
    for (int s = 0; s < kMaxElemsPerItem; ++s) {
      const int c = item_in_row + s * kItemsPerRow;
      if (c < dim_size) {
        out_row[c] = static_cast<scalar_t>(rf[s] * inv_sum);
      }
    }
  }
}

// Multi-row SLM-coalesced kernel for unaligned/odd-width 2-byte contiguous
// rows: loads kRowsPerWG consecutive rows via coalesced 16B vectors into SLM,
// computes softmax per row in registers, and stores coalesced 16B vectors.
template <
    typename scalar_t,
    typename accscalar_t,
    int kRowsPerWG,
    int kItemsPerRow,
    int kMaxElemsPerItem>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::sub_group_size<kSubgroupSize>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void softmax_slm_multirow_kernel(
    const scalar_t* RESTRICT in_ptr,
    scalar_t* RESTRICT out_ptr,
    int64_t outer_size,
    int dim_size) {
  constexpr int kVec = kVecBytes / sizeof(scalar_t);
  static_assert(
      kRowsPerWG % kVec == 0,
      "kRowsPerWG must be a multiple of kVec so kRowsPerWG * dim_size is "
      "always 16B-aligned");
  using vec_t = memory::aligned_vector<scalar_t, kVec>;
  constexpr int kWG = kRowsPerWG * kItemsPerRow;

  auto item = syclext::this_work_item::get_nd_item<1>();
  auto sg = item.get_sub_group();
  const int sg_lid = static_cast<int>(sg.get_local_linear_id());
  const int lid = static_cast<int>(item.get_local_linear_id());
  const int64_t row_base = static_cast<int64_t>(item.get_group(0)) * kRowsPerWG;
  const int local_row = lid / kItemsPerRow;
  const int item_in_row = sg_lid & (kItemsPerRow - 1);

  if (row_base + kRowsPerWG <= outer_size) {
    vec_t* slm_vecs = local_scratch_ptr<vec_t>();
    const int num_vecs = (kRowsPerWG * dim_size) / kVec;
    const vec_t* RESTRICT in_v =
        reinterpret_cast<const vec_t*>(in_ptr + row_base * dim_size);
    for (int v = lid; v < num_vecs; v += kWG) {
      slm_vecs[v] = in_v[v];
    }
    sycl::group_barrier(item.get_group());

    scalar_t* row_slm =
        reinterpret_cast<scalar_t*>(slm_vecs) + local_row * dim_size;
    softmax_subrow_reduce<
        decltype(sg),
        scalar_t,
        accscalar_t,
        kItemsPerRow,
        kMaxElemsPerItem>(sg, row_slm, row_slm, dim_size, item_in_row, true);
    sycl::group_barrier(item.get_group());

    vec_t* RESTRICT out_v =
        reinterpret_cast<vec_t*>(out_ptr + row_base * dim_size);
    for (int v = lid; v < num_vecs; v += kWG) {
      out_v[v] = slm_vecs[v];
    }
  } else {
    const int64_t row = row_base + local_row;
    const bool valid = (row < outer_size);
    const scalar_t* in_row = valid ? (in_ptr + row * dim_size) : nullptr;
    scalar_t* out_row = valid ? (out_ptr + row * dim_size) : nullptr;
    softmax_subrow_reduce<
        decltype(sg),
        scalar_t,
        accscalar_t,
        kItemsPerRow,
        kMaxElemsPerItem>(sg, in_row, out_row, dim_size, item_in_row, valid);
  }
}

// Unified zero-copy outer-strided (stride(dim) == 1) single-pass kernel.
// Supports both single-subgroup rows (cols_per_row == 32, zero SLM / barriers)
// and multi-subgroup rows (cols_per_row > 32, SLM subgroup reduction).
template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    int kMaxPerItem,
    bool kMultiSubgroup>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::sub_group_size<kSubgroupSize>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void softmax_outer_strided_kernel(
    const inscalar_t* RESTRICT in_ptr,
    outscalar_t* RESTRICT out_ptr,
    int64_t outer_size,
    int dim_size,
    OuterStrideDesc outer_desc) {
  constexpr accscalar_t kNegInf = -std::numeric_limits<accscalar_t>::infinity();
  auto item = syclext::this_work_item::get_nd_item<1>();
  auto sg = item.get_sub_group();
  const int wg_size = static_cast<int>(item.get_local_range(0));
  const int sg_id = static_cast<int>(sg.get_group_linear_id());
  const int sg_lid = static_cast<int>(sg.get_local_linear_id());

  const int cols_per_row = kMultiSubgroup ? wg_size : kSubgroupSize;
  const int col_idx =
      kMultiSubgroup ? static_cast<int>(item.get_local_linear_id()) : sg_lid;
  const int rows_per_wg = kMultiSubgroup ? 1 : (wg_size / kSubgroupSize);
  const int64_t row = kMultiSubgroup
      ? static_cast<int64_t>(item.get_group(0))
      : (static_cast<int64_t>(item.get_group(0)) * rows_per_wg + sg_id);
  if (row >= outer_size) {
    return;
  }

  int64_t off = (sg_lid == 0) ? outer_desc.offset(row) : 0;
  off = sycl::group_broadcast(sg, off, 0);
  const inscalar_t* RESTRICT in_row = in_ptr + off;

  accscalar_t rf[kMaxPerItem];
  accscalar_t max_val = kNegInf;
#pragma unroll
  for (int s = 0; s < kMaxPerItem; ++s) {
    const int c = col_idx + s * cols_per_row;
    if (c < dim_size) {
      rf[s] = static_cast<accscalar_t>(in_row[c]);
      max_val = max_propagate_nan(max_val, rf[s]);
    }
  }
  max_val = sg_reduce_max_nan(sg, max_val);

  if constexpr (kMultiSubgroup) {
    const int num_sgs = wg_size / kSubgroupSize;
    accscalar_t* slm_max = local_scratch_ptr<accscalar_t>();
    if (sg_lid == 0) {
      slm_max[sg_id] = max_val;
    }
    sycl::group_barrier(item.get_group());
    max_val = kNegInf;
    for (int s = 0; s < num_sgs; ++s) {
      max_val = max_propagate_nan(max_val, slm_max[s]);
    }
  }

  accscalar_t sum_val = accscalar_t(0);
#pragma unroll
  for (int s = 0; s < kMaxPerItem; ++s) {
    const int c = col_idx + s * cols_per_row;
    if (c < dim_size) {
      rf[s] = exp_diff_safe(rf[s], max_val);
      sum_val += rf[s];
    }
  }
  sum_val = sycl::reduce_over_group(sg, sum_val, sycl::plus<accscalar_t>());

  if constexpr (kMultiSubgroup) {
    const int num_sgs = wg_size / kSubgroupSize;
    accscalar_t* slm_sum = local_scratch_ptr<accscalar_t>() + num_sgs;
    if (sg_lid == 0) {
      slm_sum[sg_id] = sum_val;
    }
    sycl::group_barrier(item.get_group());
    sum_val = accscalar_t(0);
    for (int s = 0; s < num_sgs; ++s) {
      sum_val += slm_sum[s];
    }
  }

  const accscalar_t inv_sum = safe_inv_sum(sum_val);
  outscalar_t* RESTRICT out_row = out_ptr + row * dim_size;
#pragma unroll
  for (int s = 0; s < kMaxPerItem; ++s) {
    const int c = col_idx + s * cols_per_row;
    if (c < dim_size) {
      out_row[c] = static_cast<outscalar_t>(rf[s] * inv_sum);
    }
  }
}

// Subgroup-cooperative 16B-vectorized strided spatial softmax (dim_size > 8,
// inner_size % kVec == 0, contiguous inner dims).
template <typename scalar_t, typename accscalar_t, int kVec>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::sub_group_size<kSubgroupSize>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void softmax_strided_spatial_vec_sg_kernel(
    const scalar_t* RESTRICT in_ptr,
    scalar_t* RESTRICT out_ptr,
    StridedSpatialDesc desc) {
  using vec_t = memory::aligned_vector<scalar_t, kVec>;
  constexpr accscalar_t kNegInf = -std::numeric_limits<accscalar_t>::infinity();

  auto item = syclext::this_work_item::get_nd_item<1>();
  auto sg = item.get_sub_group();
  const int sgs_per_wg =
      static_cast<int>(item.get_local_range(0)) / kSubgroupSize;
  const int64_t fid = static_cast<int64_t>(item.get_group(0)) * sgs_per_wg +
      static_cast<int64_t>(sg.get_group_linear_id());
  if (fid >= desc.total_vec_fibers) {
    return;
  }
  const int sg_lid = static_cast<int>(sg.get_local_linear_id());

  int64_t in_base_v = 0;
  int64_t out_base_v = 0;
  if (sg_lid == 0) {
    if (desc.use_u32) {
      const auto iv_dm =
          desc.u_inner_div.divmod(static_cast<unsigned int>(fid));
      unsigned int u = iv_dm.div;
      in_base_v = static_cast<int64_t>(iv_dm.mod);
      out_base_v = static_cast<int64_t>(iv_dm.mod);
      for (int d = desc.ndims_outer - 1; d >= 0; --d) {
        const auto dm = desc.u_outer_divs[d].divmod(u);
        u = dm.div;
        in_base_v += static_cast<int64_t>(dm.mod) * desc.in_outer_vstrides[d];
        out_base_v += static_cast<int64_t>(dm.mod) * desc.out_outer_vstrides[d];
      }
    } else {
      int64_t rem = fid;
      const int64_t iv = rem % desc.inner_vecs;
      rem /= desc.inner_vecs;
      in_base_v = iv;
      out_base_v = iv;
      for (int d = desc.ndims_outer - 1; d >= 0; --d) {
        const int64_t c = rem % desc.outer_sizes[d];
        rem /= desc.outer_sizes[d];
        in_base_v += c * desc.in_outer_vstrides[d];
        out_base_v += c * desc.out_outer_vstrides[d];
      }
    }
  }
  in_base_v = sycl::group_broadcast(sg, in_base_v, 0);
  out_base_v = sycl::group_broadcast(sg, out_base_v, 0);

  const vec_t* RESTRICT in_v =
      reinterpret_cast<const vec_t*>(in_ptr) + in_base_v;
  vec_t* RESTRICT out_v = reinterpret_cast<vec_t*>(out_ptr) + out_base_v;

  if (desc.dim_size <= kStridedSpatialRegLimit * kSubgroupSize) {
    vec_t p_reg[kStridedSpatialRegLimit];
    accscalar_t m[kVec];
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
      m[k] = kNegInf;
    }
#pragma unroll
    for (int s = 0; s < kStridedSpatialRegLimit; ++s) {
      const int64_t d = sg_lid + s * kSubgroupSize;
      if (d < desc.dim_size) {
        p_reg[s] = in_v[d * desc.in_dim_vstride];
#pragma unroll
        for (int k = 0; k < kVec; ++k) {
          m[k] = max_propagate_nan(m[k], static_cast<accscalar_t>(p_reg[s][k]));
        }
      }
    }
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
      m[k] = sg_reduce_max_nan(sg, m[k]);
    }

    accscalar_t sum_v[kVec];
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
      sum_v[k] = accscalar_t(0);
    }
#pragma unroll
    for (int s = 0; s < kStridedSpatialRegLimit; ++s) {
      const int64_t d = sg_lid + s * kSubgroupSize;
      if (d < desc.dim_size) {
#pragma unroll
        for (int k = 0; k < kVec; ++k) {
          sum_v[k] +=
              exp_diff_safe(static_cast<accscalar_t>(p_reg[s][k]), m[k]);
        }
      }
    }
    accscalar_t inv[kVec];
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
      sum_v[k] =
          sycl::reduce_over_group(sg, sum_v[k], sycl::plus<accscalar_t>());
      inv[k] = safe_inv_sum(sum_v[k]);
    }
#pragma unroll
    for (int s = 0; s < kStridedSpatialRegLimit; ++s) {
      const int64_t d = sg_lid + s * kSubgroupSize;
      if (d < desc.dim_size) {
        vec_t o;
#pragma unroll
        for (int k = 0; k < kVec; ++k) {
          const accscalar_t e =
              exp_diff_safe(static_cast<accscalar_t>(p_reg[s][k]), m[k]);
          o[k] = static_cast<scalar_t>(e * inv[k]);
        }
        out_v[d * desc.out_dim_vstride] = o;
      }
    }
  } else {
    accscalar_t m[kVec];
    accscalar_t s[kVec];
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
      m[k] = kNegInf;
      s[k] = accscalar_t(0);
    }
    for (int64_t d = sg_lid; d < desc.dim_size; d += kSubgroupSize) {
      const vec_t p = in_v[d * desc.in_dim_vstride];
#pragma unroll
      for (int k = 0; k < kVec; ++k) {
        online_update(m[k], s[k], static_cast<accscalar_t>(p[k]));
      }
    }
    accscalar_t inv[kVec];
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
#pragma unroll
      for (int mask = kSubgroupSize / 2; mask >= 1; mask >>= 1) {
        const accscalar_t om = sycl::permute_group_by_xor(sg, m[k], mask);
        const accscalar_t os = sycl::permute_group_by_xor(sg, s[k], mask);
        online_combine(m[k], s[k], om, os);
      }
      inv[k] = safe_inv_sum(s[k]);
    }
    for (int64_t d = sg_lid; d < desc.dim_size; d += kSubgroupSize) {
      const vec_t p = in_v[d * desc.in_dim_vstride];
      vec_t o;
#pragma unroll
      for (int k = 0; k < kVec; ++k) {
        const accscalar_t v = static_cast<accscalar_t>(p[k]);
        o[k] = static_cast<scalar_t>(
            std::isnan(inv[k]) ? inv[k] : (std::exp(v - m[k]) * inv[k]));
      }
      out_v[d * desc.out_dim_vstride] = o;
    }
  }
}

inline bool build_outer_desc(
    const at::Tensor& in,
    int64_t dim,
    OuterStrideDesc& desc) {
  const int64_t dim_size = in.size(dim);
  if (in.is_contiguous()) {
    desc.ndims = 1;
    desc.is_contig = true;
    desc.use_u32 = true;
    desc.contig_stride = dim_size;
    return true;
  }
  int64_t sz[kMaxOuterDims];
  int64_t st[kMaxOuterDims];
  int cnt = 0;
  for (int64_t d = 0; d < in.dim(); ++d) {
    if (d == dim || in.size(d) <= 1) {
      continue;
    }
    const int64_t s = in.size(d);
    const int64_t r = in.stride(d);
    if (cnt > 0 && st[cnt - 1] == s * r) {
      sz[cnt - 1] *= s;
      st[cnt - 1] = r;
    } else {
      if (cnt >= kMaxOuterDims) {
        return false;
      }
      sz[cnt] = s;
      st[cnt] = r;
      ++cnt;
    }
  }
  if (cnt == 0) {
    desc.ndims = 0;
    desc.is_contig = true;
    desc.use_u32 = true;
    desc.contig_stride = 0;
    return true;
  }
  if (cnt == 1 && st[0] == dim_size) {
    desc.ndims = 1;
    desc.is_contig = true;
    desc.use_u32 = true;
    desc.contig_stride = dim_size;
    return true;
  }
  int64_t tot = 1;
  for (int i = 0; i < cnt; ++i) {
    tot *= sz[i];
  }
  desc.ndims = cnt;
  desc.is_contig = false;
  desc.contig_stride = 0;
  desc.use_u32 = (tot <= std::numeric_limits<int32_t>::max());
  for (int i = 0; i < cnt; ++i) {
    desc.sizes[i] = sz[i];
    if (desc.use_u32) {
      desc.u_divs[i] = at::detail::IntDivider<unsigned int>(
          static_cast<unsigned int>(sz[i]));
    }
    desc.strides[i] = st[i];
  }
  return true;
}

template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    int kVec,
    int kItemsPerRow,
    bool Backward = false>
inline bool launch_subrow_vec(
    const inscalar_t* in_ptr,
    outscalar_t* out_ptr,
    int64_t outer_size,
    int num_vecs,
    const inscalar_t* probs = nullptr) {
  constexpr auto kfn = softmax_subrow_vec_kernel<
      inscalar_t,
      outscalar_t,
      accscalar_t,
      kVec,
      kItemsPerRow,
      Backward>;
  const int64_t max_wg =
      static_cast<int64_t>(at::xpu::getKernelMaxWorkGroupSize<kfn>());
  const int64_t wg_size = static_cast<int64_t>(std::bit_floor(
      static_cast<uint64_t>(std::min<int64_t>(kSubrowMaxWgSize, max_wg))));
  if (wg_size < kSubgroupSize) {
    return false;
  }
  const int64_t rows_per_wg = wg_size / kItemsPerRow;
  const int64_t num_wgs = at::ceil_div<int64_t>(outer_size, rows_per_wg);
  sycl_kernel_submit<kfn>(
      num_wgs * wg_size,
      wg_size,
      getCurrentXPUStream(),
      0,
      in_ptr,
      out_ptr,
      outer_size,
      num_vecs,
      probs);
  return true;
}

template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    int kVec,
    int kMaxVecs,
    bool kAligned>
inline bool launch_sg_vec(
    const inscalar_t* in_ptr,
    outscalar_t* out_ptr,
    int64_t outer_size,
    int dim_size,
    int64_t desired_rows_per_wg) {
  constexpr auto kfn = softmax_sg_vec_kernel<
      inscalar_t,
      outscalar_t,
      accscalar_t,
      kVec,
      kMaxVecs,
      kAligned>;
  const int64_t max_wg =
      static_cast<int64_t>(at::xpu::getKernelMaxWorkGroupSize<kfn>());
  const int64_t wg_size =
      static_cast<int64_t>(std::bit_floor(static_cast<uint64_t>(
          std::min<int64_t>(desired_rows_per_wg * kSubgroupSize, max_wg))));
  if (wg_size < kSubgroupSize) {
    return false;
  }
  const int64_t rows_per_wg = wg_size / kSubgroupSize;
  const int64_t num_wgs = at::ceil_div<int64_t>(outer_size, rows_per_wg);
  sycl_kernel_submit<kfn>(
      num_wgs * wg_size,
      wg_size,
      getCurrentXPUStream(),
      0,
      in_ptr,
      out_ptr,
      outer_size,
      dim_size);
  return true;
}

template <
    typename scalar_t,
    typename accscalar_t,
    int kRowsPerWG,
    int kItemsPerRow,
    int kMaxElemsPerItem>
inline bool launch_slm_multirow(
    const scalar_t* in_ptr,
    scalar_t* out_ptr,
    int64_t outer_size,
    int dim_size,
    int64_t dev_slm_bytes) {
  constexpr auto kfn = softmax_slm_multirow_kernel<
      scalar_t,
      accscalar_t,
      kRowsPerWG,
      kItemsPerRow,
      kMaxElemsPerItem>;
  constexpr int64_t kWG = static_cast<int64_t>(kRowsPerWG) * kItemsPerRow;
  const int64_t slm_bytes =
      static_cast<int64_t>(kRowsPerWG) * dim_size * sizeof(scalar_t);
  if (static_cast<int64_t>(at::xpu::getKernelMaxWorkGroupSize<kfn>()) < kWG ||
      slm_bytes > dev_slm_bytes) {
    return false;
  }
  const int64_t num_wgs = at::ceil_div<int64_t>(outer_size, kRowsPerWG);
  sycl_kernel_submit<kfn>(
      num_wgs * kWG,
      kWG,
      getCurrentXPUStream(),
      static_cast<size_t>(slm_bytes),
      in_ptr,
      out_ptr,
      outer_size,
      dim_size);
  return true;
}

template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    int kMaxPerItem,
    bool kMultiSubgroup>
inline bool launch_outer_strided(
    const inscalar_t* in_ptr,
    outscalar_t* out_ptr,
    int64_t outer_size,
    int dim_size,
    const OuterStrideDesc& odesc,
    int64_t desired_wg,
    int64_t dev_slm_bytes) {
  constexpr auto kfn = softmax_outer_strided_kernel<
      inscalar_t,
      outscalar_t,
      accscalar_t,
      kMaxPerItem,
      kMultiSubgroup>;
  const int64_t max_wg =
      static_cast<int64_t>(at::xpu::getKernelMaxWorkGroupSize<kfn>());
  const int64_t wg_size = static_cast<int64_t>(std::bit_floor(
      static_cast<uint64_t>(std::min<int64_t>(desired_wg, max_wg))));
  if (wg_size < (kMultiSubgroup ? desired_wg : kSubgroupSize)) {
    return false;
  }
  const int64_t slm_bytes = kMultiSubgroup
      ? (2 * (wg_size / kSubgroupSize) *
         static_cast<int64_t>(sizeof(accscalar_t)))
      : 0;
  if (slm_bytes > dev_slm_bytes) {
    return false;
  }
  const int64_t rows_per_wg = kMultiSubgroup ? 1 : (wg_size / kSubgroupSize);
  const int64_t num_wgs = at::ceil_div<int64_t>(outer_size, rows_per_wg);
  sycl_kernel_submit<kfn>(
      num_wgs * wg_size,
      wg_size,
      getCurrentXPUStream(),
      static_cast<size_t>(slm_bytes),
      in_ptr,
      out_ptr,
      outer_size,
      dim_size,
      odesc);
  return true;
}

template <int kVec>
inline bool build_strided_spatial_desc(
    const at::Tensor& in_work,
    const at::Tensor& out_work,
    int64_t dim,
    int64_t inner_size,
    StridedSpatialDesc& desc) {
  const int64_t ndim = in_work.dim();
  int64_t expected_stride = 1;
  for (int64_t d = ndim - 1; d > dim; --d) {
    if (in_work.size(d) > 1) {
      if (in_work.stride(d) != expected_stride ||
          out_work.stride(d) != expected_stride) {
        return false;
      }
      expected_stride *= in_work.size(d);
    }
  }

  int64_t outer_sizes[kMaxSpatialOuterDims];
  int64_t in_outer_strides[kMaxSpatialOuterDims];
  int64_t out_outer_strides[kMaxSpatialOuterDims];
  int outer_cnt = 0;
  for (int64_t d = 0; d < dim; ++d) {
    if (in_work.size(d) <= 1) {
      continue;
    }
    const int64_t dim_len = in_work.size(d);
    const int64_t in_stride = in_work.stride(d);
    const int64_t out_stride = out_work.stride(d);
    if ((in_stride % kVec != 0) || (out_stride % kVec != 0)) {
      return false;
    }
    if (outer_cnt > 0 &&
        in_outer_strides[outer_cnt - 1] == dim_len * in_stride &&
        out_outer_strides[outer_cnt - 1] == dim_len * out_stride) {
      outer_sizes[outer_cnt - 1] *= dim_len;
      in_outer_strides[outer_cnt - 1] = in_stride;
      out_outer_strides[outer_cnt - 1] = out_stride;
    } else {
      if (outer_cnt >= kMaxSpatialOuterDims) {
        return false;
      }
      outer_sizes[outer_cnt] = dim_len;
      in_outer_strides[outer_cnt] = in_stride;
      out_outer_strides[outer_cnt] = out_stride;
      ++outer_cnt;
    }
  }

  const int64_t inner_vecs = inner_size / kVec;
  int64_t total_vec_fibers = inner_vecs;
  desc.ndims_outer = outer_cnt;
  for (int i = 0; i < outer_cnt; ++i) {
    desc.outer_sizes[i] = outer_sizes[i];
    desc.in_outer_vstrides[i] = in_outer_strides[i] / kVec;
    desc.out_outer_vstrides[i] = out_outer_strides[i] / kVec;
    total_vec_fibers *= outer_sizes[i];
  }
  desc.inner_vecs = inner_vecs;
  desc.use_u32 = (total_vec_fibers <= std::numeric_limits<int32_t>::max());
  if (desc.use_u32) {
    desc.u_inner_div = at::detail::IntDivider<unsigned int>(
        static_cast<unsigned int>(inner_vecs));
    for (int i = 0; i < outer_cnt; ++i) {
      desc.u_outer_divs[i] = at::detail::IntDivider<unsigned int>(
          static_cast<unsigned int>(outer_sizes[i]));
    }
  }
  desc.dim_size = in_work.size(dim);
  desc.in_dim_vstride = in_work.stride(dim) / kVec;
  desc.out_dim_vstride = out_work.stride(dim) / kVec;
  desc.total_vec_fibers = total_vec_fibers;
  return true;
}

template <
    typename scalar_t,
    typename accscalar_t,
    int kVec,
    bool Backward = false>
inline bool try_dispatch_nhwc(
    const at::Tensor& in_work,
    const scalar_t* in_ptr,
    scalar_t* out_ptr,
    bool align_vec,
    int64_t dev_slm_bytes,
    const scalar_t* probs = nullptr) {
  const int64_t batch = in_work.size(0);
  const int64_t channels = in_work.size(1);
  const int64_t height = in_work.size(2);
  const int64_t width = in_work.size(3);
  const int64_t stride_n = in_work.stride(0);
  const int64_t stride_h = in_work.stride(2);
  if (!align_vec || channels < kVec || (channels % kVec != 0) || width < kVec ||
      (width % kVec != 0) ||
      width > kNhwcMaxVecsPerItem * kSubgroupSize * kVec ||
      (stride_n % kVec != 0) || (stride_h % kVec != 0)) {
    return false;
  }

  constexpr auto kfn = softmax_nhwc_tile_kernel<
      scalar_t,
      accscalar_t,
      kVec,
      kNhwcMaxVecsPerItem,
      Backward>;
  const int64_t max_wg =
      static_cast<int64_t>(at::xpu::getKernelMaxWorkGroupSize<kfn>());
  int64_t wg_size = static_cast<int64_t>(std::bit_floor(
      static_cast<uint64_t>(std::min<int64_t>(kNhwcMaxWgSize, max_wg))));
  const int64_t max_sgs = wg_size / kSubgroupSize;
  const int64_t max_c_tile = (max_sgs / kVec) * kVec;
  if (max_c_tile < kVec) {
    return false;
  }

  // Pick largest divisor of channels (multiple of kVec) up to max_c_tile.
  int64_t c_tile = kVec;
  for (int64_t cand = std::min(channels, max_c_tile); cand >= kVec;
       cand -= kVec) {
    if (channels % cand == 0) {
      c_tile = cand;
      break;
    }
  }
  wg_size = c_tile * kSubgroupSize;
  const int64_t w_vecs = width / kVec;
  // Odd vector stride avoids SLM bank conflicts across channels.
  const int64_t slm_row_vecs = (w_vecs + 1) | 1;
  const int64_t slm_bytes = (c_tile * slm_row_vecs + kNhwcBankShiftVecs) *
      static_cast<int64_t>(sizeof(memory::aligned_vector<scalar_t, kVec>));
  if (slm_bytes > dev_slm_bytes) {
    return false;
  }

  const int64_t total_tiles = batch * height * (channels / c_tile);
  sycl_kernel_submit<kfn>(
      total_tiles * wg_size,
      wg_size,
      getCurrentXPUStream(),
      static_cast<size_t>(slm_bytes),
      in_ptr,
      out_ptr,
      static_cast<int>(channels),
      static_cast<int>(height),
      static_cast<int>(width),
      static_cast<int>(c_tile),
      static_cast<int>(slm_row_vecs),
      stride_n,
      stride_h,
      probs);
  return true;
}

template <typename scalar_t, typename accscalar_t, int kVec>
inline bool try_dispatch_spatial(
    const at::Tensor& in_work,
    const at::Tensor& out_work,
    const scalar_t* in_ptr,
    scalar_t* out_ptr,
    int64_t dim,
    int64_t inner_size,
    bool align_vec) {
  const int64_t ndim = in_work.dim();
  const int64_t dim_size = in_work.size(dim);
  if (!align_vec || inner_size <= 1 || (inner_size % kVec != 0)) {
    return false;
  }

  if (dim < ndim - 1 && dim_size > kStridedSpatialRegLimit &&
      (in_work.stride(dim) % kVec == 0) && (out_work.stride(dim) % kVec == 0)) {
    StridedSpatialDesc desc{};
    if (build_strided_spatial_desc<kVec>(
            in_work, out_work, dim, inner_size, desc)) {
      constexpr auto kfn =
          softmax_strided_spatial_vec_sg_kernel<scalar_t, accscalar_t, kVec>;
      const int64_t max_wg =
          static_cast<int64_t>(at::xpu::getKernelMaxWorkGroupSize<kfn>());
      const int64_t wg_size =
          static_cast<int64_t>(std::bit_floor(static_cast<uint64_t>(
              std::min<int64_t>(kStridedSpatialMaxWgSize, max_wg))));
      if (wg_size >= kSubgroupSize) {
        const int64_t sgs_per_wg = wg_size / kSubgroupSize;
        const int64_t num_wgs =
            at::ceil_div<int64_t>(desc.total_vec_fibers, sgs_per_wg);
        sycl_kernel_submit<kfn>(
            num_wgs * wg_size,
            wg_size,
            getCurrentXPUStream(),
            0,
            in_ptr,
            out_ptr,
            desc);
        return true;
      }
    }
  }

  return false;
}

template <int WG, int Items>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::sub_group_size<kSubgroupSize>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void softmax_striped_kernel(
    const float* RESTRICT in,
    float* RESTRICT out,
    int width) {
  const auto it = syclext::this_work_item::get_nd_item<1>();
  const int local_id = it.get_local_linear_id();
  const int base = static_cast<int>(it.get_group_linear_id()) * width;
  constexpr float neg_inf = -std::numeric_limits<float>::infinity();
  float v[Items];
  float mx = neg_inf;
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    const int col = local_id + i * WG;
    v[i] = col < width ? in[base + col] : neg_inf;
    mx = sycl::fmax(mx, v[i]);
  }
  mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
  float sum = 0;
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    v[i] = sycl::exp(v[i] - mx);
    sum += v[i];
  }
  const float inv =
      1.0f / sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    const int col = local_id + i * WG;
    if (col < width)
      out[base + col] = v[i] * inv;
  }
}

template <int WG, int Items>
static bool striped(const Tensor& x, const Tensor& y, int width) {
  constexpr auto kfn = softmax_striped_kernel<WG, Items>;
  if (at::xpu::getKernelMaxWorkGroupSize<kfn>() < WG) {
    return false;
  }
  // One work-group reduces one row. Use four subgroups for the shortest
  // rows and eight for wider rows to keep at most eight values per item.
  const auto rows = x.numel() / width;
  sycl_kernel_submit<kfn>(
      rows * WG,
      WG,
      getCurrentXPUStream(),
      0,
      x.const_data_ptr<float>(),
      y.mutable_data_ptr<float>(),
      width);
  return true;
}

// Small batches need enough independent lanes to saturate the device.
inline bool try_striped(
    const Tensor& x,
    const Tensor& y,
    int64_t dim,
    bool promote) {
  if (promote || x.scalar_type() != at::kFloat ||
      y.scalar_type() != at::kFloat || x.dim() == 0 ||
      (dim != -1 && dim != x.dim() - 1) || !x.is_contiguous() ||
      !y.is_contiguous() || x.numel() == 0 || x.is_alias_of(y))
    return false;
  const auto width = x.size(-1);
  if (width <= 256 || width > 2048 || x.numel() / width > 1024 ||
      !device_supports_subgroup_size(kSubgroupSize))
    return false;
  if (width <= 512)
    return striped<128, 4>(x, y, width);
  if (width <= 768)
    return striped<256, 3>(x, y, width);
  if (width <= 1024)
    return striped<256, 4>(x, y, width);
  if (width <= 1280)
    return striped<256, 5>(x, y, width);
  if (width <= 1536)
    return striped<256, 6>(x, y, width);
  return striped<256, 8>(x, y, width);
}

template <class T>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void softmax_fiber_pair_kernel(const T* in, T* out, int inner, int count) {
  const auto item = syclext::this_work_item::get_nd_item<1>();
  XPU_KERNEL_LOOP(item, pair, count) {
    const int i = pair + (pair / inner) * inner;
    const float a = in[i], b = in[i + inner];
    const float m = sycl::fmax(a, b);
    const float p = sycl::exp(a - m), q = sycl::exp(b - m);
    const float inv = 1.f / (p + q);
    out[i] = T(p * inv);
    out[i + inner] = T(q * inv);
  }
}

template <class T>
void fiber_pair(const Tensor& x, const Tensor& y, int inner) {
  const int count = x.numel() / 2;
  constexpr auto kfn = softmax_fiber_pair_kernel<T>;
  const auto wg = at::xpu::getKernelMaxWorkGroupSize<kfn>();
  const auto groups = xpuKernelLoopGroupRange(count, wg);
  sycl_kernel_submit<kfn>(
      groups * wg,
      wg,
      getCurrentXPUStream(),
      0,
      x.const_data_ptr<T>(),
      y.mutable_data_ptr<T>(),
      inner,
      count);
}

template <class T>
bool try_rows(const Tensor& x, const Tensor& y, int64_t d) {
  const int64_t w = x.size(d);
  const int64_t rows = x.numel() / w;
  const auto* in = x.const_data_ptr<T>();
  auto* out = y.mutable_data_ptr<T>();
  const bool aligned = ((uintptr_t(in) | uintptr_t(out)) & 15) == 0;
  const int64_t slm = at::xpu::getDeviceLocalMemSize();
  if (d != x.dim() - 1) {
    if (w == 2 && x.is_contiguous()) {
      fiber_pair<T>(x, y, x.stride(d));
      return true;
    }
    int64_t inner = 1;
    for (auto j = d + 1; j < x.dim(); ++j)
      inner *= x.size(j);
    return try_dispatch_spatial<T, float, 8>(x, y, in, out, d, inner, aligned);
  }
  if (!x.is_contiguous()) {
    if (x.dim() == 4 && x.stride(1) == 1 && x.stride(3) == x.size(1))
      return try_dispatch_nhwc<T, float, 8>(x, in, out, aligned, slm);
    if (x.stride(d) != 1 || w > 16)
      return false;
    return try_rows<T>(x.contiguous(), y, d);
  }
  if (!aligned)
    return false;
  if (w % 8 == 0 && w <= 128) {
    const int v = w / 8;
    if (v <= 2)
      return launch_subrow_vec<T, T, float, 8, 2>(in, out, rows, v);
    if (v <= 4)
      return launch_subrow_vec<T, T, float, 8, 4>(in, out, rows, v);
    if (v <= 8)
      return launch_subrow_vec<T, T, float, 8, 8>(in, out, rows, v);
    return launch_subrow_vec<T, T, float, 8, 16>(in, out, rows, v);
  }
  if (w <= 16)
    return launch_slm_multirow<T, float, 64, 2, 8>(in, out, rows, w, slm);
  if (w <= 64)
    return launch_slm_multirow<T, float, 64, 8, 8>(in, out, rows, w, slm);
  if (w <= 256 && w % 8 != 0)
    return launch_slm_multirow<T, float, 16, 32, 8>(in, out, rows, w, slm);
  if (w <= 512 && w % 8 != 0)
    return launch_sg_vec<T, T, float, 8, 4, false>(in, out, rows, w, 4);
  if (w <= 512)
    return launch_sg_vec<T, T, float, 8, 2, true>(
        in, out, rows, w, rows >= 1024 ? 32 : 4);
  return false;
}

inline bool compact(const Tensor& x, const Tensor& y, int64_t dim) {
  if (x.dim() == 0 || x.numel() == 0 || x.scalar_type() != y.scalar_type())
    return false;
  const int64_t d = at::maybe_wrap_dim(dim, x.dim());
  if (try_striped(x, y, d, false))
    return true;
  if (!canUse32BitIndexMath(x) || !canUse32BitIndexMath(y) ||
      !device_supports_subgroup_size(32))
    return false;
  if (x.scalar_type() == at::kHalf)
    return try_rows<at::Half>(x, y, d);
  if (x.scalar_type() == at::kBFloat16)
    return try_rows<at::BFloat16>(x, y, d);
  if (x.scalar_type() == at::kFloat && d == x.dim() - 1 && x.stride(d) == 1) {
    const int w = x.size(d);
    const auto* in = x.const_data_ptr<float>();
    auto* out = y.mutable_data_ptr<float>();
    if (x.is_contiguous() && w <= 256 && w % 4 == 0 &&
        ((uintptr_t(in) | uintptr_t(out)) & 15) == 0)
      return launch_sg_vec<float, float, float, 4, 2, true>(
          in, out, x.numel() / w, w, 4);
    OuterStrideDesc desc{};
    if (!x.is_contiguous() && w <= kOuterStridedSgMediumMaxDim &&
        build_outer_desc(x, d, desc))
      return launch_outer_strided<float, float, float, 18, false>(
          in,
          out,
          x.numel() / w,
          w,
          desc,
          256,
          at::xpu::getDeviceLocalMemSize());
  }
  return false;
}
template <class T>
bool try_backward(const Tensor& grad, const Tensor& prob, const Tensor& dst) {
  const auto* in = grad.const_data_ptr<T>();
  const auto* p = prob.const_data_ptr<T>();
  auto* out = dst.mutable_data_ptr<T>();
  constexpr int V = 16 / sizeof(T);
  const int w = grad.size(-1);
  if ((uintptr_t(in) | uintptr_t(p) | uintptr_t(out)) & 15)
    return false;
  if (!grad.is_contiguous()) {
    if (grad.dim() != 4 || grad.stride(1) != 1 ||
        grad.stride(3) != grad.size(1))
      return false;
    return try_dispatch_nhwc<T, float, V, true>(
        grad, in, out, true, at::xpu::getDeviceLocalMemSize(), p);
  }
  if (w % V != 0 || w > 32 * V)
    return false;
  const int n = w / V;
  const int64_t rows = grad.numel() / w;
  if (n <= 2)
    return launch_subrow_vec<T, T, float, V, 2, true>(in, out, rows, n, p);
  if (n <= 8)
    return launch_subrow_vec<T, T, float, V, 8, true>(in, out, rows, n, p);
  if (n <= 16)
    return launch_subrow_vec<T, T, float, V, 16, true>(in, out, rows, n, p);
  return launch_subrow_vec<T, T, float, V, 32, true>(in, out, rows, n, p);
}
} // namespace softmax_fwd_opt

void _softmax_kernel(
    const Tensor& input,
    const int64_t dim,
    const bool half_to_float,
    const Tensor& output) {
  if (!output.is_contiguous() || output.is_alias_of(input)) {
    Tensor tmp = at::empty_like(output, MemoryFormat::Contiguous);
    _softmax_kernel(input, dim, half_to_float, tmp);
    output.copy_(tmp);
    return;
  }
  if (!half_to_float && softmax_fwd_opt::compact(input, output, dim)) {
    return;
  }
  return host_softmax<false>(input.contiguous(), dim, half_to_float, output);
}

void _log_softmax_kernel(
    const Tensor& input,
    const int64_t dim,
    const bool half_to_float,
    const Tensor& output) {
  host_softmax<true>(input.contiguous(), dim, half_to_float, output);
}

void _softmax_backward_kernel(
    const Tensor& grad,
    const Tensor& output,
    int64_t dim,
    bool half_to_float,
    const Tensor& grad_input) {
  if (!half_to_float && grad.dim() > 0 && grad.numel() > 0 &&
      (dim == -1 || dim == grad.dim() - 1) && output.is_contiguous() &&
      grad_input.is_contiguous() && !grad_input.is_alias_of(grad) &&
      !grad_input.is_alias_of(output) && grad.sizes() == output.sizes() &&
      grad.sizes() == grad_input.sizes() &&
      grad.scalar_type() == output.scalar_type() &&
      grad.scalar_type() == grad_input.scalar_type() &&
      canUse32BitIndexMath(grad) && canUse32BitIndexMath(output) &&
      softmax_fwd_opt::device_supports_subgroup_size(32)) {
    if (grad.scalar_type() == at::kBFloat16 &&
        softmax_fwd_opt::try_backward<at::BFloat16>(grad, output, grad_input))
      return;
    if (grad.scalar_type() == at::kFloat &&
        softmax_fwd_opt::try_backward<float>(grad, output, grad_input))
      return;
  }
  return host_softmax_backward<false>(
      grad.contiguous(), output.contiguous(), dim, half_to_float, grad_input);
}

void _log_softmax_backward_kernel(
    const Tensor& grad,
    const Tensor& output,
    int64_t dim,
    bool half_to_float,
    const Tensor& grad_input) {
  host_softmax_backward<true>(
      grad.contiguous(), output.contiguous(), dim, half_to_float, grad_input);
}

Tensor _safe_softmax_kernel(
    const Tensor& self,
    int64_t dim,
    const bool half_to_float) {
  auto output_options =
      self.options().memory_format(LEGACY_CONTIGUOUS_MEMORY_FORMAT);
  if (half_to_float) {
    output_options = output_options.dtype(ScalarType::Float);
  }
  Tensor output = at::empty_like(self, output_options);
  AT_DISPATCH_FLOATING_TYPES_AND2(
      ScalarType::Half,
      ScalarType::BFloat16,
      self.scalar_type(),
      "_safe_softmax",
      [&] {
        host_softmax<false, true>(
            self.contiguous(), dim, half_to_float, output);
      });

  return output;
}

Tensor masked_softmax_kernel(
    const Tensor& input_,
    const Tensor& mask_,
    const std::optional<int64_t> dim_,
    const std::optional<int64_t> mask_type_) {
  Tensor output = at::empty_like(input_, input_.options());
  TORCH_CHECK(
      mask_.scalar_type() == ScalarType::Bool,
      "Mask should be a boolean tensor");

  TORCH_CHECK(mask_type_.has_value(), "Mask Type should be defined");
  int64_t mask_type = mask_type_.value();
  TORCH_CHECK(
      (mask_type == 0) || (mask_type == 1) || (mask_type == 2),
      "Mask Type should be 0 (src_mask), 1 (src_key_padding_mask), or 2 (default_mask)");

  // If input is [B, H, T, T] and mask is [B, T]
  // we have special fast kernel
  // mask_type == 1 => mask_ is a src_key_padding_mask
  bool is_BxT_mask = (mask_type == 1) &&
      (input_.dim() == 4 && mask_.dim() == 2 &&
       input_.size(0) == mask_.size(0) && input_.size(2) == mask_.size(1) &&
       input_.size(3) == mask_.size(1));

  // If input is [B, H, T, T] and mask is [T, T]
  // expand mask to [B, H, T, T] and treat it like regular mask
  // TODO We should have special fast kernel for TxT mask as well
  // mask_type == 0 => mask_ is a src_mask
  bool is_TxT_mask = (mask_type == 0) && input_.dim() == 4 &&
      mask_.dim() == 2 && input_.size(3) == mask_.size(1) &&
      input_.size(2) == mask_.size(0) && mask_.size(0) == mask_.size(1);
  // If mask_type == 2, then mask_.sizes() must equal input_.sizes()
  TORCH_CHECK(
      mask_.sizes() == input_.sizes() || is_BxT_mask || is_TxT_mask,
      "Mask shape should match input. mask: ",
      mask_.sizes(),
      " input: ",
      input_.sizes());

  auto input = input_.dim() == 0 ? input_.view(1) : input_;
  auto mask = mask_.dim() == 0 ? mask_.view(1) : mask_;
  int64_t dim = dim_.has_value() ? dim_.value() : input.dim() - 1;

  if (is_BxT_mask) {
    mask = mask.view({mask_.size(0), 1, 1, mask_.size(1)});
  }
  // Here assumes that the mask is broadcastable for input
  AT_DISPATCH_FLOATING_TYPES_AND2(
      ScalarType::Half,
      ScalarType::BFloat16,
      input.scalar_type(),
      "masked_softmax",
      [&] {
        using accscalar_t = acc_type_device<scalar_t, kXPU>;
        impl::masked_softmax_forward<scalar_t, accscalar_t, false>(
            output, input, dim, mask);
      });
  return output;
}

Tensor masked_softmax_backward_kernel(
    const Tensor& grad_,
    const Tensor& output_,
    const Tensor& mask_,
    const std::optional<int64_t> dim_) {
  Tensor grad_input = at::empty_like(grad_, grad_.options());
  if (grad_.numel() == 0) {
    return grad_input;
  }

  auto grad = grad_.contiguous();
  auto output = output_.contiguous();
  auto mask = mask_.contiguous();
  int64_t dim = dim_.has_value() ? maybe_wrap_dim(dim_.value(), output.dim())
                                 : output.dim() - 1;

  grad = grad.dim() == 0 ? grad.view(1) : grad;
  mask = mask.dim() == 0 ? mask.view(1) : mask;
  output = output.dim() == 0 ? output.view(1) : output;

  TORCH_CHECK(
      dim >= 0 && dim < grad.dim(),
      "dim must be non-negative and less than input dimensions");
  TORCH_CHECK(
      grad.sizes() == mask.sizes(), "Mask shape should match grad shape");
  TORCH_CHECK(
      mask.scalar_type() == ScalarType::Bool,
      "Mask should be a boolean tensor");

  AT_DISPATCH_FLOATING_TYPES_AND2(
      ScalarType::Half,
      ScalarType::BFloat16,
      grad_input.scalar_type(),
      "masked_softmax_backward",
      [&] {
        using accscalar_t = acc_type_device<scalar_t, kXPU>;
        impl::masked_softmax_backward<scalar_t, accscalar_t, false>(
            grad_input, output, grad, mask, dim);
      });
  return grad_input;
}

} // namespace xpu
} // namespace native
} // namespace at
