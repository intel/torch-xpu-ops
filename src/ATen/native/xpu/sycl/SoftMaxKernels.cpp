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
#include <ATen/native/xpu/sycl/Loops.h>
#include <ATen/native/xpu/sycl/MemoryAccessUtils.h>
#include <ATen/xpu/XPUContext.h>
#include <comm/SYCLContext.h>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/_softmax_backward_data.h>
#include <ATen/ops/empty.h>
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
#include <utility>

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
  auto inner_size = input.stride(dim);
  auto dim_size = input.size(dim);
  auto outer_size = input.numel() / (inner_size * dim_size);

  constexpr int float4_size = sizeof(float) * 4;
  // Size the config by the wider dtype so half_to_float reduces in the same
  // order as the float path and gives bitwise-identical results.
  constexpr int max_vec_size =
      float4_size / std::max(sizeof(inscalar_t), sizeof(outscalar_t));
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
  auto inner_size = output.stride(dim);
  auto dim_size = output.size(dim);
  auto outer_size = output.numel() / (dim_size * inner_size);

  constexpr int float4_size = sizeof(float) * 4;
  // Size the config by the wider dtype so half_to_float reduces in the same
  // order as the float path and gives bitwise-identical results.
  constexpr int max_vec_size =
      float4_size / std::max(sizeof(inscalar_t), sizeof(outscalar_t));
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

namespace log_softmax_fwd_opt {

// 128-bit memory transaction width shared across Intel Xe GPUs.
constexpr int kVecBytes = 16;
constexpr int kSubgroupSize16 = 16;
constexpr int kSubgroupSize32 = 32;

// Odd multiplier (coprime to power-of-two subgroup counts) used to de-phase
// subgroup memory accesses across concurrent rows.
constexpr uint32_t kChunkRotationMultiplier = 5u;

// Dimensionless LLC residency and persistent-grid parameters:
//   - Reserve 1/2 of LLC for Pass-1 input reads so rows stay warm for Pass 2
//     while leaving headroom for output writes.
//   - Oversubscribe persistent medium-row grids by 4x resident capacity to
//     amortize tail imbalance across work-groups.
constexpr int64_t kLlcReadBudgetDiv = 2;
constexpr int64_t kPersistentOversubFactor = 4;
constexpr int64_t kSgMaxGridOversub = 64;

struct DeviceLaunchInfo {
  at::DeviceIndex dev_id;
  int64_t xe_cores;
  int64_t xve_per_core;
  int64_t slots_per_core;
  int64_t total_hw_threads;
  int64_t max_work_items;
  int64_t local_mem_bytes;
  int64_t llc_bytes;
  uint32_t cache_line_bytes;
  int64_t min_sg_size;
  int preferred_sg;
  int64_t core_wg_size;
  int64_t half_core_wg_size;
};

inline DeviceLaunchInfo query_device_launch_info(at::DeviceIndex dev_id) {
  const auto* dev_prop = at::xpu::getDeviceProperties(dev_id);
  const auto& sg_sizes = dev_prop->sub_group_sizes;
  auto supports_sg = [&](int sg) {
    return std::find(
               sg_sizes.begin(), sg_sizes.end(), static_cast<size_t>(sg)) !=
        sg_sizes.end();
  };
  const int preferred_sg = supports_sg(kSubgroupSize32)
      ? kSubgroupSize32
      : (supports_sg(kSubgroupSize16) ? kSubgroupSize16 : 0);
  const int64_t xe_cores = std::max<int64_t>(
      1, static_cast<int64_t>(at::xpu::getDeviceXeCoreCount(dev_id)));
  const int64_t xve_per_core = std::max<int64_t>(
      1, static_cast<int64_t>(at::xpu::getDeviceEUCountPerXeCore(dev_id)));
  // gpu_hw_threads_per_eu is the legacy PyTorch XPU DeviceProp API name for
  // concurrent XVE threads per Xe Vector Engine.
  const int64_t threads_per_xve = std::max<int64_t>(
      1, static_cast<int64_t>(dev_prop->gpu_hw_threads_per_eu));
  const int64_t slots_per_core = xve_per_core * threads_per_xve;
  const int64_t total_hw_threads = std::max<int64_t>(
      1, static_cast<int64_t>(at::xpu::getDeviceHWThreads(dev_id)));
  const int64_t max_work_items = std::max<int64_t>(
      1, static_cast<int64_t>(at::xpu::getDeviceMaxWorkItems(dev_id)));
  const int64_t local_mem_bytes =
      static_cast<int64_t>(at::xpu::getDeviceLocalMemSize(dev_id));
  const int64_t llc_bytes =
      static_cast<int64_t>(dev_prop->global_mem_cache_size);
  const uint64_t raw_line =
      static_cast<uint64_t>(dev_prop->global_mem_cache_line_size);
  const uint32_t cache_line_bytes =
      (raw_line >= static_cast<uint64_t>(kVecBytes))
      ? static_cast<uint32_t>(std::bit_floor(raw_line))
      : 64u;
  const int64_t min_sg_size = std::max<int64_t>(
      8, static_cast<int64_t>(at::xpu::getDeviceMinSubGroupSize(dev_id)));
  // One subgroup per XVE in an Xe-core naturally sizes work-groups across
  // Xe architectures (e.g., 256 on 8-XVE BMG/PVC, 512 on 16-XVE DG2/Xe3).
  const int64_t core_wg_size = preferred_sg > 0
      ? static_cast<int64_t>(std::bit_floor(
            static_cast<uint64_t>(preferred_sg) *
            static_cast<uint64_t>(xve_per_core)))
      : 0;
  const int64_t half_core_wg_size =
      preferred_sg > 0 ? std::max<int64_t>(preferred_sg, core_wg_size / 2) : 0;
  return {
      dev_id,
      xe_cores,
      xve_per_core,
      slots_per_core,
      total_hw_threads,
      max_work_items,
      local_mem_bytes,
      llc_bytes,
      cache_line_bytes,
      min_sg_size,
      preferred_sg,
      core_wg_size,
      half_core_wg_size};
}

inline int64_t concurrency_wg_size(
    const DeviceLaunchInfo& info,
    int64_t target_wgs_per_core) {
  // Each hardware thread executes one native (min_sg_size) subgroup, so an
  // Xe-core holds slots_per_core * min_sg_size concurrent work-items.
  const int64_t items_per_core = info.slots_per_core * info.min_sg_size;
  const int64_t target_items =
      std::max<int64_t>(info.min_sg_size, items_per_core / target_wgs_per_core);
  return static_cast<int64_t>(
      std::bit_floor(static_cast<uint64_t>(target_items)));
}

template <auto* KernelFn>
inline int64_t cached_kernel_max_wg_size(at::DeviceIndex dev_id) {
  static thread_local std::pair<at::DeviceIndex, int64_t> cached{-1, 0};
  if (C10_LIKELY(cached.first == dev_id && cached.second > 0)) {
    return cached.second;
  }
  const int64_t max_wg = static_cast<int64_t>(
      at::xpu::getKernelMaxWorkGroupSize<KernelFn>(dev_id));
  cached = {dev_id, max_wg};
  return max_wg;
}

template <auto* KernelFn>
inline int64_t bound_wg_size(
    const DeviceLaunchInfo& info,
    int64_t desired_wg,
    int64_t slm_bytes_per_sg = 0) {
  int64_t cap = std::min<int64_t>(
      desired_wg, cached_kernel_max_wg_size<KernelFn>(info.dev_id));
  if (slm_bytes_per_sg > 0) {
    const int64_t max_sgs = info.local_mem_bytes / slm_bytes_per_sg;
    cap = std::min<int64_t>(cap, max_sgs * info.min_sg_size);
  }
  if (cap < info.min_sg_size) {
    return 0;
  }
  return static_cast<int64_t>(std::bit_floor(static_cast<uint64_t>(cap)));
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

template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    int kVec>
inline void store_log_softmax_vec(
    outscalar_t* RESTRICT out_ptr,
    uint32_t vec_idx,
    const memory::aligned_vector<inscalar_t, kVec>& in_vec,
    accscalar_t row_max,
    accscalar_t log_sum) {
  using out_vec_t = memory::aligned_vector<outscalar_t, kVec>;
  out_vec_t out_vec;
#pragma unroll
  for (int k = 0; k < kVec; ++k) {
    out_vec[k] = static_cast<outscalar_t>(
        (static_cast<accscalar_t>(in_vec[k]) - row_max) - log_sum);
  }
  out_vec_t* RESTRICT out_vecs = reinterpret_cast<out_vec_t*>(out_ptr);
  out_vecs[vec_idx] = out_vec;
}

template <typename accscalar_t>
inline void push_scalar_online(
    accscalar_t& max_val,
    accscalar_t& sum_val,
    accscalar_t val) {
  constexpr accscalar_t kMax = std::numeric_limits<accscalar_t>::max();
  if (val > max_val) {
    sum_val = sum_val * std::exp(max_val - val) + accscalar_t(1);
    max_val = val;
  } else {
    sum_val += std::exp(val - std::fmax(max_val, -kMax));
  }
}

template <typename inscalar_t, typename accscalar_t, int kVec, int kCount>
inline void push_vecs_online(
    accscalar_t& max_val,
    accscalar_t& sum_val,
    const memory::aligned_vector<inscalar_t, kVec> (&vecs)[kCount]) {
  constexpr accscalar_t kMax = std::numeric_limits<accscalar_t>::max();
  accscalar_t vals[kCount * kVec];
  accscalar_t new_max = max_val;
#pragma unroll
  for (int c = 0; c < kCount; ++c) {
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
      const accscalar_t v = static_cast<accscalar_t>(vecs[c][k]);
      vals[c * kVec + k] = v;
      new_max = std::fmax(new_max, v);
    }
  }
  if (new_max > max_val) {
    sum_val *= std::exp(max_val - new_max);
    max_val = new_max;
  }
  const accscalar_t m_safe = std::fmax(max_val, -kMax);
#pragma unroll
  for (int i = 0; i < kCount * kVec; ++i) {
    sum_val += std::exp(vals[i] - m_safe);
  }
}

template <typename accscalar_t>
inline void combine_online(
    accscalar_t& m1,
    accscalar_t& s1,
    accscalar_t m2,
    accscalar_t s2) {
  constexpr accscalar_t kInf = std::numeric_limits<accscalar_t>::infinity();
  if (std::isnan(m1) || std::isnan(s1) || std::isnan(m2) || std::isnan(s2)) {
    const accscalar_t qnan = std::numeric_limits<accscalar_t>::quiet_NaN();
    m1 = qnan;
    s1 = qnan;
    return;
  }
  if (m1 == m2 && !std::isfinite(m1)) {
    s1 = (m1 > accscalar_t(0)) ? std::numeric_limits<accscalar_t>::quiet_NaN()
                               : (s1 + s2);
  } else if (m1 >= m2) {
    if (m2 > -kInf) {
      s1 += s2 * std::exp(m2 - m1);
    }
  } else {
    s1 = ((m1 > -kInf) ? (s1 * std::exp(m1 - m2)) : accscalar_t(0)) + s2;
    m1 = m2;
  }
}

template <typename accscalar_t>
inline accscalar_t finalize_log_sum(accscalar_t max_val, accscalar_t sum_val) {
  if (!std::isfinite(max_val) || std::isnan(sum_val) ||
      sum_val <= accscalar_t(0)) {
    return std::numeric_limits<accscalar_t>::quiet_NaN();
  }
  return std::log(sum_val);
}

template <typename SG, typename accscalar_t>
inline void sg_reduce_online(
    const SG& sg,
    accscalar_t& max_val,
    accscalar_t& sum_val) {
  const uint32_t sg_size = static_cast<uint32_t>(sg.get_local_range()[0]);
  for (uint32_t mask = sg_size >> 1; mask >= 1u; mask >>= 1) {
    const accscalar_t other_m = sycl::permute_group_by_xor(sg, max_val, mask);
    const accscalar_t other_s = sycl::permute_group_by_xor(sg, sum_val, mask);
    combine_online(max_val, sum_val, other_m, other_s);
  }
}

template <typename SG, typename Group, typename accscalar_t>
inline void wg_reduce_online_slm(
    const SG& sg,
    const Group& wg,
    accscalar_t sg_max,
    accscalar_t sg_sum,
    accscalar_t* slm_m,
    accscalar_t* slm_s,
    uint32_t num_sgs,
    accscalar_t& out_max,
    accscalar_t& out_sum) {
  constexpr accscalar_t kInf = std::numeric_limits<accscalar_t>::infinity();
  const uint32_t sg_id = static_cast<uint32_t>(sg.get_group_linear_id());
  const uint32_t sg_lid = static_cast<uint32_t>(sg.get_local_linear_id());
  const uint32_t sg_size = static_cast<uint32_t>(sg.get_local_range()[0]);
  if (sg_lid == 0u) {
    slm_m[sg_id] = sg_max;
    slm_s[sg_id] = sg_sum;
  }
  sycl::group_barrier(wg);
  out_max = -kInf;
  out_sum = accscalar_t(0);
  for (uint32_t s = sg_lid; s < num_sgs; s += sg_size) {
    combine_online(out_max, out_sum, slm_m[s], slm_s[s]);
  }
  sg_reduce_online(sg, out_max, out_sum);
}

struct RowPeelInfo {
  uint32_t peel;
  bool vec_in;
  bool vec_out;
};

template <typename inscalar_t, typename outscalar_t, int kVec>
inline RowPeelInfo compute_row_peel(
    const inscalar_t* in_row,
    const outscalar_t* out_row,
    uint32_t dim_size,
    uint32_t cache_line_bytes) {
  constexpr uintptr_t in_align_mask =
      sizeof(memory::aligned_vector<inscalar_t, kVec>) - 1;
  constexpr uintptr_t out_align_mask =
      sizeof(memory::aligned_vector<outscalar_t, kVec>) - 1;
  const uintptr_t in_addr = reinterpret_cast<uintptr_t>(in_row);
  const uintptr_t out_addr = reinterpret_cast<uintptr_t>(out_row);
  if ((in_addr % sizeof(inscalar_t) != 0) ||
      (out_addr % sizeof(outscalar_t) != 0)) {
    return {dim_size, false, false};
  }
  const uint32_t line_mask = cache_line_bytes - 1u;
  const uint32_t misalign_bytes = static_cast<uint32_t>(in_addr & line_mask);
  uint32_t peel = (misalign_bytes == 0u)
      ? 0u
      : ((cache_line_bytes - misalign_bytes) /
         static_cast<uint32_t>(sizeof(inscalar_t)));
  if (peel > dim_size) {
    peel = dim_size;
  }
  const bool has_bulk = (dim_size - peel) >= static_cast<uint32_t>(kVec);
  const bool vec_in = has_bulk &&
      ((reinterpret_cast<uintptr_t>(in_row + peel) & in_align_mask) == 0u);
  const bool vec_out = vec_in &&
      ((reinterpret_cast<uintptr_t>(out_row + peel) & out_align_mask) == 0u);
  return {vec_in ? peel : dim_size, vec_in, vec_out};
}

template <typename inscalar_t, typename accscalar_t, int kVec>
inline void row_pass1_strided(
    const inscalar_t* RESTRICT in_row,
    uint32_t dim_size,
    const RowPeelInfo& info,
    uint32_t item_idx,
    uint32_t vec_start_idx,
    uint32_t stride,
    accscalar_t& max_val,
    accscalar_t& sum_val) {
  using in_vec_t = memory::aligned_vector<inscalar_t, kVec>;
  for (uint32_t i = item_idx; i < info.peel; i += stride) {
    push_scalar_online(max_val, sum_val, static_cast<accscalar_t>(in_row[i]));
  }
  if (!info.vec_in) {
    return;
  }
  const in_vec_t* RESTRICT in_vecs =
      reinterpret_cast<const in_vec_t*>(in_row + info.peel);
  const uint32_t num_vecs =
      (dim_size - info.peel) / static_cast<uint32_t>(kVec);
  uint32_t vec_idx = vec_start_idx;
  for (; vec_idx + 3u * stride < num_vecs; vec_idx += 4u * stride) {
    const in_vec_t batch[4] = {
        in_vecs[vec_idx],
        in_vecs[vec_idx + stride],
        in_vecs[vec_idx + 2u * stride],
        in_vecs[vec_idx + 3u * stride]};
    push_vecs_online<inscalar_t, accscalar_t, kVec, 4>(max_val, sum_val, batch);
  }
  if (vec_idx + stride < num_vecs) {
    const in_vec_t batch[2] = {in_vecs[vec_idx], in_vecs[vec_idx + stride]};
    push_vecs_online<inscalar_t, accscalar_t, kVec, 2>(max_val, sum_val, batch);
    vec_idx += 2u * stride;
  }
  if (vec_idx < num_vecs) {
    const in_vec_t batch[1] = {in_vecs[vec_idx]};
    push_vecs_online<inscalar_t, accscalar_t, kVec, 1>(max_val, sum_val, batch);
  }
  const uint32_t tail_idx =
      info.peel + num_vecs * static_cast<uint32_t>(kVec) + item_idx;
  if (tail_idx < dim_size) {
    push_scalar_online(
        max_val, sum_val, static_cast<accscalar_t>(in_row[tail_idx]));
  }
}

template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    int kVec>
inline void row_pass2_strided(
    const inscalar_t* RESTRICT in_row,
    outscalar_t* RESTRICT out_row,
    uint32_t dim_size,
    const RowPeelInfo& info,
    uint32_t item_idx,
    uint32_t vec_start_idx,
    uint32_t stride,
    accscalar_t row_max,
    accscalar_t log_sum) {
  using in_vec_t = memory::aligned_vector<inscalar_t, kVec>;
  for (uint32_t i = item_idx; i < info.peel; i += stride) {
    out_row[i] = static_cast<outscalar_t>(
        (static_cast<accscalar_t>(in_row[i]) - row_max) - log_sum);
  }
  if (!info.vec_in) {
    return;
  }
  const in_vec_t* RESTRICT in_vecs =
      reinterpret_cast<const in_vec_t*>(in_row + info.peel);
  outscalar_t* RESTRICT out_aligned = out_row + info.peel;
  const uint32_t num_vecs =
      (dim_size - info.peel) / static_cast<uint32_t>(kVec);
  if (info.vec_out) {
    uint32_t vec_idx = vec_start_idx;
    for (; vec_idx + 3u * stride < num_vecs; vec_idx += 4u * stride) {
      const in_vec_t v0 = in_vecs[vec_idx];
      const in_vec_t v1 = in_vecs[vec_idx + stride];
      const in_vec_t v2 = in_vecs[vec_idx + 2u * stride];
      const in_vec_t v3 = in_vecs[vec_idx + 3u * stride];
      store_log_softmax_vec<inscalar_t, outscalar_t, accscalar_t, kVec>(
          out_aligned, vec_idx, v0, row_max, log_sum);
      store_log_softmax_vec<inscalar_t, outscalar_t, accscalar_t, kVec>(
          out_aligned, vec_idx + stride, v1, row_max, log_sum);
      store_log_softmax_vec<inscalar_t, outscalar_t, accscalar_t, kVec>(
          out_aligned, vec_idx + 2u * stride, v2, row_max, log_sum);
      store_log_softmax_vec<inscalar_t, outscalar_t, accscalar_t, kVec>(
          out_aligned, vec_idx + 3u * stride, v3, row_max, log_sum);
    }
    if (vec_idx + stride < num_vecs) {
      const in_vec_t v0 = in_vecs[vec_idx];
      const in_vec_t v1 = in_vecs[vec_idx + stride];
      store_log_softmax_vec<inscalar_t, outscalar_t, accscalar_t, kVec>(
          out_aligned, vec_idx, v0, row_max, log_sum);
      store_log_softmax_vec<inscalar_t, outscalar_t, accscalar_t, kVec>(
          out_aligned, vec_idx + stride, v1, row_max, log_sum);
      vec_idx += 2u * stride;
    }
    if (vec_idx < num_vecs) {
      store_log_softmax_vec<inscalar_t, outscalar_t, accscalar_t, kVec>(
          out_aligned, vec_idx, in_vecs[vec_idx], row_max, log_sum);
    }
  } else {
    for (uint32_t vec_idx = vec_start_idx; vec_idx < num_vecs;
         vec_idx += stride) {
      const in_vec_t in_vec = in_vecs[vec_idx];
#pragma unroll
      for (int k = 0; k < kVec; ++k) {
        out_aligned[vec_idx * static_cast<uint32_t>(kVec) + k] =
            static_cast<outscalar_t>(
                (static_cast<accscalar_t>(in_vec[k]) - row_max) - log_sum);
      }
    }
  }
  const uint32_t tail_idx =
      info.peel + num_vecs * static_cast<uint32_t>(kVec) + item_idx;
  if (tail_idx < dim_size) {
    out_row[tail_idx] = static_cast<outscalar_t>(
        (static_cast<accscalar_t>(in_row[tail_idx]) - row_max) - log_sum);
  }
}

// Single-pass subgroup kernel: each row is owned by kItemsPerRow lanes within a
// subgroup, register-cached in a single pass with no SLM (Shared Local Memory)
// or work-group barrier. Uses std::fmax for max reduction; any NaN element
// propagates through std::exp(val - m_safe) into row_sum and finalize_log_sum,
// preserving exact NaN semantics without per-element isnan branches in the
// inner loop.
template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    int kVec,
    int kItemsPerRow,
    int kMaxVecs,
    int kSubgroupSize>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::sub_group_size<kSubgroupSize>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void log_softmax_sg_vec_kernel(
    const inscalar_t* RESTRICT in_data,
    outscalar_t* RESTRICT out_data,
    int64_t outer_size,
    int64_t dim_size,
    uint32_t num_vecs) {
  using in_vec_t = memory::aligned_vector<inscalar_t, kVec>;
  constexpr accscalar_t kInf = std::numeric_limits<accscalar_t>::infinity();
  constexpr accscalar_t kMax = std::numeric_limits<accscalar_t>::max();
  constexpr int64_t kRowsPerSg = kSubgroupSize / kItemsPerRow;

  auto item = syclext::this_work_item::get_nd_item<1>();
  auto sg = item.get_sub_group();
  const int64_t rows_per_wg =
      static_cast<int64_t>(item.get_local_range(0)) / kItemsPerRow;
  const uint32_t sg_id = static_cast<uint32_t>(sg.get_group_linear_id());
  const uint32_t sg_lid = static_cast<uint32_t>(sg.get_local_linear_id());
  const uint32_t item_in_row = sg_lid & static_cast<uint32_t>(kItemsPerRow - 1);
  const int64_t row_in_sg =
      static_cast<int64_t>(sg_lid / static_cast<uint32_t>(kItemsPerRow));
  const int64_t grid_rows =
      static_cast<int64_t>(item.get_group_range(0)) * rows_per_wg;
  const int64_t start_sg_row =
      static_cast<int64_t>(item.get_group(0)) * rows_per_wg +
      static_cast<int64_t>(sg_id) * kRowsPerSg;

  for (int64_t sg_row = start_sg_row; sg_row < outer_size;
       sg_row += grid_rows) {
    const int64_t row = sg_row + row_in_sg;
    const bool valid = (row < outer_size);
    in_vec_t cached[kMaxVecs];
    accscalar_t local_max = valid ? -kInf : accscalar_t(0);
    if (valid) {
      const in_vec_t* RESTRICT in_row =
          reinterpret_cast<const in_vec_t*>(in_data + row * dim_size);
#pragma unroll
      for (int j = 0; j < kMaxVecs; ++j) {
        const uint32_t vi =
            item_in_row + static_cast<uint32_t>(j * kItemsPerRow);
        if (vi < num_vecs) {
          cached[j] = in_row[vi];
#pragma unroll
          for (int k = 0; k < kVec; ++k) {
            local_max =
                std::fmax(local_max, static_cast<accscalar_t>(cached[j][k]));
          }
        }
      }
    }

    accscalar_t row_max = local_max;
    if constexpr (kItemsPerRow == kSubgroupSize) {
      row_max =
          sycl::reduce_over_group(sg, row_max, sycl::maximum<accscalar_t>());
    } else {
#pragma unroll
      for (uint32_t mask = 1u; mask < static_cast<uint32_t>(kItemsPerRow);
           mask <<= 1) {
        row_max =
            std::fmax(row_max, sycl::permute_group_by_xor(sg, row_max, mask));
      }
    }

    const accscalar_t m_safe = std::fmax(row_max, -kMax);
    accscalar_t local_sum = valid ? accscalar_t(0) : accscalar_t(1);
    if (valid) {
#pragma unroll
      for (int j = 0; j < kMaxVecs; ++j) {
        const uint32_t vi =
            item_in_row + static_cast<uint32_t>(j * kItemsPerRow);
        if (vi < num_vecs) {
#pragma unroll
          for (int k = 0; k < kVec; ++k) {
            local_sum +=
                std::exp(static_cast<accscalar_t>(cached[j][k]) - m_safe);
          }
        }
      }
    }

    accscalar_t row_sum = local_sum;
    if constexpr (kItemsPerRow == kSubgroupSize) {
      row_sum = sycl::reduce_over_group(sg, row_sum, sycl::plus<accscalar_t>());
    } else {
#pragma unroll
      for (uint32_t mask = 1u; mask < static_cast<uint32_t>(kItemsPerRow);
           mask <<= 1) {
        row_sum += sycl::permute_group_by_xor(sg, row_sum, mask);
      }
    }

    if (valid) {
      const accscalar_t log_sum = finalize_log_sum(row_max, row_sum);
      outscalar_t* RESTRICT out_row = out_data + row * dim_size;
#pragma unroll
      for (int j = 0; j < kMaxVecs; ++j) {
        const uint32_t vi =
            item_in_row + static_cast<uint32_t>(j * kItemsPerRow);
        if (vi < num_vecs) {
          store_log_softmax_vec<inscalar_t, outscalar_t, accscalar_t, kVec>(
              out_row, vi, cached[j], row_max, log_sum);
        }
      }
    }
  }
}
// Single-pass work-group-per-row kernel: register-cached with SLM reduction
// (subgroup-size agnostic).
template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    int kVec,
    int kMaxVecs>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void log_softmax_wg_1pass_kernel(
    const inscalar_t* RESTRICT in_data,
    outscalar_t* RESTRICT out_data,
    int64_t dim_size,
    uint32_t num_vecs) {
  using in_vec_t = memory::aligned_vector<inscalar_t, kVec>;
  constexpr accscalar_t kInf = std::numeric_limits<accscalar_t>::infinity();
  constexpr accscalar_t kMax = std::numeric_limits<accscalar_t>::max();

  auto item = syclext::this_work_item::get_nd_item<1>();
  auto sg = item.get_sub_group();
  const uint32_t local_id = static_cast<uint32_t>(item.get_local_linear_id());
  const uint32_t wg_size = static_cast<uint32_t>(item.get_local_range(0));
  const uint32_t num_sgs = static_cast<uint32_t>(sg.get_group_range()[0]);
  accscalar_t* slm_m = local_scratch_ptr<accscalar_t>();
  accscalar_t* slm_s = slm_m + num_sgs;

  const int64_t row = static_cast<int64_t>(item.get_group(0));
  const in_vec_t* RESTRICT in_row =
      reinterpret_cast<const in_vec_t*>(in_data + row * dim_size);
  outscalar_t* RESTRICT out_row = out_data + row * dim_size;

  in_vec_t cached[kMaxVecs];
  accscalar_t local_max = -kInf;
#pragma unroll
  for (int j = 0; j < kMaxVecs; ++j) {
    const uint32_t vi = local_id + static_cast<uint32_t>(j) * wg_size;
    if (vi < num_vecs) {
      cached[j] = in_row[vi];
#pragma unroll
      for (int k = 0; k < kVec; ++k) {
        local_max =
            std::fmax(local_max, static_cast<accscalar_t>(cached[j][k]));
      }
    }
  }

  const accscalar_t sg_max =
      sycl::reduce_over_group(sg, local_max, sycl::maximum<accscalar_t>());
  const accscalar_t sm_safe = std::fmax(sg_max, -kMax);
  accscalar_t local_sum = accscalar_t(0);
#pragma unroll
  for (int j = 0; j < kMaxVecs; ++j) {
    const uint32_t vi = local_id + static_cast<uint32_t>(j) * wg_size;
    if (vi < num_vecs) {
#pragma unroll
      for (int k = 0; k < kVec; ++k) {
        local_sum += std::exp(static_cast<accscalar_t>(cached[j][k]) - sm_safe);
      }
    }
  }
  const accscalar_t sg_sum =
      sycl::reduce_over_group(sg, local_sum, sycl::plus<accscalar_t>());

  accscalar_t row_max;
  accscalar_t row_sum;
  wg_reduce_online_slm(
      sg,
      item.get_group(),
      sg_max,
      sg_sum,
      slm_m,
      slm_s,
      num_sgs,
      row_max,
      row_sum);
  const accscalar_t log_sum = finalize_log_sum(row_max, row_sum);

#pragma unroll
  for (int j = 0; j < kMaxVecs; ++j) {
    const uint32_t vi = local_id + static_cast<uint32_t>(j) * wg_size;
    if (vi < num_vecs) {
      store_log_softmax_vec<inscalar_t, outscalar_t, accscalar_t, kVec>(
          out_row, vi, cached[j], row_max, log_sum);
    }
  }
}

// Persistent 2-pass online log_softmax work-group-per-row kernel with
// double-buffered SLM reduction and optional 512B subgroup chunk rotation
// (subgroup-size agnostic).
template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    int kVec>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void log_softmax_2pass_persistent_kernel(
    const inscalar_t* RESTRICT in_data,
    outscalar_t* RESTRICT out_data,
    int64_t outer_size,
    int64_t dim_size,
    bool rotate_chunks,
    uint32_t cache_line_bytes) {
  constexpr accscalar_t kInf = std::numeric_limits<accscalar_t>::infinity();
  auto item = syclext::this_work_item::get_nd_item<1>();
  auto sg = item.get_sub_group();
  const uint32_t local_id = static_cast<uint32_t>(item.get_local_linear_id());
  const uint32_t wg_size = static_cast<uint32_t>(item.get_local_range(0));
  const uint32_t sg_size = static_cast<uint32_t>(sg.get_local_range()[0]);
  const uint32_t num_sgs = static_cast<uint32_t>(sg.get_group_range()[0]);
  const uint32_t sg_id = static_cast<uint32_t>(sg.get_group_linear_id());
  const uint32_t sg_lid = static_cast<uint32_t>(sg.get_local_linear_id());
  const int64_t num_wgs = static_cast<int64_t>(item.get_group_range(0));
  const uint32_t dim_u32 = static_cast<uint32_t>(dim_size);

  accscalar_t* slm_m = local_scratch_ptr<accscalar_t>();
  accscalar_t* slm_s = slm_m + 2u * num_sgs;

  uint32_t iter = 0u;
  for (int64_t row = static_cast<int64_t>(item.get_group(0)); row < outer_size;
       row += num_wgs, ++iter) {
    const uint32_t buf = (iter & 1u) * num_sgs;
    const uint32_t vec_start = rotate_chunks
        ? (((sg_id + static_cast<uint32_t>(row) * kChunkRotationMultiplier) &
            (num_sgs - 1u)) *
               sg_size +
           sg_lid)
        : local_id;

    const inscalar_t* RESTRICT in_row = in_data + row * dim_size;
    outscalar_t* RESTRICT out_row = out_data + row * dim_size;
    const RowPeelInfo info = compute_row_peel<inscalar_t, outscalar_t, kVec>(
        in_row, out_row, dim_u32, cache_line_bytes);

    accscalar_t max_val = -kInf;
    accscalar_t sum_val = accscalar_t(0);
    row_pass1_strided<inscalar_t, accscalar_t, kVec>(
        in_row, dim_u32, info, local_id, vec_start, wg_size, max_val, sum_val);
    sg_reduce_online(sg, max_val, sum_val);

    accscalar_t row_max;
    accscalar_t row_sum;
    wg_reduce_online_slm(
        sg,
        item.get_group(),
        max_val,
        sum_val,
        slm_m + buf,
        slm_s + buf,
        num_sgs,
        row_max,
        row_sum);
    const accscalar_t log_sum = finalize_log_sum(row_max, row_sum);

    row_pass2_strided<inscalar_t, outscalar_t, accscalar_t, kVec>(
        in_row,
        out_row,
        dim_u32,
        info,
        local_id,
        vec_start,
        wg_size,
        row_max,
        log_sum);
  }
}

// Deadlock-free, atomic-free two-kernel split for ultra-wide rows. Host
// launches LLC-sized row chunks where split_wgs work-groups cooperate per row,
// keeping Pass-1 inputs resident in LLC for Pass 2 without inter-WG spin-waits.
template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    int kVec>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void log_softmax_split_pass1_kernel(
    const inscalar_t* RESTRICT in_data,
    const outscalar_t* RESTRICT out_data,
    accscalar_t* RESTRICT part_max,
    accscalar_t* RESTRICT part_sum,
    int64_t dim_size,
    int64_t row_start,
    int split_wgs,
    uint32_t cache_line_bytes) {
  constexpr accscalar_t kInf = std::numeric_limits<accscalar_t>::infinity();
  auto item = syclext::this_work_item::get_nd_item<1>();
  auto sg = item.get_sub_group();
  const uint32_t local_id = static_cast<uint32_t>(item.get_local_linear_id());
  const uint32_t wg_size = static_cast<uint32_t>(item.get_local_range(0));
  const uint32_t num_sgs = static_cast<uint32_t>(sg.get_group_range()[0]);
  const int64_t group_id = static_cast<int64_t>(item.get_group(0));
  const int64_t local_row = group_id / split_wgs;
  const uint32_t mate_id = static_cast<uint32_t>(group_id % split_wgs);
  const uint32_t split_item_id = mate_id * wg_size + local_id;
  const uint32_t split_stride = static_cast<uint32_t>(split_wgs) * wg_size;
  const uint32_t dim_u32 = static_cast<uint32_t>(dim_size);

  const int64_t row = row_start + local_row;
  const inscalar_t* RESTRICT in_row = in_data + row * dim_size;
  const outscalar_t* RESTRICT out_row = out_data + row * dim_size;
  const RowPeelInfo info = compute_row_peel<inscalar_t, outscalar_t, kVec>(
      in_row, out_row, dim_u32, cache_line_bytes);

  accscalar_t max_val = -kInf;
  accscalar_t sum_val = accscalar_t(0);
  row_pass1_strided<inscalar_t, accscalar_t, kVec>(
      in_row,
      dim_u32,
      info,
      split_item_id,
      split_item_id,
      split_stride,
      max_val,
      sum_val);
  sg_reduce_online(sg, max_val, sum_val);

  accscalar_t* slm_m = local_scratch_ptr<accscalar_t>();
  accscalar_t* slm_s = slm_m + num_sgs;
  accscalar_t wg_max;
  accscalar_t wg_sum;
  wg_reduce_online_slm(
      sg,
      item.get_group(),
      max_val,
      sum_val,
      slm_m,
      slm_s,
      num_sgs,
      wg_max,
      wg_sum);
  if (local_id == 0u) {
    part_max[group_id] = wg_max;
    part_sum[group_id] = wg_sum;
  }
}

template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    int kVec>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void log_softmax_split_pass2_kernel(
    const inscalar_t* RESTRICT in_data,
    outscalar_t* RESTRICT out_data,
    const accscalar_t* RESTRICT part_max,
    const accscalar_t* RESTRICT part_sum,
    int64_t dim_size,
    int64_t row_start,
    int split_wgs,
    uint32_t cache_line_bytes) {
  auto item = syclext::this_work_item::get_nd_item<1>();
  const uint32_t local_id = static_cast<uint32_t>(item.get_local_linear_id());
  const uint32_t wg_size = static_cast<uint32_t>(item.get_local_range(0));
  const int64_t group_id = static_cast<int64_t>(item.get_group(0));
  const int64_t local_row = group_id / split_wgs;
  const uint32_t mate_id = static_cast<uint32_t>(group_id % split_wgs);
  const uint32_t split_item_id = mate_id * wg_size + local_id;
  const uint32_t split_stride = static_cast<uint32_t>(split_wgs) * wg_size;
  const uint32_t dim_u32 = static_cast<uint32_t>(dim_size);

  const int64_t part_base = local_row * split_wgs;
  accscalar_t row_max = part_max[part_base];
  accscalar_t row_sum = part_sum[part_base];
  for (int s = 1; s < split_wgs; ++s) {
    combine_online(
        row_max, row_sum, part_max[part_base + s], part_sum[part_base + s]);
  }
  const accscalar_t log_sum = finalize_log_sum(row_max, row_sum);

  const int64_t row = row_start + local_row;
  const inscalar_t* RESTRICT in_row = in_data + row * dim_size;
  outscalar_t* RESTRICT out_row = out_data + row * dim_size;
  const RowPeelInfo info = compute_row_peel<inscalar_t, outscalar_t, kVec>(
      in_row, out_row, dim_u32, cache_line_bytes);
  row_pass2_strided<inscalar_t, outscalar_t, accscalar_t, kVec>(
      in_row,
      out_row,
      dim_u32,
      info,
      split_item_id,
      split_item_id,
      split_stride,
      row_max,
      log_sum);
}

template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    int kVec,
    int kItemsPerRow,
    int kMaxVecs,
    int kSubgroupSize>
inline bool launch_sg_vec(
    const inscalar_t* in_ptr,
    outscalar_t* out_ptr,
    int64_t outer_size,
    int64_t dim_size,
    uint32_t num_vecs,
    const DeviceLaunchInfo& info,
    at::xpu::XPUStream stream) {
  constexpr auto sg_fn = log_softmax_sg_vec_kernel<
      inscalar_t,
      outscalar_t,
      accscalar_t,
      kVec,
      kItemsPerRow,
      kMaxVecs,
      kSubgroupSize>;
  const int64_t wg_size = bound_wg_size<sg_fn>(info, info.core_wg_size);
  if (wg_size < kSubgroupSize) {
    return false;
  }
  const int64_t rows_per_wg = wg_size / kItemsPerRow;
  // Cap grid size for pathological tall-narrow shapes while leaving typical
  // workloads at 1 iteration per work-group.
  const int64_t max_wgs =
      std::max<int64_t>(1, info.max_work_items / wg_size * kSgMaxGridOversub);
  const int64_t num_wgs = std::min<int64_t>(
      at::ceil_div<int64_t>(outer_size, rows_per_wg), max_wgs);
  sycl_kernel_submit<sg_fn>(
      num_wgs * wg_size,
      wg_size,
      stream,
      0,
      in_ptr,
      out_ptr,
      outer_size,
      dim_size,
      num_vecs);
  return true;
}

template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    int kVec,
    int kMaxVecs>
inline bool launch_wg_1pass(
    const inscalar_t* in_ptr,
    outscalar_t* out_ptr,
    int64_t outer_size,
    int64_t dim_size,
    uint32_t num_vecs,
    int64_t desired_wg,
    const DeviceLaunchInfo& info,
    at::xpu::XPUStream stream) {
  constexpr auto wg_fn = log_softmax_wg_1pass_kernel<
      inscalar_t,
      outscalar_t,
      accscalar_t,
      kVec,
      kMaxVecs>;
  const int64_t slm_per_sg = 2 * static_cast<int64_t>(sizeof(accscalar_t));
  const int64_t wg_size = bound_wg_size<wg_fn>(info, desired_wg, slm_per_sg);
  if (wg_size < desired_wg) {
    return false;
  }
  const int64_t slm_bytes =
      at::ceil_div<int64_t>(wg_size, info.min_sg_size) * slm_per_sg;
  if (slm_bytes > info.local_mem_bytes) {
    return false;
  }
  sycl_kernel_submit<wg_fn>(
      outer_size * wg_size,
      wg_size,
      stream,
      static_cast<size_t>(slm_bytes),
      in_ptr,
      out_ptr,
      dim_size,
      num_vecs);
  return true;
}

template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    int kVec,
    int kSubgroupSize>
inline bool try_dispatch_sg_1pass_impl(
    const inscalar_t* in_ptr,
    outscalar_t* out_ptr,
    int64_t outer_size,
    int64_t dim_size,
    int64_t in_bytes,
    bool aligned_16,
    bool aligned_4,
    const DeviceLaunchInfo& info,
    at::xpu::XPUStream stream) {
  constexpr int kVec4Bytes = 4;
  constexpr int kVec4 = kVec4Bytes / sizeof(inscalar_t);
  constexpr int64_t kSgMaxBytes =
      2 * static_cast<int64_t>(kSubgroupSize) * kVecBytes;
  constexpr int64_t kSgSmallRowBytes =
      static_cast<int64_t>(kSubgroupSize) * kVec4Bytes;
  constexpr uint32_t kSgVec4Tier1Max = static_cast<uint32_t>(4 * kSubgroupSize);
  if (in_bytes > kSgMaxBytes) {
    return false;
  }

  if (aligned_16) {
    const uint32_t num_vec16 = static_cast<uint32_t>(in_bytes / kVecBytes);
    auto try_sg = [&](auto items_tag, auto vecs_tag) {
      return launch_sg_vec<
          inscalar_t,
          outscalar_t,
          accscalar_t,
          kVec,
          decltype(items_tag)::value,
          decltype(vecs_tag)::value,
          kSubgroupSize>(
          in_ptr, out_ptr, outer_size, dim_size, num_vec16, info, stream);
    };
    if (num_vec16 == 1u &&
        try_sg(
            std::integral_constant<int, 1>{},
            std::integral_constant<int, 1>{})) {
      return true;
    }
    if (num_vec16 == 2u &&
        try_sg(
            std::integral_constant<int, 2>{},
            std::integral_constant<int, 1>{})) {
      return true;
    }
    if (num_vec16 <= 4u &&
        try_sg(
            std::integral_constant<int, 4>{},
            std::integral_constant<int, 1>{})) {
      return true;
    }
    if (num_vec16 <= 8u &&
        try_sg(
            std::integral_constant<int, 8>{},
            std::integral_constant<int, 1>{})) {
      return true;
    }
    if (num_vec16 <= 16u &&
        try_sg(
            std::integral_constant<int, 16>{},
            std::integral_constant<int, 1>{})) {
      return true;
    }
    if constexpr (kSubgroupSize == kSubgroupSize32) {
      if (num_vec16 <= 32u &&
          try_sg(
              std::integral_constant<int, 32>{},
              std::integral_constant<int, 1>{})) {
        return true;
      }
      if (try_sg(
              std::integral_constant<int, 32>{},
              std::integral_constant<int, 2>{})) {
        return true;
      }
    } else {
      if (try_sg(
              std::integral_constant<int, 16>{},
              std::integral_constant<int, 2>{})) {
        return true;
      }
    }
  }

  const int64_t min_outer_for_sg =
      std::max<int64_t>(1, info.total_hw_threads / 2);
  if (aligned_4 &&
      (in_bytes <= kSgSmallRowBytes || outer_size >= min_outer_for_sg)) {
    const uint32_t num_vec4 = static_cast<uint32_t>(in_bytes / kVec4Bytes);
    return (num_vec4 <= kSgVec4Tier1Max)
        ? launch_sg_vec<
              inscalar_t,
              outscalar_t,
              accscalar_t,
              kVec4,
              kSubgroupSize,
              4,
              kSubgroupSize>(
              in_ptr, out_ptr, outer_size, dim_size, num_vec4, info, stream)
        : launch_sg_vec<
              inscalar_t,
              outscalar_t,
              accscalar_t,
              kVec4,
              kSubgroupSize,
              8,
              kSubgroupSize>(
              in_ptr, out_ptr, outer_size, dim_size, num_vec4, info, stream);
  }
  return false;
}

template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    int kVec>
inline bool try_dispatch_sg_1pass(
    const inscalar_t* in_ptr,
    outscalar_t* out_ptr,
    int64_t outer_size,
    int64_t dim_size,
    int64_t in_bytes,
    bool aligned_16,
    bool aligned_4,
    const DeviceLaunchInfo& info,
    at::xpu::XPUStream stream) {
  if (info.preferred_sg == kSubgroupSize32) {
    return try_dispatch_sg_1pass_impl<
        inscalar_t,
        outscalar_t,
        accscalar_t,
        kVec,
        kSubgroupSize32>(
        in_ptr,
        out_ptr,
        outer_size,
        dim_size,
        in_bytes,
        aligned_16,
        aligned_4,
        info,
        stream);
  }
  if (info.preferred_sg == kSubgroupSize16) {
    return try_dispatch_sg_1pass_impl<
        inscalar_t,
        outscalar_t,
        accscalar_t,
        kVec,
        kSubgroupSize16>(
        in_ptr,
        out_ptr,
        outer_size,
        dim_size,
        in_bytes,
        aligned_16,
        aligned_4,
        info,
        stream);
  }
  return false;
}

template <typename inscalar_t, typename outscalar_t, typename accscalar_t>
inline bool try_dispatch_wg_1pass(
    const inscalar_t* in_ptr,
    outscalar_t* out_ptr,
    int64_t outer_size,
    int64_t dim_size,
    int64_t in_bytes,
    bool aligned_8,
    bool aligned_4,
    const DeviceLaunchInfo& info,
    at::xpu::XPUStream stream) {
  constexpr int kVec8Bytes = 8;
  constexpr int kVec4Bytes = 4;
  constexpr int kVec4 = kVec4Bytes / sizeof(inscalar_t);
  const int64_t wg_small = info.half_core_wg_size;
  const int64_t wg_large = info.core_wg_size;
  if (wg_small < info.min_sg_size || wg_large < info.min_sg_size) {
    return false;
  }
  const int64_t wg_max_bytes = wg_large * 8 * kVec4Bytes;
  if (in_bytes > wg_max_bytes) {
    return false;
  }
  const uint32_t tier1_max_vecs = static_cast<uint32_t>(wg_small * 2);
  const uint32_t tier2_max_vecs = static_cast<uint32_t>(wg_small * 4);

  if constexpr (sizeof(inscalar_t) == 2) {
    const int64_t wg_half_max_bytes = wg_small * 4 * kVec8Bytes;
    if (aligned_8 && in_bytes <= wg_half_max_bytes) {
      constexpr int kVec8 = kVec8Bytes / sizeof(inscalar_t);
      const uint32_t num_vec8 = static_cast<uint32_t>(in_bytes / kVec8Bytes);
      const bool launched = (num_vec8 <= tier1_max_vecs)
          ? launch_wg_1pass<inscalar_t, outscalar_t, accscalar_t, kVec8, 2>(
                in_ptr,
                out_ptr,
                outer_size,
                dim_size,
                num_vec8,
                wg_small,
                info,
                stream)
          : launch_wg_1pass<inscalar_t, outscalar_t, accscalar_t, kVec8, 4>(
                in_ptr,
                out_ptr,
                outer_size,
                dim_size,
                num_vec8,
                wg_small,
                info,
                stream);
      if (launched) {
        return true;
      }
    }
  }
  if (!aligned_4) {
    return false;
  }
  const uint32_t num_vec4 = static_cast<uint32_t>(in_bytes / kVec4Bytes);
  if (num_vec4 <= tier1_max_vecs) {
    return launch_wg_1pass<inscalar_t, outscalar_t, accscalar_t, kVec4, 2>(
        in_ptr,
        out_ptr,
        outer_size,
        dim_size,
        num_vec4,
        wg_small,
        info,
        stream);
  }
  if (num_vec4 <= tier2_max_vecs) {
    return launch_wg_1pass<inscalar_t, outscalar_t, accscalar_t, kVec4, 4>(
        in_ptr,
        out_ptr,
        outer_size,
        dim_size,
        num_vec4,
        wg_small,
        info,
        stream);
  }
  return launch_wg_1pass<inscalar_t, outscalar_t, accscalar_t, kVec4, 8>(
      in_ptr, out_ptr, outer_size, dim_size, num_vec4, wg_large, info, stream);
}

template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    int kVec>
inline bool try_dispatch_1pass(
    const inscalar_t* in_ptr,
    outscalar_t* out_ptr,
    int64_t outer_size,
    int64_t dim_size,
    const DeviceLaunchInfo& info,
    at::xpu::XPUStream stream) {
  constexpr uintptr_t kVec16Align = kVecBytes;
  constexpr uintptr_t kVec8Align = 8u;
  constexpr uintptr_t kVec4Align = 4u;
  const int64_t in_bytes = dim_size * static_cast<int64_t>(sizeof(inscalar_t));
  const uintptr_t in_addr = reinterpret_cast<uintptr_t>(in_ptr);
  const uintptr_t out_addr = reinterpret_cast<uintptr_t>(out_ptr);
  const bool aligned_16 = ((in_bytes % kVecBytes) == 0) &&
      ((in_addr % kVec16Align) == 0u) && ((out_addr % kVec16Align) == 0u);
  const bool aligned_8 = ((in_bytes % 8) == 0) &&
      ((in_addr % kVec8Align) == 0u) && ((out_addr % kVec8Align) == 0u);
  const bool aligned_4 = ((in_bytes % 4) == 0) &&
      ((in_addr % kVec4Align) == 0u) && ((out_addr % kVec4Align) == 0u);

  if (try_dispatch_sg_1pass<inscalar_t, outscalar_t, accscalar_t, kVec>(
          in_ptr,
          out_ptr,
          outer_size,
          dim_size,
          in_bytes,
          aligned_16,
          aligned_4,
          info,
          stream)) {
    return true;
  }
  return try_dispatch_wg_1pass<inscalar_t, outscalar_t, accscalar_t>(
      in_ptr,
      out_ptr,
      outer_size,
      dim_size,
      in_bytes,
      aligned_8,
      aligned_4,
      info,
      stream);
}

template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    int kVec>
inline bool try_dispatch_2pass_split(
    const at::Tensor& input,
    const inscalar_t* in_ptr,
    outscalar_t* out_ptr,
    int64_t outer_size,
    int64_t dim_size,
    int64_t in_bytes,
    const DeviceLaunchInfo& info,
    at::xpu::XPUStream stream) {
  if (info.llc_bytes <= 0 || in_bytes <= 0 || outer_size < 4) {
    return false;
  }

  constexpr auto pass1_fn = log_softmax_split_pass1_kernel<
      inscalar_t,
      outscalar_t,
      accscalar_t,
      kVec>;
  constexpr auto pass2_fn = log_softmax_split_pass2_kernel<
      inscalar_t,
      outscalar_t,
      accscalar_t,
      kVec>;
  const int64_t slm_per_sg = 2 * static_cast<int64_t>(sizeof(accscalar_t));
  const int64_t desired_wg = concurrency_wg_size(info, 4);
  const int64_t max_wg = std::min<int64_t>(
      bound_wg_size<pass1_fn>(info, desired_wg, slm_per_sg),
      bound_wg_size<pass2_fn>(info, desired_wg, 0));
  if (max_wg < info.min_sg_size) {
    return false;
  }
  const int64_t wg_size = max_wg;
  const int64_t slm_bytes =
      at::ceil_div<int64_t>(wg_size, info.min_sg_size) * slm_per_sg;
  if (slm_bytes > info.local_mem_bytes) {
    return false;
  }

  const int64_t items_per_core = info.slots_per_core * info.min_sg_size;
  const int64_t wgs_per_core = std::max<int64_t>(1, items_per_core / wg_size);
  const int64_t llc_read_budget = info.llc_bytes / kLlcReadBudgetDiv;
  // Split only when even one active row per Xe-core exceeds the LLC read
  // budget; otherwise the single-launch persistent 2-pass kernel fits cleanly.
  if (in_bytes * info.xe_cores <= llc_read_budget) {
    return false;
  }

  const int64_t max_resident_wgs = info.xe_cores * wgs_per_core;
  const int64_t max_useful_split =
      at::ceil_div<int64_t>(dim_size, static_cast<int64_t>(kVec) * wg_size * 4);
  const int64_t max_split =
      std::min<int64_t>(max_resident_wgs, max_useful_split);
  if (max_split < 2) {
    return false;
  }
  const int64_t rows_in_llc = std::max<int64_t>(1, llc_read_budget / in_bytes);
  const int64_t target_full_wgs =
      info.xe_cores * std::min<int64_t>(2, wgs_per_core);
  const int64_t needed_split =
      at::ceil_div<int64_t>(target_full_wgs, rows_in_llc);
  const int64_t split_wgs_i64 = std::clamp<int64_t>(
      static_cast<int64_t>(std::bit_ceil(
          static_cast<uint64_t>(std::max<int64_t>(2, needed_split)))),
      2,
      static_cast<int64_t>(std::bit_floor(static_cast<uint64_t>(max_split))));
  const int split_wgs = static_cast<int>(split_wgs_i64);

  const int64_t max_rows_by_cores =
      std::max<int64_t>(1, max_resident_wgs / split_wgs_i64);
  const int64_t chunk_rows =
      std::min<int64_t>({outer_size, max_rows_by_cores, rows_in_llc});

  const auto acc_dtype = c10::CppTypeToScalarType<accscalar_t>::value;
  at::Tensor partials = at::empty(
      {2 * chunk_rows * split_wgs_i64}, input.options().dtype(acc_dtype));
  accscalar_t* part_max = partials.mutable_data_ptr<accscalar_t>();
  accscalar_t* part_sum = part_max + chunk_rows * split_wgs_i64;

  for (int64_t row_start = 0; row_start < outer_size; row_start += chunk_rows) {
    const int64_t rows = std::min<int64_t>(chunk_rows, outer_size - row_start);
    const int64_t global_range = rows * split_wgs_i64 * wg_size;
    sycl_kernel_submit<pass1_fn>(
        global_range,
        wg_size,
        stream,
        static_cast<size_t>(slm_bytes),
        in_ptr,
        out_ptr,
        part_max,
        part_sum,
        dim_size,
        row_start,
        split_wgs,
        info.cache_line_bytes);
    sycl_kernel_submit<pass2_fn>(
        global_range,
        wg_size,
        stream,
        0,
        in_ptr,
        out_ptr,
        part_max,
        part_sum,
        dim_size,
        row_start,
        split_wgs,
        info.cache_line_bytes);
  }
  return true;
}

template <typename inscalar_t, typename outscalar_t, typename accscalar_t>
inline bool dispatch_log_softmax_fwd(
    const at::Tensor& input,
    const at::Tensor& output,
    int64_t dim) {
  // Size vector width by the wider dtype so half_to_float and float take
  // the same reduction layout.
  constexpr int kMaxElemBytes = sizeof(inscalar_t) > sizeof(outscalar_t)
      ? sizeof(inscalar_t)
      : sizeof(outscalar_t);
  constexpr int kVec = kVecBytes / kMaxElemBytes;
  constexpr bool kSameSmallDtype =
      (sizeof(inscalar_t) == sizeof(outscalar_t)) && (sizeof(inscalar_t) <= 4);

  int64_t outer_size = 1;
  for (int64_t i = 0; i < dim; ++i) {
    outer_size *= input.size(i);
  }
  const int64_t dim_size = input.size(dim);
  const inscalar_t* in_ptr = input.const_data_ptr<inscalar_t>();
  outscalar_t* out_ptr = output.mutable_data_ptr<outscalar_t>();

  auto stream = getCurrentXPUStream();
  const DeviceLaunchInfo info = query_device_launch_info(stream.device_index());

  if constexpr (kSameSmallDtype) {
    if (try_dispatch_1pass<inscalar_t, outscalar_t, accscalar_t, kVec>(
            in_ptr, out_ptr, outer_size, dim_size, info, stream)) {
      return true;
    }
  }

  const int64_t in_bytes = dim_size * static_cast<int64_t>(sizeof(inscalar_t));
  const int64_t medium_pers_max_vecs =
      2 * std::max<int64_t>(info.min_sg_size, info.core_wg_size);

  if (dim_size > medium_pers_max_vecs * kVec &&
      try_dispatch_2pass_split<inscalar_t, outscalar_t, accscalar_t, kVec>(
          input,
          in_ptr,
          out_ptr,
          outer_size,
          dim_size,
          in_bytes,
          info,
          stream)) {
    return true;
  }

  constexpr auto pers_fn = log_softmax_2pass_persistent_kernel<
      inscalar_t,
      outscalar_t,
      accscalar_t,
      kVec>;
  // Double-buffered SLM layout: 2 banks * (max + sum) = 4 slots per
  // subgroup.
  const int64_t slm_per_sg = 4 * static_cast<int64_t>(sizeof(accscalar_t));
    const int64_t wg_size =
        bound_wg_size<pers_fn>(info, info.core_wg_size, slm_per_sg);
    if (wg_size >= info.min_sg_size) {
      const int64_t slm_bytes =
          at::ceil_div<int64_t>(wg_size, info.min_sg_size) * slm_per_sg;
      const int64_t max_wgs = std::max<int64_t>(
          1, info.max_work_items / wg_size * kPersistentOversubFactor);
      const int64_t num_wgs = std::min<int64_t>(outer_size, max_wgs);
      sycl_kernel_submit<pers_fn>(
          num_wgs * wg_size,
          wg_size,
          stream,
          static_cast<size_t>(slm_bytes),
          in_ptr,
          out_ptr,
          outer_size,
          dim_size,
          /*rotate_chunks=*/false,
          info.cache_line_bytes);
      return true;
    }
  }

  const int64_t desired_wide_wg = concurrency_wg_size(info, 2);
  const int64_t wg_size =
      bound_wg_size<pers_fn>(info, desired_wide_wg, slm_per_2);
  const int64_t wg_size =
      bound_wg_size<pers_fn>(info, desired_wide_wg, slm_per_sg);
  if (wg_size < info.min_sg_size) {
    return false;
  }
  const int64_t slm_bytes =
      at::ceil_div<int64_t>(wg_size, info.min_sg_size) * slm_per_sg;
  const int64_t items_per_core = info.slots_per_core * info.min_sg_size;
  const int64_t wgs_per_core = std::max<int64_t>(1, items_per_core / wg_size
  const bool fits_llc =
      (info.llc_bytes == 0) || (in_bytes * full_wgs <= llc_read_budget);
  int64_t num_wgs = outer_size;
  if (!fits_llc) {
    const int64_t active_bytes = dim_size *
        static_cast<int64_t>(sizeof(inscalar_t) + sizeof(outscalar_t));
    const int64_t max_wgs = std::min<int64_t>(
        full_wgs,
        std::max<int64_t>(
            1, info.llc_bytes / std::max<int64_t>(1, active_bytes)));
    num_wgs = std::min<int64_t>(outer_size, max_wgs);
  }
  sycl_kernel_submit<pers_fn>(
      num_wgs * wg_size,
      wg_size,
      stream,
      static_cast<size_t>(slm_bytes),
      in_ptr,
      out_ptr,
      outer_size,
      dim_size,
      /*rotate_chunks=*/fits_llc,
      info.cache_line_bytes);
  return true;
}

inline bool try_log_softmax_fwd(
    const Tensor& input_contig,
    int64_t dim_,
    bool half_to_float,
    const Tensor& output) {
  if (half_to_float) {
    TORCH_CHECK(
        input_contig.scalar_type() == at::ScalarType::Half,
        "conversion is supported for Half type only");
  }
  const int64_t ndim_check = input_contig.dim() == 0 ? 1 : input_contig.dim();
  const int64_t dim_check = at::maybe_wrap_dim(dim_, ndim_check);
  TORCH_CHECK(
      dim_check >= 0 && dim_check < ndim_check,
      "dim must be non-negative and less than input dimensions");
  if (input_contig.numel() == 0) {
    return true;
  }
  if (!at::native::canUse32BitIndexMath(input_contig) ||
      !at::native::canUse32BitIndexMath(output) || !output.is_contiguous() ||
      input_contig.is_alias_of(output)) {
    return false;
  }
  if (input_contig.dim() > 0) {
    int64_t inner_size = 1;
    for (int64_t i = dim_check + 1; i < input_contig.dim(); ++i) {
      inner_size *= input_contig.size(i);
    }
    if (inner_size > 1) {
      return false;
    }
  }

  at::Tensor input =
      (input_contig.dim() == 0) ? input_contig.view(1) : input_contig;
  const int64_t dim = at::maybe_wrap_dim(dim_, input.dim());

  bool launched = false;
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::BFloat16,
      at::ScalarType::Half,
      input.scalar_type(),
      "host_log_softmax",
      [&] {
        using accscalar_t = at::acc_type_device<scalar_t, at::kXPU>;
        if constexpr (std::is_same_v<scalar_t, at::Half>) {
          if (half_to_float) {
            launched =
                dispatch_log_softmax_fwd<scalar_t, accscalar_t, accscalar_t>(
                    input, output, dim);
            return;
          }
        }
        launched = dispatch_log_softmax_fwd<scalar_t, scalar_t, accscalar_t>(
            input, output, dim);
      });
  return launched;
}

} // namespace log_softmax_fwd_opt

void _softmax_kernel(
    const Tensor& input,
    const int64_t dim,
    const bool half_to_float,
    const Tensor& output) {
  return host_softmax<false>(input.contiguous(), dim, half_to_float, output);
}

void _log_softmax_kernel(
    const Tensor& input,
    const int64_t dim,
    const bool half_to_float,
    const Tensor& output) {
  if (!output.is_contiguous() || output.is_alias_of(input)) {
    Tensor tmp = at::empty_like(output, MemoryFormat::Contiguous);
    _log_softmax_kernel(input, dim, half_to_float, tmp);
    output.copy_(tmp);
    return;
  }
  const Tensor input_contig = input.contiguous();
  if (log_softmax_fwd_opt::try_log_softmax_fwd(
          input_contig, dim, half_to_float, output)) {
    return;
  }
  host_softmax<true>(input_contig, dim, half_to_float, output);
}

void _softmax_backward_kernel(
    const Tensor& grad,
    const Tensor& output,
    int64_t dim,
    bool half_to_float,
    const Tensor& grad_input) {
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
