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

namespace log_softmax_bwd_opt {

// 128-bit memory transaction width shared across Intel Xe GPUs.
constexpr int kVecBytes = 16;
constexpr int kSubgroupSize16 = 16;
constexpr int kSubgroupSize32 = 32;

// Dimensionless Last-Level Cache (LLC) residency policy:
//   - Reserve 1/2 of LLC for Pass-1 grad_output reads so rows stay warm for
//     Pass 2 while leaving headroom for output reads and grad_input writes.
//   - Trigger the multi-work-group chunked split when LLC-resident rows would
//     utilize fewer than 2/3 of the device's Xe-cores.
constexpr int64_t kLlcReadBudgetDiv = 2;
constexpr int64_t kMinSplitCoreUtilNum = 2;
constexpr int64_t kMinSplitCoreUtilDen = 3;

struct DeviceLaunchInfo {
  at::DeviceIndex dev_id;
  int64_t xe_cores;
  int64_t xve_per_core;
  int64_t slots_per_core;
  int64_t total_hw_threads;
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
      local_mem_bytes,
      llc_bytes,
      cache_line_bytes,
      min_sg_size,
      preferred_sg,
      core_wg_size,
      half_core_wg_size};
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

template <typename inscalar_t, typename outscalar_t, typename accscalar_t>
inline inscalar_t log_softmax_backward_element(
    outscalar_t grad_val,
    outscalar_t out_val,
    accscalar_t row_sum) {
  return static_cast<inscalar_t>(
      static_cast<accscalar_t>(grad_val) -
      std::exp(static_cast<accscalar_t>(out_val)) * row_sum);
}

template <typename outscalar_t, typename accscalar_t, int kVec>
inline accscalar_t sum_vector(
    const memory::aligned_vector<outscalar_t, kVec>& vec) {
  accscalar_t sum = accscalar_t(0);
#pragma unroll
  for (int k = 0; k < kVec; ++k) {
    sum += static_cast<accscalar_t>(vec[k]);
  }
  return sum;
}

template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    int kVec>
inline void store_eval_vector(
    inscalar_t* RESTRICT grad_in_base,
    int64_t vec_idx,
    const memory::aligned_vector<outscalar_t, kVec>& grad_out_vec,
    const memory::aligned_vector<outscalar_t, kVec>& out_vec,
    accscalar_t row_sum) {
  using in_vec_t = memory::aligned_vector<inscalar_t, kVec>;
  in_vec_t result_vec;
#pragma unroll
  for (int k = 0; k < kVec; ++k) {
    result_vec[k] =
        log_softmax_backward_element<inscalar_t, outscalar_t, accscalar_t>(
            grad_out_vec[k], out_vec[k], row_sum);
  }
  constexpr uintptr_t store_align_mask = sizeof(in_vec_t) - 1;
  if constexpr (sizeof(inscalar_t) == sizeof(outscalar_t)) {
    in_vec_t* RESTRICT grad_in_vecs = reinterpret_cast<in_vec_t*>(grad_in_base);
    grad_in_vecs[vec_idx] = result_vec;
  } else if (
      (reinterpret_cast<uintptr_t>(grad_in_base) & store_align_mask) == 0u) {
    in_vec_t* RESTRICT grad_in_vecs = reinterpret_cast<in_vec_t*>(grad_in_base);
    grad_in_vecs[vec_idx] = result_vec;
  } else {
    inscalar_t* RESTRICT dst = grad_in_base + vec_idx * kVec;
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
      dst[k] = result_vec[k];
    }
  }
}

template <typename inscalar_t, typename outscalar_t, int kVec>
inline bool is_row_vectorizable(
    const outscalar_t* grad_out_row,
    const outscalar_t* out_row,
    const inscalar_t* grad_in_row,
    uint32_t dim_u32) {
  constexpr uintptr_t out_align_mask = kVecBytes - 1;
  constexpr uintptr_t in_align_mask =
      sizeof(memory::aligned_vector<inscalar_t, kVec>) - 1;
  return ((reinterpret_cast<uintptr_t>(grad_out_row) & out_align_mask) == 0u) &&
      ((reinterpret_cast<uintptr_t>(out_row) & out_align_mask) == 0u) &&
      ((reinterpret_cast<uintptr_t>(grad_in_row) & in_align_mask) == 0u) &&
      ((dim_u32 % static_cast<uint32_t>(kVec)) == 0u);
}

template <typename SG, typename Group, typename accscalar_t>
inline accscalar_t wg_reduce_sum_slm(
    const SG& sg,
    const Group& wg,
    accscalar_t local_sum,
    accscalar_t* slm_sum,
    uint32_t num_sgs) {
  const uint32_t sg_id = static_cast<uint32_t>(sg.get_group_linear_id());
  const uint32_t sg_lid = static_cast<uint32_t>(sg.get_local_linear_id());
  const uint32_t sg_size = static_cast<uint32_t>(sg.get_local_range()[0]);
  const accscalar_t sg_sum =
      sycl::reduce_over_group(sg, local_sum, sycl::plus<accscalar_t>());
  if (sg_lid == 0u) {
    slm_sum[sg_id] = sg_sum;
  }
  sycl::group_barrier(wg);
  accscalar_t sg_partial = accscalar_t(0);
  for (uint32_t s = sg_lid; s < num_sgs; s += sg_size) {
    sg_partial += slm_sum[s];
  }
  return sycl::reduce_over_group(sg, sg_partial, sycl::plus<accscalar_t>());
}

template <typename inscalar_t, typename outscalar_t>
inline int64_t compute_pass2_peel(
    const outscalar_t* grad_out_row,
    const outscalar_t* out_row,
    const inscalar_t* grad_in_row,
    int64_t dim_size,
    uint32_t cache_line_bytes) {
  constexpr bool same_elem_size = (sizeof(inscalar_t) == sizeof(outscalar_t));
  const uintptr_t addr_go = reinterpret_cast<uintptr_t>(grad_out_row);
  const uintptr_t addr_out = reinterpret_cast<uintptr_t>(out_row);
  const uintptr_t addr_gi = reinterpret_cast<uintptr_t>(grad_in_row);
  if ((addr_go % sizeof(outscalar_t) != 0) ||
      (addr_out % sizeof(outscalar_t) != 0) ||
      (addr_gi % sizeof(inscalar_t) != 0)) {
    return dim_size;
  }
  // Prefer peeling to a device cache-line boundary so body vector stores write
  // complete cache lines without read-for-ownership merge traffic.
  const uint32_t line_mask = cache_line_bytes - 1u;
  if (((addr_go & line_mask) == (addr_out & line_mask)) &&
      (!same_elem_size || ((addr_go & line_mask) == (addr_gi & line_mask)))) {
    const int64_t peel = static_cast<int64_t>(
        ((cache_line_bytes - static_cast<uint32_t>(addr_go & line_mask)) &
         line_mask) /
        sizeof(outscalar_t));
    return peel < dim_size ? peel : dim_size;
  }
  constexpr uint32_t vec_mask = kVecBytes - 1;
  if (((addr_go & vec_mask) == (addr_out & vec_mask)) &&
      (!same_elem_size || ((addr_go & vec_mask) == (addr_gi & vec_mask)))) {
    const int64_t peel = static_cast<int64_t>(
        ((kVecBytes - static_cast<uint32_t>(addr_go & vec_mask)) & vec_mask) /
        sizeof(outscalar_t));
    return peel < dim_size ? peel : dim_size;
  }
  return dim_size;
}

template <typename outscalar_t, typename accscalar_t, int kVec>
inline accscalar_t reduce_row_grad_sum_strided(
    const outscalar_t* RESTRICT grad_out_row,
    int64_t dim_size,
    int64_t start_idx,
    int64_t stride) {
  using out_vec_t = memory::aligned_vector<outscalar_t, kVec>;
  accscalar_t sum = accscalar_t(0);
  const uintptr_t addr_go = reinterpret_cast<uintptr_t>(grad_out_row);
  if ((addr_go % sizeof(outscalar_t)) != 0u) {
    for (int64_t idx = start_idx; idx < dim_size; idx += stride) {
      sum += static_cast<accscalar_t>(grad_out_row[idx]);
    }
    return sum;
  }

  constexpr uint32_t vec_mask = kVecBytes - 1;
  const int64_t head_raw = static_cast<int64_t>(
      ((kVecBytes - static_cast<uint32_t>(addr_go & vec_mask)) & vec_mask) /
      sizeof(outscalar_t));
  const int64_t head = head_raw < dim_size ? head_raw : dim_size;
  const int64_t body_vecs = (dim_size - head) / kVec;
  const int64_t tail_start = head + body_vecs * kVec;

  for (int64_t idx = start_idx; idx < head; idx += stride) {
    sum += static_cast<accscalar_t>(grad_out_row[idx]);
  }
  const out_vec_t* RESTRICT vec_go =
      reinterpret_cast<const out_vec_t*>(grad_out_row + head);
  int64_t vec_idx = start_idx;
  for (; vec_idx + 3 * stride < body_vecs; vec_idx += 4 * stride) {
    const out_vec_t v0 = vec_go[vec_idx];
    const out_vec_t v1 = vec_go[vec_idx + stride];
    const out_vec_t v2 = vec_go[vec_idx + 2 * stride];
    const out_vec_t v3 = vec_go[vec_idx + 3 * stride];
    sum += sum_vector<outscalar_t, accscalar_t, kVec>(v0);
    sum += sum_vector<outscalar_t, accscalar_t, kVec>(v1);
    sum += sum_vector<outscalar_t, accscalar_t, kVec>(v2);
    sum += sum_vector<outscalar_t, accscalar_t, kVec>(v3);
  }
  for (; vec_idx < body_vecs; vec_idx += stride) {
    sum += sum_vector<outscalar_t, accscalar_t, kVec>(vec_go[vec_idx]);
  }
  for (int64_t idx = tail_start + start_idx; idx < dim_size; idx += stride) {
    sum += static_cast<accscalar_t>(grad_out_row[idx]);
  }
  return sum;
}

template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    int kVec>
inline void write_row_grad_input_strided(
    inscalar_t* RESTRICT grad_in_row,
    const outscalar_t* RESTRICT out_row,
    const outscalar_t* RESTRICT grad_out_row,
    int64_t dim_size,
    int64_t start_idx,
    int64_t stride,
    accscalar_t row_sum,
    uint32_t cache_line_bytes) {
  using out_vec_t = memory::aligned_vector<outscalar_t, kVec>;
  const int64_t peel = compute_pass2_peel<inscalar_t, outscalar_t>(
      grad_out_row, out_row, grad_in_row, dim_size, cache_line_bytes);
  const int64_t body_vecs = (dim_size - peel) / kVec;
  const int64_t tail_start = peel + body_vecs * kVec;

  for (int64_t idx = start_idx; idx < peel; idx += stride) {
    grad_in_row[idx] =
        log_softmax_backward_element<inscalar_t, outscalar_t, accscalar_t>(
            grad_out_row[idx], out_row[idx], row_sum);
  }
  const out_vec_t* RESTRICT vec_go =
      reinterpret_cast<const out_vec_t*>(grad_out_row + peel);
  const out_vec_t* RESTRICT vec_out =
      reinterpret_cast<const out_vec_t*>(out_row + peel);
  inscalar_t* RESTRICT gi_body = grad_in_row + peel;
  int64_t vec_idx = start_idx;
  for (; vec_idx + 3 * stride < body_vecs; vec_idx += 4 * stride) {
    const out_vec_t vgo0 = vec_go[vec_idx];
    const out_vec_t vout0 = vec_out[vec_idx];
    const out_vec_t vgo1 = vec_go[vec_idx + stride];
    const out_vec_t vout1 = vec_out[vec_idx + stride];
    const out_vec_t vgo2 = vec_go[vec_idx + 2 * stride];
    const out_vec_t vout2 = vec_out[vec_idx + 2 * stride];
    const out_vec_t vgo3 = vec_go[vec_idx + 3 * stride];
    const out_vec_t vout3 = vec_out[vec_idx + 3 * stride];
    store_eval_vector<inscalar_t, outscalar_t, accscalar_t, kVec>(
        gi_body, vec_idx, vgo0, vout0, row_sum);
    store_eval_vector<inscalar_t, outscalar_t, accscalar_t, kVec>(
        gi_body, vec_idx + stride, vgo1, vout1, row_sum);
    store_eval_vector<inscalar_t, outscalar_t, accscalar_t, kVec>(
        gi_body, vec_idx + 2 * stride, vgo2, vout2, row_sum);
    store_eval_vector<inscalar_t, outscalar_t, accscalar_t, kVec>(
        gi_body, vec_idx + 3 * stride, vgo3, vout3, row_sum);
  }
  for (; vec_idx < body_vecs; vec_idx += stride) {
    store_eval_vector<inscalar_t, outscalar_t, accscalar_t, kVec>(
        gi_body, vec_idx, vec_go[vec_idx], vec_out[vec_idx], row_sum);
  }
  for (int64_t idx = tail_start + start_idx; idx < dim_size; idx += stride) {
    grad_in_row[idx] =
        log_softmax_backward_element<inscalar_t, outscalar_t, accscalar_t>(
            grad_out_row[idx], out_row[idx], row_sum);
  }
}

// One subgroup per row, register-cached single pass (no SLM (Shared Local
// Memory) or work-group barrier).
template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    int kVec,
    int kMaxVecs,
    int kSubgroupSize>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::sub_group_size<kSubgroupSize>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void log_softmax_bwd_sg_1pass_kernel(
    inscalar_t* RESTRICT grad_input,
    const outscalar_t* RESTRICT output,
    const outscalar_t* RESTRICT grad_output,
    int64_t dim_size,
    int64_t outer_size,
    int rows_per_wg) {
  using out_vec_t = memory::aligned_vector<outscalar_t, kVec>;
  constexpr int max_scalars = kMaxVecs * kVec;

  auto item = syclext::this_work_item::get_nd_item<1>();
  auto sg = item.get_sub_group();
  const uint32_t sg_id = static_cast<uint32_t>(sg.get_group_linear_id());
  const uint32_t sg_lid = static_cast<uint32_t>(sg.get_local_linear_id());
  const int64_t row =
      static_cast<int64_t>(item.get_group(0)) * rows_per_wg + sg_id;
  if (row >= outer_size) {
    return;
  }

  const int64_t row_off = row * dim_size;
  const outscalar_t* RESTRICT go_row = grad_output + row_off;
  const outscalar_t* RESTRICT out_row = output + row_off;
  inscalar_t* RESTRICT gi_row = grad_input + row_off;
  const uint32_t dim_u32 = static_cast<uint32_t>(dim_size);

  if (is_row_vectorizable<inscalar_t, outscalar_t, kVec>(
          go_row, out_row, gi_row, dim_u32)) {
    const out_vec_t* RESTRICT vec_go =
        reinterpret_cast<const out_vec_t*>(go_row);
    const out_vec_t* RESTRICT vec_out =
        reinterpret_cast<const out_vec_t*>(out_row);
    const uint32_t num_vecs = dim_u32 / static_cast<uint32_t>(kVec);
    out_vec_t cached_go[kMaxVecs];
    out_vec_t cached_out[kMaxVecs];
    accscalar_t local_sum = accscalar_t(0);
#pragma unroll
    for (int u = 0; u < kMaxVecs; ++u) {
      const uint32_t vec_idx =
          static_cast<uint32_t>(u * kSubgroupSize) + sg_lid;
      if (vec_idx < num_vecs) {
        cached_go[u] = vec_go[vec_idx];
        cached_out[u] = vec_out[vec_idx];
        local_sum += sum_vector<outscalar_t, accscalar_t, kVec>(cached_go[u]);
      }
    }
    const accscalar_t row_sum =
        sycl::reduce_over_group(sg, local_sum, sycl::plus<accscalar_t>());
#pragma unroll
    for (int u = 0; u < kMaxVecs; ++u) {
      const uint32_t vec_idx =
          static_cast<uint32_t>(u * kSubgroupSize) + sg_lid;
      if (vec_idx < num_vecs) {
        store_eval_vector<inscalar_t, outscalar_t, accscalar_t, kVec>(
            gi_row, vec_idx, cached_go[u], cached_out[u], row_sum);
      }
    }
  } else {
    outscalar_t cached_go[max_scalars];
    outscalar_t cached_out[max_scalars];
    accscalar_t local_sum = accscalar_t(0);
#pragma unroll
    for (int s = 0; s < max_scalars; ++s) {
      const uint32_t idx = sg_lid + static_cast<uint32_t>(s * kSubgroupSize);
      if (idx < dim_u32) {
        cached_go[s] = go_row[idx];
        cached_out[s] = out_row[idx];
        local_sum += static_cast<accscalar_t>(cached_go[s]);
      }
    }
    const accscalar_t row_sum =
        sycl::reduce_over_group(sg, local_sum, sycl::plus<accscalar_t>());
#pragma unroll
    for (int s = 0; s < max_scalars; ++s) {
      const uint32_t idx = sg_lid + static_cast<uint32_t>(s * kSubgroupSize);
      if (idx < dim_u32) {
        gi_row[idx] =
            log_softmax_backward_element<inscalar_t, outscalar_t, accscalar_t>(
                cached_go[s], cached_out[s], row_sum);
      }
    }
  }
}

// One work-group per row, register-cached single pass with one SLM reduction
// barrier (subgroup-size agnostic).
template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    int kVec>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void log_softmax_bwd_wg_1pass_kernel(
    inscalar_t* RESTRICT grad_input,
    const outscalar_t* RESTRICT output,
    const outscalar_t* RESTRICT grad_output,
    int64_t dim_size) {
  using out_vec_t = memory::aligned_vector<outscalar_t, kVec>;

  auto item = syclext::this_work_item::get_nd_item<1>();
  auto sg = item.get_sub_group();
  const uint32_t local_id = static_cast<uint32_t>(item.get_local_id(0));
  const uint32_t wg_size = static_cast<uint32_t>(item.get_local_range(0));
  const uint32_t num_sgs = static_cast<uint32_t>(sg.get_group_range()[0]);
  accscalar_t* slm_sum = local_scratch_ptr<accscalar_t>();

  const int64_t row = static_cast<int64_t>(item.get_group(0));
  const int64_t row_off = row * dim_size;
  const outscalar_t* RESTRICT go_row = grad_output + row_off;
  const outscalar_t* RESTRICT out_row = output + row_off;
  inscalar_t* RESTRICT gi_row = grad_input + row_off;
  const uint32_t dim_u32 = static_cast<uint32_t>(dim_size);

  if (is_row_vectorizable<inscalar_t, outscalar_t, kVec>(
          go_row, out_row, gi_row, dim_u32)) {
    const out_vec_t* RESTRICT vec_go =
        reinterpret_cast<const out_vec_t*>(go_row);
    const out_vec_t* RESTRICT vec_out =
        reinterpret_cast<const out_vec_t*>(out_row);
    const uint32_t num_vecs = dim_u32 / static_cast<uint32_t>(kVec);
    out_vec_t cached_go{};
    out_vec_t cached_out{};
    accscalar_t local_sum = accscalar_t(0);
    if (local_id < num_vecs) {
      cached_go = vec_go[local_id];
      cached_out = vec_out[local_id];
      local_sum = sum_vector<outscalar_t, accscalar_t, kVec>(cached_go);
    }
    const accscalar_t row_sum =
        wg_reduce_sum_slm(sg, item.get_group(), local_sum, slm_sum, num_sgs);
    if (local_id < num_vecs) {
      store_eval_vector<inscalar_t, outscalar_t, accscalar_t, kVec>(
          gi_row, local_id, cached_go, cached_out, row_sum);
    }
  } else {
    outscalar_t cached_go[kVec];
    outscalar_t cached_out[kVec];
    accscalar_t local_sum = accscalar_t(0);
#pragma unroll
    for (int s = 0; s < kVec; ++s) {
      const uint32_t idx = local_id + static_cast<uint32_t>(s) * wg_size;
      if (idx < dim_u32) {
        cached_go[s] = go_row[idx];
        cached_out[s] = out_row[idx];
        local_sum += static_cast<accscalar_t>(cached_go[s]);
      }
    }
    const accscalar_t row_sum =
        wg_reduce_sum_slm(sg, item.get_group(), local_sum, slm_sum, num_sgs);
#pragma unroll
    for (int s = 0; s < kVec; ++s) {
      const uint32_t idx = local_id + static_cast<uint32_t>(s) * wg_size;
      if (idx < dim_u32) {
        gi_row[idx] =
            log_softmax_backward_element<inscalar_t, outscalar_t, accscalar_t>(
                cached_go[s], cached_out[s], row_sum);
      }
    }
  }
}

// Persistent LLC-capped work-group-per-row 2-pass kernel for medium/wide
// rows.
template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    int kVec>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void log_softmax_bwd_row_2pass_kernel(
    inscalar_t* RESTRICT grad_input,
    const outscalar_t* RESTRICT output,
    const outscalar_t* RESTRICT grad_output,
    int64_t dim_size,
    int64_t outer_size,
    uint32_t cache_line_bytes) {
  auto item = syclext::this_work_item::get_nd_item<1>();
  const int64_t local_id = static_cast<int64_t>(item.get_local_id(0));
  const int64_t wg_size = static_cast<int64_t>(item.get_local_range(0));
  const int64_t num_wgs = static_cast<int64_t>(item.get_group_range(0));

  for (int64_t row = static_cast<int64_t>(item.get_group(0)); row < outer_size;
       row += num_wgs) {
    const int64_t row_off = row * dim_size;
    const outscalar_t* RESTRICT go_row = grad_output + row_off;
    const outscalar_t* RESTRICT out_row = output + row_off;
    inscalar_t* RESTRICT gi_row = grad_input + row_off;

    const accscalar_t local_sum =
        reduce_row_grad_sum_strided<outscalar_t, accscalar_t, kVec>(
            go_row, dim_size, local_id, wg_size);
    const accscalar_t row_sum = sycl::reduce_over_group(
        item.get_group(), local_sum, sycl::plus<accscalar_t>());

    write_row_grad_input_strided<inscalar_t, outscalar_t, accscalar_t, kVec>(
        gi_row,
        out_row,
        go_row,
        dim_size,
        local_id,
        wg_size,
        row_sum,
        cache_line_bytes);
  }
}

// Deadlock-free, atomic-free two-kernel split for ultra-wide rows whose
// per-Xe-core working set exceeds LLC capacity. Host dispatches chunks of
// rows fitting within 1/2 LLC so grad_output read in Pass 1 stays resident
// for Pass 2 while split_wgs work-groups cooperate per row.
template <typename outscalar_t, typename accscalar_t, int kVec>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void log_softmax_bwd_split_pass1_kernel(
    const outscalar_t* RESTRICT grad_output,
    accscalar_t* RESTRICT partials,
    int64_t dim_size,
    int64_t row_start,
    int split_wgs) {
  auto item = syclext::this_work_item::get_nd_item<1>();
  const int64_t local_id = static_cast<int64_t>(item.get_local_id(0));
  const int64_t wg_size = static_cast<int64_t>(item.get_local_range(0));
  const int64_t group_id = static_cast<int64_t>(item.get_group(0));
  const int64_t local_row = group_id / split_wgs;
  const int64_t split_id = group_id % split_wgs;
  const int64_t row_off = (row_start + local_row) * dim_size;
  const int64_t split_stride = static_cast<int64_t>(split_wgs) * wg_size;

  const accscalar_t local_sum =
      reduce_row_grad_sum_strided<outscalar_t, accscalar_t, kVec>(
          grad_output + row_off,
          dim_size,
          split_id * wg_size + local_id,
          split_stride);
  const accscalar_t wg_sum = sycl::reduce_over_group(
      item.get_group(), local_sum, sycl::plus<accscalar_t>());
  if (local_id == 0) {
    partials[group_id] = wg_sum;
  }
}

template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    int kVec>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void log_softmax_bwd_split_pass2_kernel(
    inscalar_t* RESTRICT grad_input,
    const outscalar_t* RESTRICT output,
    const outscalar_t* RESTRICT grad_output,
    const accscalar_t* RESTRICT partials,
    int64_t dim_size,
    int64_t row_start,
    int split_wgs,
    uint32_t cache_line_bytes) {
  auto item = syclext::this_work_item::get_nd_item<1>();
  const int64_t local_id = static_cast<int64_t>(item.get_local_id(0));
  const int64_t wg_size = static_cast<int64_t>(item.get_local_range(0));
  const int64_t group_id = static_cast<int64_t>(item.get_group(0));
  const int64_t local_row = group_id / split_wgs;
  const int64_t split_id = group_id % split_wgs;
  const int64_t row_off = (row_start + local_row) * dim_size;
  const int64_t split_stride = static_cast<int64_t>(split_wgs) * wg_size;

  accscalar_t row_sum = accscalar_t(0);
  const accscalar_t* RESTRICT row_partials = partials + local_row * split_wgs;
  for (int s = 0; s < split_wgs; ++s) {
    row_sum += row_partials[s];
  }
  write_row_grad_input_strided<inscalar_t, outscalar_t, accscalar_t, kVec>(
      grad_input + row_off,
      output + row_off,
      grad_output + row_off,
      dim_size,
      split_id * wg_size + local_id,
      split_stride,
      row_sum,
      cache_line_bytes);
}

template <typename inscalar_t, typename outscalar_t, typename accscalar_t>
inline bool try_launch_chunked_split(
    inscalar_t* gi_ptr,
    const outscalar_t* out_ptr,
    const outscalar_t* go_ptr,
    const at::Tensor& grad_output,
    int64_t outer_size,
    int64_t dim_size,
    const DeviceLaunchInfo& info,
    at::xpu::XPUStream stream) {
  constexpr int kVec = kVecBytes / sizeof(outscalar_t);
  const int64_t row_bytes =
      dim_size * static_cast<int64_t>(sizeof(outscalar_t));
  if (info.llc_bytes <= 0 || row_bytes <= 0) {
    return false;
  }
  const int64_t llc_read_budget = info.llc_bytes / kLlcReadBudgetDiv;
  const int64_t rows_in_llc = llc_read_budget / row_bytes;
  if (rows_in_llc * kMinSplitCoreUtilDen >=
      info.xe_cores * kMinSplitCoreUtilNum) {
    return false;
  }

  constexpr auto pass1_fn =
      log_softmax_bwd_split_pass1_kernel<outscalar_t, accscalar_t, kVec>;
  constexpr auto pass2_fn = log_softmax_bwd_split_pass2_kernel<
      inscalar_t,
      outscalar_t,
      accscalar_t,
      kVec>;
  const int64_t max_wg = std::min<int64_t>(
      cached_kernel_max_wg_size<pass1_fn>(info.dev_id),
      cached_kernel_max_wg_size<pass2_fn>(info.dev_id));
  const int64_t desired_wg = info.core_wg_size > 0 ? info.core_wg_size : max_wg;
  const int64_t wg_size = static_cast<int64_t>(std::bit_floor(
      static_cast<uint64_t>(std::min<int64_t>(desired_wg, max_wg))));
  if (wg_size < info.min_sg_size) {
    return false;
  }

  const int64_t items_per_core = info.slots_per_core * info.min_sg_size;
  const int64_t wgs_per_core = std::max<int64_t>(1, items_per_core / wg_size);
  const int64_t max_resident_wgs = info.xe_cores * wgs_per_core;
  // Require at least one 4x-unrolled vector iteration per cooperating WG.
  const int64_t max_useful_split =
      at::ceil_div<int64_t>(dim_size, static_cast<int64_t>(kVec) * wg_size * 4);
  const int64_t max_split =
      std::min<int64_t>(max_resident_wgs, max_useful_split);
  if (max_split < 2) {
    return false;
  }
  const int64_t needed_split =
      at::ceil_div<int64_t>(info.xe_cores, std::max<int64_t>(1, rows_in_llc));
  const int64_t split_wgs_i64 = std::clamp<int64_t>(
      static_cast<int64_t>(std::bit_ceil(
          static_cast<uint64_t>(std::max<int64_t>(2, needed_split)))),
      2,
      static_cast<int64_t>(std::bit_floor(static_cast<uint64_t>(max_split))));
  const int split_wgs = static_cast<int>(split_wgs_i64);

  const int64_t max_rows_by_llc = std::max<int64_t>(1, rows_in_llc);
  const int64_t max_rows_by_cores =
      std::max<int64_t>(1, max_resident_wgs / split_wgs_i64);
  const int64_t chunk_rows =
      std::min<int64_t>({outer_size, max_rows_by_llc, max_rows_by_cores});

  const auto acc_dtype = c10::CppTypeToScalarType<accscalar_t>::value;
  at::Tensor partials = at::empty(
      {chunk_rows * split_wgs_i64}, grad_output.options().dtype(acc_dtype));
  accscalar_t* partials_ptr = partials.mutable_data_ptr<accscalar_t>();

  for (int64_t row_start = 0; row_start < outer_size; row_start += chunk_rows) {
    const int64_t rows = std::min<int64_t>(chunk_rows, outer_size - row_start);
    const int64_t global_range = rows * split_wgs_i64 * wg_size;
    sycl_kernel_submit<pass1_fn>(
        global_range,
        wg_size,
        stream,
        0,
        go_ptr,
        partials_ptr,
        dim_size,
        row_start,
        split_wgs);
    sycl_kernel_submit<pass2_fn>(
        global_range,
        wg_size,
        stream,
        0,
        gi_ptr,
        out_ptr,
        go_ptr,
        partials_ptr,
        dim_size,
        row_start,
        split_wgs,
        info.cache_line_bytes);
  }
  return true;
}

template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    int kSubgroupSize>
inline bool try_launch_sg_1pass_impl(
    inscalar_t* gi_ptr,
    const outscalar_t* out_ptr,
    const outscalar_t* go_ptr,
    int64_t outer_size,
    int64_t dim_size,
    const DeviceLaunchInfo& info,
    at::xpu::XPUStream stream) {
  constexpr int kVec = kVecBytes / sizeof(outscalar_t);
  constexpr int kSgMaxVecs = (sizeof(outscalar_t) == 2) ? 2 : 1;
  constexpr int64_t kSgMaxDim =
      static_cast<int64_t>(kSgMaxVecs) * kSubgroupSize * kVec;
  if (dim_size > kSgMaxDim) {
    return false;
  }
  constexpr auto sg_fn = log_softmax_bwd_sg_1pass_kernel<
      inscalar_t,
      outscalar_t,
      accscalar_t,
      kVec,
      kSgMaxVecs,
      kSubgroupSize>;
  const int64_t desired_wg = (outer_size >= info.total_hw_threads * 2)
      ? info.core_wg_size
      : info.half_core_wg_size;
  const int64_t wg_size = bound_wg_size<sg_fn>(info, desired_wg);
  if (wg_size < kSubgroupSize) {
    return false;
  }
  const int rows_per_wg = static_cast<int>(wg_size / kSubgroupSize);
  const int64_t num_wgs = at::ceil_div<int64_t>(outer_size, rows_per_wg);
  sycl_kernel_submit<sg_fn>(
      num_wgs * wg_size,
      wg_size,
      stream,
      0,
      gi_ptr,
      out_ptr,
      go_ptr,
      dim_size,
      outer_size,
      rows_per_wg);
  return true;
}

template <typename inscalar_t, typename outscalar_t, typename accscalar_t>
inline bool try_launch_sg_1pass(
    inscalar_t* gi_ptr,
    const outscalar_t* out_ptr,
    const outscalar_t* go_ptr,
    int64_t outer_size,
    int64_t dim_size,
    const DeviceLaunchInfo& info,
    at::xpu::XPUStream stream) {
  if (info.preferred_sg == kSubgroupSize32) {
    return try_launch_sg_1pass_impl<
        inscalar_t,
        outscalar_t,
        accscalar_t,
        kSubgroupSize32>(
        gi_ptr, out_ptr, go_ptr, outer_size, dim_size, info, stream);
  }
  if (info.preferred_sg == kSubgroupSize16) {
    return try_launch_sg_1pass_impl<
        inscalar_t,
        outscalar_t,
        accscalar_t,
        kSubgroupSize16>(
        gi_ptr, out_ptr, go_ptr, outer_size, dim_size, info, stream);
  }
  return false;
}

template <typename inscalar_t, typename outscalar_t, typename accscalar_t>
inline bool try_launch_wg_1pass(
    inscalar_t* gi_ptr,
    const outscalar_t* out_ptr,
    const outscalar_t* go_ptr,
    int64_t outer_size,
    int64_t dim_size,
    const DeviceLaunchInfo& info,
    at::xpu::XPUStream stream) {
  constexpr int kVec = kVecBytes / sizeof(outscalar_t);
  constexpr auto wg_fn = log_softmax_bwd_wg_1pass_kernel<
      inscalar_t,
      outscalar_t,
      accscalar_t,
      kVec>;
  const int64_t max_wg_1pass = bound_wg_size<wg_fn>(
      info, info.core_wg_size, static_cast<int64_t>(sizeof(accscalar_t)));
  if (max_wg_1pass < info.min_sg_size || dim_size > max_wg_1pass * kVec) {
    return false;
  }
  const int64_t needed_wg = static_cast<int64_t>(std::bit_ceil(
      static_cast<uint64_t>(at::ceil_div<int64_t>(dim_size, kVec))));
  const int64_t wg_size = std::clamp<int64_t>(
      needed_wg,
      std::min<int64_t>(info.half_core_wg_size, max_wg_1pass),
      max_wg_1pass);
  const int64_t slm_bytes = at::ceil_div<int64_t>(wg_size, info.min_sg_size) *
      static_cast<int64_t>(sizeof(accscalar_t));
  if (slm_bytes > info.local_mem_bytes) {
    return false;
  }
  sycl_kernel_submit<wg_fn>(
      outer_size * wg_size,
      wg_size,
      stream,
      static_cast<size_t>(slm_bytes),
      gi_ptr,
      out_ptr,
      go_ptr,
      dim_size);
  return true;
}

template <typename inscalar_t, typename outscalar_t, typename accscalar_t>
inline void dispatch_log_softmax_bwd(
    at::Tensor& grad_input,
    const at::Tensor& output,
    const at::Tensor& grad_output,
    int64_t outer_size,
    int64_t dim_size) {
  constexpr int kVec = kVecBytes / sizeof(outscalar_t);

  inscalar_t* gi_ptr = grad_input.mutable_data_ptr<inscalar_t>();
  const outscalar_t* out_ptr = output.const_data_ptr<outscalar_t>();
  const outscalar_t* go_ptr = grad_output.const_data_ptr<outscalar_t>();

  auto stream = getCurrentXPUStream();
  const DeviceLaunchInfo info = query_device_launch_info(stream.device_index());

  if (try_launch_sg_1pass<inscalar_t, outscalar_t, accscalar_t>(
          gi_ptr, out_ptr, go_ptr, outer_size, dim_size, info, stream)) {
    return;
  }

  if (try_launch_wg_1pass<inscalar_t, outscalar_t, accscalar_t>(
          gi_ptr, out_ptr, go_ptr, outer_size, dim_size, info, stream)) {
    return;
  }

  if (try_launch_chunked_split<inscalar_t, outscalar_t, accscalar_t>(
          gi_ptr,
          out_ptr,
          go_ptr,
          grad_output,
          outer_size,
          dim_size,
          info,
          stream)) {
    return;
  }

  // Persistent LLC-capped 1-WG-per-row 2-pass kernel.
  constexpr auto row_fn = log_softmax_bwd_row_2pass_kernel<
      inscalar_t,
      outscalar_t,
      accscalar_t,
      kVec>;
  const int64_t max_wg = cached_kernel_max_wg_size<row_fn>(info.dev_id);
  const int64_t local_size = std::max<int64_t>(
      1, std::min<int64_t>(at::ceil_div<int64_t>(dim_size, kVec), max_wg));
  int64_t num_wgs = outer_size;
  if (info.llc_bytes > 0) {
    const int64_t row_bytes =
        dim_size * static_cast<int64_t>(sizeof(outscalar_t));
    const int64_t llc_read_budget = info.llc_bytes / kLlcReadBudgetDiv;
    const int64_t items_per_core = info.slots_per_core * info.min_sg_size;
    const int64_t wgs_per_core =
        std::max<int64_t>(1, items_per_core / local_size);
    const int64_t full_wgs = info.xe_cores * wgs_per_core;
    if (row_bytes * full_wgs > llc_read_budget) {
      const int64_t llc_wgs = std::max<int64_t>(
          1, llc_read_budget / std::max<int64_t>(1, row_bytes));
      num_wgs = std::min<int64_t>({outer_size, info.xe_cores, llc_wgs});
    }
  }
  sycl_kernel_submit<row_fn>(
      num_wgs * local_size,
      local_size,
      stream,
      0,
      gi_ptr,
      out_ptr,
      go_ptr,
      dim_size,
      outer_size,
      info.cache_line_bytes);
}

inline bool try_log_softmax_backward(
    const Tensor& grad_output,
    const Tensor& output,
    int64_t dim_,
    bool half_to_float,
    const Tensor& grad_input) {
  const int64_t ndim_check = grad_output.dim() == 0 ? 1 : grad_output.dim();
  const int64_t dim = at::maybe_wrap_dim(dim_, ndim_check);
  TORCH_CHECK(
      dim >= 0 && dim < ndim_check,
      "dim must be non-negative and less than input dimensions");
  if (output.numel() == 0) {
    return true;
  }
  // Standalone precondition guard (enforced by _log_softmax_backward_kernel
  // via temporary buffer staging before calling here).
  if (!at::native::canUse32BitIndexMath(grad_output) ||
      !at::native::canUse32BitIndexMath(output) ||
      !at::native::canUse32BitIndexMath(grad_input) ||
      !grad_input.is_contiguous() || grad_input.is_alias_of(grad_output) ||
      grad_input.is_alias_of(output)) {
    return false;
  }
  const auto input_dtype = grad_input.scalar_type();
  if (input_dtype != at::ScalarType::Float &&
      input_dtype != at::ScalarType::BFloat16 &&
      input_dtype != at::ScalarType::Half) {
    return false;
  }
  if (half_to_float && input_dtype != at::ScalarType::Half) {
    return false;
  }
  if (grad_output.dim() > 0) {
    int64_t inner_size = 1;
    for (int64_t i = dim + 1; i < grad_output.dim(); ++i) {
      inner_size *= grad_output.size(i);
    }
    if (inner_size > 1) {
      return false;
    }
  }

  at::Tensor grad =
      grad_output.is_contiguous() ? grad_output : grad_output.contiguous();
  at::Tensor out = output.is_contiguous() ? output : output.contiguous();
  if (grad.dim() == 0) {
    grad = grad.view(1);
  }
  if (out.dim() == 0) {
    out = out.view(1);
  }

  int64_t outer_size = 1;
  for (int64_t i = 0; i < dim; ++i) {
    outer_size *= grad.size(i);
  }
  const int64_t dim_size = grad.size(dim);
  at::Tensor gi = grad_input;

  switch (input_dtype) {
    case at::ScalarType::Float: {
      using accscalar_t = at::acc_type_device<float, kXPU>;
      dispatch_log_softmax_bwd<float, float, accscalar_t>(
          gi, out, grad, outer_size, dim_size);
      return true;
    }
    case at::ScalarType::BFloat16: {
      using accscalar_t = at::acc_type_device<at::BFloat16, kXPU>;
      dispatch_log_softmax_bwd<at::BFloat16, at::BFloat16, accscalar_t>(
          gi, out, grad, outer_size, dim_size);
      return true;
    }
    case at::ScalarType::Half: {
      using accscalar_t = at::acc_type_device<at::Half, kXPU>;
      if (!half_to_float) {
        dispatch_log_softmax_bwd<at::Half, at::Half, accscalar_t>(
            gi, out, grad, outer_size, dim_size);
      } else {
        dispatch_log_softmax_bwd<at::Half, accscalar_t, accscalar_t>(
            gi, out, grad, outer_size, dim_size);
      }
      return true;
    }
    default:
      return false;
  }
}

} // namespace log_softmax_bwd_opt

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
  host_softmax<true>(input.contiguous(), dim, half_to_float, output);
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
  if (!grad_input.is_contiguous() || grad_input.is_alias_of(grad) ||
      grad_input.is_alias_of(output)) {
    Tensor tmp = at::empty_like(grad_input, MemoryFormat::Contiguous);
    _log_softmax_backward_kernel(grad, output, dim, half_to_float, tmp);
    grad_input.copy_(tmp);
    return;
  }
  if (log_softmax_bwd_opt::try_log_softmax_backward(
          grad, output, dim, half_to_float, grad_input)) {
    return;
  }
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
