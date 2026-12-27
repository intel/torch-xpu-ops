/*
 * Copyright 2020-2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 */

#include <ATen/AccumulateType.h>
#include <ATen/Dispatch.h>
#include <ATen/NumericUtils.h>
#include <ATen/ceil_div.h>
#include <ATen/native/CanUse32BitIndexMath.h>
#include <ATen/native/TensorIterator.h>
#include <ATen/native/xpu/sycl/Loops.h>
#include <ATen/ops/empty_like.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/util/accumulate.h>
#include <comm/SYCLContext.h>

#include <ATen/ops/_softmax_backward_data.h>
#include <ATen/ops/empty_like_native.h>
#include <ATen/ops/softmax.h>

#include <ATen/native/xpu/sycl/SoftMaxKernels.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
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

namespace syclexp = sycl::ext::oneapi::experimental;

constexpr int kVecBytes = 16;
// Locked to 32 for half_to_float/float reduction-order parity (#6495).
constexpr int kSubgroupSize = 32;
constexpr int kNhwcMaxVecsPerItem = 4;
constexpr int kNhwcBankShiftStep = 8;
constexpr int kNhwcBankShiftVecs = 1;
constexpr int kMaxOuterDims = 8;
constexpr int kMaxSpatialOuterDims = 8;
constexpr int kStridedSpatialRegLimit = 8;

struct DeviceLaunchInfo {
  at::DeviceIndex dev_id;
  int64_t slots_per_core, total_hw_threads, local_mem_bytes, min_sg_size;
  int64_t core_wg_size, half_core_wg_size;
  bool has_sg32;
};

inline DeviceLaunchInfo query_device_launch_info(at::DeviceIndex dev_id) {
  const auto* prop = at::xpu::getDeviceProperties(dev_id);
  const auto& sgs = prop->sub_group_sizes;
  const bool has_sg32 =
      std::find(sgs.begin(), sgs.end(), static_cast<size_t>(kSubgroupSize)) !=
      sgs.end();
  const int64_t xve = std::max<int64_t>(
      1, static_cast<int64_t>(at::xpu::getDeviceEUCountPerXeCore(dev_id)));
  const int64_t tpx =
      std::max<int64_t>(1, static_cast<int64_t>(prop->gpu_hw_threads_per_eu));
  const int64_t hw = std::max<int64_t>(
      1, static_cast<int64_t>(at::xpu::getDeviceHWThreads(dev_id)));
  const int64_t slm =
      static_cast<int64_t>(at::xpu::getDeviceLocalMemSize(dev_id));
  const int64_t min_sg = std::max<int64_t>(
      8, static_cast<int64_t>(at::xpu::getDeviceMinSubGroupSize(dev_id)));
  const int64_t core_wg = static_cast<int64_t>(
      std::bit_floor(static_cast<uint64_t>(kSubgroupSize * xve)));
  return {
      dev_id,
      xve * tpx,
      hw,
      slm,
      min_sg,
      core_wg,
      std::max<int64_t>(kSubgroupSize, core_wg / 2),
      has_sg32};
}

inline int64_t concurrency_wg_size(
    const DeviceLaunchInfo& info,
    int64_t target_wgs_per_core) {
  const int64_t target = std::max<int64_t>(
      info.min_sg_size,
      (info.slots_per_core * info.min_sg_size) / target_wgs_per_core);
  return static_cast<int64_t>(std::bit_floor(static_cast<uint64_t>(target)));
}

template <typename T>
inline T* local_scratch_ptr() {
  auto* raw = static_cast<char*>(syclexp::get_work_group_scratch_memory());
  return reinterpret_cast<T*>(sycl::address_space_cast<
                                  sycl::access::address_space::local_space,
                                  sycl::access::decorated::no>(raw)
                                  .get());
}

template <auto* KernelFn>
inline int64_t bound_wg_size(const DeviceLaunchInfo& info, int64_t desired_wg) {
  static thread_local std::pair<at::DeviceIndex, int64_t> cached{-1, 0};
  if (C10_UNLIKELY(cached.first != info.dev_id || cached.second <= 0)) {
    cached = {
        info.dev_id,
        static_cast<int64_t>(
            at::xpu::getKernelMaxWorkGroupSize<KernelFn>(info.dev_id))};
  }
  const int64_t cap = std::min<int64_t>(desired_wg, cached.second);
  return cap < info.min_sg_size
      ? 0
      : static_cast<int64_t>(std::bit_floor(static_cast<uint64_t>(cap)));
}

template <typename accscalar_t>
inline accscalar_t max_propagate_nan(accscalar_t a, accscalar_t b) {
  return std::isnan(a) ? a : (std::isnan(b) ? b : (a > b ? a : b));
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
  reinterpret_cast<out_vec_t*>(dst_base)[vec_idx] = out_vec;
}

// Sub-subgroup multi-row vectorized kernel: packs kSubgroupSize / kItemsPerRow
// narrow rows per subgroup using XOR butterfly reductions (zero SLM/barriers).
template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    int kVec,
    int kItemsPerRow>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::sub_group_size<kSubgroupSize>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void softmax_subrow_vec_kernel(
    const inscalar_t* RESTRICT in_ptr,
    outscalar_t* RESTRICT out_ptr,
    int64_t outer_size,
    int num_vecs) {
  using in_vec_t = memory::aligned_vector<inscalar_t, kVec>;
  constexpr accscalar_t kNegInf = -std::numeric_limits<accscalar_t>::infinity();
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<1>();
  auto sg = item.get_sub_group();
  const int rpw = static_cast<int>(item.get_local_range(0)) / kItemsPerRow;
  const int lid = static_cast<int>(item.get_local_linear_id());
  const int sg_lid = static_cast<int>(sg.get_local_linear_id());
  const int64_t row =
      static_cast<int64_t>(item.get_group(0)) * rpw + (lid / kItemsPerRow);
  const int lane = sg_lid & (kItemsPerRow - 1);
  const bool valid = (row < outer_size) && (lane < num_vecs);
  accscalar_t rf[kVec];
  accscalar_t max_val = (row < outer_size) ? kNegInf : accscalar_t(0);
  if (valid) {
    const in_vec_t p =
        reinterpret_cast<const in_vec_t*>(in_ptr)[row * num_vecs + lane];
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
      rf[k] = static_cast<accscalar_t>(p[k]);
      max_val = max_propagate_nan(max_val, rf[k]);
    }
  }
#pragma unroll
  for (int m = 1; m < kItemsPerRow; m <<= 1) {
    max_val =
        max_propagate_nan(max_val, sycl::permute_group_by_xor(sg, max_val, m));
  }
  accscalar_t sum_val = (row < outer_size) ? accscalar_t(0) : accscalar_t(1);
  if (valid) {
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
      rf[k] = exp_diff_safe(rf[k], max_val);
      sum_val += rf[k];
    }
  }
#pragma unroll
  for (int m = 1; m < kItemsPerRow; m <<= 1) {
    sum_val += sycl::permute_group_by_xor(sg, sum_val, m);
  }
  if (valid) {
    store_normalized_vec<outscalar_t, accscalar_t, kVec>(
        out_ptr, row * num_vecs + lane, rf, safe_inv_sum(sum_val));
  }
}

template <typename scalar_t, typename accscalar_t, int kVec, int kItemsPerRow>
inline bool launch_subrow_vec(
    const scalar_t* in_p,
    scalar_t* out_p,
    int64_t outer_size,
    int num_vecs,
    const DeviceLaunchInfo& info,
    at::xpu::XPUStream stream) {
  constexpr auto kfn = softmax_subrow_vec_kernel<
      scalar_t,
      scalar_t,
      accscalar_t,
      kVec,
      kItemsPerRow>;
  const int64_t wg = bound_wg_size<kfn>(info, info.core_wg_size);
  if (wg < kSubgroupSize) {
    return false;
  }
  const int64_t rpw = wg / kItemsPerRow;
  sycl_kernel_submit<kfn>(
      at::ceil_div<int64_t>(outer_size, rpw) * wg,
      wg,
      stream,
      0,
      in_p,
      out_p,
      outer_size,
      num_vecs);
  return true;
}

// Single-pass subgroup kernel with head/tail peel (no SLM or WG barrier).
template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    int kVec,
    int kMaxVecs>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::sub_group_size<kSubgroupSize>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void softmax_sg_vec_kernel(
    const inscalar_t* RESTRICT in_ptr,
    outscalar_t* RESTRICT out_ptr,
    int64_t outer_size,
    int dim_size) {
  using in_vec_t = memory::aligned_vector<inscalar_t, kVec>;
  constexpr accscalar_t kNegInf = -std::numeric_limits<accscalar_t>::infinity();
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<1>();
  auto sg = item.get_sub_group();
  const int rpw = static_cast<int>(item.get_local_range(0)) / kSubgroupSize;
  const int64_t row = static_cast<int64_t>(item.get_group(0)) * rpw +
      static_cast<int64_t>(sg.get_group_linear_id());
  if (row >= outer_size) {
    return;
  }
  const int sg_lid = static_cast<int>(sg.get_local_linear_id());
  const int64_t row_off = row * dim_size;
  const inscalar_t* RESTRICT in_row = in_ptr + row_off;
  outscalar_t* RESTRICT out_row = out_ptr + row_off;
  const int mis = static_cast<int>(row_off & (kVec - 1));
  const int peel = std::min<int>((mis == 0) ? 0 : (kVec - mis), dim_size);
  const int num_vecs = (dim_size - peel) / kVec;
  const int tail_start = peel + num_vecs * kVec;
  const int tail = dim_size - tail_start;
  accscalar_t head_rf[kVec], tail_rf[kVec], rf[kMaxVecs][kVec];
  accscalar_t max_val = kNegInf;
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
  const auto* RESTRICT in_vecs =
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
  const accscalar_t inv_sum = safe_inv_sum(
      sycl::reduce_over_group(sg, sum_val, sycl::plus<accscalar_t>()));
  outscalar_t* RESTRICT out_al = out_row + peel;
#pragma unroll
  for (int s = 0; s < kMaxVecs; ++s) {
    const int v = sg_lid + s * kSubgroupSize;
    if (v < num_vecs) {
      store_normalized_vec<outscalar_t, accscalar_t, kVec>(
          out_al, v, rf[s], inv_sum);
    }
  }
  if (sg_lid == 0) {
    for (int c = 0; c < peel; ++c) {
      out_row[c] = static_cast<outscalar_t>(head_rf[c] * inv_sum);
    }
    for (int c = 0; c < tail; ++c) {
      out_row[tail_start + c] = static_cast<outscalar_t>(tail_rf[c] * inv_sum);
    }
  }
}

template <typename scalar_t, typename accscalar_t, int kVec, int kMaxVecs>
inline bool launch_sg_vec(
    const scalar_t* in_p,
    scalar_t* out_p,
    int64_t outer_size,
    int64_t dim_size,
    const DeviceLaunchInfo& info,
    at::xpu::XPUStream stream) {
  constexpr auto kfn =
      softmax_sg_vec_kernel<scalar_t, scalar_t, accscalar_t, kVec, kMaxVecs>;
  const int64_t desired = (outer_size >= info.total_hw_threads * 2)
      ? info.core_wg_size
      : info.half_core_wg_size;
  const int64_t wg = bound_wg_size<kfn>(info, desired);
  if (wg < kSubgroupSize) {
    return false;
  }
  const int64_t rpw = wg / kSubgroupSize;
  sycl_kernel_submit<kfn>(
      at::ceil_div<int64_t>(outer_size, rpw) * wg,
      wg,
      stream,
      0,
      in_p,
      out_p,
      outer_size,
      static_cast<int>(dim_size));
  return true;
}

template <
    typename SG,
    typename scalar_t,
    typename accscalar_t,
    int kItemsPerRow,
    int kMaxElems>
inline void softmax_subrow_reduce(
    const SG& sg,
    const scalar_t* in_row,
    scalar_t* out_row,
    int dim_size,
    int lane,
    bool valid) {
  constexpr accscalar_t kNegInf = -std::numeric_limits<accscalar_t>::infinity();
  accscalar_t rf[kMaxElems];
  accscalar_t max_val = valid ? kNegInf : accscalar_t(0);
  if (valid) {
#pragma unroll
    for (int s = 0; s < kMaxElems; ++s) {
      const int c = lane + s * kItemsPerRow;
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
    for (int s = 0; s < kMaxElems; ++s) {
      const int c = lane + s * kItemsPerRow;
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
    for (int s = 0; s < kMaxElems; ++s) {
      const int c = lane + s * kItemsPerRow;
      if (c < dim_size) {
        out_row[c] = static_cast<scalar_t>(rf[s] * inv_sum);
      }
    }
  }
}

// Multi-row SLM-coalesced kernel for unaligned 2-byte contiguous rows.
template <
    typename scalar_t,
    typename accscalar_t,
    int kRowsPerWG,
    int kItemsPerRow,
    int kMaxElems>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::sub_group_size<kSubgroupSize>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void softmax_slm_multirow_kernel(
    const scalar_t* RESTRICT in_ptr,
    scalar_t* RESTRICT out_ptr,
    int64_t outer_size,
    int dim_size) {
  constexpr int kVec = kVecBytes / sizeof(scalar_t);
  using vec_t = memory::aligned_vector<scalar_t, kVec>;
  constexpr int kWG = kRowsPerWG * kItemsPerRow;
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<1>();
  auto sg = item.get_sub_group();
  const int lid = static_cast<int>(item.get_local_linear_id());
  const int64_t row_base = static_cast<int64_t>(item.get_group(0)) * kRowsPerWG;
  const int local_row = lid / kItemsPerRow;
  const int lane =
      static_cast<int>(sg.get_local_linear_id()) & (kItemsPerRow - 1);
  if (row_base + kRowsPerWG <= outer_size) {
    vec_t* slm_v = local_scratch_ptr<vec_t>();
    const int nvecs = (kRowsPerWG * dim_size) / kVec;
    const auto* RESTRICT iv =
        reinterpret_cast<const vec_t*>(in_ptr + row_base * dim_size);
    for (int v = lid; v < nvecs; v += kWG) {
      slm_v[v] = iv[v];
    }
    sycl::group_barrier(item.get_group());
    scalar_t* row_s = reinterpret_cast<scalar_t*>(slm_v) + local_row * dim_size;
    softmax_subrow_reduce<
        decltype(sg),
        scalar_t,
        accscalar_t,
        kItemsPerRow,
        kMaxElems>(sg, row_s, row_s, dim_size, lane, true);
    sycl::group_barrier(item.get_group());
    auto* RESTRICT ov = reinterpret_cast<vec_t*>(out_ptr + row_base * dim_size);
    for (int v = lid; v < nvecs; v += kWG) {
      ov[v] = slm_v[v];
    }
  } else {
    const int64_t row = row_base + local_row;
    const bool valid = row < outer_size;
    softmax_subrow_reduce<
        decltype(sg),
        scalar_t,
        accscalar_t,
        kItemsPerRow,
        kMaxElems>(
        sg,
        valid ? in_ptr + row * dim_size : nullptr,
        valid ? out_ptr + row * dim_size : nullptr,
        dim_size,
        lane,
        valid);
  }
}

template <
    typename scalar_t,
    typename accscalar_t,
    int kRowsPerWG,
    int kItemsPerRow,
    int kMaxElems>
inline bool launch_slm_multirow(
    const scalar_t* in_p,
    scalar_t* out_p,
    int64_t outer_size,
    int64_t dim_size,
    const DeviceLaunchInfo& info,
    at::xpu::XPUStream stream) {
  constexpr int64_t kWG = kRowsPerWG * kItemsPerRow;
  constexpr auto kfn = softmax_slm_multirow_kernel<
      scalar_t,
      accscalar_t,
      kRowsPerWG,
      kItemsPerRow,
      kMaxElems>;
  const int64_t slm_bytes =
      kRowsPerWG * dim_size * static_cast<int64_t>(sizeof(scalar_t));
  if (bound_wg_size<kfn>(info, kWG) < kWG || slm_bytes > info.local_mem_bytes) {
    return false;
  }
  sycl_kernel_submit<kfn>(
      at::ceil_div<int64_t>(outer_size, kRowsPerWG) * kWG,
      kWG,
      stream,
      static_cast<size_t>(slm_bytes),
      in_p,
      out_p,
      outer_size,
      static_cast<int>(dim_size));
  return true;
}

// Multi-subgroup single-pass hoisted vector work-group softmax (2 SLM barriers,
// 1 exp per element) with head/tail alignment peel.
template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    int kVec,
    int kMaxVecs>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::sub_group_size<kSubgroupSize>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void softmax_wg_vec_kernel(
    const inscalar_t* RESTRICT in_ptr,
    outscalar_t* RESTRICT out_ptr,
    int64_t outer_size,
    int dim_size,
    int cols_per_row,
    int rows_per_wg) {
  using in_vec_t = memory::aligned_vector<inscalar_t, kVec>;
  constexpr accscalar_t kNegInf = -std::numeric_limits<accscalar_t>::infinity();
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<1>();
  auto sg = item.get_sub_group();
  const int lid = static_cast<int>(item.get_local_linear_id());
  const int sg_lid = static_cast<int>(sg.get_local_linear_id());
  const int sgs_per_row = cols_per_row / kSubgroupSize;
  const int lid_row = (rows_per_wg == 1) ? 0 : (lid / cols_per_row);
  const int lid_col = (rows_per_wg == 1) ? lid : (lid - lid_row * cols_per_row);
  const int sg_in_row = lid_col / kSubgroupSize;
  const int64_t row =
      static_cast<int64_t>(item.get_group(0)) * rows_per_wg + lid_row;
  const bool valid = row < outer_size;
  accscalar_t* slm_max = local_scratch_ptr<accscalar_t>();
  accscalar_t* slm_sum = slm_max + rows_per_wg * sgs_per_row;
  const int64_t row_off = valid ? (row * dim_size) : 0;
  const inscalar_t* RESTRICT in_row = in_ptr + row_off;
  outscalar_t* RESTRICT out_row = out_ptr + row_off;
  const int mis = valid ? static_cast<int>(row_off & (kVec - 1)) : 0;
  const int peel =
      valid ? std::min<int>((mis == 0) ? 0 : (kVec - mis), dim_size) : 0;
  const int num_vecs = valid ? ((dim_size - peel) / kVec) : 0;
  const int tail_start = peel + num_vecs * kVec;
  const int tail = valid ? (dim_size - tail_start) : 0;
  accscalar_t head_rf[kVec], tail_rf[kVec], rf[kMaxVecs][kVec];
  accscalar_t max_val = kNegInf;
  if (valid) {
    if (lid_col == 0) {
      for (int c = 0; c < peel; ++c) {
        head_rf[c] = static_cast<accscalar_t>(in_row[c]);
        max_val = max_propagate_nan(max_val, head_rf[c]);
      }
      for (int c = 0; c < tail; ++c) {
        tail_rf[c] = static_cast<accscalar_t>(in_row[tail_start + c]);
        max_val = max_propagate_nan(max_val, tail_rf[c]);
      }
    }
    const auto* RESTRICT iv = reinterpret_cast<const in_vec_t*>(in_row + peel);
#pragma unroll
    for (int s = 0; s < kMaxVecs; ++s) {
      const int v = lid_col + s * cols_per_row;
      if (v < num_vecs) {
        const in_vec_t p = iv[v];
#pragma unroll
        for (int k = 0; k < kVec; ++k) {
          rf[s][k] = static_cast<accscalar_t>(p[k]);
          max_val = max_propagate_nan(max_val, rf[s][k]);
        }
      }
    }
  }
  max_val = sg_reduce_max_nan(sg, max_val);
  if (sg_lid == 0) {
    slm_max[lid_row * sgs_per_row + sg_in_row] = max_val;
  }
  sycl::group_barrier(item.get_group());
  accscalar_t row_max = kNegInf;
  for (int s = 0; s < sgs_per_row; ++s) {
    row_max = max_propagate_nan(row_max, slm_max[lid_row * sgs_per_row + s]);
  }
  accscalar_t sum_val = accscalar_t(0);
  if (valid) {
    if (lid_col == 0) {
      for (int c = 0; c < peel; ++c) {
        head_rf[c] = exp_diff_safe(head_rf[c], row_max);
        sum_val += head_rf[c];
      }
      for (int c = 0; c < tail; ++c) {
        tail_rf[c] = exp_diff_safe(tail_rf[c], row_max);
        sum_val += tail_rf[c];
      }
    }
#pragma unroll
    for (int s = 0; s < kMaxVecs; ++s) {
      const int v = lid_col + s * cols_per_row;
      if (v < num_vecs) {
#pragma unroll
        for (int k = 0; k < kVec; ++k) {
          rf[s][k] = exp_diff_safe(rf[s][k], row_max);
          sum_val += rf[s][k];
        }
      }
    }
  }
  sum_val = sycl::reduce_over_group(sg, sum_val, sycl::plus<accscalar_t>());
  if (sg_lid == 0) {
    slm_sum[lid_row * sgs_per_row + sg_in_row] = sum_val;
  }
  sycl::group_barrier(item.get_group());
  accscalar_t row_sum = accscalar_t(0);
  for (int s = 0; s < sgs_per_row; ++s) {
    row_sum += slm_sum[lid_row * sgs_per_row + s];
  }
  if (valid) {
    const accscalar_t inv_sum = safe_inv_sum(row_sum);
    outscalar_t* RESTRICT out_al = out_row + peel;
#pragma unroll
    for (int s = 0; s < kMaxVecs; ++s) {
      const int v = lid_col + s * cols_per_row;
      if (v < num_vecs) {
        store_normalized_vec<outscalar_t, accscalar_t, kVec>(
            out_al, v, rf[s], inv_sum);
      }
    }
    if (lid_col == 0) {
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
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    int kVec,
    int kMaxVecs>
inline bool launch_wg_vec(
    const inscalar_t* in_p,
    outscalar_t* out_p,
    int64_t outer_size,
    int64_t dim_size,
    int64_t cols_per_row,
    const DeviceLaunchInfo& info,
    at::xpu::XPUStream stream) {
  constexpr auto kfn = softmax_wg_vec_kernel<
      inscalar_t,
      outscalar_t,
      accscalar_t,
      kVec,
      kMaxVecs>;
  const int64_t max_wg = bound_wg_size<kfn>(info, info.core_wg_size);
  if (max_wg < cols_per_row) {
    return false;
  }
  const int64_t rpw = std::max<int64_t>(1, max_wg / cols_per_row);
  const int64_t wg = rpw * cols_per_row;
  const int64_t slm_bytes =
      2 * rpw * (cols_per_row / kSubgroupSize) * sizeof(accscalar_t);
  if (slm_bytes > info.local_mem_bytes) {
    return false;
  }
  sycl_kernel_submit<kfn>(
      at::ceil_div<int64_t>(outer_size, rpw) * wg,
      wg,
      stream,
      static_cast<size_t>(slm_bytes),
      in_p,
      out_p,
      outer_size,
      static_cast<int>(dim_size),
      static_cast<int>(cols_per_row),
      static_cast<int>(rpw));
  return true;
}

template <typename inscalar_t, typename outscalar_t, typename accscalar_t>
inline bool dispatch_wg_1pass(
    const inscalar_t* in_p,
    outscalar_t* out_p,
    int64_t outer_size,
    int64_t dim_size,
    const DeviceLaunchInfo& info,
    at::xpu::XPUStream stream) {
  constexpr int kMaxElem = sizeof(inscalar_t) > sizeof(outscalar_t)
      ? sizeof(inscalar_t)
      : sizeof(outscalar_t);
  constexpr int kVec = kVecBytes / kMaxElem;
  constexpr uintptr_t in_mask =
      sizeof(memory::aligned_vector<inscalar_t, kVec>) - 1;
  constexpr uintptr_t out_mask =
      sizeof(memory::aligned_vector<outscalar_t, kVec>) - 1;
  if (((reinterpret_cast<uintptr_t>(in_p) & in_mask) != 0u) ||
      ((reinterpret_cast<uintptr_t>(out_p) & out_mask) != 0u)) {
    return false;
  }
  const int64_t max_vecs = at::ceil_div<int64_t>(dim_size, kVec);
  const int64_t core_wg = std::max<int64_t>(kSubgroupSize, info.core_wg_size);
  if (max_vecs > 4 * core_wg) {
    return false;
  }
  const int64_t cols = std::clamp<int64_t>(
      static_cast<int64_t>(std::bit_ceil(
          static_cast<uint64_t>(at::ceil_div<int64_t>(max_vecs, 2)))),
      static_cast<int64_t>(2 * kSubgroupSize),
      core_wg);
  if (max_vecs <= cols) {
    return launch_wg_vec<inscalar_t, outscalar_t, accscalar_t, kVec, 1>(
        in_p, out_p, outer_size, dim_size, cols, info, stream);
  }
  if (max_vecs <= 2 * cols) {
    return launch_wg_vec<inscalar_t, outscalar_t, accscalar_t, kVec, 2>(
        in_p, out_p, outer_size, dim_size, cols, info, stream);
  }
  return launch_wg_vec<inscalar_t, outscalar_t, accscalar_t, kVec, 4>(
      in_p, out_p, outer_size, dim_size, cols, info, stream);
}

template <typename accscalar_t>
inline void online_update(accscalar_t& m, accscalar_t& s, accscalar_t x) {
  constexpr accscalar_t kInf = std::numeric_limits<accscalar_t>::infinity();
  if (std::isnan(x) || x == kInf || std::isnan(m)) {
    m = s = std::numeric_limits<accscalar_t>::quiet_NaN();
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
    m1 = s1 = std::numeric_limits<accscalar_t>::quiet_NaN();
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

template <typename inscalar_t, typename accscalar_t, int kVec>
inline void online_update_vec(
    accscalar_t& m,
    accscalar_t& s,
    const memory::aligned_vector<inscalar_t, kVec>& vec) {
  constexpr accscalar_t kNegInf = -std::numeric_limits<accscalar_t>::infinity();
  accscalar_t vals[kVec], vm = kNegInf;
#pragma unroll
  for (int k = 0; k < kVec; ++k) {
    vals[k] = static_cast<accscalar_t>(vec[k]);
    vm = std::fmax(vm, vals[k]);
  }
  if (vm == kNegInf) {
    accscalar_t probe = vals[0];
#pragma unroll
    for (int k = 1; k < kVec; ++k) {
      probe += vals[k];
    }
    if (std::isnan(probe)) {
      m = s = std::numeric_limits<accscalar_t>::quiet_NaN();
    }
    return;
  }
  accscalar_t vs = accscalar_t(0);
#pragma unroll
  for (int k = 0; k < kVec; ++k) {
    vs += std::exp(vals[k] - vm);
  }
  online_combine(m, s, vm, vs);
}

// Persistent 2-pass online softmax kernel for large rows (locked to SG32 for
// half_to_float bitwise parity #6495).
template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    int kVec>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::sub_group_size<kSubgroupSize>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void softmax_large_row_2pass_kernel(
    const inscalar_t* RESTRICT in_ptr,
    outscalar_t* RESTRICT out_ptr,
    int64_t outer_size,
    int64_t dim_size) {
  using in_vec_t = memory::aligned_vector<inscalar_t, kVec>;
  using out_vec_t = memory::aligned_vector<outscalar_t, kVec>;
  constexpr accscalar_t kNegInf = -std::numeric_limits<accscalar_t>::infinity();
  constexpr uintptr_t kInVB = sizeof(in_vec_t);
  constexpr uintptr_t kOutVM = sizeof(out_vec_t) - 1;
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<1>();
  auto sg = item.get_sub_group();
  const int lid = static_cast<int>(item.get_local_linear_id());
  const int wg_size = static_cast<int>(item.get_local_range(0));
  const int num_sgs = wg_size / kSubgroupSize;
  const int sg_id = static_cast<int>(sg.get_group_linear_id());
  const int sg_lid = static_cast<int>(sg.get_local_linear_id());
  const int64_t ng = static_cast<int64_t>(item.get_group_range(0));
  accscalar_t* slm_m = local_scratch_ptr<accscalar_t>();
  accscalar_t* slm_s = slm_m + num_sgs;
  for (int64_t row = static_cast<int64_t>(item.get_group(0)); row < outer_size;
       row += ng) {
    const inscalar_t* RESTRICT in_row = in_ptr + row * dim_size;
    outscalar_t* RESTRICT out_row = out_ptr + row * dim_size;
    const uintptr_t in_a = reinterpret_cast<uintptr_t>(in_row);
    const uintptr_t mis = in_a & (kInVB - 1);
    int64_t peel =
        mis == 0 ? 0 : static_cast<int64_t>((kInVB - mis) / sizeof(inscalar_t));
    if (peel > dim_size || (in_a % sizeof(inscalar_t)) != 0) {
      peel = dim_size;
    }
    const int64_t vcnt = (dim_size - peel) / kVec;
    const int64_t tstart = peel + vcnt * kVec;
    accscalar_t m = kNegInf, s = accscalar_t(0);
    for (int64_t c = lid; c < peel; c += wg_size) {
      online_update(m, s, static_cast<accscalar_t>(in_row[c]));
    }
    const auto* RESTRICT iv = reinterpret_cast<const in_vec_t*>(in_row + peel);
    for (int64_t v = lid; v < vcnt; v += wg_size) {
      online_update_vec<inscalar_t, accscalar_t, kVec>(m, s, iv[v]);
    }
    for (int64_t c = tstart + lid; c < dim_size; c += wg_size) {
      online_update(m, s, static_cast<accscalar_t>(in_row[c]));
    }
#pragma unroll
    for (int mask = kSubgroupSize / 2; mask >= 1; mask >>= 1) {
      online_combine(
          m,
          s,
          sycl::permute_group_by_xor(sg, m, mask),
          sycl::permute_group_by_xor(sg, s, mask));
    }
    if (sg_lid == 0) {
      slm_m[sg_id] = m;
      slm_s[sg_id] = s;
    }
    sycl::group_barrier(item.get_group());
    accscalar_t rm = kNegInf, rs = accscalar_t(0);
    for (int g = 0; g < num_sgs; ++g) {
      online_combine(rm, rs, slm_m[g], slm_s[g]);
    }
    const accscalar_t inv_s = safe_inv_sum(rs);
    const bool bad = std::isnan(inv_s);
    auto eval = [&](inscalar_t x) {
      return static_cast<outscalar_t>(
          bad ? inv_s : (std::exp(static_cast<accscalar_t>(x) - rm) * inv_s));
    };
    if (vcnt > 0 &&
        ((reinterpret_cast<uintptr_t>(out_row + peel) & kOutVM) == 0)) {
      for (int64_t c = lid; c < peel; c += wg_size) {
        out_row[c] = eval(in_row[c]);
      }
      auto* RESTRICT ov = reinterpret_cast<out_vec_t*>(out_row + peel);
      for (int64_t v = lid; v < vcnt; v += wg_size) {
        const in_vec_t p = iv[v];
        out_vec_t o;
#pragma unroll
        for (int k = 0; k < kVec; ++k) {
          o[k] = eval(p[k]);
        }
        ov[v] = o;
      }
      for (int64_t c = tstart + lid; c < dim_size; c += wg_size) {
        out_row[c] = eval(in_row[c]);
      }
    } else {
      for (int64_t c = lid; c < dim_size; c += wg_size) {
        out_row[c] = eval(in_row[c]);
      }
    }
    if (row + ng < outer_size) {
      sycl::group_barrier(item.get_group());
    }
  }
}

template <typename inscalar_t, typename outscalar_t, typename accscalar_t>
inline bool launch_large_row_2pass(
    const inscalar_t* in_p,
    outscalar_t* out_p,
    int64_t outer_size,
    int64_t dim_size,
    const DeviceLaunchInfo& info,
    at::xpu::XPUStream stream) {
  constexpr int kMaxElem = sizeof(inscalar_t) > sizeof(outscalar_t)
      ? sizeof(inscalar_t)
      : sizeof(outscalar_t);
  constexpr int kVec = kVecBytes / kMaxElem;
  constexpr auto kfn = softmax_large_row_2pass_kernel<
      inscalar_t,
      outscalar_t,
      accscalar_t,
      kVec>;
  const int64_t wg = bound_wg_size<kfn>(info, info.core_wg_size);
  if (wg < kSubgroupSize) {
    return false;
  }
  const int64_t slm_bytes = 2 * (wg / kSubgroupSize) * sizeof(accscalar_t);
  if (slm_bytes > info.local_mem_bytes) {
    return false;
  }
  const int64_t max_wgs =
      std::max<int64_t>(1, info.total_hw_threads / (wg / kSubgroupSize) * 4);
  const int64_t num_wgs = std::min<int64_t>(outer_size, max_wgs);
  sycl_kernel_submit<kfn>(
      num_wgs * wg,
      wg,
      stream,
      static_cast<size_t>(slm_bytes),
      in_p,
      out_p,
      outer_size,
      dim_size);
  return true;
}

// NHWC 4D channel-last tiled SLM transpose + width-dim softmax kernel.
template <
    typename scalar_t,
    typename accscalar_t,
    int kVec,
    int kMaxVecsPerItem>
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
    int64_t stride_h) {
  using vec_t = memory::aligned_vector<scalar_t, kVec>;
  constexpr accscalar_t kNegInf = -std::numeric_limits<accscalar_t>::infinity();
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<1>();
  auto sg = item.get_sub_group();
  const int lid = static_cast<int>(item.get_local_linear_id());
  const int wg_size = static_cast<int>(item.get_local_range(0));
  const int c_tiles = channels / c_tile;
  const int64_t gid = static_cast<int64_t>(item.get_group(0));
  const int ct = static_cast<int>(gid % c_tiles);
  const int64_t nh = gid / c_tiles;
  const int64_t n = nh / height, h = nh - n * height;
  const int c_base = ct * c_tile;
  vec_t* slm_vecs = local_scratch_ptr<vec_t>();
  scalar_t* slm_elems = reinterpret_cast<scalar_t*>(slm_vecs);
  const int slm_row_elems = slm_row_vecs * kVec;
  const auto* RESTRICT in_tile = reinterpret_cast<const vec_t*>(
      in_ptr + n * stride_n + h * stride_h + c_base);
  const int c_total_v = channels / kVec, c_tile_v = c_tile / kVec;
  for (int v = lid; v < width * c_tile_v; v += wg_size) {
    const int w = v / c_tile_v, cv = v - w * c_tile_v;
    const vec_t iv = in_tile[w * c_total_v + cv];
    const int c_lb = cv * kVec;
    const int bshift =
        (((c_lb / kNhwcBankShiftStep) & 1) * kNhwcBankShiftVecs) * kVec;
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
      slm_elems[(c_lb + k) * slm_row_elems + bshift + w] = iv[k];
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
      (((c_local / kNhwcBankShiftStep) & 1) * kNhwcBankShiftVecs);
  accscalar_t rf[kMaxVecsPerItem][kVec], max_val = kNegInf;
#pragma unroll
  for (int s = 0; s < kMaxVecsPerItem; ++s) {
    const int v = sg_lid + s * kSubgroupSize;
    if (v < w_vecs) {
      const vec_t p = slm_row[v];
#pragma unroll
      for (int k = 0; k < kVec; ++k) {
        rf[s][k] = static_cast<accscalar_t>(p[k]);
        max_val = max_propagate_nan(max_val, rf[s][k]);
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
  const accscalar_t inv_s = safe_inv_sum(
      sycl::reduce_over_group(sg, sum_val, sycl::plus<accscalar_t>()));
  scalar_t* RESTRICT out_row =
      out_ptr + ((n * channels + (c_base + c_local)) * height + h) * width;
#pragma unroll
  for (int s = 0; s < kMaxVecsPerItem; ++s) {
    const int v = sg_lid + s * kSubgroupSize;
    if (v < w_vecs) {
      store_normalized_vec<scalar_t, accscalar_t, kVec>(
          out_row, v, rf[s], inv_s);
    }
  }
}

template <typename scalar_t, typename accscalar_t, int kVec>
inline bool try_dispatch_nhwc(
    const at::Tensor& in,
    const scalar_t* in_p,
    scalar_t* out_p,
    const DeviceLaunchInfo& info,
    at::xpu::XPUStream stream) {
  const int64_t batch = in.size(0), channels = in.size(1), height = in.size(2),
                width = in.size(3);
  const int64_t sn = in.stride(0), sh = in.stride(2);
  if (((reinterpret_cast<uintptr_t>(in_p) & (kVecBytes - 1)) != 0u) ||
      ((reinterpret_cast<uintptr_t>(out_p) & (kVecBytes - 1)) != 0u) ||
      channels < kVec || (channels % kVec != 0) || width < kVec ||
      (width % kVec != 0) ||
      width > kNhwcMaxVecsPerItem * kSubgroupSize * kVec || (sn % kVec != 0) ||
      (sh % kVec != 0)) {
    return false;
  }
  constexpr auto kfn = softmax_nhwc_tile_kernel<
      scalar_t,
      accscalar_t,
      kVec,
      kNhwcMaxVecsPerItem>;
  const int64_t max_wg = bound_wg_size<kfn>(info, concurrency_wg_size(info, 2));
  const int64_t max_c_tile = ((max_wg / kSubgroupSize) / kVec) * kVec;
  if (max_c_tile < kVec) {
    return false;
  }
  const int64_t slm_row_vecs = (width / kVec + 1) | 1;
  const int64_t vb =
      static_cast<int64_t>(sizeof(memory::aligned_vector<scalar_t, kVec>));
  int64_t c_tile = 0, slm_bytes = 0;
  for (int64_t c = std::min(channels, max_c_tile); c >= kVec; c -= kVec) {
    if (channels % c == 0) {
      const int64_t cs = (c * slm_row_vecs + kNhwcBankShiftVecs) * vb;
      if (cs <= info.local_mem_bytes) {
        c_tile = c;
        slm_bytes = cs;
        break;
      }
    }
  }
  if (c_tile < kVec) {
    return false;
  }
  const int64_t wg = c_tile * kSubgroupSize;
  sycl_kernel_submit<kfn>(
      batch * height * (channels / c_tile) * wg,
      wg,
      stream,
      static_cast<size_t>(slm_bytes),
      in_p,
      out_p,
      static_cast<int>(channels),
      static_cast<int>(height),
      static_cast<int>(width),
      static_cast<int>(c_tile),
      static_cast<int>(slm_row_vecs),
      sn,
      sh);
  return true;
}

struct OuterStrideDesc {
  int ndims;
  bool use_u32;
  int64_t sizes[kMaxOuterDims];
  at::detail::IntDivider<unsigned int> u_divs[kMaxOuterDims];
  int64_t strides[kMaxOuterDims];

  inline int64_t offset(int64_t idx) const {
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
      off += (idx % sizes[d]) * strides[d];
      idx /= sizes[d];
    }
    return off;
  }
};

inline bool build_outer_desc(
    const at::Tensor& in,
    int64_t dim,
    OuterStrideDesc& desc) {
  int64_t sz[kMaxOuterDims], st[kMaxOuterDims];
  int cnt = 0;
  for (int64_t d = 0; d < in.dim(); ++d) {
    if (d == dim || in.size(d) <= 1) {
      continue;
    }
    const int64_t s = in.size(d), r = in.stride(d);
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
  int64_t tot = 1;
  for (int i = 0; i < cnt; ++i) {
    tot *= sz[i];
  }
  desc.ndims = cnt;
  desc.use_u32 = tot <= std::numeric_limits<int32_t>::max();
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

// Zero-copy outer-strided (stride(dim) == 1) single-pass softmax kernel.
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
    OuterStrideDesc desc) {
  constexpr accscalar_t kNegInf = -std::numeric_limits<accscalar_t>::infinity();
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<1>();
  auto sg = item.get_sub_group();
  const int wg_size = static_cast<int>(item.get_local_range(0));
  const int sg_id = static_cast<int>(sg.get_group_linear_id());
  const int sg_lid = static_cast<int>(sg.get_local_linear_id());
  const int cols_per_row = kMultiSubgroup ? wg_size : kSubgroupSize;
  const int col =
      kMultiSubgroup ? static_cast<int>(item.get_local_linear_id()) : sg_lid;
  const int64_t row = kMultiSubgroup
      ? static_cast<int64_t>(item.get_group(0))
      : (static_cast<int64_t>(item.get_group(0)) * (wg_size / kSubgroupSize) +
         sg_id);
  if (row >= outer_size) {
    return;
  }
  const int64_t off =
      sycl::group_broadcast(sg, (sg_lid == 0) ? desc.offset(row) : 0, 0);
  const inscalar_t* RESTRICT in_row = in_ptr + off;
  accscalar_t rf[kMaxPerItem], max_val = kNegInf;
#pragma unroll
  for (int s = 0; s < kMaxPerItem; ++s) {
    const int c = col + s * cols_per_row;
    if (c < dim_size) {
      rf[s] = static_cast<accscalar_t>(in_row[c]);
      max_val = max_propagate_nan(max_val, rf[s]);
    }
  }
  max_val = sg_reduce_max_nan(sg, max_val);
  if constexpr (kMultiSubgroup) {
    const int ns = wg_size / kSubgroupSize;
    accscalar_t* sm = local_scratch_ptr<accscalar_t>();
    if (sg_lid == 0) {
      sm[sg_id] = max_val;
    }
    sycl::group_barrier(item.get_group());
    max_val = kNegInf;
    for (int s = 0; s < ns; ++s) {
      max_val = max_propagate_nan(max_val, sm[s]);
    }
  }
  accscalar_t sum_val = accscalar_t(0);
#pragma unroll
  for (int s = 0; s < kMaxPerItem; ++s) {
    const int c = col + s * cols_per_row;
    if (c < dim_size) {
      rf[s] = exp_diff_safe(rf[s], max_val);
      sum_val += rf[s];
    }
  }
  sum_val = sycl::reduce_over_group(sg, sum_val, sycl::plus<accscalar_t>());
  if constexpr (kMultiSubgroup) {
    const int ns = wg_size / kSubgroupSize;
    accscalar_t* ss = local_scratch_ptr<accscalar_t>() + ns;
    if (sg_lid == 0) {
      ss[sg_id] = sum_val;
    }
    sycl::group_barrier(item.get_group());
    sum_val = accscalar_t(0);
    for (int s = 0; s < ns; ++s) {
      sum_val += ss[s];
    }
  }
  const accscalar_t inv_s = safe_inv_sum(sum_val);
  outscalar_t* RESTRICT out_row = out_ptr + row * dim_size;
#pragma unroll
  for (int s = 0; s < kMaxPerItem; ++s) {
    const int c = col + s * cols_per_row;
    if (c < dim_size) {
      out_row[c] = static_cast<outscalar_t>(rf[s] * inv_s);
    }
  }
}

template <
    typename scalar_t,
    typename accscalar_t,
    int kMaxPerItem,
    bool kMultiSubgroup>
inline bool launch_outer_strided(
    const scalar_t* in_p,
    scalar_t* out_p,
    int64_t outer_size,
    int64_t dim_size,
    const OuterStrideDesc& desc,
    const DeviceLaunchInfo& info,
    at::xpu::XPUStream stream) {
  constexpr auto kfn = softmax_outer_strided_kernel<
      scalar_t,
      scalar_t,
      accscalar_t,
      kMaxPerItem,
      kMultiSubgroup>;
  const int64_t wg = bound_wg_size<kfn>(info, info.core_wg_size);
  if (wg < kSubgroupSize) {
    return false;
  }
  const int64_t slm =
      kMultiSubgroup ? 2 * (wg / kSubgroupSize) * sizeof(accscalar_t) : 0;
  if (slm > info.local_mem_bytes) {
    return false;
  }
  const int64_t rpw = kMultiSubgroup ? 1 : (wg / kSubgroupSize);
  sycl_kernel_submit<kfn>(
      at::ceil_div<int64_t>(outer_size, rpw) * wg,
      wg,
      stream,
      static_cast<size_t>(slm),
      in_p,
      out_p,
      outer_size,
      static_cast<int>(dim_size),
      desc);
  return true;
}

// Contiguous vectorized spatial softmax (inner_size % kVec == 0, zero SLM,
// subgroup-size agnostic).
template <typename scalar_t, typename accscalar_t, int kVec>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void softmax_spatial_vec_kernel(
    const scalar_t* RESTRICT in_ptr,
    scalar_t* RESTRICT out_ptr,
    int64_t total_vecs,
    int64_t inner_vecs,
    int64_t dim_size,
    at::detail::IntDivider<unsigned int> inner_div,
    bool use_u32) {
  using vec_t = memory::aligned_vector<scalar_t, kVec>;
  constexpr accscalar_t kNegInf = -std::numeric_limits<accscalar_t>::infinity();
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<1>();
  const auto* RESTRICT in_v = reinterpret_cast<const vec_t*>(in_ptr);
  auto* RESTRICT out_v = reinterpret_cast<vec_t*>(out_ptr);
  const int64_t gstride = static_cast<int64_t>(item.get_global_range(0));
  for (int64_t idx = static_cast<int64_t>(item.get_global_linear_id());
       idx < total_vecs;
       idx += gstride) {
    int64_t oi, iv;
    if (use_u32) {
      const auto dm = inner_div.divmod(static_cast<unsigned int>(idx));
      oi = static_cast<int64_t>(dm.div);
      iv = static_cast<int64_t>(dm.mod);
    } else {
      oi = idx / inner_vecs;
      iv = idx - oi * inner_vecs;
    }
    const int64_t base_v = oi * dim_size * inner_vecs + iv;
    if (dim_size == 2) {
      const vec_t p0 = in_v[base_v], p1 = in_v[base_v + inner_vecs];
      vec_t o0, o1;
#pragma unroll
      for (int k = 0; k < kVec; ++k) {
        const accscalar_t x0 = static_cast<accscalar_t>(p0[k]);
        const accscalar_t x1 = static_cast<accscalar_t>(p1[k]);
        const accscalar_t mv = max_propagate_nan(x0, x1);
        const accscalar_t e0 = exp_diff_safe(x0, mv);
        const accscalar_t e1 = exp_diff_safe(x1, mv);
        const accscalar_t inv = safe_inv_sum(e0 + e1);
        o0[k] = static_cast<scalar_t>(e0 * inv);
        o1[k] = static_cast<scalar_t>(e1 * inv);
      }
      out_v[base_v] = o0;
      out_v[base_v + inner_vecs] = o1;
    } else {
      accscalar_t m[kVec], s[kVec];
#pragma unroll
      for (int k = 0; k < kVec; ++k) {
        m[k] = kNegInf;
        s[k] = accscalar_t(0);
      }
      for (int64_t d = 0; d < dim_size; ++d) {
        const vec_t p = in_v[base_v + d * inner_vecs];
#pragma unroll
        for (int k = 0; k < kVec; ++k) {
          online_update(m[k], s[k], static_cast<accscalar_t>(p[k]));
        }
      }
      accscalar_t inv[kVec];
#pragma unroll
      for (int k = 0; k < kVec; ++k) {
        inv[k] = safe_inv_sum(s[k]);
      }
      for (int64_t d = 0; d < dim_size; ++d) {
        const vec_t p = in_v[base_v + d * inner_vecs];
        vec_t o;
#pragma unroll
        for (int k = 0; k < kVec; ++k) {
          const accscalar_t v = static_cast<accscalar_t>(p[k]);
          o[k] = static_cast<scalar_t>(
              std::isnan(inv[k]) ? inv[k] : (std::exp(v - m[k]) * inv[k]));
        }
        out_v[base_v + d * inner_vecs] = o;
      }
    }
  }
}

template <typename scalar_t, typename accscalar_t, int kVec>
inline bool launch_spatial_vec(
    const scalar_t* in_p,
    scalar_t* out_p,
    int64_t outer_size,
    int64_t inner_size,
    int64_t dim_size,
    const DeviceLaunchInfo& info,
    at::xpu::XPUStream stream) {
  if (((reinterpret_cast<uintptr_t>(in_p) & (kVecBytes - 1)) != 0u) ||
      ((reinterpret_cast<uintptr_t>(out_p) & (kVecBytes - 1)) != 0u) ||
      (inner_size % kVec) != 0) {
    return false;
  }
  constexpr auto kfn = softmax_spatial_vec_kernel<scalar_t, accscalar_t, kVec>;
  const int64_t wg = bound_wg_size<kfn>(info, info.core_wg_size);
  if (wg < info.min_sg_size) {
    return false;
  }
  const int64_t inner_vecs = inner_size / kVec;
  const int64_t total_vecs = outer_size * inner_vecs;
  const bool use_u32 = total_vecs <= std::numeric_limits<int32_t>::max();
  const auto div = use_u32 ? at::detail::IntDivider<unsigned int>(
                                 static_cast<unsigned int>(inner_vecs))
                           : at::detail::IntDivider<unsigned int>(1u);
  const int64_t max_wgs = std::max<int64_t>(1, info.total_hw_threads * 4);
  const int64_t num_wgs =
      std::min<int64_t>(at::ceil_div<int64_t>(total_vecs, wg), max_wgs);
  sycl_kernel_submit<kfn>(
      num_wgs * wg,
      wg,
      stream,
      0,
      in_p,
      out_p,
      total_vecs,
      inner_vecs,
      dim_size,
      div,
      use_u32);
  return true;
}

struct StridedSpatialDesc {
  int ndims_outer;
  bool use_u32;
  int64_t outer_sizes[kMaxSpatialOuterDims];
  at::detail::IntDivider<unsigned int> u_outer_divs[kMaxSpatialOuterDims];
  int64_t in_outer_vstrides[kMaxSpatialOuterDims];
  int64_t out_outer_vstrides[kMaxSpatialOuterDims];
  int64_t inner_vecs;
  at::detail::IntDivider<unsigned int> u_inner_div;
  int64_t dim_size, in_dim_vstride, out_dim_vstride, total_vec_fibers;
};

template <int kVec>
inline bool build_strided_spatial_desc(
    const at::Tensor& in,
    const at::Tensor& out,
    int64_t dim,
    int64_t inner_size,
    StridedSpatialDesc& desc) {
  int64_t exp_st = 1;
  for (int64_t d = in.dim() - 1; d > dim; --d) {
    if (in.size(d) > 1) {
      if (in.stride(d) != exp_st || out.stride(d) != exp_st) {
        return false;
      }
      exp_st *= in.size(d);
    }
  }
  int64_t osz[kMaxSpatialOuterDims], ist[kMaxSpatialOuterDims],
      ost[kMaxSpatialOuterDims];
  int cnt = 0;
  for (int64_t d = 0; d < dim; ++d) {
    if (in.size(d) <= 1) {
      continue;
    }
    const int64_t s = in.size(d), is = in.stride(d), os = out.stride(d);
    if ((is % kVec != 0) || (os % kVec != 0)) {
      return false;
    }
    if (cnt > 0 && ist[cnt - 1] == s * is && ost[cnt - 1] == s * os) {
      osz[cnt - 1] *= s;
      ist[cnt - 1] = is;
      ost[cnt - 1] = os;
    } else {
      if (cnt >= kMaxSpatialOuterDims) {
        return false;
      }
      osz[cnt] = s;
      ist[cnt] = is;
      ost[cnt] = os;
      ++cnt;
    }
  }
  const int64_t iv = inner_size / kVec;
  int64_t tot = iv;
  desc.ndims_outer = cnt;
  for (int i = 0; i < cnt; ++i) {
    desc.outer_sizes[i] = osz[i];
    desc.in_outer_vstrides[i] = ist[i] / kVec;
    desc.out_outer_vstrides[i] = ost[i] / kVec;
    tot *= osz[i];
  }
  desc.inner_vecs = iv;
  desc.use_u32 = tot <= std::numeric_limits<int32_t>::max();
  if (desc.use_u32) {
    desc.u_inner_div =
        at::detail::IntDivider<unsigned int>(static_cast<unsigned int>(iv));
    for (int i = 0; i < cnt; ++i) {
      desc.u_outer_divs[i] = at::detail::IntDivider<unsigned int>(
          static_cast<unsigned int>(osz[i]));
    }
  }
  desc.dim_size = in.size(dim);
  desc.in_dim_vstride = in.stride(dim) / kVec;
  desc.out_dim_vstride = out.stride(dim) / kVec;
  desc.total_vec_fibers = tot;
  return true;
}

// Subgroup-cooperative 16B-vectorized strided spatial softmax (dim_size > 8).
template <typename scalar_t, typename accscalar_t, int kVec>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::sub_group_size<kSubgroupSize>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void softmax_strided_spatial_vec_sg_kernel(
    const scalar_t* RESTRICT in_ptr,
    scalar_t* RESTRICT out_ptr,
    StridedSpatialDesc desc) {
  using vec_t = memory::aligned_vector<scalar_t, kVec>;
  constexpr accscalar_t kNegInf = -std::numeric_limits<accscalar_t>::infinity();
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<1>();
  auto sg = item.get_sub_group();
  const int sgs_per_wg =
      static_cast<int>(item.get_local_range(0)) / kSubgroupSize;
  const int64_t fid = static_cast<int64_t>(item.get_group(0)) * sgs_per_wg +
      static_cast<int64_t>(sg.get_group_linear_id());
  if (fid >= desc.total_vec_fibers) {
    return;
  }
  const int sg_lid = static_cast<int>(sg.get_local_linear_id());
  int64_t ib = 0, ob = 0;
  if (sg_lid == 0) {
    if (desc.use_u32) {
      const auto iv = desc.u_inner_div.divmod(static_cast<unsigned int>(fid));
      unsigned int u = iv.div;
      ib = ob = static_cast<int64_t>(iv.mod);
      for (int d = desc.ndims_outer - 1; d >= 0; --d) {
        const auto dm = desc.u_outer_divs[d].divmod(u);
        u = dm.div;
        ib += static_cast<int64_t>(dm.mod) * desc.in_outer_vstrides[d];
        ob += static_cast<int64_t>(dm.mod) * desc.out_outer_vstrides[d];
      }
    } else {
      int64_t rem = fid;
      ib = ob = rem % desc.inner_vecs;
      rem /= desc.inner_vecs;
      for (int d = desc.ndims_outer - 1; d >= 0; --d) {
        const int64_t c = rem % desc.outer_sizes[d];
        rem /= desc.outer_sizes[d];
        ib += c * desc.in_outer_vstrides[d];
        ob += c * desc.out_outer_vstrides[d];
      }
    }
  }
  const auto* RESTRICT in_v =
      reinterpret_cast<const vec_t*>(in_ptr) + sycl::group_broadcast(sg, ib, 0);
  auto* RESTRICT out_v =
      reinterpret_cast<vec_t*>(out_ptr) + sycl::group_broadcast(sg, ob, 0);
  if (desc.dim_size <= kStridedSpatialRegLimit * kSubgroupSize) {
    vec_t p_reg[kStridedSpatialRegLimit];
    accscalar_t m[kVec], sum_v[kVec], inv[kVec];
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
      m[k] = kNegInf;
      sum_v[k] = accscalar_t(0);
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
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
      inv[k] = safe_inv_sum(
          sycl::reduce_over_group(sg, sum_v[k], sycl::plus<accscalar_t>()));
    }
#pragma unroll
    for (int s = 0; s < kStridedSpatialRegLimit; ++s) {
      const int64_t d = sg_lid + s * kSubgroupSize;
      if (d < desc.dim_size) {
        vec_t o;
#pragma unroll
        for (int k = 0; k < kVec; ++k) {
          o[k] = static_cast<scalar_t>(
              exp_diff_safe(static_cast<accscalar_t>(p_reg[s][k]), m[k]) *
              inv[k]);
        }
        out_v[d * desc.out_dim_vstride] = o;
      }
    }
  } else {
    accscalar_t m[kVec], s[kVec], inv[kVec];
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
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
#pragma unroll
      for (int mask = kSubgroupSize / 2; mask >= 1; mask >>= 1) {
        online_combine(
            m[k],
            s[k],
            sycl::permute_group_by_xor(sg, m[k], mask),
            sycl::permute_group_by_xor(sg, s[k], mask));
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

template <typename scalar_t, typename accscalar_t, int kVec>
inline bool launch_strided_spatial(
    const at::Tensor& in,
    const at::Tensor& out,
    const scalar_t* in_p,
    scalar_t* out_p,
    int64_t dim,
    int64_t inner_size,
    const DeviceLaunchInfo& info,
    at::xpu::XPUStream stream) {
  if (((reinterpret_cast<uintptr_t>(in_p) & (kVecBytes - 1)) != 0u) ||
      ((reinterpret_cast<uintptr_t>(out_p) & (kVecBytes - 1)) != 0u) ||
      (inner_size % kVec) != 0 || in.size(dim) <= kStridedSpatialRegLimit ||
      (in.stride(dim) % kVec) != 0 || (out.stride(dim) % kVec) != 0) {
    return false;
  }
  StridedSpatialDesc desc{};
  if (!build_strided_spatial_desc<kVec>(in, out, dim, inner_size, desc)) {
    return false;
  }
  constexpr auto kfn =
      softmax_strided_spatial_vec_sg_kernel<scalar_t, accscalar_t, kVec>;
  const int64_t wg = bound_wg_size<kfn>(info, info.half_core_wg_size);
  if (wg < kSubgroupSize) {
    return false;
  }
  const int64_t sgs = wg / kSubgroupSize;
  sycl_kernel_submit<kfn>(
      at::ceil_div<int64_t>(desc.total_vec_fibers, sgs) * wg,
      wg,
      stream,
      0,
      in_p,
      out_p,
      desc);
  return true;
}

inline bool try_softmax_fwd(
    const Tensor& input,
    int64_t dim_,
    bool half_to_float,
    const Tensor& output) {
  if (input.numel() == 0 || !output.is_contiguous() ||
      input.is_alias_of(output) || !at::native::canUse32BitIndexMath(input) ||
      !at::native::canUse32BitIndexMath(output) ||
      (half_to_float && input.scalar_type() != at::ScalarType::Half)) {
    return false;
  }
  const int64_t ndim = input.dim() == 0 ? 1 : input.dim();
  const int64_t dim = at::maybe_wrap_dim(dim_, ndim);
  if (dim < 0 || dim >= ndim) {
    return false;
  }
  auto stream = getCurrentXPUStream();
  const DeviceLaunchInfo info = query_device_launch_info(stream.device_index());
  if (!info.has_sg32) {
    return false;
  }
  if (!half_to_float && input.dim() == 4 && dim == 3 && input.stride(1) == 1 &&
      input.stride(3) == input.size(1)) {
    bool nhwc_ok = false;
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::BFloat16,
        at::ScalarType::Half,
        input.scalar_type(),
        "softmax_nhwc_xpu_opt",
        [&] {
          if constexpr (sizeof(scalar_t) <= 4) {
            using acc_t = at::acc_type_device<scalar_t, at::kXPU>;
            constexpr int kVec = kVecBytes / sizeof(scalar_t);
            nhwc_ok = try_dispatch_nhwc<scalar_t, acc_t, kVec>(
                input,
                input.const_data_ptr<scalar_t>(),
                output.mutable_data_ptr<scalar_t>(),
                info,
                stream);
          }
        });
    if (nhwc_ok) {
      return true;
    }
  }
  const bool dim_is_last = input.dim() <= dim + 1 ||
      c10::multiply_integers(input.sizes().slice(dim + 1)) == 1;
  if (!input.is_contiguous()) {
    if (!half_to_float && !dim_is_last) {
      const int64_t inner_size =
          c10::multiply_integers(input.sizes().slice(dim + 1));
      bool ok = false;
      AT_DISPATCH_FLOATING_TYPES_AND2(
          at::ScalarType::BFloat16,
          at::ScalarType::Half,
          input.scalar_type(),
          "softmax_strided_spatial_xpu_opt",
          [&] {
            if constexpr (sizeof(scalar_t) <= 4) {
              using acc_t = at::acc_type_device<scalar_t, at::kXPU>;
              constexpr int kVec = kVecBytes / sizeof(scalar_t);
              ok = launch_strided_spatial<scalar_t, acc_t, kVec>(
                  input,
                  output,
                  input.const_data_ptr<scalar_t>(),
                  output.mutable_data_ptr<scalar_t>(),
                  dim,
                  inner_size,
                  info,
                  stream);
            }
          });
      if (ok) {
        return true;
      }
    }
    OuterStrideDesc desc;
    if (!half_to_float && dim_is_last && input.stride(dim) == 1 &&
        input.size(dim) <= 16 * info.core_wg_size &&
        build_outer_desc(input, dim, desc)) {
      const int64_t outer_size =
          c10::multiply_integers(input.sizes().slice(0, dim));
      const int64_t dim_size = input.size(dim);
      bool ok = false;
      AT_DISPATCH_FLOATING_TYPES_AND2(
          at::ScalarType::BFloat16,
          at::ScalarType::Half,
          input.scalar_type(),
          "softmax_outer_strided_xpu_opt",
          [&] {
            using acc_t = at::acc_type_device<scalar_t, at::kXPU>;
            const auto* ip = input.const_data_ptr<scalar_t>();
            auto* op = output.mutable_data_ptr<scalar_t>();
            if (dim_size <= 8 * kSubgroupSize) {
              ok = launch_outer_strided<scalar_t, acc_t, 8, false>(
                  ip, op, outer_size, dim_size, desc, info, stream);
            } else if (dim_size <= 16 * kSubgroupSize) {
              ok = launch_outer_strided<scalar_t, acc_t, 16, false>(
                  ip, op, outer_size, dim_size, desc, info, stream);
            } else if (dim_size <= 4 * info.core_wg_size) {
              ok = launch_outer_strided<scalar_t, acc_t, 4, true>(
                  ip, op, outer_size, dim_size, desc, info, stream);
            } else {
              ok = launch_outer_strided<scalar_t, acc_t, 16, true>(
                  ip, op, outer_size, dim_size, desc, info, stream);
            }
          });
      if (ok) {
        return true;
      }
    }
    return false;
  }
  if (!dim_is_last) {
    if (half_to_float) {
      return false;
    }
    const int64_t outer_size =
        c10::multiply_integers(input.sizes().slice(0, dim));
    const int64_t inner_size =
        c10::multiply_integers(input.sizes().slice(dim + 1));
    const int64_t dim_size = input.size(dim);
    bool sp_ok = false;
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::BFloat16,
        at::ScalarType::Half,
        input.scalar_type(),
        "softmax_spatial_vec_xpu_opt",
        [&] {
          if constexpr (sizeof(scalar_t) <= 4) {
            using acc_t = at::acc_type_device<scalar_t, at::kXPU>;
            constexpr int kVec = kVecBytes / sizeof(scalar_t);
            sp_ok = launch_spatial_vec<scalar_t, acc_t, kVec>(
                input.const_data_ptr<scalar_t>(),
                output.mutable_data_ptr<scalar_t>(),
                outer_size,
                inner_size,
                dim_size,
                info,
                stream);
          }
        });
    return sp_ok;
  }
  const Tensor in = input.dim() == 0 ? input.view(1) : input;
  const int64_t outer_size = c10::multiply_integers(in.sizes().slice(0, dim));
  const int64_t dim_size = in.size(dim);
  bool launched = false;
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::BFloat16,
      at::ScalarType::Half,
      in.scalar_type(),
      "softmax_xpu_opt",
      [&] {
        using acc_t = at::acc_type_device<scalar_t, at::kXPU>;
        if constexpr (std::is_same_v<scalar_t, at::Half>) {
          if (half_to_float) {
            const auto* in_p = in.const_data_ptr<scalar_t>();
            auto* out_p = output.mutable_data_ptr<acc_t>();
            launched = dispatch_wg_1pass<scalar_t, acc_t, acc_t>(
                           in_p, out_p, outer_size, dim_size, info, stream) ||
                launch_large_row_2pass<scalar_t, acc_t, acc_t>(
                           in_p, out_p, outer_size, dim_size, info, stream);
            return;
          }
        }
        const auto* in_p = in.const_data_ptr<scalar_t>();
        auto* out_p = output.mutable_data_ptr<scalar_t>();
        if constexpr (sizeof(scalar_t) <= 4) {
          constexpr int kVec = kVecBytes / sizeof(scalar_t);
          const bool ptr_al =
              ((reinterpret_cast<uintptr_t>(in_p) & (kVecBytes - 1)) == 0u) &&
              ((reinterpret_cast<uintptr_t>(out_p) & (kVecBytes - 1)) == 0u);
          if (ptr_al && (dim_size % kVec) == 0 && dim_size <= 16 * kVec) {
            const int nv = static_cast<int>(dim_size / kVec);
            if (nv <= 1) {
              launched = launch_subrow_vec<scalar_t, acc_t, kVec, 1>(
                  in_p, out_p, outer_size, nv, info, stream);
            } else if (nv <= 2) {
              launched = launch_subrow_vec<scalar_t, acc_t, kVec, 2>(
                  in_p, out_p, outer_size, nv, info, stream);
            } else if (nv <= 4) {
              launched = launch_subrow_vec<scalar_t, acc_t, kVec, 4>(
                  in_p, out_p, outer_size, nv, info, stream);
            } else if (nv <= 8) {
              launched = launch_subrow_vec<scalar_t, acc_t, kVec, 8>(
                  in_p, out_p, outer_size, nv, info, stream);
            } else {
              launched = launch_subrow_vec<scalar_t, acc_t, kVec, 16>(
                  in_p, out_p, outer_size, nv, info, stream);
            }
            if (launched) {
              return;
            }
          }
          if constexpr (sizeof(scalar_t) == 2) {
            if (ptr_al && (dim_size % kVec) != 0 && dim_size <= 128) {
              if (dim_size <= 16) {
                launched = launch_slm_multirow<scalar_t, acc_t, 64, 4, 4>(
                    in_p, out_p, outer_size, dim_size, info, stream);
              } else if (dim_size <= 64) {
                launched = launch_slm_multirow<scalar_t, acc_t, 32, 8, 8>(
                    in_p, out_p, outer_size, dim_size, info, stream);
              } else {
                launched = launch_slm_multirow<scalar_t, acc_t, 16, 16, 8>(
                    in_p, out_p, outer_size, dim_size, info, stream);
              }
              if (launched) {
                return;
              }
            }
          }
          if (ptr_al && dim_size >= kSubgroupSize * kVec / 2 &&
              dim_size <= 2 * kSubgroupSize * kVec) {
            launched = (dim_size <= kSubgroupSize * kVec)
                ? launch_sg_vec<scalar_t, acc_t, kVec, 1>(
                      in_p, out_p, outer_size, dim_size, info, stream)
                : launch_sg_vec<scalar_t, acc_t, kVec, 2>(
                      in_p, out_p, outer_size, dim_size, info, stream);
            if (launched) {
              return;
            }
          }
        }
        launched = dispatch_wg_1pass<scalar_t, scalar_t, acc_t>(
                       in_p, out_p, outer_size, dim_size, info, stream) ||
            launch_large_row_2pass<scalar_t, scalar_t, acc_t>(
                       in_p, out_p, outer_size, dim_size, info, stream);
      });
  return launched;
}

} // namespace softmax_fwd_opt

void _softmax_kernel(
    const Tensor& input,
    const int64_t dim,
    const bool half_to_float,
    const Tensor& output) {
  if (softmax_fwd_opt::try_softmax_fwd(input, dim, half_to_float, output)) {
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
