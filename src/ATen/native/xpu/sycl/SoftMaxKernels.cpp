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
#include <ATen/xpu/XPUContext.h>
#include <comm/SYCLContext.h>
#include <comm/xpu_aten.h>

#include <ATen/ops/_softmax_backward_data.h>
#include <ATen/ops/empty_like_native.h>
#include <ATen/ops/softmax.h>

#include <ATen/native/xpu/sycl/SoftMaxKernels.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>

using namespace xpu::sycl;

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
  auto& queue = getCurrentSYCLQueue();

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
    sycl_kernel_submit(global_range, local_range, queue, kfn);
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
    sycl_kernel_submit(global_range, local_range, queue, kfn);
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

  auto& queue = getCurrentSYCLQueue();
  sycl_kernel_submit(global_range, local_range, queue, kfn);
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
  auto& queue = getCurrentSYCLQueue();
  sycl_kernel_submit(global_range, local_range, queue, kfn);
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
  auto& queue = getCurrentSYCLQueue();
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

    sycl_kernel_submit(global_range, local_range, queue, kfn);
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

    sycl_kernel_submit(global_range, local_range, queue, kfn);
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

  auto& queue = getCurrentSYCLQueue();
  sycl_kernel_submit(global_range, local_range, queue, kfn);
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

  auto& queue = getCurrentSYCLQueue();
  sycl_kernel_submit(global_range, local_range, queue, kfn);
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
  auto inner_size = output.stride(dim);
  auto dim_size = output.size(dim);
  auto outer_size = output.numel() / (dim_size * inner_size);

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

namespace smx_fwd_opt {

inline int ctz64_pow2(int64_t v) {
  int shift = 0;
  while ((v & 1) == 0) {
    v >>= 1;
    ++shift;
  }
  return shift;
}

template <typename T, int N>
struct alignas(sizeof(T) * N) AlignedPack {
  T v[N];
};

template <typename acc_t>
inline acc_t smx_nan() {
  return std::numeric_limits<acc_t>::quiet_NaN();
}

template <typename acc_t>
inline acc_t smx_neg_inf() {
  return -std::numeric_limits<acc_t>::infinity();
}

template <typename acc_t>
inline acc_t smx_pos_inf() {
  return std::numeric_limits<acc_t>::infinity();
}

template <typename acc_t>
inline acc_t smx_max_op(acc_t a, acc_t b) {
  if (sycl::isnan(a))
    return a;
  if (sycl::isnan(b))
    return b;
  return a > b ? a : b;
}

template <typename acc_t, typename sg_t>
inline acc_t sg_reduce_max_nan(sg_t sg, acc_t v) {
  bool any_nan = sycl::any_of_group(sg, sycl::isnan(v));
  acc_t clean = sycl::isnan(v) ? smx_neg_inf<acc_t>() : v;
  acc_t m = sycl::reduce_over_group(sg, clean, sycl::maximum<acc_t>());
  return any_nan ? smx_nan<acc_t>() : m;
}

template <typename acc_t>
inline acc_t smx_exp_diff(acc_t x, acc_t max_v) {
  if (!sycl::isfinite(max_v)) {
    return (sycl::isnan(max_v) || sycl::isnan(x) || x == max_v)
        ? smx_nan<acc_t>()
        : acc_t(0);
  }
  return sycl::exp(x - max_v);
}

template <typename acc_t>
inline acc_t smx_inv_sum(acc_t s) {
  return (s == acc_t(0) || sycl::isnan(s)) ? smx_nan<acc_t>() : (acc_t(1) / s);
}

template <typename outscalar_t, typename accscalar_t, int kVec>
inline void store_norm_vec16(
    outscalar_t* dst,
    const accscalar_t (&rf)[kVec],
    accscalar_t inv_s) {
  if constexpr (sizeof(outscalar_t) * kVec == 16) {
    AlignedPack<outscalar_t, kVec> p;
#pragma unroll
    for (int k = 0; k < kVec; ++k)
      p.v[k] = static_cast<outscalar_t>(rf[k] * inv_s);
    *reinterpret_cast<AlignedPack<outscalar_t, kVec>*>(dst) = p;
  } else {
    AlignedPack<outscalar_t, kVec / 2> p0, p1;
#pragma unroll
    for (int k = 0; k < kVec / 2; ++k) {
      p0.v[k] = static_cast<outscalar_t>(rf[k] * inv_s);
      p1.v[k] = static_cast<outscalar_t>(rf[k + kVec / 2] * inv_s);
    }
    *reinterpret_cast<AlignedPack<outscalar_t, kVec / 2>*>(dst) = p0;
    *reinterpret_cast<AlignedPack<outscalar_t, kVec / 2>*>(dst + kVec / 2) = p1;
  }
}

struct OuterStrideDesc {
  int ndims;
  bool is_contig;
  bool use_u32;
  int64_t contig_stride;
  int64_t sizes[5];
  uint32_t u_sizes[5];
  int64_t strides[5];
  inline int64_t offset(int64_t idx) const {
    if (is_contig)
      return idx * contig_stride;
    int64_t off = 0;
    if (use_u32) {
      uint32_t u = static_cast<uint32_t>(idx);
      for (int d = ndims - 1; d >= 0; --d) {
        uint32_t sz = u_sizes[d];
        uint32_t q = u / sz;
        uint32_t c = u - q * sz;
        u = q;
        off += int64_t(c) * strides[d];
      }
      return off;
    }
    for (int d = ndims - 1; d >= 0; --d) {
      int64_t c = idx % sizes[d];
      idx /= sizes[d];
      off += c * strides[d];
    }
    return off;
  }
};

// Regime 1a: Fused 4D NHWC (C==16, W<=576, W%8==0) SLM Tile-Transpose Softmax
template <typename scalar_t>
struct SmxFwdNHWC16TileKernel : public __SYCL_KER_CONFIG_CONVENTION__ {
  using Pack16 = AlignedPack<scalar_t, 8>;
  const scalar_t* in_ptr;
  scalar_t* out_ptr;
  int H;
  int W;
  int64_t s_n;
  int64_t s_h;
  sycl_local_acc_t<Pack16, 1> slm_v_;

  SYCL_REQD_SUB_GROUP_SIZE(32) void operator()(sycl::nd_item<1> item) const {
    constexpr int kPad =
        584; // 73 * 8 scalar_t; +16 scalar_t bank-shift for c >= 8
    int nh = static_cast<int>(item.get_group(0));
    int n = nh / H;
    int h = nh - n * H;
    int lid = static_cast<int>(item.get_local_linear_id());
    scalar_t* slm_s = reinterpret_cast<scalar_t*>(&slm_v_[0]);
    const Pack16* in_v = reinterpret_cast<const Pack16*>(
        in_ptr + int64_t(n) * s_n + int64_t(h) * s_h);
    int total_in_vecs = W << 1;
    for (int v = lid; v < total_in_vecs; v += 512) {
      Pack16 p = in_v[v];
      int w = v >> 1;
      int c0 = (v & 1) << 3;
      int shift = (c0 >= 8) ? 16 : 0;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        slm_s[(c0 + k) * kPad + shift + w] = p.v[k];
      }
    }
    sycl::group_barrier(item.get_group());

    auto sg = item.get_sub_group();
    int c = static_cast<int>(sg.get_group_linear_id());
    int sg_lid = static_cast<int>(sg.get_local_linear_id());
    int num_vecs = W >> 3;
    const Pack16* slm_cv = &slm_v_[c * (kPad / 8) + ((c >= 8) ? 2 : 0)];
    float rf[3][8];
    float max_v = smx_neg_inf<float>();
#pragma unroll
    for (int s = 0; s < 3; ++s) {
      int v = sg_lid + s * 32;
      if (v < num_vecs) {
        Pack16 p = slm_cv[v];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          float val = static_cast<float>(p.v[k]);
          rf[s][k] = val;
          max_v = smx_max_op(max_v, val);
        }
      }
    }
    max_v = sg_reduce_max_nan(sg, max_v);
    float sum_v = 0.0f;
#pragma unroll
    for (int s = 0; s < 3; ++s) {
      int v = sg_lid + s * 32;
      if (v < num_vecs) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          rf[s][k] = smx_exp_diff(rf[s][k], max_v);
          sum_v += rf[s][k];
        }
      }
    }
    sum_v = sycl::reduce_over_group(sg, sum_v, sycl::plus<float>());
    float inv_s = smx_inv_sum(sum_v);
    Pack16* out_cv = reinterpret_cast<Pack16*>(
        out_ptr + ((int64_t(n) * 16 + c) * H + h) * W);
#pragma unroll
    for (int s = 0; s < 3; ++s) {
      int v = sg_lid + s * 32;
      if (v < num_vecs)
        store_norm_vec16<scalar_t, float, 8>(
            reinterpret_cast<scalar_t*>(&out_cv[v]), rf[s], inv_s);
    }
  }

  void sycl_ker_config_convention(sycl::handler& cgh) {
    slm_v_ =
        sycl_local_acc_t<Pack16, 1>(sycl::range<1>{(16 * 584 + 16) / 8}, cgh);
  }
};

// Regime 2: sub-group size 32 Sub-Row Multi-Row Packed Short-D
// (kLanesPerRow=1,2,4,8,16; 0 SLM, 0 barriers)
template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    int kLanesPerRow>
struct SmxFwdSubRowPackKernel {
  static constexpr int kVec = 16 / sizeof(inscalar_t);
  using Pack16 = AlignedPack<inscalar_t, kVec>;
  const inscalar_t* in_ptr;
  outscalar_t* out_ptr;
  int64_t outer_size;

  SYCL_REQD_SUB_GROUP_SIZE(32) void operator()(sycl::nd_item<1> item) const {
    constexpr int kRowsPerWG = 256 / kLanesPerRow;
    auto sg = item.get_sub_group();
    int sg_id = static_cast<int>(sg.get_group_linear_id());
    int sg_lid = static_cast<int>(sg.get_local_linear_id());
    int lid = sg_id * 32 + sg_lid;
    int64_t row_idx =
        int64_t(item.get_group(0)) * kRowsPerWG + (lid / kLanesPerRow);
    int lane_in_row = sg_lid & (kLanesPerRow - 1);
    bool valid = (row_idx < outer_size);

    accscalar_t rf[kVec];
    accscalar_t max_v = accscalar_t(0);
    if (valid) {
      Pack16 p = reinterpret_cast<const Pack16*>(
          in_ptr)[row_idx * kLanesPerRow + lane_in_row];
      max_v = smx_neg_inf<accscalar_t>();
#pragma unroll
      for (int k = 0; k < kVec; ++k) {
        rf[k] = static_cast<accscalar_t>(p.v[k]);
        max_v = smx_max_op(max_v, rf[k]);
      }
    }
    if constexpr (kLanesPerRow >= 2)
      max_v = smx_max_op(max_v, sycl::permute_group_by_xor(sg, max_v, 1));
    if constexpr (kLanesPerRow >= 4)
      max_v = smx_max_op(max_v, sycl::permute_group_by_xor(sg, max_v, 2));
    if constexpr (kLanesPerRow >= 8)
      max_v = smx_max_op(max_v, sycl::permute_group_by_xor(sg, max_v, 4));
    if constexpr (kLanesPerRow >= 16)
      max_v = smx_max_op(max_v, sycl::permute_group_by_xor(sg, max_v, 8));
    accscalar_t sum_v = accscalar_t(1);
    if (valid) {
      sum_v = accscalar_t(0);
#pragma unroll
      for (int k = 0; k < kVec; ++k) {
        rf[k] = smx_exp_diff(rf[k], max_v);
        sum_v += rf[k];
      }
    }
    if constexpr (kLanesPerRow >= 2)
      sum_v += sycl::permute_group_by_xor(sg, sum_v, 1);
    if constexpr (kLanesPerRow >= 4)
      sum_v += sycl::permute_group_by_xor(sg, sum_v, 2);
    if constexpr (kLanesPerRow >= 8)
      sum_v += sycl::permute_group_by_xor(sg, sum_v, 4);
    if constexpr (kLanesPerRow >= 16)
      sum_v += sycl::permute_group_by_xor(sg, sum_v, 8);
    if (valid) {
      accscalar_t inv_s = smx_inv_sum(sum_v);
      store_norm_vec16<outscalar_t, accscalar_t, kVec>(
          out_ptr + (row_idx * kLanesPerRow + lane_in_row) * kVec, rf, inv_s);
    }
  }
};

// Regime 3a-16B: 1-Subgroup Hoisted 2x16B Vector Softmax (0 SLM, 0 barriers;
// megatron_fp16_512)
template <typename inscalar_t, typename outscalar_t, typename accscalar_t>
struct SmxFwdSGVec16BKernel {
  static constexpr int kVec = 16 / sizeof(inscalar_t);
  using Pack16 = AlignedPack<inscalar_t, kVec>;
  const inscalar_t* in_ptr;
  outscalar_t* out_ptr;
  int64_t outer_size;
  int dim_size;
  int rows_per_wg;

  SYCL_REQD_SUB_GROUP_SIZE(32) void operator()(sycl::nd_item<1> item) const {
    auto sg = item.get_sub_group();
    int64_t row =
        int64_t(item.get_group(0)) * rows_per_wg + sg.get_group_linear_id();
    if (row >= outer_size)
      return;
    int sg_lid = static_cast<int>(sg.get_local_linear_id());
    int num_vecs = dim_size / kVec;
    const Pack16* in_row =
        reinterpret_cast<const Pack16*>(in_ptr + row * dim_size);
    int v0 = sg_lid;
    int v1 = sg_lid + 32;
    Pack16 p0{}, p1{};
    if (v0 < num_vecs)
      p0 = in_row[v0];
    if (v1 < num_vecs)
      p1 = in_row[v1];

    accscalar_t rf0[kVec], rf1[kVec];
    accscalar_t max_v = smx_neg_inf<accscalar_t>();
    if (v0 < num_vecs) {
#pragma unroll
      for (int k = 0; k < kVec; ++k) {
        rf0[k] = static_cast<accscalar_t>(p0.v[k]);
        max_v = smx_max_op(max_v, rf0[k]);
      }
    }
    if (v1 < num_vecs) {
#pragma unroll
      for (int k = 0; k < kVec; ++k) {
        rf1[k] = static_cast<accscalar_t>(p1.v[k]);
        max_v = smx_max_op(max_v, rf1[k]);
      }
    }
    max_v = sg_reduce_max_nan(sg, max_v);
    accscalar_t sum_v = accscalar_t(0);
    if (v0 < num_vecs) {
#pragma unroll
      for (int k = 0; k < kVec; ++k) {
        rf0[k] = smx_exp_diff(rf0[k], max_v);
        sum_v += rf0[k];
      }
    }
    if (v1 < num_vecs) {
#pragma unroll
      for (int k = 0; k < kVec; ++k) {
        rf1[k] = smx_exp_diff(rf1[k], max_v);
        sum_v += rf1[k];
      }
    }
    sum_v = sycl::reduce_over_group(sg, sum_v, sycl::plus<accscalar_t>());
    accscalar_t inv_s = smx_inv_sum(sum_v);
    outscalar_t* out_row = out_ptr + row * dim_size;
    if (v0 < num_vecs)
      store_norm_vec16<outscalar_t, accscalar_t, kVec>(
          out_row + v0 * kVec, rf0, inv_s);
    if (v1 < num_vecs)
      store_norm_vec16<outscalar_t, accscalar_t, kVec>(
          out_row + v1 * kVec, rf1, inv_s);
  }
};

// Regime 3a-8B: 1-Subgroup Hoisted 2x8B Vector Softmax (0 SLM, 0 barriers;
// volo_fp16_196)
template <typename scalar_t>
struct SmxFwdSGVec8BKernel {
  using Pack8 = AlignedPack<scalar_t, 4>;
  const scalar_t* in_ptr;
  scalar_t* out_ptr;
  int64_t outer_size;
  int dim_size;
  int rows_per_wg;

  SYCL_REQD_SUB_GROUP_SIZE(32) void operator()(sycl::nd_item<1> item) const {
    auto sg = item.get_sub_group();
    int64_t row =
        int64_t(item.get_group(0)) * rows_per_wg + sg.get_group_linear_id();
    if (row >= outer_size)
      return;
    int sg_lid = static_cast<int>(sg.get_local_linear_id());
    int num_vecs = dim_size >> 2;
    const Pack8* in_row =
        reinterpret_cast<const Pack8*>(in_ptr + row * dim_size);
    int v0 = sg_lid, v1 = sg_lid + 32;
    Pack8 p0{}, p1{};
    if (v0 < num_vecs)
      p0 = in_row[v0];
    if (v1 < num_vecs)
      p1 = in_row[v1];

    float rf0[4], rf1[4];
    float max_v = smx_neg_inf<float>();
    if (v0 < num_vecs) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        rf0[k] = static_cast<float>(p0.v[k]);
        max_v = smx_max_op(max_v, rf0[k]);
      }
    }
    if (v1 < num_vecs) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        rf1[k] = static_cast<float>(p1.v[k]);
        max_v = smx_max_op(max_v, rf1[k]);
      }
    }
    max_v = sg_reduce_max_nan(sg, max_v);
    float sum_v = 0.0f;
    if (v0 < num_vecs) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        rf0[k] = smx_exp_diff(rf0[k], max_v);
        sum_v += rf0[k];
      }
    }
    if (v1 < num_vecs) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        rf1[k] = smx_exp_diff(rf1[k], max_v);
        sum_v += rf1[k];
      }
    }
    sum_v = sycl::reduce_over_group(sg, sum_v, sycl::plus<float>());
    float inv_s = smx_inv_sum(sum_v);
    Pack8* out_row = reinterpret_cast<Pack8*>(out_ptr + row * dim_size);
    if (v0 < num_vecs) {
      Pack8 o0;
#pragma unroll
      for (int k = 0; k < 4; ++k)
        o0.v[k] = static_cast<scalar_t>(rf0[k] * inv_s);
      out_row[v0] = o0;
    }
    if (v1 < num_vecs) {
      Pack8 o1;
#pragma unroll
      for (int k = 0; k < 4; ++k)
        o1.v[k] = static_cast<scalar_t>(rf1[k] * inv_s);
      out_row[v1] = o1;
    }
  }
};

// Regime 3b-short: 64-Row kWG=128 (2 lanes/row) SLM uint4 Tile-Coalesced Very
// Short Odd D (D<=16 FP16/BF16)
template <typename scalar_t, int kMaxS>
struct SmxFwdSLMMultiRowShortKernel : public __SYCL_KER_CONFIG_CONVENTION__ {
  using Pack16 = AlignedPack<scalar_t, 8>;
  const scalar_t* in_ptr;
  scalar_t* out_ptr;
  int64_t outer_size;
  int dim_size;
  sycl_local_acc_t<Pack16, 1> slm_v_;

  SYCL_REQD_SUB_GROUP_SIZE(32) void operator()(sycl::nd_item<1> item) const {
    auto sg = item.get_sub_group();
    int sg_id = static_cast<int>(sg.get_group_linear_id());
    int sg_lid = static_cast<int>(sg.get_local_linear_id());
    int lid = sg_id * 32 + sg_lid;
    int64_t row_base = int64_t(item.get_group(0)) * 64;
    int r = sg_id * 16 + (sg_lid >> 1);
    int lane_c = sg_lid & 1;

    if (row_base + 64 <= outer_size) {
      int num_vecs = 8 * dim_size; // <= 128 for dim_size <= 16
      const Pack16* in_v =
          reinterpret_cast<const Pack16*>(in_ptr + row_base * dim_size);
      if (lid < num_vecs)
        slm_v_[lid] = in_v[lid];
      sycl::group_barrier(item.get_group());

      scalar_t* row_s = reinterpret_cast<scalar_t*>(&slm_v_[0]) + r * dim_size;
      float rf[kMaxS];
      float max_v = smx_neg_inf<float>();
#pragma unroll
      for (int s = 0; s < kMaxS; ++s) {
        int c = lane_c + s * 2;
        if (c < dim_size) {
          rf[s] = static_cast<float>(row_s[c]);
          max_v = smx_max_op(max_v, rf[s]);
        }
      }
      max_v = smx_max_op(max_v, sycl::permute_group_by_xor(sg, max_v, 1));
      float sum_v = 0.0f;
#pragma unroll
      for (int s = 0; s < kMaxS; ++s) {
        int c = lane_c + s * 2;
        if (c < dim_size) {
          rf[s] = smx_exp_diff(rf[s], max_v);
          sum_v += rf[s];
        }
      }
      sum_v += sycl::permute_group_by_xor(sg, sum_v, 1);
      float inv_s = smx_inv_sum(sum_v);
#pragma unroll
      for (int s = 0; s < kMaxS; ++s) {
        int c = lane_c + s * 2;
        if (c < dim_size)
          row_s[c] = static_cast<scalar_t>(rf[s] * inv_s);
      }
      sycl::group_barrier(item.get_group());
      Pack16* out_v = reinterpret_cast<Pack16*>(out_ptr + row_base * dim_size);
      if (lid < num_vecs)
        out_v[lid] = slm_v_[lid];
    } else {
      int64_t row = row_base + r;
      bool valid = (row < outer_size);
      float rf[kMaxS];
      float max_v = valid ? smx_neg_inf<float>() : 0.0f;
      if (valid) {
        const scalar_t* in_r = in_ptr + row * dim_size;
        for (int s = 0; s < kMaxS; ++s) {
          int c = lane_c + s * 2;
          if (c < dim_size) {
            rf[s] = static_cast<float>(in_r[c]);
            max_v = smx_max_op(max_v, rf[s]);
          }
        }
      }
      max_v = smx_max_op(max_v, sycl::permute_group_by_xor(sg, max_v, 1));
      float sum_v = valid ? 0.0f : 1.0f;
      if (valid) {
        for (int s = 0; s < kMaxS; ++s) {
          int c = lane_c + s * 2;
          if (c < dim_size) {
            rf[s] = smx_exp_diff(rf[s], max_v);
            sum_v += rf[s];
          }
        }
      }
      sum_v += sycl::permute_group_by_xor(sg, sum_v, 1);
      if (valid) {
        float inv_s = smx_inv_sum(sum_v);
        scalar_t* out_r = out_ptr + row * dim_size;
        for (int s = 0; s < kMaxS; ++s) {
          int c = lane_c + s * 2;
          if (c < dim_size)
            out_r[c] = static_cast<scalar_t>(rf[s] * inv_s);
        }
      }
    }
  }

  void sycl_ker_config_convention(sycl::handler& cgh) {
    slm_v_ = sycl_local_acc_t<Pack16, 1>(sycl::range<1>{128}, cgh);
  }
};

// Regime 3b: 64-Row kWG=512 SLM uint4 Tile-Coalesced Odd Short-D (17 <= D <= 63
// FP16/BF16; swin_fp16_49)
template <typename scalar_t, int kMaxS>
struct SmxFwdSLMMultiRow64Kernel : public __SYCL_KER_CONFIG_CONVENTION__ {
  using Pack16 = AlignedPack<scalar_t, 8>;
  const scalar_t* in_ptr;
  scalar_t* out_ptr;
  int64_t outer_size;
  int dim_size;
  sycl_local_acc_t<Pack16, 1> slm_v_;

  SYCL_REQD_SUB_GROUP_SIZE(32) void operator()(sycl::nd_item<1> item) const {
    auto sg = item.get_sub_group();
    int sg_id = static_cast<int>(sg.get_group_linear_id());
    int sg_lid = static_cast<int>(sg.get_local_linear_id());
    int lid = sg_id * 32 + sg_lid;
    int64_t row_base = int64_t(item.get_group(0)) * 64;
    int r = sg_id * 4 + (sg_lid >> 3);
    int lane_c = sg_lid & 7;

    if (row_base + 64 <= outer_size) {
      int num_vecs = 8 * dim_size;
      const Pack16* in_v =
          reinterpret_cast<const Pack16*>(in_ptr + row_base * dim_size);
      if (lid < num_vecs)
        slm_v_[lid] = in_v[lid];
      sycl::group_barrier(item.get_group());

      scalar_t* row_s = reinterpret_cast<scalar_t*>(&slm_v_[0]) + r * dim_size;
      float rf[kMaxS];
      float max_v = smx_neg_inf<float>();
#pragma unroll
      for (int s = 0; s < kMaxS; ++s) {
        int c = lane_c + s * 8;
        if (c < dim_size) {
          rf[s] = static_cast<float>(row_s[c]);
          max_v = smx_max_op(max_v, rf[s]);
        }
      }
#pragma unroll
      for (int m = 1; m <= 4; m <<= 1)
        max_v = smx_max_op(max_v, sycl::permute_group_by_xor(sg, max_v, m));
      float sum_v = 0.0f;
#pragma unroll
      for (int s = 0; s < kMaxS; ++s) {
        int c = lane_c + s * 8;
        if (c < dim_size) {
          rf[s] = smx_exp_diff(rf[s], max_v);
          sum_v += rf[s];
        }
      }
#pragma unroll
      for (int m = 1; m <= 4; m <<= 1)
        sum_v += sycl::permute_group_by_xor(sg, sum_v, m);
      float inv_s = smx_inv_sum(sum_v);
#pragma unroll
      for (int s = 0; s < kMaxS; ++s) {
        int c = lane_c + s * 8;
        if (c < dim_size)
          row_s[c] = static_cast<scalar_t>(rf[s] * inv_s);
      }
      sycl::group_barrier(item.get_group());
      Pack16* out_v = reinterpret_cast<Pack16*>(out_ptr + row_base * dim_size);
      if (lid < num_vecs)
        out_v[lid] = slm_v_[lid];
    } else {
      int64_t row = row_base + r;
      bool valid = (row < outer_size);
      float rf[kMaxS];
      float max_v = valid ? smx_neg_inf<float>() : 0.0f;
      if (valid) {
        const scalar_t* in_r = in_ptr + row * dim_size;
        for (int s = 0; s < kMaxS; ++s) {
          int c = lane_c + s * 8;
          if (c < dim_size) {
            rf[s] = static_cast<float>(in_r[c]);
            max_v = smx_max_op(max_v, rf[s]);
          }
        }
      }
      for (int m = 1; m <= 4; m <<= 1)
        max_v = smx_max_op(max_v, sycl::permute_group_by_xor(sg, max_v, m));
      float sum_v = valid ? 0.0f : 1.0f;
      if (valid) {
        for (int s = 0; s < kMaxS; ++s) {
          int c = lane_c + s * 8;
          if (c < dim_size) {
            rf[s] = smx_exp_diff(rf[s], max_v);
            sum_v += rf[s];
          }
        }
      }
      for (int m = 1; m <= 4; m <<= 1)
        sum_v += sycl::permute_group_by_xor(sg, sum_v, m);
      if (valid) {
        float inv_s = smx_inv_sum(sum_v);
        scalar_t* out_r = out_ptr + row * dim_size;
        for (int s = 0; s < kMaxS; ++s) {
          int c = lane_c + s * 8;
          if (c < dim_size)
            out_r[c] = static_cast<scalar_t>(rf[s] * inv_s);
        }
      }
    }
  }

  void sycl_ker_config_convention(sycl::handler& cgh) {
    slm_v_ = sycl_local_acc_t<Pack16, 1>(sycl::range<1>{512}, cgh);
  }
};

// Regime 3c: 32-Row kWG=512 SLM uint4 Tile-Coalesced Medium-D (64 < D <= 256;
// volo_196, tnt_197)
template <typename scalar_t>
struct SmxFwdSLMMultiRow32Kernel : public __SYCL_KER_CONFIG_CONVENTION__ {
  using Pack16 = AlignedPack<scalar_t, 8>;
  using Pack8 = AlignedPack<scalar_t, 4>;
  const scalar_t* in_ptr;
  scalar_t* out_ptr;
  int64_t outer_size;
  int dim_size;
  sycl_local_acc_t<Pack16, 1> slm_v_;

  SYCL_REQD_SUB_GROUP_SIZE(32) void operator()(sycl::nd_item<1> item) const {
    auto sg = item.get_sub_group();
    int sg_id = static_cast<int>(sg.get_group_linear_id());
    int sg_lid = static_cast<int>(sg.get_local_linear_id());
    int lid = sg_id * 32 + sg_lid;
    int64_t row_base = int64_t(item.get_group(0)) * 32;

    if (row_base + 32 <= outer_size) {
      int num_vecs = 4 * dim_size;
      const Pack16* in_v =
          reinterpret_cast<const Pack16*>(in_ptr + row_base * dim_size);
      if (lid < num_vecs)
        slm_v_[lid] = in_v[lid];
      if (lid + 512 < num_vecs)
        slm_v_[lid + 512] = in_v[lid + 512];
      sycl::group_barrier(item.get_group());
      scalar_t* slm_s = reinterpret_cast<scalar_t*>(&slm_v_[0]);

      if ((dim_size & 3) == 0) {
        int num_v8 = dim_size >> 2;
        int v0 = sg_lid, v1 = sg_lid + 32;
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
          Pack8* row_v8 =
              reinterpret_cast<Pack8*>(slm_s + (sg_id + pass * 16) * dim_size);
          Pack8 p0{}, p1{};
          if (v0 < num_v8)
            p0 = row_v8[v0];
          if (v1 < num_v8)
            p1 = row_v8[v1];
          float rf0[4], rf1[4], max_v = smx_neg_inf<float>(), sum_v = 0.0f;
          if (v0 < num_v8) {
            for (int k = 0; k < 4; ++k) {
              rf0[k] = static_cast<float>(p0.v[k]);
              max_v = smx_max_op(max_v, rf0[k]);
            }
          }
          if (v1 < num_v8) {
            for (int k = 0; k < 4; ++k) {
              rf1[k] = static_cast<float>(p1.v[k]);
              max_v = smx_max_op(max_v, rf1[k]);
            }
          }
          max_v = sg_reduce_max_nan(sg, max_v);
          if (v0 < num_v8) {
            for (int k = 0; k < 4; ++k) {
              rf0[k] = smx_exp_diff(rf0[k], max_v);
              sum_v += rf0[k];
            }
          }
          if (v1 < num_v8) {
            for (int k = 0; k < 4; ++k) {
              rf1[k] = smx_exp_diff(rf1[k], max_v);
              sum_v += rf1[k];
            }
          }
          sum_v = sycl::reduce_over_group(sg, sum_v, sycl::plus<float>());
          float inv_s = smx_inv_sum(sum_v);
          if (v0 < num_v8) {
            Pack8 o0;
            for (int k = 0; k < 4; ++k)
              o0.v[k] = static_cast<scalar_t>(rf0[k] * inv_s);
            row_v8[v0] = o0;
          }
          if (v1 < num_v8) {
            Pack8 o1;
            for (int k = 0; k < 4; ++k)
              o1.v[k] = static_cast<scalar_t>(rf1[k] * inv_s);
            row_v8[v1] = o1;
          }
        }
      } else {
        for (int pass = 0; pass < 2; ++pass) {
          scalar_t* row_s = slm_s + (sg_id + pass * 16) * dim_size;
          float rf[8], max_v = smx_neg_inf<float>(), sum_v = 0.0f;
#pragma unroll
          for (int s = 0; s < 8; ++s) {
            int c = sg_lid + s * 32;
            if (c < dim_size) {
              rf[s] = static_cast<float>(row_s[c]);
              max_v = smx_max_op(max_v, rf[s]);
            }
          }
          max_v = sg_reduce_max_nan(sg, max_v);
#pragma unroll
          for (int s = 0; s < 8; ++s) {
            int c = sg_lid + s * 32;
            if (c < dim_size) {
              rf[s] = smx_exp_diff(rf[s], max_v);
              sum_v += rf[s];
            }
          }
          sum_v = sycl::reduce_over_group(sg, sum_v, sycl::plus<float>());
          float inv_s = smx_inv_sum(sum_v);
#pragma unroll
          for (int s = 0; s < 8; ++s) {
            int c = sg_lid + s * 32;
            if (c < dim_size)
              row_s[c] = static_cast<scalar_t>(rf[s] * inv_s);
          }
        }
      }
      sycl::group_barrier(item.get_group());
      Pack16* out_v = reinterpret_cast<Pack16*>(out_ptr + row_base * dim_size);
      if (lid < num_vecs)
        out_v[lid] = slm_v_[lid];
      if (lid + 512 < num_vecs)
        out_v[lid + 512] = slm_v_[lid + 512];
    } else {
      for (int pass = 0; pass < 2; ++pass) {
        int64_t row = row_base + sg_id + pass * 16;
        if (row >= outer_size)
          continue;
        const scalar_t* in_r = in_ptr + row * dim_size;
        float rf[8], max_v = smx_neg_inf<float>(), sum_v = 0.0f;
        for (int s = 0; s < 8; ++s) {
          int c = sg_lid + s * 32;
          if (c < dim_size) {
            rf[s] = static_cast<float>(in_r[c]);
            max_v = smx_max_op(max_v, rf[s]);
          }
        }
        max_v = sg_reduce_max_nan(sg, max_v);
        for (int s = 0; s < 8; ++s) {
          int c = sg_lid + s * 32;
          if (c < dim_size) {
            rf[s] = smx_exp_diff(rf[s], max_v);
            sum_v += rf[s];
          }
        }
        sum_v = sycl::reduce_over_group(sg, sum_v, sycl::plus<float>());
        float inv_s = smx_inv_sum(sum_v);
        scalar_t* out_r = out_ptr + row * dim_size;
        for (int s = 0; s < 8; ++s) {
          int c = sg_lid + s * 32;
          if (c < dim_size)
            out_r[c] = static_cast<scalar_t>(rf[s] * inv_s);
        }
      }
    }
  }

  void sycl_ker_config_convention(sycl::handler& cgh) {
    slm_v_ = sycl_local_acc_t<Pack16, 1>(sycl::range<1>{1024}, cgh);
  }
};

// Regime 4: Multi-SG Hoisted 2x16B Roofline Kernel (2 SLM barriers, 1 exp/elem;
// hf_t5_fp32_2048)
template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    int kCols,
    int kRowsPerWG>
struct SmxFwdWGAligned2VecKernel : public __SYCL_KER_CONFIG_CONVENTION__ {
  static constexpr int kVec = 16 / sizeof(inscalar_t);
  static constexpr int kSGsPerRow = kCols / 32;
  using Pack16 = AlignedPack<inscalar_t, kVec>;
  const inscalar_t* in_ptr;
  outscalar_t* out_ptr;
  int64_t outer_size;
  int dim_size;
  sycl_local_acc_t<accscalar_t, 1> slm_max_;
  sycl_local_acc_t<accscalar_t, 1> slm_sum_;

  SYCL_REQD_SUB_GROUP_SIZE(32) void operator()(sycl::nd_item<1> item) const {
    auto sg = item.get_sub_group();
    int sg_id = static_cast<int>(sg.get_group_linear_id());
    int sg_lid = static_cast<int>(sg.get_local_linear_id());
    int lid = sg_id * 32 + sg_lid;
    int lid_row = (kRowsPerWG == 1) ? 0 : (lid / kCols);
    int lid_col = (kRowsPerWG == 1) ? lid : (lid & (kCols - 1));
    int sg_in_row = lid_col >> 5;
    int64_t row = int64_t(item.get_group(0)) * kRowsPerWG + lid_row;
    bool valid = (row < outer_size);
    int num_vecs = dim_size / kVec;
    int v0 = lid_col, v1 = lid_col + kCols;

    Pack16 p0{}, p1{};
    if (valid) {
      const Pack16* in_row =
          reinterpret_cast<const Pack16*>(in_ptr + row * dim_size);
      if (v0 < num_vecs)
        p0 = in_row[v0];
      if (v1 < num_vecs)
        p1 = in_row[v1];
    }

    accscalar_t rf0[kVec], rf1[kVec];
    accscalar_t max_v = smx_neg_inf<accscalar_t>();
    if (valid && v0 < num_vecs) {
#pragma unroll
      for (int k = 0; k < kVec; ++k) {
        rf0[k] = static_cast<accscalar_t>(p0.v[k]);
        max_v = smx_max_op(max_v, rf0[k]);
      }
    }
    if (valid && v1 < num_vecs) {
#pragma unroll
      for (int k = 0; k < kVec; ++k) {
        rf1[k] = static_cast<accscalar_t>(p1.v[k]);
        max_v = smx_max_op(max_v, rf1[k]);
      }
    }
    max_v = sg_reduce_max_nan(sg, max_v);
    if (sg_lid == 0)
      slm_max_[lid_row * kSGsPerRow + sg_in_row] = max_v;
    sycl::group_barrier(item.get_group());

    accscalar_t row_max = smx_neg_inf<accscalar_t>();
#pragma unroll
    for (int s = 0; s < kSGsPerRow; ++s)
      row_max = smx_max_op(row_max, slm_max_[lid_row * kSGsPerRow + s]);

    accscalar_t sum_v = accscalar_t(0);
    if (valid && v0 < num_vecs) {
#pragma unroll
      for (int k = 0; k < kVec; ++k) {
        rf0[k] = smx_exp_diff(rf0[k], row_max);
        sum_v += rf0[k];
      }
    }
    if (valid && v1 < num_vecs) {
#pragma unroll
      for (int k = 0; k < kVec; ++k) {
        rf1[k] = smx_exp_diff(rf1[k], row_max);
        sum_v += rf1[k];
      }
    }
    sum_v = sycl::reduce_over_group(sg, sum_v, sycl::plus<accscalar_t>());
    if (sg_lid == 0)
      slm_sum_[lid_row * kSGsPerRow + sg_in_row] = sum_v;
    sycl::group_barrier(item.get_group());

    accscalar_t row_sum = accscalar_t(0);
#pragma unroll
    for (int s = 0; s < kSGsPerRow; ++s)
      row_sum += slm_sum_[lid_row * kSGsPerRow + s];

    if (valid) {
      accscalar_t inv_s = smx_inv_sum(row_sum);
      outscalar_t* out_row = out_ptr + row * dim_size;
      if (v0 < num_vecs)
        store_norm_vec16<outscalar_t, accscalar_t, kVec>(
            out_row + v0 * kVec, rf0, inv_s);
      if (v1 < num_vecs)
        store_norm_vec16<outscalar_t, accscalar_t, kVec>(
            out_row + v1 * kVec, rf1, inv_s);
    }
  }

  void sycl_ker_config_convention(sycl::handler& cgh) {
    slm_max_ = sycl_local_acc_t<accscalar_t, 1>(
        sycl::range<1>{kRowsPerWG * kSGsPerRow}, cgh);
    slm_sum_ = sycl_local_acc_t<accscalar_t, 1>(
        sycl::range<1>{kRowsPerWG * kSGsPerRow}, cgh);
  }
};

// Regime 4b: 1-Pass Hoisted 16B-Peeled Contiguous Subgroup Kernel (0 SLM, 0
// barriers; arbitrary D<=1024 FP32 / D<=2048 FP16)
template <typename scalar_t, typename accscalar_t, int kMaxVecs>
struct SmxFwdContigPeeledSGKernel {
  static constexpr int kVec = 16 / sizeof(scalar_t);
  using Pack16 = AlignedPack<scalar_t, kVec>;
  const scalar_t* in_ptr;
  scalar_t* out_ptr;
  int64_t outer_size;
  int dim_size;
  int rows_per_wg;

  SYCL_REQD_SUB_GROUP_SIZE(32) void operator()(sycl::nd_item<1> item) const {
    auto sg = item.get_sub_group();
    int64_t row =
        int64_t(item.get_group(0)) * rows_per_wg + sg.get_group_linear_id();
    if (row >= outer_size)
      return;
    int sg_lid = static_cast<int>(sg.get_local_linear_id());
    int64_t row_off = row * dim_size;
    const scalar_t* in_row = in_ptr + row_off;
    scalar_t* out_row = out_ptr + row_off;

    int mis = static_cast<int>(row_off & (kVec - 1));
    int peel = (mis == 0) ? 0 : (kVec - mis);
    if (peel > dim_size)
      peel = dim_size;
    int num_vecs = (dim_size - peel) / kVec;
    int tail_start = peel + num_vecs * kVec;
    int tail = dim_size - tail_start;

    accscalar_t head_rf[kVec], tail_rf[kVec];
    accscalar_t rf[kMaxVecs][kVec];
    accscalar_t max_v = smx_neg_inf<accscalar_t>();

    if (sg_lid == 0) {
      for (int c = 0; c < peel; ++c) {
        head_rf[c] = static_cast<accscalar_t>(in_row[c]);
        max_v = smx_max_op(max_v, head_rf[c]);
      }
      for (int c = 0; c < tail; ++c) {
        tail_rf[c] = static_cast<accscalar_t>(in_row[tail_start + c]);
        max_v = smx_max_op(max_v, tail_rf[c]);
      }
    }
    const Pack16* in_v = reinterpret_cast<const Pack16*>(in_row + peel);
#pragma unroll
    for (int s = 0; s < kMaxVecs; ++s) {
      int v = sg_lid + s * 32;
      if (v < num_vecs) {
        Pack16 p = in_v[v];
#pragma unroll
        for (int k = 0; k < kVec; ++k) {
          rf[s][k] = static_cast<accscalar_t>(p.v[k]);
          max_v = smx_max_op(max_v, rf[s][k]);
        }
      }
    }
    max_v = sg_reduce_max_nan(sg, max_v);

    accscalar_t sum_v = accscalar_t(0);
    if (sg_lid == 0) {
      for (int c = 0; c < peel; ++c) {
        head_rf[c] = smx_exp_diff(head_rf[c], max_v);
        sum_v += head_rf[c];
      }
      for (int c = 0; c < tail; ++c) {
        tail_rf[c] = smx_exp_diff(tail_rf[c], max_v);
        sum_v += tail_rf[c];
      }
    }
#pragma unroll
    for (int s = 0; s < kMaxVecs; ++s) {
      int v = sg_lid + s * 32;
      if (v < num_vecs) {
#pragma unroll
        for (int k = 0; k < kVec; ++k) {
          rf[s][k] = smx_exp_diff(rf[s][k], max_v);
          sum_v += rf[s][k];
        }
      }
    }
    sum_v = sycl::reduce_over_group(sg, sum_v, sycl::plus<accscalar_t>());
    accscalar_t inv_s = smx_inv_sum(sum_v);

    scalar_t* out_al = out_row + peel;
#pragma unroll
    for (int s = 0; s < kMaxVecs; ++s) {
      int v = sg_lid + s * 32;
      if (v < num_vecs)
        store_norm_vec16<scalar_t, accscalar_t, kVec>(
            out_al + v * kVec, rf[s], inv_s);
    }
    if (sg_lid == 0) {
      for (int c = 0; c < peel; ++c)
        out_row[c] = static_cast<scalar_t>(head_rf[c] * inv_s);
      for (int c = 0; c < tail; ++c)
        out_row[tail_start + c] = static_cast<scalar_t>(tail_rf[c] * inv_s);
    }
  }
};

// Regime 4c: 1-Pass Hoisted 16B-Peeled Contiguous Workgroup Kernel (arbitrary
// D<=4096 FP32; cm3leon_1533)
template <typename scalar_t, typename accscalar_t, int kWG, int kMaxVecs>
struct SmxFwdContigPeeledWGKernel : public __SYCL_KER_CONFIG_CONVENTION__ {
  static constexpr int kVec = 16 / sizeof(scalar_t);
  static constexpr int kSGs = kWG / 32;
  using Pack16 = AlignedPack<scalar_t, kVec>;
  const scalar_t* in_ptr;
  scalar_t* out_ptr;
  int dim_size;
  sycl_local_acc_t<accscalar_t, 1> slm_max_;
  sycl_local_acc_t<accscalar_t, 1> slm_sum_;

  SYCL_REQD_SUB_GROUP_SIZE(32) void operator()(sycl::nd_item<1> item) const {
    auto sg = item.get_sub_group();
    int sg_id = static_cast<int>(sg.get_group_linear_id());
    int sg_lid = static_cast<int>(sg.get_local_linear_id());
    int lid = sg_id * 32 + sg_lid;
    int64_t row = int64_t(item.get_group(0));
    int64_t row_off = row * dim_size;
    const scalar_t* in_row = in_ptr + row_off;
    scalar_t* out_row = out_ptr + row_off;

    int mis = static_cast<int>(row_off & (kVec - 1));
    int peel = (mis == 0) ? 0 : (kVec - mis);
    if (peel > dim_size)
      peel = dim_size;
    int num_vecs = (dim_size - peel) / kVec;
    int tail_start = peel + num_vecs * kVec;
    int tail = dim_size - tail_start;

    accscalar_t head_rf[kVec], tail_rf[kVec];
    accscalar_t rf[kMaxVecs][kVec];
    accscalar_t max_v = smx_neg_inf<accscalar_t>();

    if (lid == 0) {
      for (int c = 0; c < peel; ++c) {
        head_rf[c] = static_cast<accscalar_t>(in_row[c]);
        max_v = smx_max_op(max_v, head_rf[c]);
      }
      for (int c = 0; c < tail; ++c) {
        tail_rf[c] = static_cast<accscalar_t>(in_row[tail_start + c]);
        max_v = smx_max_op(max_v, tail_rf[c]);
      }
    }
    const Pack16* in_v = reinterpret_cast<const Pack16*>(in_row + peel);
#pragma unroll
    for (int s = 0; s < kMaxVecs; ++s) {
      int v = lid + s * kWG;
      if (v < num_vecs) {
        Pack16 p = in_v[v];
#pragma unroll
        for (int k = 0; k < kVec; ++k) {
          rf[s][k] = static_cast<accscalar_t>(p.v[k]);
          max_v = smx_max_op(max_v, rf[s][k]);
        }
      }
    }
    max_v = sg_reduce_max_nan(sg, max_v);
    if (sg_lid == 0)
      slm_max_[sg_id] = max_v;
    sycl::group_barrier(item.get_group());

    accscalar_t row_max = smx_neg_inf<accscalar_t>();
#pragma unroll
    for (int s = 0; s < kSGs; ++s)
      row_max = smx_max_op(row_max, slm_max_[s]);

    accscalar_t sum_v = accscalar_t(0);
    if (lid == 0) {
      for (int c = 0; c < peel; ++c) {
        head_rf[c] = smx_exp_diff(head_rf[c], row_max);
        sum_v += head_rf[c];
      }
      for (int c = 0; c < tail; ++c) {
        tail_rf[c] = smx_exp_diff(tail_rf[c], row_max);
        sum_v += tail_rf[c];
      }
    }
#pragma unroll
    for (int s = 0; s < kMaxVecs; ++s) {
      int v = lid + s * kWG;
      if (v < num_vecs) {
#pragma unroll
        for (int k = 0; k < kVec; ++k) {
          rf[s][k] = smx_exp_diff(rf[s][k], row_max);
          sum_v += rf[s][k];
        }
      }
    }
    sum_v = sycl::reduce_over_group(sg, sum_v, sycl::plus<accscalar_t>());
    if (sg_lid == 0)
      slm_sum_[sg_id] = sum_v;
    sycl::group_barrier(item.get_group());

    accscalar_t row_sum = accscalar_t(0);
#pragma unroll
    for (int s = 0; s < kSGs; ++s)
      row_sum += slm_sum_[s];
    accscalar_t inv_s = smx_inv_sum(row_sum);

    scalar_t* out_al = out_row + peel;
#pragma unroll
    for (int s = 0; s < kMaxVecs; ++s) {
      int v = lid + s * kWG;
      if (v < num_vecs)
        store_norm_vec16<scalar_t, accscalar_t, kVec>(
            out_al + v * kVec, rf[s], inv_s);
    }
    if (lid == 0) {
      for (int c = 0; c < peel; ++c)
        out_row[c] = static_cast<scalar_t>(head_rf[c] * inv_s);
      for (int c = 0; c < tail; ++c)
        out_row[tail_start + c] = static_cast<scalar_t>(tail_rf[c] * inv_s);
    }
  }

  void sycl_ker_config_convention(sycl::handler& cgh) {
    slm_max_ = sycl_local_acc_t<accscalar_t, 1>(sycl::range<1>{kSGs}, cgh);
    slm_sum_ = sycl_local_acc_t<accscalar_t, 1>(sycl::range<1>{kSGs}, cgh);
  }
};

// Regime 5a-sub: Zero-Copy Outer-Strided Sub-Row Subgroup Kernel (D<=64, 0 SLM,
// 0 barriers; volo 5D permuted D=9)
template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    int kLanesPerRow,
    int kMaxPerLane>
struct SmxFwdOuterStridedSubRowKernel {
  const inscalar_t* in_ptr;
  outscalar_t* out_ptr;
  int64_t outer_size;
  int dim_size;
  OuterStrideDesc outer_desc;

  SYCL_REQD_SUB_GROUP_SIZE(32) void operator()(sycl::nd_item<1> item) const {
    constexpr int kRowsPerWG = 256 / kLanesPerRow;
    auto sg = item.get_sub_group();
    int sg_id = static_cast<int>(sg.get_group_linear_id());
    int sg_lid = static_cast<int>(sg.get_local_linear_id());
    int lid = sg_id * 32 + sg_lid;
    int64_t row =
        int64_t(item.get_group(0)) * kRowsPerWG + (lid / kLanesPerRow);
    int lane_c = sg_lid & (kLanesPerRow - 1);
    bool valid = (row < outer_size);

    int64_t off = (valid && lane_c == 0) ? outer_desc.offset(row) : 0;
#pragma unroll
    for (int m = 1; m < kLanesPerRow; m <<= 1) {
      off |= sycl::permute_group_by_xor(sg, off, m);
    }

    accscalar_t rf[kMaxPerLane];
    accscalar_t max_v = valid ? smx_neg_inf<accscalar_t>() : accscalar_t(0);
    if (valid) {
      const inscalar_t* in_row = in_ptr + off;
#pragma unroll
      for (int s = 0; s < kMaxPerLane; ++s) {
        int c = lane_c + s * kLanesPerRow;
        if (c < dim_size) {
          rf[s] = static_cast<accscalar_t>(in_row[c]);
          max_v = smx_max_op(max_v, rf[s]);
        }
      }
    }
    if constexpr (kLanesPerRow >= 2)
      max_v = smx_max_op(max_v, sycl::permute_group_by_xor(sg, max_v, 1));
    if constexpr (kLanesPerRow >= 4)
      max_v = smx_max_op(max_v, sycl::permute_group_by_xor(sg, max_v, 2));
    if constexpr (kLanesPerRow >= 8)
      max_v = smx_max_op(max_v, sycl::permute_group_by_xor(sg, max_v, 4));
    if constexpr (kLanesPerRow >= 16)
      max_v = smx_max_op(max_v, sycl::permute_group_by_xor(sg, max_v, 8));

    accscalar_t sum_v = valid ? accscalar_t(0) : accscalar_t(1);
    if (valid) {
#pragma unroll
      for (int s = 0; s < kMaxPerLane; ++s) {
        int c = lane_c + s * kLanesPerRow;
        if (c < dim_size) {
          rf[s] = smx_exp_diff(rf[s], max_v);
          sum_v += rf[s];
        }
      }
    }
    if constexpr (kLanesPerRow >= 2)
      sum_v += sycl::permute_group_by_xor(sg, sum_v, 1);
    if constexpr (kLanesPerRow >= 4)
      sum_v += sycl::permute_group_by_xor(sg, sum_v, 2);
    if constexpr (kLanesPerRow >= 8)
      sum_v += sycl::permute_group_by_xor(sg, sum_v, 4);
    if constexpr (kLanesPerRow >= 16)
      sum_v += sycl::permute_group_by_xor(sg, sum_v, 8);

    if (valid) {
      accscalar_t inv_s = smx_inv_sum(sum_v);
      outscalar_t* out_row = out_ptr + row * dim_size;
#pragma unroll
      for (int s = 0; s < kMaxPerLane; ++s) {
        int c = lane_c + s * kLanesPerRow;
        if (c < dim_size)
          out_row[c] = static_cast<outscalar_t>(rf[s] * inv_s);
      }
    }
  }
};

// Regime 5a: Zero-Copy Outer-Strided & Unaligned Subgroup Kernel (D<=576, 0
// SLM, 0 barriers)
template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    int kMaxPerLane,
    int kRowsPerWG>
struct SmxFwdOuterStridedSGKernel {
  const inscalar_t* in_ptr;
  outscalar_t* out_ptr;
  int64_t outer_size;
  int dim_size;
  OuterStrideDesc outer_desc;

  SYCL_REQD_SUB_GROUP_SIZE(32) void operator()(sycl::nd_item<1> item) const {
    auto sg = item.get_sub_group();
    int64_t row =
        int64_t(item.get_group(0)) * kRowsPerWG + sg.get_group_linear_id();
    if (row >= outer_size)
      return;
    int sg_lid = static_cast<int>(sg.get_local_linear_id());
    int64_t off = (sg_lid == 0) ? outer_desc.offset(row) : 0;
    off = sycl::select_from_group(sg, off, 0);
    const inscalar_t* in_row = in_ptr + off;
    accscalar_t rf[kMaxPerLane], max_v = smx_neg_inf<accscalar_t>(),
                                 sum_v = accscalar_t(0);
#pragma unroll
    for (int s = 0; s < kMaxPerLane; ++s) {
      int c = sg_lid + s * 32;
      if (c < dim_size) {
        rf[s] = static_cast<accscalar_t>(in_row[c]);
        max_v = smx_max_op(max_v, rf[s]);
      }
    }
    max_v = sg_reduce_max_nan(sg, max_v);
#pragma unroll
    for (int s = 0; s < kMaxPerLane; ++s) {
      int c = sg_lid + s * 32;
      if (c < dim_size) {
        rf[s] = smx_exp_diff(rf[s], max_v);
        sum_v += rf[s];
      }
    }
    sum_v = sycl::reduce_over_group(sg, sum_v, sycl::plus<accscalar_t>());
    accscalar_t inv_s = smx_inv_sum(sum_v);
    outscalar_t* out_row = out_ptr + row * dim_size;
#pragma unroll
    for (int s = 0; s < kMaxPerLane; ++s) {
      int c = sg_lid + s * 32;
      if (c < dim_size)
        out_row[c] = static_cast<outscalar_t>(rf[s] * inv_s);
    }
  }
};

// Regime 5b: Zero-Copy Outer-Strided & Odd Medium/Large 1-Pass WG Kernel
// (D<=4096; cm3leon_1533)
template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    int kWG,
    int kMaxPerLane>
struct SmxFwdOuterStridedWGKernel : public __SYCL_KER_CONFIG_CONVENTION__ {
  static constexpr int kSGs = kWG / 32;
  const inscalar_t* in_ptr;
  outscalar_t* out_ptr;
  int dim_size;
  OuterStrideDesc outer_desc;
  sycl_local_acc_t<accscalar_t, 1> slm_max_;
  sycl_local_acc_t<accscalar_t, 1> slm_sum_;

  SYCL_REQD_SUB_GROUP_SIZE(32) void operator()(sycl::nd_item<1> item) const {
    auto sg = item.get_sub_group();
    int sg_id = static_cast<int>(sg.get_group_linear_id());
    int sg_lid = static_cast<int>(sg.get_local_linear_id());
    int lid = sg_id * 32 + sg_lid;
    int64_t row = int64_t(item.get_group(0));
    int64_t off = (sg_lid == 0) ? outer_desc.offset(row) : 0;
    off = sycl::select_from_group(sg, off, 0);
    const inscalar_t* in_row = in_ptr + off;
    accscalar_t rf[kMaxPerLane], max_v = smx_neg_inf<accscalar_t>(),
                                 sum_v = accscalar_t(0);
#pragma unroll
    for (int s = 0; s < kMaxPerLane; ++s) {
      int c = lid + s * kWG;
      if (c < dim_size) {
        rf[s] = static_cast<accscalar_t>(in_row[c]);
        max_v = smx_max_op(max_v, rf[s]);
      }
    }
    max_v = sg_reduce_max_nan(sg, max_v);
    if (sg_lid == 0)
      slm_max_[sg_id] = max_v;
    sycl::group_barrier(item.get_group());
    accscalar_t row_max = smx_neg_inf<accscalar_t>();
#pragma unroll
    for (int s = 0; s < kSGs; ++s)
      row_max = smx_max_op(row_max, slm_max_[s]);
#pragma unroll
    for (int s = 0; s < kMaxPerLane; ++s) {
      int c = lid + s * kWG;
      if (c < dim_size) {
        rf[s] = smx_exp_diff(rf[s], row_max);
        sum_v += rf[s];
      }
    }
    sum_v = sycl::reduce_over_group(sg, sum_v, sycl::plus<accscalar_t>());
    if (sg_lid == 0)
      slm_sum_[sg_id] = sum_v;
    sycl::group_barrier(item.get_group());
    accscalar_t row_sum = accscalar_t(0);
#pragma unroll
    for (int s = 0; s < kSGs; ++s)
      row_sum += slm_sum_[s];
    accscalar_t inv_s = smx_inv_sum(row_sum);
    outscalar_t* out_row = out_ptr + row * dim_size;
#pragma unroll
    for (int s = 0; s < kMaxPerLane; ++s) {
      int c = lid + s * kWG;
      if (c < dim_size)
        out_row[c] = static_cast<outscalar_t>(rf[s] * inv_s);
    }
  }

  void sycl_ker_config_convention(sycl::handler& cgh) {
    slm_max_ = sycl_local_acc_t<accscalar_t, 1>(sycl::range<1>{kSGs}, cgh);
    slm_sum_ = sycl_local_acc_t<accscalar_t, 1>(sycl::range<1>{kSGs}, cgh);
  }
};

template <typename acc_t>
inline void online_update(acc_t& m, acc_t& s, acc_t x) {
  if (sycl::isnan(x) || x == smx_pos_inf<acc_t>() || sycl::isnan(m)) {
    m = smx_nan<acc_t>();
    s = smx_nan<acc_t>();
  } else if (x > m) {
    s = (s == acc_t(0)) ? acc_t(1) : (s * sycl::exp(m - x) + acc_t(1));
    m = x;
  } else if (sycl::isfinite(x)) {
    s += sycl::exp(x - m);
  }
}

template <typename acc_t>
inline void online_combine(acc_t& m1, acc_t& s1, acc_t m2, acc_t s2) {
  if (sycl::isnan(m1) || sycl::isnan(m2)) {
    m1 = smx_nan<acc_t>();
    s1 = smx_nan<acc_t>();
  } else if (s2 == acc_t(0)) {
    return;
  } else if (s1 == acc_t(0)) {
    m1 = m2;
    s1 = s2;
  } else if (m1 >= m2) {
    s1 += s2 * sycl::exp(m2 - m1);
  } else {
    s1 = s1 * sycl::exp(m1 - m2) + s2;
    m1 = m2;
  }
}

// Regime 5c: Persistent 2-Pass Vectorized Online Softmax for Very Wide Rows (D
// > 4096; 32005)
template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    bool is_same_dtype>
struct SmxFwdLargeRow2PassKernel : public __SYCL_KER_CONFIG_CONVENTION__ {
  static constexpr int kWG = 512;
  static constexpr int kSGs = kWG / 32;
  static constexpr int kVec = 16 / sizeof(inscalar_t);
  using Pack16In = AlignedPack<inscalar_t, kVec>;
  const inscalar_t* in_ptr;
  outscalar_t* out_ptr;
  int64_t outer_size;
  int64_t dim_size;
  OuterStrideDesc outer_desc;
  sycl_local_acc_t<accscalar_t, 1> slm_m_;
  sycl_local_acc_t<accscalar_t, 1> slm_s_;

  SYCL_REQD_SUB_GROUP_SIZE(32) void operator()(sycl::nd_item<1> item) const {
    auto sg = item.get_sub_group();
    int sg_id = static_cast<int>(sg.get_group_linear_id());
    int sg_lid = static_cast<int>(sg.get_local_linear_id());
    int lid = sg_id * 32 + sg_lid;
    int64_t num_groups = int64_t(item.get_group_range(0));

    for (int64_t row = int64_t(item.get_group(0)); row < outer_size;
         row += num_groups) {
      const inscalar_t* in_row = in_ptr + outer_desc.offset(row);
      outscalar_t* out_row = out_ptr + row * dim_size;
      uintptr_t mis = uintptr_t(in_row) & 15;
      int64_t peel = (mis == 0) ? 0 : ((16 - mis) / sizeof(inscalar_t));
      if (peel > dim_size || ((uintptr_t(in_row) % sizeof(inscalar_t)) != 0))
        peel = dim_size;
      int64_t vec_cnt = (dim_size - peel) / kVec;
      int64_t tail_start = peel + vec_cnt * kVec;

      accscalar_t m = smx_neg_inf<accscalar_t>(), s = accscalar_t(0);
      for (int64_t c = lid; c < peel; c += kWG)
        online_update(m, s, static_cast<accscalar_t>(in_row[c]));
      const Pack16In* in_v = reinterpret_cast<const Pack16In*>(in_row + peel);
      for (int64_t v = lid; v < vec_cnt; v += kWG) {
        Pack16In p = in_v[v];
#pragma unroll
        for (int k = 0; k < kVec; ++k)
          online_update(m, s, static_cast<accscalar_t>(p.v[k]));
      }
      for (int64_t c = tail_start + lid; c < dim_size; c += kWG)
        online_update(m, s, static_cast<accscalar_t>(in_row[c]));

#pragma unroll
      for (int mask = 16; mask >= 1; mask >>= 1) {
        accscalar_t om = sycl::permute_group_by_xor(sg, m, mask);
        accscalar_t os = sycl::permute_group_by_xor(sg, s, mask);
        online_combine(m, s, om, os);
      }
      if (sg_lid == 0) {
        slm_m_[sg_id] = m;
        slm_s_[sg_id] = s;
      }
      sycl::group_barrier(item.get_group());

      accscalar_t rm = smx_neg_inf<accscalar_t>(), rs = accscalar_t(0);
#pragma unroll
      for (int g = 0; g < kSGs; ++g)
        online_combine(rm, rs, slm_m_[g], slm_s_[g]);
      accscalar_t inv_s = smx_inv_sum(rs);
      bool bad = sycl::isnan(inv_s);

      if constexpr (is_same_dtype) {
        if (((uintptr_t(out_row + peel) & 15) == 0) && vec_cnt > 0) {
          for (int64_t c = lid; c < peel; c += kWG)
            out_row[c] = static_cast<outscalar_t>(
                bad ? inv_s
                    : (sycl::exp(static_cast<accscalar_t>(in_row[c]) - rm) *
                       inv_s));
          AlignedPack<outscalar_t, kVec>* out_v =
              reinterpret_cast<AlignedPack<outscalar_t, kVec>*>(out_row + peel);
          for (int64_t v = lid; v < vec_cnt; v += kWG) {
            Pack16In p = in_v[v];
            AlignedPack<outscalar_t, kVec> o;
#pragma unroll
            for (int k = 0; k < kVec; ++k)
              o.v[k] = static_cast<outscalar_t>(
                  bad ? inv_s
                      : (sycl::exp(static_cast<accscalar_t>(p.v[k]) - rm) *
                         inv_s));
            out_v[v] = o;
          }
          for (int64_t c = tail_start + lid; c < dim_size; c += kWG)
            out_row[c] = static_cast<outscalar_t>(
                bad ? inv_s
                    : (sycl::exp(static_cast<accscalar_t>(in_row[c]) - rm) *
                       inv_s));
        } else {
          for (int64_t c = lid; c < dim_size; c += kWG)
            out_row[c] = static_cast<outscalar_t>(
                bad ? inv_s
                    : (sycl::exp(static_cast<accscalar_t>(in_row[c]) - rm) *
                       inv_s));
        }
      } else {
        for (int64_t c = lid; c < dim_size; c += kWG)
          out_row[c] = static_cast<outscalar_t>(
              bad ? inv_s
                  : (sycl::exp(static_cast<accscalar_t>(in_row[c]) - rm) *
                     inv_s));
      }
      if (row + num_groups < outer_size)
        sycl::group_barrier(item.get_group());
    }
  }

  void sycl_ker_config_convention(sycl::handler& cgh) {
    slm_m_ = sycl_local_acc_t<accscalar_t, 1>(sycl::range<1>{kSGs}, cgh);
    slm_s_ = sycl_local_acc_t<accscalar_t, 1>(sycl::range<1>{kSGs}, cgh);
  }
};

// Regime 6a: Vectorized Contiguous Spatial Softmax (inner_size % kVec == 0, 0
// SLM; resnest dim=1)
template <typename scalar_t, typename accscalar_t>
struct SmxFwdSpatialVecKernel {
  static constexpr int kVec = 16 / sizeof(scalar_t);
  using Pack16 = AlignedPack<scalar_t, kVec>;
  const scalar_t* in_ptr;
  scalar_t* out_ptr;
  int64_t total_vecs;
  int64_t inner_vecs;
  int64_t dim_size;
  int inner_shift;
  uint32_t inner_vecs_u32;
  bool use_u32;

  SYCL_REQD_SUB_GROUP_SIZE(32) void operator()(sycl::nd_item<1> item) const {
    int64_t idx = int64_t(item.get_global_linear_id());
    if (idx >= total_vecs)
      return;
    int64_t outer_idx, inner_v;
    if (inner_shift >= 0) {
      outer_idx = idx >> inner_shift;
      inner_v = idx & (inner_vecs - 1);
    } else if (use_u32) {
      uint32_t u = static_cast<uint32_t>(idx);
      uint32_t q = u / inner_vecs_u32;
      outer_idx = q;
      inner_v = u - q * inner_vecs_u32;
    } else {
      outer_idx = idx / inner_vecs;
      inner_v = idx - outer_idx * inner_vecs;
    }
    int64_t base_v = outer_idx * dim_size * inner_vecs + inner_v;
    const Pack16* in_v = reinterpret_cast<const Pack16*>(in_ptr);
    Pack16* out_v = reinterpret_cast<Pack16*>(out_ptr);

    if (dim_size == 2) {
      Pack16 p0 = in_v[base_v];
      Pack16 p1 = in_v[base_v + inner_vecs];
      Pack16 o0, o1;
#pragma unroll
      for (int k = 0; k < kVec; ++k) {
        accscalar_t x0 = static_cast<accscalar_t>(p0.v[k]);
        accscalar_t x1 = static_cast<accscalar_t>(p1.v[k]);
        accscalar_t mv = smx_max_op(x0, x1);
        accscalar_t e0 = smx_exp_diff(x0, mv);
        accscalar_t e1 = smx_exp_diff(x1, mv);
        accscalar_t inv = smx_inv_sum(e0 + e1);
        o0.v[k] = static_cast<scalar_t>(e0 * inv);
        o1.v[k] = static_cast<scalar_t>(e1 * inv);
      }
      out_v[base_v] = o0;
      out_v[base_v + inner_vecs] = o1;
    } else {
      accscalar_t m[kVec], s[kVec];
#pragma unroll
      for (int k = 0; k < kVec; ++k) {
        m[k] = smx_neg_inf<accscalar_t>();
        s[k] = accscalar_t(0);
      }
      for (int64_t d = 0; d < dim_size; ++d) {
        Pack16 p = in_v[base_v + d * inner_vecs];
#pragma unroll
        for (int k = 0; k < kVec; ++k)
          online_update(m[k], s[k], static_cast<accscalar_t>(p.v[k]));
      }
      accscalar_t inv[kVec];
#pragma unroll
      for (int k = 0; k < kVec; ++k)
        inv[k] = smx_inv_sum(s[k]);
      for (int64_t d = 0; d < dim_size; ++d) {
        Pack16 p = in_v[base_v + d * inner_vecs];
        Pack16 o;
#pragma unroll
        for (int k = 0; k < kVec; ++k) {
          accscalar_t v = static_cast<accscalar_t>(p.v[k]);
          o.v[k] = static_cast<scalar_t>(
              sycl::isnan(inv[k]) ? inv[k] : (sycl::exp(v - m[k]) * inv[k]));
        }
        out_v[base_v + d * inner_vecs] = o;
      }
    }
  }
};

// Regime 6a-sg: Subgroup-Cooperative 16B-Vectorized Strided Spatial Softmax
// (coat QKV-sliced dim=2)
template <typename scalar_t, typename accscalar_t>
struct SmxFwdStridedSpatialVecSGKernel {
  static constexpr int kVec = 16 / sizeof(scalar_t);
  using Pack16 = AlignedPack<scalar_t, kVec>;
  const scalar_t* in_ptr;
  scalar_t* out_ptr;
  int ndims_outer;
  bool use_u32;
  int64_t outer_sizes[4];
  uint32_t u_outer_sizes[4];
  int64_t in_outer_vstrides[4];
  int64_t out_outer_vstrides[4];
  int64_t inner_vecs;
  uint32_t u_inner_vecs;
  int64_t dim_size;
  int64_t in_dim_vstride;
  int64_t out_dim_vstride;
  int64_t total_vec_fibers;

  SYCL_REQD_SUB_GROUP_SIZE(32) void operator()(sycl::nd_item<1> item) const {
    auto sg = item.get_sub_group();
    int64_t fid = int64_t(item.get_group(0)) * 4 + sg.get_group_linear_id();
    if (fid >= total_vec_fibers)
      return;
    int sg_lid = static_cast<int>(sg.get_local_linear_id());

    int64_t in_base_v = 0, out_base_v = 0;
    if (sg_lid == 0) {
      if (use_u32) {
        uint32_t u = static_cast<uint32_t>(fid);
        uint32_t q = u / u_inner_vecs;
        uint32_t iv = u - q * u_inner_vecs;
        u = q;
        in_base_v = iv;
        out_base_v = iv;
        for (int d = ndims_outer - 1; d >= 0; --d) {
          uint32_t sz = u_outer_sizes[d];
          uint32_t nq = u / sz;
          uint32_t c = u - nq * sz;
          u = nq;
          in_base_v += int64_t(c) * in_outer_vstrides[d];
          out_base_v += int64_t(c) * out_outer_vstrides[d];
        }
      } else {
        int64_t rem = fid;
        int64_t iv = rem % inner_vecs;
        rem /= inner_vecs;
        in_base_v = iv;
        out_base_v = iv;
        for (int d = ndims_outer - 1; d >= 0; --d) {
          int64_t c = rem % outer_sizes[d];
          rem /= outer_sizes[d];
          in_base_v += c * in_outer_vstrides[d];
          out_base_v += c * out_outer_vstrides[d];
        }
      }
    }
    in_base_v = sycl::group_broadcast(sg, in_base_v, 0);
    out_base_v = sycl::group_broadcast(sg, out_base_v, 0);

    const Pack16* in_v = reinterpret_cast<const Pack16*>(in_ptr) + in_base_v;
    Pack16* out_v = reinterpret_cast<Pack16*>(out_ptr) + out_base_v;

    if (dim_size <= 256) {
      Pack16 p_reg[8];
      accscalar_t m[kVec];
#pragma unroll
      for (int k = 0; k < kVec; ++k)
        m[k] = smx_neg_inf<accscalar_t>();
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        int64_t d = sg_lid + s * 32;
        if (d < dim_size) {
          p_reg[s] = in_v[d * in_dim_vstride];
#pragma unroll
          for (int k = 0; k < kVec; ++k)
            m[k] = smx_max_op(m[k], static_cast<accscalar_t>(p_reg[s].v[k]));
        }
      }
#pragma unroll
      for (int k = 0; k < kVec; ++k)
        m[k] = sg_reduce_max_nan(sg, m[k]);

      accscalar_t sum_v[kVec];
#pragma unroll
      for (int k = 0; k < kVec; ++k)
        sum_v[k] = accscalar_t(0);
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        int64_t d = sg_lid + s * 32;
        if (d < dim_size) {
#pragma unroll
          for (int k = 0; k < kVec; ++k) {
            sum_v[k] +=
                smx_exp_diff(static_cast<accscalar_t>(p_reg[s].v[k]), m[k]);
          }
        }
      }
      accscalar_t inv[kVec];
#pragma unroll
      for (int k = 0; k < kVec; ++k) {
        sum_v[k] =
            sycl::reduce_over_group(sg, sum_v[k], sycl::plus<accscalar_t>());
        inv[k] = smx_inv_sum(sum_v[k]);
      }
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        int64_t d = sg_lid + s * 32;
        if (d < dim_size) {
          Pack16 o;
#pragma unroll
          for (int k = 0; k < kVec; ++k) {
            accscalar_t e =
                smx_exp_diff(static_cast<accscalar_t>(p_reg[s].v[k]), m[k]);
            o.v[k] = static_cast<scalar_t>(e * inv[k]);
          }
          out_v[d * out_dim_vstride] = o;
        }
      }
    } else {
      accscalar_t m[kVec], s[kVec];
#pragma unroll
      for (int k = 0; k < kVec; ++k) {
        m[k] = smx_neg_inf<accscalar_t>();
        s[k] = accscalar_t(0);
      }
      for (int64_t d = sg_lid; d < dim_size; d += 32) {
        Pack16 p = in_v[d * in_dim_vstride];
#pragma unroll
        for (int k = 0; k < kVec; ++k)
          online_update(m[k], s[k], static_cast<accscalar_t>(p.v[k]));
      }
      accscalar_t inv[kVec];
#pragma unroll
      for (int k = 0; k < kVec; ++k) {
#pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) {
          accscalar_t om = sycl::permute_group_by_xor(sg, m[k], mask);
          accscalar_t os = sycl::permute_group_by_xor(sg, s[k], mask);
          online_combine(m[k], s[k], om, os);
        }
        inv[k] = smx_inv_sum(s[k]);
      }
      for (int64_t d = sg_lid; d < dim_size; d += 32) {
        Pack16 p = in_v[d * in_dim_vstride];
        Pack16 o;
#pragma unroll
        for (int k = 0; k < kVec; ++k) {
          accscalar_t v = static_cast<accscalar_t>(p.v[k]);
          o.v[k] = static_cast<scalar_t>(
              sycl::isnan(inv[k]) ? inv[k] : (sycl::exp(v - m[k]) * inv[k]));
        }
        out_v[d * out_dim_vstride] = o;
      }
    }
  }
};

// Regime 6b: Zero-Copy Arbitrary Strided Spatial Softmax (ndim<=6)
template <typename inscalar_t, typename outscalar_t, typename accscalar_t>
struct SmxFwdStridedSpatialKernel {
  const inscalar_t* in_ptr;
  outscalar_t* out_ptr;
  int ndims_other;
  bool use_u32;
  int64_t sizes[5];
  uint32_t u_sizes[5];
  int64_t in_strides[5];
  int64_t out_strides[5];
  int64_t dim_size;
  int64_t in_dim_stride;
  int64_t out_dim_stride;
  int64_t total_fibers;

  SYCL_REQD_SUB_GROUP_SIZE(32) void operator()(sycl::nd_item<1> item) const {
    int64_t fid = int64_t(item.get_global_linear_id());
    if (fid >= total_fibers)
      return;
    int64_t in_base = 0, out_base = 0;
    if (use_u32) {
      uint32_t u = static_cast<uint32_t>(fid);
      for (int d = ndims_other - 1; d >= 0; --d) {
        uint32_t sz = u_sizes[d];
        uint32_t q = u / sz;
        uint32_t c = u - q * sz;
        u = q;
        in_base += int64_t(c) * in_strides[d];
        out_base += int64_t(c) * out_strides[d];
      }
    } else {
      int64_t rem = fid;
      for (int d = ndims_other - 1; d >= 0; --d) {
        int64_t c = rem % sizes[d];
        rem /= sizes[d];
        in_base += c * in_strides[d];
        out_base += c * out_strides[d];
      }
    }
    const inscalar_t* in_f = in_ptr + in_base;
    outscalar_t* out_f = out_ptr + out_base;

    if (dim_size <= 16) {
      accscalar_t rf[16], max_v = smx_neg_inf<accscalar_t>(),
                          sum_v = accscalar_t(0);
      for (int64_t d = 0; d < dim_size; ++d) {
        rf[d] = static_cast<accscalar_t>(in_f[d * in_dim_stride]);
        max_v = smx_max_op(max_v, rf[d]);
      }
      for (int64_t d = 0; d < dim_size; ++d) {
        rf[d] = smx_exp_diff(rf[d], max_v);
        sum_v += rf[d];
      }
      accscalar_t inv_s = smx_inv_sum(sum_v);
      for (int64_t d = 0; d < dim_size; ++d)
        out_f[d * out_dim_stride] = static_cast<outscalar_t>(rf[d] * inv_s);
    } else {
      accscalar_t m = smx_neg_inf<accscalar_t>(), s = accscalar_t(0);
      for (int64_t d = 0; d < dim_size; ++d)
        online_update(m, s, static_cast<accscalar_t>(in_f[d * in_dim_stride]));
      accscalar_t inv_s = smx_inv_sum(s);
      bool bad = sycl::isnan(inv_s);
      for (int64_t d = 0; d < dim_size; ++d) {
        accscalar_t v = static_cast<accscalar_t>(in_f[d * in_dim_stride]);
        out_f[d * out_dim_stride] =
            static_cast<outscalar_t>(bad ? inv_s : (sycl::exp(v - m) * inv_s));
      }
    }
  }
};

inline bool build_outer_desc(
    const at::Tensor& in,
    int64_t dim,
    OuterStrideDesc& desc) {
  int64_t dim_size = in.size(dim);
  if (in.is_contiguous()) {
    desc.ndims = 1;
    desc.is_contig = true;
    desc.contig_stride = dim_size;
    return true;
  }
  int64_t sz[16], st[16];
  int cnt = 0;
  for (int64_t d = 0; d < in.dim(); ++d) {
    if (d == dim || in.size(d) <= 1)
      continue;
    if (cnt >= 16)
      return false;
    int64_t s = in.size(d), r = in.stride(d);
    if (cnt > 0 && st[cnt - 1] == s * r) {
      sz[cnt - 1] *= s;
      st[cnt - 1] = r;
    } else {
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
  if (cnt > 5)
    return false;
  int64_t tot = 1;
  for (int i = 0; i < cnt; ++i)
    tot *= sz[i];
  desc.ndims = cnt;
  desc.is_contig = false;
  desc.contig_stride = 0;
  desc.use_u32 = (tot <= int64_t(0x7fffffff));
  for (int i = 0; i < cnt; ++i) {
    desc.sizes[i] = sz[i];
    desc.u_sizes[i] = static_cast<uint32_t>(sz[i]);
    desc.strides[i] = st[i];
  }
  return true;
}

template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    bool is_same_dtype>
void dispatch_softmax_fwd(
    const at::Tensor& in_work,
    at::Tensor& out_work,
    int64_t dim,
    size_t dev_max_wg) {
  auto& queue = getCurrentSYCLQueue();
  const inscalar_t* in_ptr = in_work.const_data_ptr<inscalar_t>();
  outscalar_t* out_ptr = out_work.mutable_data_ptr<outscalar_t>();
  int64_t ndim = in_work.dim(), dim_size = in_work.size(dim);
  bool in_contig = in_work.is_contiguous(),
       out_contig = out_work.is_contiguous();
  bool align16 =
      ((uintptr_t(in_ptr) & 15) == 0) && ((uintptr_t(out_ptr) & 15) == 0);
  bool align8 =
      ((uintptr_t(in_ptr) & 7) == 0) && ((uintptr_t(out_ptr) & 7) == 0);
  constexpr int64_t kVec = 16 / sizeof(inscalar_t);

  if constexpr (is_same_dtype && sizeof(inscalar_t) == 2) {
    if (!in_contig && out_contig && ndim == 4 && dim == 3 &&
        in_work.stride(1) == 1 && in_work.stride(3) == in_work.size(1)) {
      int64_t N = in_work.size(0), C = in_work.size(1), H = in_work.size(2),
              W = in_work.size(3);
      int64_t s_n = in_work.stride(0), s_h = in_work.stride(2);
      if (C == 16 && W >= 8 && W <= 576 && (W % 8 == 0) && align16 &&
          (s_n % 8 == 0) && (s_h % 8 == 0)) {
        SmxFwdNHWC16TileKernel<inscalar_t> kfn{};
        kfn.in_ptr = in_ptr;
        kfn.out_ptr = out_ptr;
        kfn.H = int(H);
        kfn.W = int(W);
        kfn.s_n = s_n;
        kfn.s_h = s_h;
        sycl_kernel_submit(int64_t(N * H * 512), int64_t(512), queue, kfn);
        return;
      }
      // Non-16-channel or non-8-aligned-W NHWC: materialize contiguous once and
      // reuse vectorized row kernels.
      at::Tensor in_c = in_work.contiguous();
      dispatch_softmax_fwd<inscalar_t, outscalar_t, accscalar_t, is_same_dtype>(
          in_c, out_work, dim, dev_max_wg);
      return;
    }
  }

  int64_t outer_size = 1, inner_size = 1;
  for (int64_t d = 0; d < dim; ++d)
    outer_size *= in_work.size(d);
  for (int64_t d = dim + 1; d < ndim; ++d)
    inner_size *= in_work.size(d);

  OuterStrideDesc odesc{};
  if (inner_size == 1 && out_contig &&
      (in_contig ||
       ((dim_size == 1 || in_work.stride(dim) == 1) &&
        build_outer_desc(in_work, dim, odesc)))) {
    if (in_contig) {
      odesc.ndims = 1;
      odesc.is_contig = true;
      odesc.contig_stride = dim_size;
      if (align16 && dim_size >= kVec && (dim_size % kVec == 0)) {
        int64_t nvecs = dim_size / kVec;
        if (nvecs == 1) {
          SmxFwdSubRowPackKernel<inscalar_t, outscalar_t, accscalar_t, 1> kfn{
              in_ptr, out_ptr, outer_size};
          sycl_kernel_submit(
              ((outer_size + 255) / 256) * 256, int64_t(256), queue, kfn);
          return;
        }
        if (nvecs == 2) {
          SmxFwdSubRowPackKernel<inscalar_t, outscalar_t, accscalar_t, 2> kfn{
              in_ptr, out_ptr, outer_size};
          sycl_kernel_submit(
              ((outer_size + 127) / 128) * 256, int64_t(256), queue, kfn);
          return;
        }
        if (nvecs == 4) {
          SmxFwdSubRowPackKernel<inscalar_t, outscalar_t, accscalar_t, 4> kfn{
              in_ptr, out_ptr, outer_size};
          sycl_kernel_submit(
              ((outer_size + 63) / 64) * 256, int64_t(256), queue, kfn);
          return;
        }
        if (nvecs == 8) {
          SmxFwdSubRowPackKernel<inscalar_t, outscalar_t, accscalar_t, 8> kfn{
              in_ptr, out_ptr, outer_size};
          sycl_kernel_submit(
              ((outer_size + 31) / 32) * 256, int64_t(256), queue, kfn);
          return;
        }
        if (nvecs == 16) {
          SmxFwdSubRowPackKernel<inscalar_t, outscalar_t, accscalar_t, 16> kfn{
              in_ptr, out_ptr, outer_size};
          sycl_kernel_submit(
              ((outer_size + 15) / 16) * 256, int64_t(256), queue, kfn);
          return;
        }
      }
      if (align16 && dim_size >= 16 * kVec && (dim_size % kVec == 0) &&
          dim_size <= 64 * kVec) {
        int rpw = (outer_size >= 1024 && dev_max_wg >= 1024) ? 32 : 4;
        SmxFwdSGVec16BKernel<inscalar_t, outscalar_t, accscalar_t> kfn{
            in_ptr, out_ptr, outer_size, int(dim_size), rpw};
        sycl_kernel_submit(
            ((outer_size + rpw - 1) / rpw) * (rpw * 32),
            static_cast<int64_t>(rpw) * 32,
            queue,
            kfn);
        return;
      }
      if constexpr (is_same_dtype && sizeof(inscalar_t) == 2) {
        if (align16 && dim_size >= 2 && dim_size <= 16 && outer_size >= 64) {
          SmxFwdSLMMultiRowShortKernel<inscalar_t, 8> kfn{};
          kfn.in_ptr = in_ptr;
          kfn.out_ptr = out_ptr;
          kfn.outer_size = outer_size;
          kfn.dim_size = int(dim_size);
          sycl_kernel_submit(
              ((outer_size + 63) / 64) * 128, int64_t(128), queue, kfn);
          return;
        }
        if (align16 && dim_size > 16 && dim_size < 64 && outer_size >= 64) {
          if (dim_size <= 56) {
            SmxFwdSLMMultiRow64Kernel<inscalar_t, 7> kfn{};
            kfn.in_ptr = in_ptr;
            kfn.out_ptr = out_ptr;
            kfn.outer_size = outer_size;
            kfn.dim_size = int(dim_size);
            sycl_kernel_submit(
                ((outer_size + 63) / 64) * 512, int64_t(512), queue, kfn);
          } else {
            SmxFwdSLMMultiRow64Kernel<inscalar_t, 8> kfn{};
            kfn.in_ptr = in_ptr;
            kfn.out_ptr = out_ptr;
            kfn.outer_size = outer_size;
            kfn.dim_size = int(dim_size);
            sycl_kernel_submit(
                ((outer_size + 63) / 64) * 512, int64_t(512), queue, kfn);
          }
          return;
        }
        if (align16 && dim_size > 64 && dim_size <= 256 && outer_size >= 2048) {
          SmxFwdSLMMultiRow32Kernel<inscalar_t> kfn{};
          kfn.in_ptr = in_ptr;
          kfn.out_ptr = out_ptr;
          kfn.outer_size = outer_size;
          kfn.dim_size = int(dim_size);
          sycl_kernel_submit(
              ((outer_size + 31) / 32) * 512, int64_t(512), queue, kfn);
          return;
        }
        if (align8 && dim_size >= 4 && (dim_size % 4 == 0) && dim_size <= 256) {
          int rpw = (outer_size >= 256) ? 8 : 2;
          SmxFwdSGVec8BKernel<inscalar_t> kfn{
              in_ptr, out_ptr, outer_size, int(dim_size), rpw};
          sycl_kernel_submit(
              ((outer_size + rpw - 1) / rpw) * (rpw * 32),
              static_cast<int64_t>(rpw) * 32,
              queue,
              kfn);
          return;
        }
      }
      if (align16 && (dim_size % kVec == 0) && dim_size > 64 * kVec &&
          dim_size <= 512 * kVec) {
        if (dim_size <= 128 * kVec ||
            (dim_size <= 256 * kVec && outer_size <= 1024)) {
          SmxFwdWGAligned2VecKernel<
              inscalar_t,
              outscalar_t,
              accscalar_t,
              128,
              1>
              kfn{};
          kfn.in_ptr = in_ptr;
          kfn.out_ptr = out_ptr;
          kfn.outer_size = outer_size;
          kfn.dim_size = int(dim_size);
          sycl_kernel_submit(outer_size * 128, int64_t(128), queue, kfn);
        } else if (outer_size >= 4096 && dev_max_wg >= 1024) {
          SmxFwdWGAligned2VecKernel<
              inscalar_t,
              outscalar_t,
              accscalar_t,
              256,
              4>
              kfn{};
          kfn.in_ptr = in_ptr;
          kfn.out_ptr = out_ptr;
          kfn.outer_size = outer_size;
          kfn.dim_size = int(dim_size);
          sycl_kernel_submit(
              ((outer_size + 3) / 4) * 1024, int64_t(1024), queue, kfn);
        } else {
          SmxFwdWGAligned2VecKernel<
              inscalar_t,
              outscalar_t,
              accscalar_t,
              256,
              1>
              kfn{};
          kfn.in_ptr = in_ptr;
          kfn.out_ptr = out_ptr;
          kfn.outer_size = outer_size;
          kfn.dim_size = int(dim_size);
          sycl_kernel_submit(outer_size * 256, int64_t(256), queue, kfn);
        }
        return;
      }
      if constexpr (is_same_dtype) {
        if (align16 && dim_size >= kVec && dim_size <= 1024 * kVec) {
          if (dim_size <= 128 * kVec) {
            int rpw = (outer_size >= 1024) ? 8 : 4;
            SmxFwdContigPeeledSGKernel<inscalar_t, accscalar_t, 4> kfn{
                in_ptr, out_ptr, outer_size, int(dim_size), rpw};
            sycl_kernel_submit(
                ((outer_size + rpw - 1) / rpw) * (rpw * 32),
                static_cast<int64_t>(rpw) * 32,
                queue,
                kfn);
          } else if (dim_size <= 256 * kVec) {
            SmxFwdContigPeeledWGKernel<inscalar_t, accscalar_t, 64, 4> kfn{};
            kfn.in_ptr = in_ptr;
            kfn.out_ptr = out_ptr;
            kfn.dim_size = int(dim_size);
            sycl_kernel_submit(outer_size * 64, int64_t(64), queue, kfn);
          } else if (dim_size <= 512 * kVec) {
            SmxFwdContigPeeledWGKernel<inscalar_t, accscalar_t, 128, 4> kfn{};
            kfn.in_ptr = in_ptr;
            kfn.out_ptr = out_ptr;
            kfn.dim_size = int(dim_size);
            sycl_kernel_submit(outer_size * 128, int64_t(128), queue, kfn);
          } else {
            SmxFwdContigPeeledWGKernel<inscalar_t, accscalar_t, 256, 4> kfn{};
            kfn.in_ptr = in_ptr;
            kfn.out_ptr = out_ptr;
            kfn.dim_size = int(dim_size);
            sycl_kernel_submit(outer_size * 256, int64_t(256), queue, kfn);
          }
          return;
        }
      }
    }
    if (!in_contig && dim_size <= 64) {
      // If a row is narrower than one 64B cache line and outer dims are
      // transposed (non-monotonic strides), materializing contiguous input once
      // avoids sub-cache-line strided read amplification and feeds our
      // vectorized multi-row contiguous kernels (SmxFwdSubRowPackKernel /
      // SmxFwdSLMMultiRowShortKernel).
      bool outer_transposed = false;
      for (int i = 0; i + 1 < odesc.ndims; ++i) {
        if (odesc.strides[i] < odesc.strides[i + 1]) {
          outer_transposed = true;
          break;
        }
      }
      if (outer_transposed &&
          dim_size * static_cast<int64_t>(sizeof(inscalar_t)) < 64 &&
          outer_size >= 4096) {
        at::Tensor in_c = in_work.contiguous();
        dispatch_softmax_fwd<
            inscalar_t,
            outscalar_t,
            accscalar_t,
            is_same_dtype>(in_c, out_work, dim, dev_max_wg);
        return;
      }
      if (dim_size <= 4) {
        SmxFwdOuterStridedSubRowKernel<
            inscalar_t,
            outscalar_t,
            accscalar_t,
            2,
            2>
            kfn{in_ptr, out_ptr, outer_size, int(dim_size), odesc};
        sycl_kernel_submit(
            ((outer_size + 127) / 128) * 256, int64_t(256), queue, kfn);
      } else if (dim_size <= 12) {
        SmxFwdOuterStridedSubRowKernel<
            inscalar_t,
            outscalar_t,
            accscalar_t,
            4,
            3>
            kfn{in_ptr, out_ptr, outer_size, int(dim_size), odesc};
        sycl_kernel_submit(
            ((outer_size + 63) / 64) * 256, int64_t(256), queue, kfn);
      } else if (dim_size <= 32) {
        SmxFwdOuterStridedSubRowKernel<
            inscalar_t,
            outscalar_t,
            accscalar_t,
            8,
            4>
            kfn{in_ptr, out_ptr, outer_size, int(dim_size), odesc};
        sycl_kernel_submit(
            ((outer_size + 31) / 32) * 256, int64_t(256), queue, kfn);
      } else {
        SmxFwdOuterStridedSubRowKernel<
            inscalar_t,
            outscalar_t,
            accscalar_t,
            16,
            4>
            kfn{in_ptr, out_ptr, outer_size, int(dim_size), odesc};
        sycl_kernel_submit(
            ((outer_size + 15) / 16) * 256, int64_t(256), queue, kfn);
      }
      return;
    }
    if (dim_size <= 256) {
      SmxFwdOuterStridedSGKernel<inscalar_t, outscalar_t, accscalar_t, 8, 4>
          kfn{in_ptr, out_ptr, outer_size, int(dim_size), odesc};
      sycl_kernel_submit(
          ((outer_size + 3) / 4) * 128, int64_t(128), queue, kfn);
      return;
    }
    if constexpr (sizeof(accscalar_t) == 4) {
      if (dim_size <= 576) {
        SmxFwdOuterStridedSGKernel<inscalar_t, outscalar_t, accscalar_t, 18, 8>
            kfn{in_ptr, out_ptr, outer_size, int(dim_size), odesc};
        sycl_kernel_submit(
            ((outer_size + 7) / 8) * 256, int64_t(256), queue, kfn);
        return;
      }
    }
    if (dim_size <= 1024) {
      SmxFwdOuterStridedWGKernel<inscalar_t, outscalar_t, accscalar_t, 128, 8>
          kfn{};
      kfn.in_ptr = in_ptr;
      kfn.out_ptr = out_ptr;
      kfn.dim_size = int(dim_size);
      kfn.outer_desc = odesc;
      sycl_kernel_submit(outer_size * 128, int64_t(128), queue, kfn);
    } else if (dim_size <= 2048) {
      SmxFwdOuterStridedWGKernel<inscalar_t, outscalar_t, accscalar_t, 256, 8>
          kfn{};
      kfn.in_ptr = in_ptr;
      kfn.out_ptr = out_ptr;
      kfn.dim_size = int(dim_size);
      kfn.outer_desc = odesc;
      sycl_kernel_submit(outer_size * 256, int64_t(256), queue, kfn);
    } else if (dim_size <= 4096) {
      SmxFwdOuterStridedWGKernel<inscalar_t, outscalar_t, accscalar_t, 256, 16>
          kfn{};
      kfn.in_ptr = in_ptr;
      kfn.out_ptr = out_ptr;
      kfn.dim_size = int(dim_size);
      kfn.outer_desc = odesc;
      sycl_kernel_submit(outer_size * 256, int64_t(256), queue, kfn);
    } else {
      SmxFwdLargeRow2PassKernel<
          inscalar_t,
          outscalar_t,
          accscalar_t,
          is_same_dtype>
          kfn{};
      kfn.in_ptr = in_ptr;
      kfn.out_ptr = out_ptr;
      kfn.outer_size = outer_size;
      kfn.dim_size = dim_size;
      kfn.outer_desc = odesc;
      sycl_kernel_submit(
          std::min<int64_t>(outer_size, 80) * 512, int64_t(512), queue, kfn);
    }
    return;
  }

  if constexpr (is_same_dtype) {
    if (in_contig && out_contig && inner_size > 1 && (inner_size % kVec == 0) &&
        align16 && dim_size <= 8) {
      int64_t inner_vecs = inner_size / kVec,
              total_vecs = outer_size * inner_vecs;
      int shift =
          ((inner_vecs & (inner_vecs - 1)) == 0) ? ctz64_pow2(inner_vecs) : -1;
      bool use_u32 = (total_vecs <= int64_t(0x7fffffff));
      int64_t wg = (total_vecs <= 4096) ? 64 : 256;
      SmxFwdSpatialVecKernel<inscalar_t, accscalar_t> kfn{
          in_ptr,
          out_ptr,
          total_vecs,
          inner_vecs,
          dim_size,
          shift,
          static_cast<uint32_t>(inner_vecs),
          use_u32};
      sycl_kernel_submit(((total_vecs + wg - 1) / wg) * wg, wg, queue, kfn);
      return;
    }
    if (dim < ndim - 1 && inner_size > 1 && (inner_size % kVec == 0) &&
        align16 && dim_size > 8 && (in_work.stride(dim) % kVec == 0) &&
        (out_work.stride(dim) % kVec == 0)) {
      bool inner_contig = true;
      int64_t exp_st = 1;
      for (int64_t d = ndim - 1; d > dim; --d) {
        if (in_work.size(d) > 1) {
          if (in_work.stride(d) != exp_st || out_work.stride(d) != exp_st) {
            inner_contig = false;
            break;
          }
          exp_st *= in_work.size(d);
        }
      }
      if (inner_contig) {
        int64_t osz[16], oist[16], oost[16];
        int ocnt = 0;
        bool vec_outer_ok = true;
        for (int64_t d = 0; d < dim; ++d) {
          if (in_work.size(d) <= 1)
            continue;
          int64_t s = in_work.size(d), ir = in_work.stride(d),
                  or_s = out_work.stride(d);
          if ((ir % kVec != 0) || (or_s % kVec != 0)) {
            vec_outer_ok = false;
            break;
          }
          if (ocnt > 0 && oist[ocnt - 1] == s * ir &&
              oost[ocnt - 1] == s * or_s) {
            osz[ocnt - 1] *= s;
            oist[ocnt - 1] = ir;
            oost[ocnt - 1] = or_s;
          } else {
            osz[ocnt] = s;
            oist[ocnt] = ir;
            oost[ocnt] = or_s;
            ++ocnt;
          }
        }
        if (vec_outer_ok && ocnt <= 4) {
          SmxFwdStridedSpatialVecSGKernel<inscalar_t, accscalar_t> kfn{};
          kfn.in_ptr = in_ptr;
          kfn.out_ptr = out_ptr;
          kfn.ndims_outer = ocnt;
          int64_t ivecs = inner_size / kVec;
          int64_t tot_vf = ivecs;
          for (int i = 0; i < ocnt; ++i) {
            kfn.outer_sizes[i] = osz[i];
            kfn.u_outer_sizes[i] = static_cast<uint32_t>(osz[i]);
            kfn.in_outer_vstrides[i] = oist[i] / kVec;
            kfn.out_outer_vstrides[i] = oost[i] / kVec;
            tot_vf *= osz[i];
          }
          kfn.inner_vecs = ivecs;
          kfn.u_inner_vecs = static_cast<uint32_t>(ivecs);
          kfn.use_u32 = (tot_vf <= int64_t(0x7fffffff));
          kfn.dim_size = dim_size;
          kfn.in_dim_vstride = in_work.stride(dim) / kVec;
          kfn.out_dim_vstride = out_work.stride(dim) / kVec;
          kfn.total_vec_fibers = tot_vf;
          sycl_kernel_submit(
              ((tot_vf + 3) / 4) * 128, int64_t(128), queue, kfn);
          return;
        }
      }
    }
    if (in_contig && out_contig && inner_size > 1 && (inner_size % kVec == 0) &&
        align16) {
      int64_t inner_vecs = inner_size / kVec,
              total_vecs = outer_size * inner_vecs;
      int shift =
          ((inner_vecs & (inner_vecs - 1)) == 0) ? ctz64_pow2(inner_vecs) : -1;
      bool use_u32 = (total_vecs <= int64_t(0x7fffffff));
      int64_t wg = (total_vecs <= 4096) ? 64 : 256;
      SmxFwdSpatialVecKernel<inscalar_t, accscalar_t> kfn{
          in_ptr,
          out_ptr,
          total_vecs,
          inner_vecs,
          dim_size,
          shift,
          static_cast<uint32_t>(inner_vecs),
          use_u32};
      sycl_kernel_submit(((total_vecs + wg - 1) / wg) * wg, wg, queue, kfn);
      return;
    }
  }

  int64_t sz[16], ist[16], ost[16];
  int cnt = 0;
  bool ok = true;
  for (int64_t d = 0; d < ndim; ++d) {
    if (d == dim || in_work.size(d) <= 1)
      continue;
    if (cnt >= 16) {
      ok = false;
      break;
    }
    int64_t s = in_work.size(d), ir = in_work.stride(d),
            or_s = out_work.stride(d);
    if (cnt > 0 && ist[cnt - 1] == s * ir && ost[cnt - 1] == s * or_s) {
      sz[cnt - 1] *= s;
      ist[cnt - 1] = ir;
      ost[cnt - 1] = or_s;
    } else {
      sz[cnt] = s;
      ist[cnt] = ir;
      ost[cnt] = or_s;
      ++cnt;
    }
  }
  if (ok && cnt <= 5) {
    SmxFwdStridedSpatialKernel<inscalar_t, outscalar_t, accscalar_t> kfn{};
    kfn.in_ptr = in_ptr;
    kfn.out_ptr = out_ptr;
    kfn.ndims_other = cnt;
    int64_t fibers = 1;
    for (int i = 0; i < cnt; ++i) {
      kfn.sizes[i] = sz[i];
      kfn.u_sizes[i] = static_cast<uint32_t>(sz[i]);
      kfn.in_strides[i] = ist[i];
      kfn.out_strides[i] = ost[i];
      fibers *= sz[i];
    }
    kfn.use_u32 = (fibers <= int64_t(0x7fffffff));
    kfn.dim_size = dim_size;
    kfn.in_dim_stride = in_work.stride(dim);
    kfn.out_dim_stride = out_work.stride(dim);
    kfn.total_fibers = fibers;
    int64_t wg = (fibers <= 4096) ? 64 : 256;
    sycl_kernel_submit(((fibers + wg - 1) / wg) * wg, wg, queue, kfn);
    return;
  }

  at::Tensor in_c = in_work.contiguous();
  if (out_contig) {
    dispatch_softmax_fwd<inscalar_t, outscalar_t, accscalar_t, is_same_dtype>(
        in_c, out_work, dim, dev_max_wg);
  } else {
    at::Tensor out_c = at::empty(
        out_work.sizes(),
        out_work.options().memory_format(at::MemoryFormat::Contiguous));
    dispatch_softmax_fwd<inscalar_t, outscalar_t, accscalar_t, is_same_dtype>(
        in_c, out_c, dim, dev_max_wg);
    out_work.copy_(out_c);
  }
}

inline bool try_softmax_fwd(
    const Tensor& input_,
    int64_t dim_,
    bool half_to_float,
    const Tensor& output) {
  if (half_to_float) {
    TORCH_CHECK(
        input_.scalar_type() == at::ScalarType::Half,
        "conversion is supported for Half type only");
  }
  if (!at::native::canUse32BitIndexMath(input_) ||
      !at::native::canUse32BitIndexMath(output) || input_.is_alias_of(output)) {
    return false;
  }
  const size_t dev_max_wg =
      getCurrentSYCLQueue()
          .get_device()
          .get_info<sycl::info::device::max_work_group_size>();
  if (dev_max_wg < 512) {
    return false;
  }
  at::Tensor in_work = (input_.dim() == 0) ? input_.reshape({1}) : input_;
  at::Tensor out_work = (output.dim() == 0) ? output.reshape({1}) : output;
  int64_t dim = at::maybe_wrap_dim(dim_, in_work.dim());
  TORCH_CHECK(
      dim >= 0 && dim < in_work.dim(),
      "dim must be non-negative and less than input dimensions");
  if (in_work.numel() == 0) {
    return true;
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::BFloat16,
      at::ScalarType::Half,
      in_work.scalar_type(),
      "host_softmax",
      [&] {
        using accscalar_t = at::acc_type_device<scalar_t, at::kXPU>;
        if (!half_to_float) {
          dispatch_softmax_fwd<scalar_t, scalar_t, accscalar_t, true>(
              in_work, out_work, dim, dev_max_wg);
        } else {
          dispatch_softmax_fwd<scalar_t, accscalar_t, accscalar_t, false>(
              in_work, out_work, dim, dev_max_wg);
        }
      });
  return true;
}

} // namespace smx_fwd_opt

namespace log_smx_fwd_opt {

template <typename T, int NBytes = 16>
struct VecPack {
  static constexpr int kElems = NBytes / sizeof(T);
  using RawT = std::conditional_t<
      NBytes == 16,
      sycl::uint4,
      std::conditional_t<NBytes == 8, sycl::uint2, uint32_t>>;
  T elems[kElems];
};

template <typename T, int NBytes = 16>
static inline VecPack<T, NBytes> load_vec(const T* ptr, uint32_t vec_idx) {
  using RawT = typename VecPack<T, NBytes>::RawT;
  RawT raw = reinterpret_cast<const RawT*>(ptr)[vec_idx];
  VecPack<T, NBytes> out;
  std::memcpy(&out, &raw, NBytes);
  return out;
}

template <typename T, int NBytes = 16>
static inline void store_vec(
    T* ptr,
    uint32_t vec_idx,
    const VecPack<T, NBytes>& v) {
  using RawT = typename VecPack<T, NBytes>::RawT;
  RawT raw;
  std::memcpy(&raw, &v, NBytes);
  reinterpret_cast<RawT*>(ptr)[vec_idx] = raw;
}

template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    int NBytes = 16>
static inline void store_sub_vec(
    outscalar_t* out_ptr,
    uint32_t vec_idx,
    const VecPack<inscalar_t, NBytes>& vin,
    accscalar_t row_m,
    accscalar_t log_s) {
  constexpr int kElems = VecPack<inscalar_t, NBytes>::kElems;
  if constexpr (sizeof(inscalar_t) == sizeof(outscalar_t)) {
    VecPack<outscalar_t, NBytes> vout;
#pragma unroll
    for (int k = 0; k < kElems; ++k) {
      vout.elems[k] = static_cast<outscalar_t>(
          (static_cast<accscalar_t>(vin.elems[k]) - row_m) - log_s);
    }
    store_vec<outscalar_t, NBytes>(out_ptr, vec_idx, vout);
  } else {
    VecPack<outscalar_t, 16> lo, hi;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      lo.elems[k] = static_cast<outscalar_t>(
          (static_cast<accscalar_t>(vin.elems[k]) - row_m) - log_s);
      hi.elems[k] = static_cast<outscalar_t>(
          (static_cast<accscalar_t>(vin.elems[k + 4]) - row_m) - log_s);
    }
    store_vec<outscalar_t, 16>(out_ptr, 2u * vec_idx, lo);
    store_vec<outscalar_t, 16>(out_ptr, 2u * vec_idx + 1u, hi);
  }
}

template <typename accscalar_t>
static inline void push_scalar_online(
    accscalar_t& m,
    accscalar_t& s,
    accscalar_t v) {
  constexpr accscalar_t kMax = std::numeric_limits<accscalar_t>::max();
  if (v > m) {
    s = s * sycl::exp(m - v) + accscalar_t(1);
    m = v;
  } else {
    s += sycl::exp(v - sycl::fmax(m, -kMax));
  }
}

template <typename inscalar_t, typename accscalar_t, int NBytes = 16>
static inline void push_vec_online(
    accscalar_t& m,
    accscalar_t& s,
    const VecPack<inscalar_t, NBytes>& vp) {
  constexpr int kE = VecPack<inscalar_t, NBytes>::kElems;
  constexpr accscalar_t kMax = std::numeric_limits<accscalar_t>::max();
  accscalar_t a[kE];
  accscalar_t nm = m;
#pragma unroll
  for (int k = 0; k < kE; ++k) {
    a[k] = static_cast<accscalar_t>(vp.elems[k]);
    nm = sycl::fmax(nm, a[k]);
  }
  if (nm > m) {
    s *= sycl::exp(m - nm);
    m = nm;
  }
  accscalar_t m_safe = sycl::fmax(m, -kMax);
#pragma unroll
  for (int k = 0; k < kE; ++k)
    s += sycl::exp(a[k] - m_safe);
}

template <typename inscalar_t, typename accscalar_t>
static inline void push_vec2_online(
    accscalar_t& m,
    accscalar_t& s,
    const VecPack<inscalar_t, 16>& v0,
    const VecPack<inscalar_t, 16>& v1) {
  constexpr int kE = VecPack<inscalar_t, 16>::kElems;
  constexpr accscalar_t kMax = std::numeric_limits<accscalar_t>::max();
  accscalar_t a[2 * kE];
  accscalar_t nm = m;
#pragma unroll
  for (int k = 0; k < kE; ++k) {
    a[k] = static_cast<accscalar_t>(v0.elems[k]);
    a[k + kE] = static_cast<accscalar_t>(v1.elems[k]);
  }
#pragma unroll
  for (int i = 0; i < 2 * kE; ++i)
    nm = sycl::fmax(nm, a[i]);
  if (nm > m) {
    s *= sycl::exp(m - nm);
    m = nm;
  }
  accscalar_t m_safe = sycl::fmax(m, -kMax);
#pragma unroll
  for (int i = 0; i < 2 * kE; ++i)
    s += sycl::exp(a[i] - m_safe);
}

template <typename inscalar_t, typename accscalar_t>
static inline void push_vec4_online(
    accscalar_t& m,
    accscalar_t& s,
    const VecPack<inscalar_t, 16>& v0,
    const VecPack<inscalar_t, 16>& v1,
    const VecPack<inscalar_t, 16>& v2,
    const VecPack<inscalar_t, 16>& v3) {
  constexpr int kE = VecPack<inscalar_t, 16>::kElems;
  constexpr accscalar_t kMax = std::numeric_limits<accscalar_t>::max();
  accscalar_t a[4 * kE];
  accscalar_t nm = m;
#pragma unroll
  for (int k = 0; k < kE; ++k) {
    a[k] = static_cast<accscalar_t>(v0.elems[k]);
    a[k + kE] = static_cast<accscalar_t>(v1.elems[k]);
    a[k + 2 * kE] = static_cast<accscalar_t>(v2.elems[k]);
    a[k + 3 * kE] = static_cast<accscalar_t>(v3.elems[k]);
  }
#pragma unroll
  for (int i = 0; i < 4 * kE; ++i)
    nm = sycl::fmax(nm, a[i]);
  if (nm > m) {
    s *= sycl::exp(m - nm);
    m = nm;
  }
  accscalar_t m_safe = sycl::fmax(m, -kMax);
#pragma unroll
  for (int i = 0; i < 4 * kE; ++i)
    s += sycl::exp(a[i] - m_safe);
}

template <typename accscalar_t>
static inline void combine_online(
    accscalar_t& m1,
    accscalar_t& s1,
    accscalar_t m2,
    accscalar_t s2) {
  constexpr accscalar_t kInf = std::numeric_limits<accscalar_t>::infinity();
  if (sycl::isnan(m1) || sycl::isnan(s1) || sycl::isnan(m2) ||
      sycl::isnan(s2)) {
    accscalar_t qnan = std::numeric_limits<accscalar_t>::quiet_NaN();
    m1 = qnan;
    s1 = qnan;
    return;
  }
  if (m1 == m2 && !sycl::isfinite(m1)) {
    s1 = (m1 > accscalar_t(0)) ? std::numeric_limits<accscalar_t>::quiet_NaN()
                               : (s1 + s2);
  } else if (m1 >= m2) {
    if (m2 > -kInf)
      s1 += s2 * sycl::exp(m2 - m1);
  } else {
    s1 = ((m1 > -kInf) ? (s1 * sycl::exp(m1 - m2)) : accscalar_t(0)) + s2;
    m1 = m2;
  }
}

template <typename accscalar_t>
static inline accscalar_t finalize_log_s(accscalar_t m, accscalar_t s) {
  if (!sycl::isfinite(m) || sycl::isnan(s) || s <= accscalar_t(0)) {
    return std::numeric_limits<accscalar_t>::quiet_NaN();
  }
  return sycl::log(s);
}

template <typename SG, typename accscalar_t>
static inline void sg_reduce_online(SG& sg, accscalar_t& m, accscalar_t& s) {
#pragma unroll
  for (uint32_t mask = 16; mask >= 1; mask >>= 1) {
    accscalar_t om = sycl::permute_group_by_xor(sg, m, mask);
    accscalar_t os = sycl::permute_group_by_xor(sg, s, mask);
    combine_online(m, s, om, os);
  }
}

struct RowPeelInfo {
  uint32_t peel;
  bool vec_in;
  bool vec_out;
};

template <typename inscalar_t, typename outscalar_t>
static inline RowPeelInfo compute_row_peel(
    const inscalar_t* in_row,
    const outscalar_t* out_row,
    uint32_t dim_size) {
  constexpr uint32_t kInVec = 16 / sizeof(inscalar_t);
  uintptr_t in_addr = reinterpret_cast<uintptr_t>(in_row);
  uintptr_t out_addr = reinterpret_cast<uintptr_t>(out_row);
  if ((in_addr % sizeof(inscalar_t) != 0) ||
      (out_addr % sizeof(outscalar_t) != 0)) {
    return {dim_size, false, false};
  }
  uint32_t mis = static_cast<uint32_t>(in_addr & 63u);
  uint32_t peel = (mis == 0u)
      ? 0u
      : ((64u - mis) / static_cast<uint32_t>(sizeof(inscalar_t)));
  if (peel > dim_size)
    peel = dim_size;
  bool has_bulk = (dim_size - peel) >= kInVec;
  bool vec_in =
      has_bulk && ((reinterpret_cast<uintptr_t>(in_row + peel) & 15u) == 0u);
  bool vec_out =
      vec_in && ((reinterpret_cast<uintptr_t>(out_row + peel) & 15u) == 0u);
  return {vec_in ? peel : dim_size, vec_in, vec_out};
}

template <typename inscalar_t, typename accscalar_t, uint32_t kStride>
static inline void row_pass1_strided(
    const inscalar_t* in_row,
    uint32_t dim_size,
    const RowPeelInfo& info,
    uint32_t tid,
    accscalar_t& m,
    accscalar_t& s) {
  constexpr uint32_t kInVec = 16 / sizeof(inscalar_t);
  for (uint32_t i = tid; i < info.peel; i += kStride) {
    push_scalar_online(m, s, static_cast<accscalar_t>(in_row[i]));
  }
  if (!info.vec_in)
    return;
  const inscalar_t* in_al = in_row + info.peel;
  uint32_t nvec = (dim_size - info.peel) / kInVec;
  uint32_t v = tid;
  for (; v + 3u * kStride < nvec; v += 4u * kStride) {
    auto v0 = load_vec<inscalar_t>(in_al, v);
    auto v1 = load_vec<inscalar_t>(in_al, v + kStride);
    auto v2 = load_vec<inscalar_t>(in_al, v + 2u * kStride);
    auto v3 = load_vec<inscalar_t>(in_al, v + 3u * kStride);
    push_vec4_online(m, s, v0, v1, v2, v3);
  }
  if (v + kStride < nvec) {
    auto v0 = load_vec<inscalar_t>(in_al, v);
    auto v1 = load_vec<inscalar_t>(in_al, v + kStride);
    push_vec2_online(m, s, v0, v1);
    v += 2u * kStride;
  }
  if (v < nvec) {
    push_vec_online(m, s, load_vec<inscalar_t>(in_al, v));
  }
  uint32_t ti = info.peel + nvec * kInVec + tid;
  if (ti < dim_size) {
    push_scalar_online(m, s, static_cast<accscalar_t>(in_row[ti]));
  }
}

template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    uint32_t kStride>
static inline void row_pass2_strided(
    const inscalar_t* in_row,
    outscalar_t* out_row,
    uint32_t dim_size,
    const RowPeelInfo& info,
    uint32_t tid,
    accscalar_t row_m,
    accscalar_t log_s) {
  constexpr uint32_t kInVec = 16 / sizeof(inscalar_t);
  for (uint32_t i = tid; i < info.peel; i += kStride) {
    out_row[i] = static_cast<outscalar_t>(
        (static_cast<accscalar_t>(in_row[i]) - row_m) - log_s);
  }
  if (!info.vec_in)
    return;
  const inscalar_t* in_al = in_row + info.peel;
  outscalar_t* out_al = out_row + info.peel;
  uint32_t nvec = (dim_size - info.peel) / kInVec;
  if (info.vec_out) {
    uint32_t v = tid;
    for (; v + 3u * kStride < nvec; v += 4u * kStride) {
      auto v0 = load_vec<inscalar_t>(in_al, v);
      auto v1 = load_vec<inscalar_t>(in_al, v + kStride);
      auto v2 = load_vec<inscalar_t>(in_al, v + 2u * kStride);
      auto v3 = load_vec<inscalar_t>(in_al, v + 3u * kStride);
      store_sub_vec(out_al, v, v0, row_m, log_s);
      store_sub_vec(out_al, v + kStride, v1, row_m, log_s);
      store_sub_vec(out_al, v + 2u * kStride, v2, row_m, log_s);
      store_sub_vec(out_al, v + 3u * kStride, v3, row_m, log_s);
    }
    if (v + kStride < nvec) {
      auto v0 = load_vec<inscalar_t>(in_al, v);
      auto v1 = load_vec<inscalar_t>(in_al, v + kStride);
      store_sub_vec(out_al, v, v0, row_m, log_s);
      store_sub_vec(out_al, v + kStride, v1, row_m, log_s);
      v += 2u * kStride;
    }
    if (v < nvec) {
      store_sub_vec(out_al, v, load_vec<inscalar_t>(in_al, v), row_m, log_s);
    }
  } else {
    for (uint32_t v = tid; v < nvec; v += kStride) {
      auto vin = load_vec<inscalar_t>(in_al, v);
#pragma unroll
      for (uint32_t k = 0; k < kInVec; ++k) {
        out_al[v * kInVec + k] = static_cast<outscalar_t>(
            (static_cast<accscalar_t>(vin.elems[k]) - row_m) - log_s);
      }
    }
  }
  uint32_t ti = info.peel + nvec * kInVec + tid;
  if (ti < dim_size) {
    out_row[ti] = static_cast<outscalar_t>(
        (static_cast<accscalar_t>(in_row[ti]) - row_m) - log_s);
  }
}

template <typename inscalar_t, typename outscalar_t, typename accscalar_t>
struct LseFwdRow1WGKernel : public __SYCL_KER_CONFIG_CONVENTION__ {
  const inscalar_t* in_data;
  outscalar_t* out_data;
  int64_t dim_size;
  sycl_local_acc_t<accscalar_t, 1> slm_m_;
  sycl_local_acc_t<accscalar_t, 1> slm_s_;

  void sycl_ker_config_convention(sycl::handler& cgh) {
    slm_m_ = sycl_local_acc_t<accscalar_t, 1>(sycl::range<1>{32}, cgh);
    slm_s_ = sycl_local_acc_t<accscalar_t, 1>(sycl::range<1>{32}, cgh);
  }

  SYCL_REQD_SUB_GROUP_SIZE(32)
  void operator()(sycl::nd_item<1> item) const {
    constexpr accscalar_t kInf = std::numeric_limits<accscalar_t>::infinity();
    constexpr uint32_t kInVec = 16 / sizeof(inscalar_t);
    auto wg = item.get_group();
    auto sg = item.get_sub_group();
    uint32_t lid = static_cast<uint32_t>(item.get_local_linear_id());
    uint32_t sg_id = static_cast<uint32_t>(sg.get_group_linear_id());
    uint32_t sg_lid = static_cast<uint32_t>(sg.get_local_linear_id());
    int64_t row = static_cast<int64_t>(item.get_group_linear_id());
    uint32_t dsize = static_cast<uint32_t>(dim_size);

    // Subgroup-level 512B chunk rotation de-phases GDDR6/L3 channel access
    // across concurrent rows
    uint32_t tid_rot =
        ((sg_id + static_cast<uint32_t>(row) * 5u) & 31u) * 32u + sg_lid;

    const inscalar_t* in_row = in_data + row * dim_size;
    outscalar_t* out_row = out_data + row * dim_size;
    RowPeelInfo info = compute_row_peel(in_row, out_row, dsize);

    accscalar_t m = -kInf, s = accscalar_t(0);
    for (uint32_t i = lid; i < info.peel; i += 1024u) {
      push_scalar_online(m, s, static_cast<accscalar_t>(in_row[i]));
    }
    if (info.vec_in) {
      const inscalar_t* in_al = in_row + info.peel;
      uint32_t nvec = (dsize - info.peel) / kInVec;
      uint32_t v = tid_rot;
      for (; v + 1024u < nvec; v += 2048u) {
        auto v0 = load_vec<inscalar_t>(in_al, v);
        auto v1 = load_vec<inscalar_t>(in_al, v + 1024u);
        push_vec2_online(m, s, v0, v1);
      }
      if (v < nvec) {
        push_vec_online(m, s, load_vec<inscalar_t>(in_al, v));
      }
      uint32_t ti = info.peel + nvec * kInVec + lid;
      if (ti < dsize) {
        push_scalar_online(m, s, static_cast<accscalar_t>(in_row[ti]));
      }
    }

    sg_reduce_online(sg, m, s);
    if (sg_lid == 0u) {
      slm_m_[sg_id] = m;
      slm_s_[sg_id] = s;
    }
    sycl::group_barrier(wg);
    accscalar_t rm = slm_m_[sg_lid];
    accscalar_t rs = slm_s_[sg_lid];
    sg_reduce_online(sg, rm, rs);
    accscalar_t log_s = finalize_log_s(rm, rs);

    for (uint32_t i = lid; i < info.peel; i += 1024u) {
      out_row[i] = static_cast<outscalar_t>(
          (static_cast<accscalar_t>(in_row[i]) - rm) - log_s);
    }
    if (info.vec_in) {
      const inscalar_t* in_al = in_row + info.peel;
      outscalar_t* out_al = out_row + info.peel;
      uint32_t nvec = (dsize - info.peel) / kInVec;
      if (info.vec_out) {
        uint32_t v = tid_rot;
        for (; v + 1024u < nvec; v += 2048u) {
          auto v0 = load_vec<inscalar_t>(in_al, v);
          auto v1 = load_vec<inscalar_t>(in_al, v + 1024u);
          store_sub_vec(out_al, v, v0, rm, log_s);
          store_sub_vec(out_al, v + 1024u, v1, rm, log_s);
        }
        if (v < nvec) {
          store_sub_vec(out_al, v, load_vec<inscalar_t>(in_al, v), rm, log_s);
        }
      } else {
        for (uint32_t v = tid_rot; v < nvec; v += 1024u) {
          auto vin = load_vec<inscalar_t>(in_al, v);
#pragma unroll
          for (uint32_t k = 0; k < kInVec; ++k) {
            out_al[v * kInVec + k] = static_cast<outscalar_t>(
                (static_cast<accscalar_t>(vin.elems[k]) - rm) - log_s);
          }
        }
      }
      uint32_t ti = info.peel + nvec * kInVec + lid;
      if (ti < dsize) {
        out_row[ti] = static_cast<outscalar_t>(
            (static_cast<accscalar_t>(in_row[ti]) - rm) - log_s);
      }
    }
  }
};

template <typename inscalar_t, typename outscalar_t, typename accscalar_t>
struct LseFwdPersistentWGKernel : public __SYCL_KER_CONFIG_CONVENTION__ {
  const inscalar_t* in_data;
  outscalar_t* out_data;
  int64_t outer_size;
  int64_t dim_size;
  int64_t num_wgs;
  sycl_local_acc_t<accscalar_t, 1> slm_m_;
  sycl_local_acc_t<accscalar_t, 1> slm_s_;

  void sycl_ker_config_convention(sycl::handler& cgh) {
    slm_m_ = sycl_local_acc_t<accscalar_t, 1>(sycl::range<1>{64}, cgh);
    slm_s_ = sycl_local_acc_t<accscalar_t, 1>(sycl::range<1>{64}, cgh);
  }

  SYCL_REQD_SUB_GROUP_SIZE(32)
  void operator()(sycl::nd_item<1> item) const {
    constexpr accscalar_t kInf = std::numeric_limits<accscalar_t>::infinity();
    auto wg = item.get_group();
    auto sg = item.get_sub_group();
    uint32_t lid = static_cast<uint32_t>(item.get_local_linear_id());
    uint32_t sg_id = static_cast<uint32_t>(sg.get_group_linear_id());
    uint32_t sg_lid = static_cast<uint32_t>(sg.get_local_linear_id());
    int64_t wg_id = static_cast<int64_t>(item.get_group_linear_id());
    uint32_t dsize = static_cast<uint32_t>(dim_size);

    uint32_t iter = 0;
    for (int64_t row = wg_id; row < outer_size; row += num_wgs, ++iter) {
      uint32_t buf = (iter & 1u) * 32u;
      const inscalar_t* in_row = in_data + row * dim_size;
      outscalar_t* out_row = out_data + row * dim_size;
      RowPeelInfo info = compute_row_peel(in_row, out_row, dsize);
      accscalar_t m = -kInf, s = accscalar_t(0);
      row_pass1_strided<inscalar_t, accscalar_t, 1024u>(
          in_row, dsize, info, lid, m, s);
      sg_reduce_online(sg, m, s);
      if (sg_lid == 0u) {
        slm_m_[buf + sg_id] = m;
        slm_s_[buf + sg_id] = s;
      }
      sycl::group_barrier(wg);
      accscalar_t rm = slm_m_[buf + sg_lid];
      accscalar_t rs = slm_s_[buf + sg_lid];
      sg_reduce_online(sg, rm, rs);
      accscalar_t log_s = finalize_log_s(rm, rs);
      row_pass2_strided<inscalar_t, outscalar_t, accscalar_t, 1024u>(
          in_row, out_row, dsize, info, lid, rm, log_s);
    }
  }
};

template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    uint32_t kWG,
    uint32_t kTeamWGs>
struct LseFwdTeamKernel : public __SYCL_KER_CONFIG_CONVENTION__ {
  static constexpr uint32_t kNumSG = kWG / 32u;
  static constexpr uint32_t kTeamStride = kTeamWGs * kWG;
  const inscalar_t* in_data;
  outscalar_t* out_data;
  int64_t outer_size;
  int64_t dim_size;
  int64_t num_teams;
  int32_t* arrive;
  uint32_t* epoch;
  float* part_m;
  float* part_s;
  float* shared_m;
  float* shared_logs;
  uint32_t ep_base;
  sycl_local_acc_t<accscalar_t, 1> slm_m_;
  sycl_local_acc_t<accscalar_t, 1> slm_s_;
  sycl_local_acc_t<accscalar_t, 1> slm_lse_;

  void sycl_ker_config_convention(sycl::handler& cgh) {
    slm_m_ = sycl_local_acc_t<accscalar_t, 1>(sycl::range<1>{kNumSG}, cgh);
    slm_s_ = sycl_local_acc_t<accscalar_t, 1>(sycl::range<1>{kNumSG}, cgh);
    slm_lse_ = sycl_local_acc_t<accscalar_t, 1>(sycl::range<1>{2}, cgh);
  }

  SYCL_REQD_SUB_GROUP_SIZE(32)
  void operator()(sycl::nd_item<1> item) const {
    constexpr accscalar_t kInf = std::numeric_limits<accscalar_t>::infinity();
    auto wg = item.get_group();
    auto sg = item.get_sub_group();
    uint32_t lid = static_cast<uint32_t>(item.get_local_linear_id());
    uint32_t sg_id = static_cast<uint32_t>(sg.get_group_linear_id());
    uint32_t sg_lid = static_cast<uint32_t>(sg.get_local_linear_id());
    uint32_t wg_id = static_cast<uint32_t>(item.get_group_linear_id());
    uint32_t u_teams = static_cast<uint32_t>(num_teams);
    uint32_t team_id = wg_id % u_teams;
    uint32_t mate_id = wg_id / u_teams;
    uint32_t team_tid = mate_id * kWG + lid;
    uint32_t dsize = static_cast<uint32_t>(dim_size);

    uint32_t step = 0;
    for (int64_t row = static_cast<int64_t>(team_id); row < outer_size;
         row += num_teams, ++step) {
      const inscalar_t* in_row = in_data + row * dim_size;
      outscalar_t* out_row = out_data + row * dim_size;
      RowPeelInfo info = compute_row_peel(in_row, out_row, dsize);
      accscalar_t m = -kInf, s = accscalar_t(0);
      row_pass1_strided<inscalar_t, accscalar_t, kTeamStride>(
          in_row, dsize, info, team_tid, m, s);
      sg_reduce_online(sg, m, s);
      if (sg_lid == 0u) {
        slm_m_[sg_id] = m;
        slm_s_[sg_id] = s;
      }
      sycl::group_barrier(wg);
      if (sg_id == 0u) {
        accscalar_t wm = (sg_lid < kNumSG) ? slm_m_[sg_lid] : -kInf;
        accscalar_t ws = (sg_lid < kNumSG) ? slm_s_[sg_lid] : accscalar_t(0);
        sg_reduce_online(sg, wm, ws);
        if (sg_lid == 0u) {
          uint32_t pbase = team_id * 8u;
          part_m[pbase + mate_id] = static_cast<float>(wm);
          part_s[pbase + mate_id] = static_cast<float>(ws);
          sycl::atomic_fence(
              sycl::memory_order::release, sycl::memory_scope::device);
          sycl::atomic_ref<
              int32_t,
              sycl::memory_order::acq_rel,
              sycl::memory_scope::device,
              sycl::access::address_space::global_space>
              arr_ref(arrive[team_id]);
          sycl::atomic_ref<
              uint32_t,
              sycl::memory_order::acq_rel,
              sycl::memory_scope::device,
              sycl::access::address_space::global_space>
              ep_ref(epoch[team_id]);
          uint32_t target_ep = ep_base + step;
          uint32_t lse_slot = team_id * 2u + (step & 1u);
          if (arr_ref.fetch_add(1) == static_cast<int32_t>(kTeamWGs - 1u)) {
            accscalar_t tm = static_cast<accscalar_t>(part_m[pbase]);
            accscalar_t ts = static_cast<accscalar_t>(part_s[pbase]);
#pragma unroll
            for (uint32_t k = 1; k < kTeamWGs; ++k) {
              combine_online(
                  tm,
                  ts,
                  static_cast<accscalar_t>(part_m[pbase + k]),
                  static_cast<accscalar_t>(part_s[pbase + k]));
            }
            accscalar_t log_s = finalize_log_s(tm, ts);
            shared_m[lse_slot] = static_cast<float>(tm);
            shared_logs[lse_slot] = static_cast<float>(log_s);
            arr_ref.store(0, sycl::memory_order::relaxed);
            sycl::atomic_fence(
                sycl::memory_order::release, sycl::memory_scope::device);
            ep_ref.store(target_ep, sycl::memory_order::release);
            slm_lse_[0] = tm;
            slm_lse_[1] = log_s;
          } else {
            while (ep_ref.load(sycl::memory_order::acquire) != target_ep) {
            }
            sycl::atomic_fence(
                sycl::memory_order::acquire, sycl::memory_scope::device);
            slm_lse_[0] = static_cast<accscalar_t>(shared_m[lse_slot]);
            slm_lse_[1] = static_cast<accscalar_t>(shared_logs[lse_slot]);
          }
        }
      }
      sycl::group_barrier(wg);
      row_pass2_strided<inscalar_t, outscalar_t, accscalar_t, kTeamStride>(
          in_row, out_row, dsize, info, team_tid, slm_lse_[0], slm_lse_[1]);
    }
  }
};

template <typename inscalar_t, typename outscalar_t, typename accscalar_t>
struct LseFwdSG640BExactKernel {
  static constexpr int kE8 = VecPack<inscalar_t, 8>::kElems;
  static constexpr int kE4 = VecPack<inscalar_t, 4>::kElems;
  static constexpr uint32_t kOff512 = 512u / sizeof(inscalar_t);
  const inscalar_t* in_data;
  outscalar_t* out_data;
  int64_t outer_size;
  int64_t dim_size;

  SYCL_REQD_SUB_GROUP_SIZE(32)
  void operator()(sycl::nd_item<1> item) const {
    constexpr accscalar_t kMax = std::numeric_limits<accscalar_t>::max();
    auto sg = item.get_sub_group();
    uint32_t sg_lid = static_cast<uint32_t>(sg.get_local_linear_id());
    int64_t total_sg = static_cast<int64_t>(item.get_group_range(0)) * 8;
    int64_t sg_gid = static_cast<int64_t>(item.get_group_linear_id()) * 8 +
        static_cast<int64_t>(sg.get_group_linear_id());
    for (int64_t row = sg_gid; row < outer_size; row += total_sg) {
      const inscalar_t* in_row = in_data + row * dim_size;
      outscalar_t* out_row = out_data + row * dim_size;
      auto v0 = load_vec<inscalar_t, 8>(in_row, sg_lid);
      auto v1 = load_vec<inscalar_t, 8>(in_row, sg_lid + 32u);
      auto v2 = load_vec<inscalar_t, 4>(in_row + kOff512, sg_lid);
      accscalar_t lm = static_cast<accscalar_t>(v0.elems[0]);
#pragma unroll
      for (int k = 1; k < kE8; ++k)
        lm = sycl::fmax(lm, static_cast<accscalar_t>(v0.elems[k]));
#pragma unroll
      for (int k = 0; k < kE8; ++k)
        lm = sycl::fmax(lm, static_cast<accscalar_t>(v1.elems[k]));
#pragma unroll
      for (int k = 0; k < kE4; ++k)
        lm = sycl::fmax(lm, static_cast<accscalar_t>(v2.elems[k]));
      accscalar_t row_m =
          sycl::reduce_over_group(sg, lm, sycl::maximum<accscalar_t>());
      accscalar_t m_safe = sycl::fmax(row_m, -kMax);
      accscalar_t ls = accscalar_t(0);
#pragma unroll
      for (int k = 0; k < kE8; ++k)
        ls += sycl::exp(static_cast<accscalar_t>(v0.elems[k]) - m_safe);
#pragma unroll
      for (int k = 0; k < kE8; ++k)
        ls += sycl::exp(static_cast<accscalar_t>(v1.elems[k]) - m_safe);
#pragma unroll
      for (int k = 0; k < kE4; ++k)
        ls += sycl::exp(static_cast<accscalar_t>(v2.elems[k]) - m_safe);
      accscalar_t row_s =
          sycl::reduce_over_group(sg, ls, sycl::plus<accscalar_t>());
      accscalar_t log_s = finalize_log_s(row_m, row_s);
      store_sub_vec<inscalar_t, outscalar_t, accscalar_t, 8>(
          out_row, sg_lid, v0, row_m, log_s);
      store_sub_vec<inscalar_t, outscalar_t, accscalar_t, 8>(
          out_row, sg_lid + 32u, v1, row_m, log_s);
      store_sub_vec<inscalar_t, outscalar_t, accscalar_t, 4>(
          out_row + kOff512, sg_lid, v2, row_m, log_s);
    }
  }
};

template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    uint32_t kLanesPerRow,
    uint32_t kMaxV16,
    bool kExact>
struct LseFwdSGVec16BKernel {
  static constexpr int kE = VecPack<inscalar_t, 16>::kElems;
  static constexpr uint32_t kRowsPerWG = 256u / kLanesPerRow;
  const inscalar_t* in_data;
  outscalar_t* out_data;
  int64_t outer_size;
  int64_t dim_size;
  uint32_t nv16;

  SYCL_REQD_SUB_GROUP_SIZE(32)
  void operator()(sycl::nd_item<1> item) const {
    constexpr accscalar_t kInf = std::numeric_limits<accscalar_t>::infinity();
    constexpr accscalar_t kMax = std::numeric_limits<accscalar_t>::max();
    auto sg = item.get_sub_group();
    uint32_t sg_id = static_cast<uint32_t>(sg.get_group_linear_id());
    uint32_t sg_lid = static_cast<uint32_t>(sg.get_local_linear_id());
    uint32_t lid = sg_id * 32u + sg_lid;
    uint32_t lane_c = sg_lid & (kLanesPerRow - 1u);
    int64_t row =
        static_cast<int64_t>(item.get_group_linear_id()) * kRowsPerWG +
        (lid / kLanesPerRow);
    bool valid = (row < outer_size);

    VecPack<inscalar_t, 16> u[kMaxV16];
    accscalar_t lm = valid ? -kInf : accscalar_t(0);
    if (valid) {
      const inscalar_t* in_row = in_data + row * dim_size;
#pragma unroll
      for (uint32_t j = 0; j < kMaxV16; ++j) {
        uint32_t vi = lane_c + j * kLanesPerRow;
        if (kExact || vi < nv16) {
          u[j] = load_vec<inscalar_t, 16>(in_row, vi);
#pragma unroll
          for (int k = 0; k < kE; ++k) {
            accscalar_t val = static_cast<accscalar_t>(u[j].elems[k]);
            lm = (sycl::isnan(lm) || val <= lm) ? lm : val;
          }
        }
      }
    }
    accscalar_t row_m = lm;
    if constexpr (kLanesPerRow == 32u) {
      bool any_nan = sycl::any_of_group(sg, sycl::isnan(row_m));
      accscalar_t clean = sycl::isnan(row_m) ? -kInf : row_m;
      row_m = sycl::reduce_over_group(sg, clean, sycl::maximum<accscalar_t>());
      if (any_nan)
        row_m = std::numeric_limits<accscalar_t>::quiet_NaN();
    } else {
#pragma unroll
      for (uint32_t m = 1u; m < kLanesPerRow; m <<= 1) {
        accscalar_t o = sycl::permute_group_by_xor(sg, row_m, m);
        row_m = sycl::isnan(row_m)
            ? row_m
            : (sycl::isnan(o) ? o : (row_m > o ? row_m : o));
      }
    }

    accscalar_t m_safe = sycl::fmax(row_m, -kMax);
    accscalar_t ls = valid ? accscalar_t(0) : accscalar_t(1);
    if (valid) {
#pragma unroll
      for (uint32_t j = 0; j < kMaxV16; ++j) {
        uint32_t vi = lane_c + j * kLanesPerRow;
        if (kExact || vi < nv16) {
#pragma unroll
          for (int k = 0; k < kE; ++k)
            ls += sycl::exp(static_cast<accscalar_t>(u[j].elems[k]) - m_safe);
        }
      }
    }
    accscalar_t row_s = ls;
    if constexpr (kLanesPerRow == 32u) {
      row_s = sycl::reduce_over_group(sg, row_s, sycl::plus<accscalar_t>());
    } else {
#pragma unroll
      for (uint32_t m = 1u; m < kLanesPerRow; m <<= 1) {
        row_s += sycl::permute_group_by_xor(sg, row_s, m);
      }
    }
    if (valid) {
      accscalar_t log_s = finalize_log_s(row_m, row_s);
      outscalar_t* out_row = out_data + row * dim_size;
#pragma unroll
      for (uint32_t j = 0; j < kMaxV16; ++j) {
        uint32_t vi = lane_c + j * kLanesPerRow;
        if (kExact || vi < nv16) {
          store_sub_vec<inscalar_t, outscalar_t, accscalar_t, 16>(
              out_row, vi, u[j], row_m, log_s);
        }
      }
    }
  }
};

template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    uint32_t kMaxU32,
    bool kExact,
    bool kFullPrefix>
struct LseFwdSGVec4BKernel {
  static constexpr int kE = VecPack<inscalar_t, 4>::kElems;
  const inscalar_t* in_data;
  outscalar_t* out_data;
  int64_t outer_size;
  int64_t dim_size;
  uint32_t nu32;

  SYCL_REQD_SUB_GROUP_SIZE(32)
  void operator()(sycl::nd_item<1> item) const {
    constexpr accscalar_t kInf = std::numeric_limits<accscalar_t>::infinity();
    constexpr accscalar_t kMax = std::numeric_limits<accscalar_t>::max();
    auto sg = item.get_sub_group();
    uint32_t sg_lid = static_cast<uint32_t>(sg.get_local_linear_id());
    int64_t total_sg = static_cast<int64_t>(item.get_group_range(0)) * 8;
    int64_t sg_gid = static_cast<int64_t>(item.get_group_linear_id()) * 8 +
        static_cast<int64_t>(sg.get_group_linear_id());
    for (int64_t row = sg_gid; row < outer_size; row += total_sg) {
      const inscalar_t* in_row = in_data + row * dim_size;
      outscalar_t* out_row = out_data + row * dim_size;
      VecPack<inscalar_t, 4> u[kMaxU32];
#pragma unroll
      for (uint32_t j = 0; j < kMaxU32; ++j) {
        uint32_t vi = sg_lid + j * 32u;
        if constexpr (kExact) {
          u[j] = load_vec<inscalar_t, 4>(in_row, vi);
        } else if (kFullPrefix && (j + 1u < kMaxU32)) {
          u[j] = load_vec<inscalar_t, 4>(in_row, vi);
        } else if (vi < nu32) {
          u[j] = load_vec<inscalar_t, 4>(in_row, vi);
        }
      }
      accscalar_t lm = -kInf;
#pragma unroll
      for (uint32_t j = 0; j < kMaxU32; ++j) {
        uint32_t vi = sg_lid + j * 32u;
        if (kExact || (kFullPrefix && (j + 1u < kMaxU32)) || (vi < nu32)) {
#pragma unroll
          for (int k = 0; k < kE; ++k)
            lm = sycl::fmax(lm, static_cast<accscalar_t>(u[j].elems[k]));
        }
      }
      accscalar_t row_m =
          sycl::reduce_over_group(sg, lm, sycl::maximum<accscalar_t>());
      accscalar_t m_safe = sycl::fmax(row_m, -kMax);
      accscalar_t ls = accscalar_t(0);
#pragma unroll
      for (uint32_t j = 0; j < kMaxU32; ++j) {
        uint32_t vi = sg_lid + j * 32u;
        if (kExact || (kFullPrefix && (j + 1u < kMaxU32)) || (vi < nu32)) {
#pragma unroll
          for (int k = 0; k < kE; ++k)
            ls += sycl::exp(static_cast<accscalar_t>(u[j].elems[k]) - m_safe);
        }
      }
      accscalar_t row_s =
          sycl::reduce_over_group(sg, ls, sycl::plus<accscalar_t>());
      accscalar_t log_s = finalize_log_s(row_m, row_s);
#pragma unroll
      for (uint32_t j = 0; j < kMaxU32; ++j) {
        uint32_t vi = sg_lid + j * 32u;
        if (kExact || (kFullPrefix && (j + 1u < kMaxU32)) || (vi < nu32)) {
          store_sub_vec<inscalar_t, outscalar_t, accscalar_t, 4>(
              out_row, vi, u[j], row_m, log_s);
        }
      }
    }
  }
};

template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    uint32_t kWG,
    uint32_t kMaxU32,
    bool kExact,
    bool kFullPrefix>
struct LseFwdWGU32Kernel : public __SYCL_KER_CONFIG_CONVENTION__ {
  static constexpr uint32_t kNumSG = kWG / 32u;
  static constexpr int kE = VecPack<inscalar_t, 4>::kElems;
  const inscalar_t* in_data;
  outscalar_t* out_data;
  int64_t dim_size;
  uint32_t nu32;
  sycl_local_acc_t<accscalar_t, 1> slm_m_;
  sycl_local_acc_t<accscalar_t, 1> slm_s_;

  void sycl_ker_config_convention(sycl::handler& cgh) {
    slm_m_ = sycl_local_acc_t<accscalar_t, 1>(sycl::range<1>{kNumSG}, cgh);
    slm_s_ = sycl_local_acc_t<accscalar_t, 1>(sycl::range<1>{kNumSG}, cgh);
  }

  SYCL_REQD_SUB_GROUP_SIZE(32)
  void operator()(sycl::nd_item<1> item) const {
    constexpr accscalar_t kInf = std::numeric_limits<accscalar_t>::infinity();
    constexpr accscalar_t kMax = std::numeric_limits<accscalar_t>::max();
    auto wg = item.get_group();
    auto sg = item.get_sub_group();
    uint32_t lid = static_cast<uint32_t>(item.get_local_linear_id());
    uint32_t sg_id = static_cast<uint32_t>(sg.get_group_linear_id());
    uint32_t sg_lid = static_cast<uint32_t>(sg.get_local_linear_id());
    int64_t row = static_cast<int64_t>(item.get_group_linear_id());
    const inscalar_t* in_row = in_data + row * dim_size;
    outscalar_t* out_row = out_data + row * dim_size;
    VecPack<inscalar_t, 4> u[kMaxU32];
#pragma unroll
    for (uint32_t j = 0; j < kMaxU32; ++j) {
      uint32_t vi = lid + j * kWG;
      if constexpr (kExact) {
        u[j] = load_vec<inscalar_t, 4>(in_row, vi);
      } else if (kFullPrefix && (j + 1u < kMaxU32)) {
        u[j] = load_vec<inscalar_t, 4>(in_row, vi);
      } else if (vi < nu32) {
        u[j] = load_vec<inscalar_t, 4>(in_row, vi);
      }
    }
    accscalar_t lm = -kInf;
#pragma unroll
    for (uint32_t j = 0; j < kMaxU32; ++j) {
      uint32_t vi = lid + j * kWG;
      if (kExact || (kFullPrefix && (j + 1u < kMaxU32)) || (vi < nu32)) {
#pragma unroll
        for (int k = 0; k < kE; ++k)
          lm = sycl::fmax(lm, static_cast<accscalar_t>(u[j].elems[k]));
      }
    }
    accscalar_t sg_m =
        sycl::reduce_over_group(sg, lm, sycl::maximum<accscalar_t>());
    accscalar_t sm_safe = sycl::fmax(sg_m, -kMax);
    accscalar_t ls = accscalar_t(0);
#pragma unroll
    for (uint32_t j = 0; j < kMaxU32; ++j) {
      uint32_t vi = lid + j * kWG;
      if (kExact || (kFullPrefix && (j + 1u < kMaxU32)) || (vi < nu32)) {
#pragma unroll
        for (int k = 0; k < kE; ++k)
          ls += sycl::exp(static_cast<accscalar_t>(u[j].elems[k]) - sm_safe);
      }
    }
    accscalar_t sg_s =
        sycl::reduce_over_group(sg, ls, sycl::plus<accscalar_t>());
    if (sg_lid == 0u) {
      slm_m_[sg_id] = sg_m;
      slm_s_[sg_id] = sg_s;
    }
    sycl::group_barrier(wg);
    accscalar_t wm = -kInf;
#pragma unroll
    for (uint32_t k = 0; k < kNumSG; ++k)
      wm = sycl::fmax(wm, slm_m_[k]);
    accscalar_t wm_safe = sycl::fmax(wm, -kMax);
    accscalar_t ws = accscalar_t(0);
#pragma unroll
    for (uint32_t k = 0; k < kNumSG; ++k)
      ws += slm_s_[k] * sycl::exp(slm_m_[k] - wm_safe);
    accscalar_t log_s = finalize_log_s(wm, ws);
#pragma unroll
    for (uint32_t j = 0; j < kMaxU32; ++j) {
      uint32_t vi = lid + j * kWG;
      if (kExact || (kFullPrefix && (j + 1u < kMaxU32)) || (vi < nu32)) {
        store_sub_vec<inscalar_t, outscalar_t, accscalar_t, 4>(
            out_row, vi, u[j], wm, log_s);
      }
    }
  }
};

template <typename inscalar_t, typename outscalar_t, typename accscalar_t>
struct LseFwdMedium2PassKernel : public __SYCL_KER_CONFIG_CONVENTION__ {
  const inscalar_t* in_data;
  outscalar_t* out_data;
  int64_t outer_size;
  int64_t dim_size;
  int64_t num_wgs;
  sycl_local_acc_t<accscalar_t, 1> slm_m_;
  sycl_local_acc_t<accscalar_t, 1> slm_s_;

  void sycl_ker_config_convention(sycl::handler& cgh) {
    slm_m_ = sycl_local_acc_t<accscalar_t, 1>(sycl::range<1>{16}, cgh);
    slm_s_ = sycl_local_acc_t<accscalar_t, 1>(sycl::range<1>{16}, cgh);
  }

  SYCL_REQD_SUB_GROUP_SIZE(32)
  void operator()(sycl::nd_item<1> item) const {
    constexpr accscalar_t kInf = std::numeric_limits<accscalar_t>::infinity();
    auto wg = item.get_group();
    auto sg = item.get_sub_group();
    uint32_t lid = static_cast<uint32_t>(item.get_local_linear_id());
    uint32_t sg_id = static_cast<uint32_t>(sg.get_group_linear_id());
    uint32_t sg_lid = static_cast<uint32_t>(sg.get_local_linear_id());
    int64_t wg_id = static_cast<int64_t>(item.get_group_linear_id());
    uint32_t dsize = static_cast<uint32_t>(dim_size);
    uint32_t iter = 0;
    for (int64_t row = wg_id; row < outer_size; row += num_wgs, ++iter) {
      uint32_t buf = (iter & 1u) * 8u;
      const inscalar_t* in_row = in_data + row * dim_size;
      outscalar_t* out_row = out_data + row * dim_size;
      RowPeelInfo info = compute_row_peel(in_row, out_row, dsize);
      accscalar_t m = -kInf, s = accscalar_t(0);
      row_pass1_strided<inscalar_t, accscalar_t, 256u>(
          in_row, dsize, info, lid, m, s);
      sg_reduce_online(sg, m, s);
      if (sg_lid == 0u) {
        slm_m_[buf + sg_id] = m;
        slm_s_[buf + sg_id] = s;
      }
      sycl::group_barrier(wg);
      accscalar_t rm = (sg_lid < 8u) ? slm_m_[buf + sg_lid] : -kInf;
      accscalar_t rs = (sg_lid < 8u) ? slm_s_[buf + sg_lid] : accscalar_t(0);
#pragma unroll
      for (uint32_t mask = 4u; mask >= 1u; mask >>= 1) {
        accscalar_t om = sycl::permute_group_by_xor(sg, rm, mask);
        accscalar_t os = sycl::permute_group_by_xor(sg, rs, mask);
        combine_online(rm, rs, om, os);
      }
      accscalar_t row_m = sycl::group_broadcast(sg, rm, 0);
      accscalar_t log_s = sycl::group_broadcast(sg, finalize_log_s(rm, rs), 0);
      row_pass2_strided<inscalar_t, outscalar_t, accscalar_t, 256u>(
          in_row, out_row, dsize, info, lid, row_m, log_s);
    }
  }
};

template <
    typename inscalar_t,
    typename outscalar_t,
    typename accscalar_t,
    uint32_t kWG,
    uint32_t kTeamWGs>
inline bool launch_team_kernel(
    const at::Tensor& input,
    const inscalar_t* in_ptr,
    outscalar_t* out_ptr,
    int64_t outer_size,
    int64_t dim_size,
    int64_t num_teams,
    sycl::queue& q) {
  using Ker =
      LseFwdTeamKernel<inscalar_t, outscalar_t, accscalar_t, kWG, kTeamWGs>;
  const auto& dev = q.get_device();
  const int64_t max_wg = at::xpu::getKernelMaxWorkGroupSize<Ker>();
  const uint32_t max_cu = dev.get_info<sycl::info::device::max_compute_units>();
  // Require enough compute units to guarantee full co-residency of all team
  // work-groups so the inter-work-group epoch barrier is deadlock-free across
  // all XPU devices.
  if (max_wg < static_cast<int64_t>(kWG) || max_cu < 160u) {
    return false;
  }
  at::Tensor ws = at::zeros({16384}, input.options().dtype(at::kByte));
  uint8_t* p = ws.mutable_data_ptr<uint8_t>();
  Ker kfn{};
  kfn.in_data = in_ptr;
  kfn.out_data = out_ptr;
  kfn.outer_size = outer_size;
  kfn.dim_size = dim_size;
  kfn.num_teams = num_teams;
  kfn.arrive = reinterpret_cast<int32_t*>(p);
  kfn.epoch = reinterpret_cast<uint32_t*>(p + 256);
  kfn.part_m = reinterpret_cast<float*>(p + 512);
  kfn.part_s = reinterpret_cast<float*>(p + 2048);
  kfn.shared_m = reinterpret_cast<float*>(p + 3584);
  kfn.shared_logs = reinterpret_cast<float*>(p + 4608);
  kfn.ep_base = 1u;
  sycl_kernel_submit(
      num_teams * static_cast<int64_t>(kTeamWGs) * static_cast<int64_t>(kWG),
      static_cast<int64_t>(kWG),
      q,
      kfn);
  return true;
}

template <typename inscalar_t, typename outscalar_t, typename accscalar_t>
inline bool dispatch_lse_fwd(
    const at::Tensor& input,
    at::Tensor& output,
    int64_t dim) {
  constexpr int64_t kInVec = 16 / sizeof(inscalar_t);
  constexpr bool kFastU32 =
      (sizeof(inscalar_t) == sizeof(outscalar_t)) && (sizeof(inscalar_t) <= 4);
  int64_t outer_size = 1;
  int64_t dim_size = input.size(dim);
  int64_t inner_size = 1;
  for (int64_t i = 0; i < dim; ++i)
    outer_size *= input.size(i);
  for (int64_t i = dim + 1; i < input.dim(); ++i)
    inner_size *= input.size(i);

  const inscalar_t* in_ptr = input.const_data_ptr<inscalar_t>();
  outscalar_t* out_ptr = output.mutable_data_ptr<outscalar_t>();
  auto& q = getCurrentSYCLQueue();

  if (inner_size > 1) {
    return false;
  }

  int64_t in_bytes = dim_size * static_cast<int64_t>(sizeof(inscalar_t));
  if constexpr (kFastU32) {
    bool row_u32_ok = ((in_bytes & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(in_ptr) & 3u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out_ptr) & 3u) == 0u);
    if (in_bytes == 640 && outer_size >= 1024 &&
        ((reinterpret_cast<uintptr_t>(in_ptr) & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out_ptr) & 7u) == 0u)) {
      int64_t nwgs = std::min<int64_t>((outer_size + 7) / 8, 32768);
      LseFwdSG640BExactKernel<inscalar_t, outscalar_t, accscalar_t> kfn{
          in_ptr, out_ptr, outer_size, dim_size};
      sycl_kernel_submit(nwgs * 256, 256, q, kfn);
      return true;
    }
    bool row_v16_ok = ((in_bytes & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(in_ptr) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out_ptr) & 15u) == 0u);
    if (row_v16_ok && in_bytes <= 1024 && outer_size <= 262144) {
      uint32_t nv16 = static_cast<uint32_t>(in_bytes >> 4);
      if (nv16 == 1u) {
        LseFwdSGVec16BKernel<inscalar_t, outscalar_t, accscalar_t, 1, 1, true>
            kfn{in_ptr, out_ptr, outer_size, dim_size, nv16};
        sycl_kernel_submit(((outer_size + 255) / 256) * 256, 256, q, kfn);
        return true;
      }
      if (nv16 == 2u) {
        LseFwdSGVec16BKernel<inscalar_t, outscalar_t, accscalar_t, 2, 1, true>
            kfn{in_ptr, out_ptr, outer_size, dim_size, nv16};
        sycl_kernel_submit(((outer_size + 127) / 128) * 256, 256, q, kfn);
        return true;
      }
      if (nv16 <= 4u) {
        LseFwdSGVec16BKernel<inscalar_t, outscalar_t, accscalar_t, 4, 1, false>
            kfn{in_ptr, out_ptr, outer_size, dim_size, nv16};
        sycl_kernel_submit(((outer_size + 63) / 64) * 256, 256, q, kfn);
        return true;
      }
      if (nv16 <= 8u) {
        LseFwdSGVec16BKernel<inscalar_t, outscalar_t, accscalar_t, 8, 1, false>
            kfn{in_ptr, out_ptr, outer_size, dim_size, nv16};
        sycl_kernel_submit(((outer_size + 31) / 32) * 256, 256, q, kfn);
        return true;
      }
      if (nv16 == 16u) {
        LseFwdSGVec16BKernel<inscalar_t, outscalar_t, accscalar_t, 16, 1, true>
            kfn{in_ptr, out_ptr, outer_size, dim_size, nv16};
        sycl_kernel_submit(((outer_size + 15) / 16) * 256, 256, q, kfn);
        return true;
      }
      if (nv16 <= 32u) {
        LseFwdSGVec16BKernel<inscalar_t, outscalar_t, accscalar_t, 32, 1, false>
            kfn{in_ptr, out_ptr, outer_size, dim_size, nv16};
        sycl_kernel_submit(((outer_size + 7) / 8) * 256, 256, q, kfn);
        return true;
      }
      if (nv16 == 64u) {
        LseFwdSGVec16BKernel<inscalar_t, outscalar_t, accscalar_t, 32, 2, true>
            kfn{in_ptr, out_ptr, outer_size, dim_size, nv16};
        sycl_kernel_submit(((outer_size + 7) / 8) * 256, 256, q, kfn);
        return true;
      }
      LseFwdSGVec16BKernel<inscalar_t, outscalar_t, accscalar_t, 32, 2, false>
          kfn{in_ptr, out_ptr, outer_size, dim_size, nv16};
      sycl_kernel_submit(((outer_size + 7) / 8) * 256, 256, q, kfn);
      return true;
    }
    if (row_u32_ok && in_bytes <= 1024 && outer_size >= 1024) {
      uint32_t nu32 = static_cast<uint32_t>(in_bytes >> 2);
      int64_t nwgs = std::min<int64_t>((outer_size + 7) / 8, 32768);
      if (nu32 <= 128u) {
        LseFwdSGVec4BKernel<
            inscalar_t,
            outscalar_t,
            accscalar_t,
            4,
            false,
            false>
            kfn{in_ptr, out_ptr, outer_size, dim_size, nu32};
        sycl_kernel_submit(nwgs * 256, 256, q, kfn);
      } else {
        LseFwdSGVec4BKernel<
            inscalar_t,
            outscalar_t,
            accscalar_t,
            8,
            false,
            false>
            kfn{in_ptr, out_ptr, outer_size, dim_size, nu32};
        sycl_kernel_submit(nwgs * 256, 256, q, kfn);
      }
      return true;
    }
    if (row_u32_ok && in_bytes <= 8192 && outer_size <= 262144) {
      uint32_t nu32 = static_cast<uint32_t>(in_bytes >> 2);
      if (nu32 == 256u) {
        LseFwdWGU32Kernel<
            inscalar_t,
            outscalar_t,
            accscalar_t,
            128,
            2,
            true,
            true>
            kfn{};
        kfn.in_data = in_ptr;
        kfn.out_data = out_ptr;
        kfn.dim_size = dim_size;
        kfn.nu32 = nu32;
        sycl_kernel_submit(outer_size * 128, 128, q, kfn);
      } else if (nu32 <= 256u) {
        LseFwdWGU32Kernel<
            inscalar_t,
            outscalar_t,
            accscalar_t,
            128,
            2,
            false,
            false>
            kfn{};
        kfn.in_data = in_ptr;
        kfn.out_data = out_ptr;
        kfn.dim_size = dim_size;
        kfn.nu32 = nu32;
        sycl_kernel_submit(outer_size * 128, 128, q, kfn);
      } else if (nu32 > 384u && nu32 <= 512u) {
        LseFwdWGU32Kernel<
            inscalar_t,
            outscalar_t,
            accscalar_t,
            128,
            4,
            false,
            true>
            kfn{};
        kfn.in_data = in_ptr;
        kfn.out_data = out_ptr;
        kfn.dim_size = dim_size;
        kfn.nu32 = nu32;
        sycl_kernel_submit(outer_size * 128, 128, q, kfn);
      } else if (nu32 <= 512u) {
        LseFwdWGU32Kernel<
            inscalar_t,
            outscalar_t,
            accscalar_t,
            128,
            4,
            false,
            false>
            kfn{};
        kfn.in_data = in_ptr;
        kfn.out_data = out_ptr;
        kfn.dim_size = dim_size;
        kfn.nu32 = nu32;
        sycl_kernel_submit(outer_size * 128, 128, q, kfn);
      } else {
        LseFwdWGU32Kernel<
            inscalar_t,
            outscalar_t,
            accscalar_t,
            256,
            8,
            false,
            false>
            kfn{};
        kfn.in_data = in_ptr;
        kfn.out_data = out_ptr;
        kfn.dim_size = dim_size;
        kfn.nu32 = nu32;
        sycl_kernel_submit(outer_size * 256, 256, q, kfn);
      }
      return true;
    }
  }

  if (dim_size <= 2 * 256 * kInVec && outer_size <= 262144) {
    int64_t nwgs = std::min<int64_t>(outer_size, 32768);
    LseFwdMedium2PassKernel<inscalar_t, outscalar_t, accscalar_t> kfn{};
    kfn.in_data = in_ptr;
    kfn.out_data = out_ptr;
    kfn.outer_size = outer_size;
    kfn.dim_size = dim_size;
    kfn.num_wgs = nwgs;
    sycl_kernel_submit(nwgs * 256, 256, q, kfn);
    return true;
  }

  if constexpr (std::is_same_v<accscalar_t, float>) {
    // Only input (in_bytes) is re-read in Pass 2; output is write-once.
    if (in_bytes * 40 > 9 * 1024 * 1024 && outer_size >= 8) {
      bool launched = false;
      if (in_bytes * 20 <= 6 * 1024 * 1024) {
        launched =
            launch_team_kernel<inscalar_t, outscalar_t, accscalar_t, 1024, 2>(
                input,
                in_ptr,
                out_ptr,
                outer_size,
                dim_size,
                std::min<int64_t>(outer_size, 20),
                q);
      } else if (in_bytes * 10 <= 6 * 1024 * 1024) {
        launched =
            launch_team_kernel<inscalar_t, outscalar_t, accscalar_t, 1024, 4>(
                input,
                in_ptr,
                out_ptr,
                outer_size,
                dim_size,
                std::min<int64_t>(outer_size, 10),
                q);
      } else {
        launched =
            launch_team_kernel<inscalar_t, outscalar_t, accscalar_t, 1024, 8>(
                input,
                in_ptr,
                out_ptr,
                outer_size,
                dim_size,
                std::min<int64_t>(outer_size, 5),
                q);
      }
      if (launched) {
        return true;
      }
    }
  }

  if (in_bytes * 40 <= 9 * 1024 * 1024 && outer_size <= 262144) {
    using RowKer = LseFwdRow1WGKernel<inscalar_t, outscalar_t, accscalar_t>;
    if (at::xpu::getKernelMaxWorkGroupSize<RowKer>() >= 1024) {
      RowKer kfn{};
      kfn.in_data = in_ptr;
      kfn.out_data = out_ptr;
      kfn.dim_size = dim_size;
      sycl_kernel_submit(outer_size * 1024, 1024, q, kfn);
      return true;
    }
    return false;
  }

  using PersKer =
      LseFwdPersistentWGKernel<inscalar_t, outscalar_t, accscalar_t>;
  if (at::xpu::getKernelMaxWorkGroupSize<PersKer>() < 1024) {
    return false;
  }
  int64_t act_bytes =
      dim_size * static_cast<int64_t>(sizeof(inscalar_t) + sizeof(outscalar_t));
  int64_t max_wgs = (act_bytes * 40 <= 10 * 1024 * 1024)
      ? 40
      : ((act_bytes * 20 <= 10 * 1024 * 1024)
             ? 20
             : std::max<int64_t>(1, (10 * 1024 * 1024) / act_bytes));
  int64_t nwgs = std::min<int64_t>(outer_size, max_wgs);
  PersKer kfn{};
  kfn.in_data = in_ptr;
  kfn.out_data = out_ptr;
  kfn.outer_size = outer_size;
  kfn.dim_size = dim_size;
  kfn.num_wgs = nwgs;
  sycl_kernel_submit(nwgs * 1024, 1024, q, kfn);
  return true;
}

inline bool try_log_softmax_fwd(
    const Tensor& input_,
    int64_t dim_,
    bool half_to_float,
    const Tensor& output) {
  if (half_to_float) {
    TORCH_CHECK(
        input_.scalar_type() == at::ScalarType::Half,
        "conversion is supported for Half type only");
  }
  if (!at::native::canUse32BitIndexMath(input_) ||
      !at::native::canUse32BitIndexMath(output) || input_.is_alias_of(output)) {
    return false;
  }
  const int64_t ndim_check = input_.dim() == 0 ? 1 : input_.dim();
  const int64_t dim_check = at::maybe_wrap_dim(dim_, ndim_check);
  TORCH_CHECK(
      dim_check >= 0 && dim_check < ndim_check,
      "dim must be non-negative and less than input dimensions");
  if (input_.numel() == 0) {
    return true;
  }
  if (input_.dim() > 0) {
    int64_t inner_size = 1;
    for (int64_t i = dim_check + 1; i < input_.dim(); ++i) {
      inner_size *= input_.size(i);
    }
    if (inner_size > 1) {
      return false;
    }
  }

  auto input = input_.contiguous();
  bool out_contig = output.is_contiguous();
  auto out_work =
      out_contig ? output : at::empty(input.sizes(), output.options());
  if (input.dim() == 0) {
    input = input.view(1);
  }
  int64_t dim = at::maybe_wrap_dim(dim_, input.dim());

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
            launched = dispatch_lse_fwd<scalar_t, accscalar_t, accscalar_t>(
                input, out_work, dim);
            return;
          }
        }
        launched = dispatch_lse_fwd<scalar_t, scalar_t, accscalar_t>(
            input, out_work, dim);
      });
  if (launched && !out_contig) {
    output.copy_(out_work);
  }
  return launched;
}

} // namespace log_smx_fwd_opt

namespace log_smx_bwd_opt {

template <typename T>
inline float to_f32(T x) {
  return static_cast<float>(x);
}

template <typename T>
inline T from_f32(float x) {
  return static_cast<T>(x);
}

template <typename outscalar_t>
inline float unpack_lo_f32(uint32_t u) {
  if constexpr (std::is_same_v<outscalar_t, at::BFloat16>) {
    return sycl::bit_cast<float>(u << 16);
  } else {
    uint16_t bits = static_cast<uint16_t>(u & 0xFFFFu);
    return static_cast<float>(sycl::bit_cast<sycl::half>(bits));
  }
}

template <typename outscalar_t>
inline float unpack_hi_f32(uint32_t u) {
  if constexpr (std::is_same_v<outscalar_t, at::BFloat16>) {
    return sycl::bit_cast<float>(u & 0xFFFF0000u);
  } else {
    uint16_t bits = static_cast<uint16_t>(u >> 16);
    return static_cast<float>(sycl::bit_cast<sycl::half>(bits));
  }
}

template <typename inscalar_t>
inline uint32_t pack_2x16(float a, float b) {
  if constexpr (std::is_same_v<inscalar_t, at::BFloat16>) {
    at::BFloat16 ba = static_cast<at::BFloat16>(a);
    at::BFloat16 bb = static_cast<at::BFloat16>(b);
    return static_cast<uint32_t>(ba.x) | (static_cast<uint32_t>(bb.x) << 16);
  } else {
    uint16_t ha = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(a));
    uint16_t hb = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(b));
    return static_cast<uint32_t>(ha) | (static_cast<uint32_t>(hb) << 16);
  }
}

template <typename outscalar_t>
inline float sum_uint4(const sycl::uint4& v) {
  if constexpr (sizeof(outscalar_t) == 4) {
    float s0 = sycl::bit_cast<float>(v.x()) + sycl::bit_cast<float>(v.y());
    float s1 = sycl::bit_cast<float>(v.z()) + sycl::bit_cast<float>(v.w());
    return s0 + s1;
  } else {
    float s0 =
        unpack_lo_f32<outscalar_t>(v.x()) + unpack_hi_f32<outscalar_t>(v.x());
    float s1 =
        unpack_lo_f32<outscalar_t>(v.y()) + unpack_hi_f32<outscalar_t>(v.y());
    float s2 =
        unpack_lo_f32<outscalar_t>(v.z()) + unpack_hi_f32<outscalar_t>(v.z());
    float s3 =
        unpack_lo_f32<outscalar_t>(v.w()) + unpack_hi_f32<outscalar_t>(v.w());
    return (s0 + s1) + (s2 + s3);
  }
}

template <typename inscalar_t, typename outscalar_t, bool is_same_dtype>
inline void store_eval_uint4(
    inscalar_t* gi_ptr,
    const sycl::uint4& vgo,
    const sycl::uint4& vout,
    float row_sum) {
  if constexpr (sizeof(outscalar_t) == 4) {
    float r0 = sycl::bit_cast<float>(vgo.x()) -
        sycl::exp(sycl::bit_cast<float>(vout.x())) * row_sum;
    float r1 = sycl::bit_cast<float>(vgo.y()) -
        sycl::exp(sycl::bit_cast<float>(vout.y())) * row_sum;
    float r2 = sycl::bit_cast<float>(vgo.z()) -
        sycl::exp(sycl::bit_cast<float>(vout.z())) * row_sum;
    float r3 = sycl::bit_cast<float>(vgo.w()) -
        sycl::exp(sycl::bit_cast<float>(vout.w())) * row_sum;
    if constexpr (is_same_dtype) {
      *reinterpret_cast<sycl::uint4*>(gi_ptr) = sycl::uint4(
          sycl::bit_cast<uint32_t>(r0),
          sycl::bit_cast<uint32_t>(r1),
          sycl::bit_cast<uint32_t>(r2),
          sycl::bit_cast<uint32_t>(r3));
    } else if ((reinterpret_cast<uintptr_t>(gi_ptr) & 7u) == 0u) {
      *reinterpret_cast<sycl::uint2*>(gi_ptr) = sycl::uint2(
          pack_2x16<inscalar_t>(r0, r1), pack_2x16<inscalar_t>(r2, r3));
    } else {
      gi_ptr[0] = from_f32<inscalar_t>(r0);
      gi_ptr[1] = from_f32<inscalar_t>(r1);
      gi_ptr[2] = from_f32<inscalar_t>(r2);
      gi_ptr[3] = from_f32<inscalar_t>(r3);
    }
  } else {
    const uint32_t ugo[4] = {vgo.x(), vgo.y(), vgo.z(), vgo.w()};
    const uint32_t uout[4] = {vout.x(), vout.y(), vout.z(), vout.w()};
    uint32_t packed[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float go0 = unpack_lo_f32<outscalar_t>(ugo[k]);
      float go1 = unpack_hi_f32<outscalar_t>(ugo[k]);
      float out0 = unpack_lo_f32<outscalar_t>(uout[k]);
      float out1 = unpack_hi_f32<outscalar_t>(uout[k]);
      packed[k] = pack_2x16<inscalar_t>(
          go0 - sycl::exp(out0) * row_sum, go1 - sycl::exp(out1) * row_sum);
    }
    if constexpr (is_same_dtype) {
      *reinterpret_cast<sycl::uint4*>(gi_ptr) =
          sycl::uint4(packed[0], packed[1], packed[2], packed[3]);
    }
  }
}

template <typename inscalar_t, typename outscalar_t, bool is_same_dtype>
inline int64_t compute_row_peel(
    const outscalar_t* go_row,
    const outscalar_t* out_row,
    const inscalar_t* gi_row,
    int64_t dim_size) {
  uintptr_t a_go = reinterpret_cast<uintptr_t>(go_row);
  uintptr_t a_out = reinterpret_cast<uintptr_t>(out_row);
  uintptr_t a_gi = reinterpret_cast<uintptr_t>(gi_row);
  if ((a_go % sizeof(outscalar_t) == 0) && (a_out % sizeof(outscalar_t) == 0) &&
      (a_gi % sizeof(inscalar_t) == 0)) {
    if (((a_go & 63u) == (a_out & 63u)) &&
        (!is_same_dtype || ((a_go & 63u) == (a_gi & 63u)))) {
      int64_t p = static_cast<int64_t>(
          ((64u - static_cast<uint32_t>(a_go & 63u)) & 63u) /
          sizeof(outscalar_t));
      return p < dim_size ? p : dim_size;
    }
    if (((a_go & 15u) == (a_out & 15u)) &&
        (!is_same_dtype || ((a_go & 15u) == (a_gi & 15u)))) {
      int64_t p = static_cast<int64_t>(
          ((16u - static_cast<uint32_t>(a_go & 15u)) & 15u) /
          sizeof(outscalar_t));
      return p < dim_size ? p : dim_size;
    }
  }
  return dim_size;
}

template <typename SG>
inline float sg_reduce_sum32(const SG& sg, float val) {
  val += sycl::permute_group_by_xor(sg, val, 16);
  val += sycl::permute_group_by_xor(sg, val, 8);
  val += sycl::permute_group_by_xor(sg, val, 4);
  val += sycl::permute_group_by_xor(sg, val, 2);
  val += sycl::permute_group_by_xor(sg, val, 1);
  return val;
}

// Paths A & B: LLC-capped persistent WG-per-row 2-pass kernel (kWG = 1024 in
// compact register usage)
// - Pass 1: exact 16B-aligned left-to-right reduction + sycl::reduce_over_group
// (0.0 diff vs baseline)
// - Pass 2: 64B cache-line peel + uint4 vector stores (eliminates RFO merge
// reads; reads gradOutput from LLC)
template <typename inscalar_t, typename outscalar_t, bool is_same_dtype>
struct LseBwdRow2PassKernel {
  static constexpr int kVec = 16 / sizeof(outscalar_t);
  using vec_t = at::native::memory::aligned_vector<outscalar_t, kVec>;

  inscalar_t* gradInput_;
  const outscalar_t* output_;
  const outscalar_t* gradOutput_;
  int64_t dim_size_;
  int64_t outer_size_;
  int local_size_;

  void operator()(sycl::nd_item<1> item) const {
    const int tid = static_cast<int>(item.get_local_id(0));
    const int64_t num_wgs = static_cast<int64_t>(item.get_group_range(0));

    for (int64_t row = static_cast<int64_t>(item.get_group(0));
         row < outer_size_;
         row += num_wgs) {
      const int64_t row_off = row * dim_size_;
      const outscalar_t* go_row = gradOutput_ + row_off;
      const outscalar_t* out_row = output_ + row_off;
      inscalar_t* gi_row = gradInput_ + row_off;

      float sum_value = 0.0f;
      const uintptr_t a_go = reinterpret_cast<uintptr_t>(go_row);
      if ((a_go % sizeof(outscalar_t)) == 0u) {
        const int64_t head_raw = static_cast<int64_t>(
            ((16u - static_cast<uint32_t>(a_go & 15u)) & 15u) /
            sizeof(outscalar_t));
        const int64_t head = head_raw < dim_size_ ? head_raw : dim_size_;
        const int64_t body_vecs = (dim_size_ - head) / kVec;
        const int64_t tail_start = head + body_vecs * kVec;
        for (int64_t idx = tid; idx < head; idx += local_size_) {
          sum_value += to_f32(go_row[idx]);
        }
        const vec_t* vec_go = reinterpret_cast<const vec_t*>(go_row + head);
        for (int64_t i = tid; i < body_vecs; i += local_size_) {
          const vec_t v = vec_go[i];
#pragma unroll
          for (int j = 0; j < kVec; ++j) {
            sum_value += to_f32(v[j]);
          }
        }
        for (int64_t idx = tail_start + tid; idx < dim_size_;
             idx += local_size_) {
          sum_value += to_f32(go_row[idx]);
        }
      } else {
        for (int64_t i = tid; i < dim_size_; i += local_size_) {
          sum_value += to_f32(go_row[i]);
        }
      }

      const float row_sum = sycl::reduce_over_group(
          item.get_group(), sum_value, sycl::plus<float>());

      const int64_t peel =
          compute_row_peel<inscalar_t, outscalar_t, is_same_dtype>(
              go_row, out_row, gi_row, dim_size_);
      const int64_t body_vecs = (dim_size_ - peel) / kVec;
      const int64_t tail_start = peel + body_vecs * kVec;

      for (int64_t idx = tid; idx < peel; idx += local_size_) {
        gi_row[idx] = from_f32<inscalar_t>(
            to_f32(go_row[idx]) - sycl::exp(to_f32(out_row[idx])) * row_sum);
      }
      const sycl::uint4* go_vec64 =
          reinterpret_cast<const sycl::uint4*>(go_row + peel);
      const sycl::uint4* out_vec64 =
          reinterpret_cast<const sycl::uint4*>(out_row + peel);
      inscalar_t* gi_body = gi_row + peel;
      for (int64_t v = tid; v < body_vecs; v += local_size_) {
        store_eval_uint4<inscalar_t, outscalar_t, is_same_dtype>(
            gi_body + v * kVec, go_vec64[v], out_vec64[v], row_sum);
      }
      for (int64_t idx = tail_start + tid; idx < dim_size_;
           idx += local_size_) {
        gi_row[idx] = from_f32<inscalar_t>(
            to_f32(go_row[idx]) - sycl::exp(to_f32(out_row[idx])) * row_sum);
      }

      if (row + num_wgs < outer_size_) {
        sycl::group_barrier(item.get_group());
      }
    }
  }
};

struct alignas(64) TeamSync {
  float sg_sums[2][32];
  uint32_t arrived;
  uint32_t epoch;
  uint32_t pad[14];
};
static_assert(sizeof(TeamSync) == 320, "TeamSync size mismatch");

// Path A+: LLC-resident persistent multi-WG Team 2-pass kernel for ultra-wide
// rows (inner_size == 1 && row_bytes >= 256 KB && outer_size >= 4):
// - 4 teams x 8 WGs (32 WGs = 256 subgroups, 12.29 MB active << last-level
// cache) for row_bytes >= 768 KB
// - 8 teams x 8 WGs (64 WGs = 512 subgroups, 12.00 MB active << last-level
// cache) for 256 KB <= row_bytes < 768 KB
// - Pass 1 (team_wg < 4, 1024 lanes/team): 4x load-ahead prefetched exact
// 16B-aligned left-to-right sum
//   + 32-subgroup sycl::reduce_over_group (100% bitwise identical to baseline)
// - Team Epoch Barrier: deadlock-free (<= 64 <= 80 co-resident WGs),
// double-buffered sg_sums[2][32]
// - Pass 2 (all 8 WGs = 2048 lanes/team): 64B cache-line peel + 2x unrolled
// uint4 eval/stores
template <typename inscalar_t, typename outscalar_t, bool is_same_dtype>
struct LseBwdTeamLargeRowKernel : public __SYCL_KER_CONFIG_CONVENTION__ {
  static constexpr uint32_t kWG = 256;
  static constexpr uint32_t kTeamWGs = 4;
  static constexpr int kPass1Threads = 1024;
  static constexpr int kPass2Threads = 1024;
  static constexpr int kVec = 16 / sizeof(outscalar_t);
  using vec_t = at::native::memory::aligned_vector<outscalar_t, kVec>;

  inscalar_t* gradInput_;
  const outscalar_t* output_;
  const outscalar_t* gradOutput_;
  TeamSync* sync_;
  int64_t dim_size_;
  int64_t outer_size_;
  uint32_t num_teams_;
  sycl_local_acc_t<float, 1> slm_row_sum_;

  void sycl_ker_config_convention(sycl::handler& cgh) {
    slm_row_sum_ = sycl_local_acc_t<float, 1>(sycl::range<1>(9), cgh);
  }

  SYCL_REQD_SUB_GROUP_SIZE(32) void operator()(sycl::nd_item<1> item) const {
    const uint32_t tid = static_cast<uint32_t>(item.get_local_id(0));
    const uint32_t group_id = static_cast<uint32_t>(item.get_group(0));
    const uint32_t team_id = group_id / kTeamWGs;
    const uint32_t team_wg = group_id % kTeamWGs;
    auto sg = item.get_sub_group();
    const uint32_t sg_id = static_cast<uint32_t>(sg.get_group_linear_id());
    const uint32_t sg_lid = static_cast<uint32_t>(sg.get_local_linear_id());

    uint32_t cur_epoch = 0u;
    for (int64_t row = static_cast<int64_t>(team_id); row < outer_size_;
         row += static_cast<int64_t>(num_teams_)) {
      const uint32_t slot = cur_epoch & 1u;
      const uint32_t target_epoch = cur_epoch + 1u;

      const int64_t row_off = row * dim_size_;
      const outscalar_t* go_row = gradOutput_ + row_off;
      const outscalar_t* out_row = output_ + row_off;
      inscalar_t* gi_row = gradInput_ + row_off;

      const int team_tid = static_cast<int>(team_wg * kWG + tid);
      float sum_value = 0.0f;
      const uintptr_t a_go = reinterpret_cast<uintptr_t>(go_row);
      if ((a_go % sizeof(outscalar_t)) == 0u) {
        const int64_t head_raw = static_cast<int64_t>(
            ((16u - static_cast<uint32_t>(a_go & 15u)) & 15u) /
            sizeof(outscalar_t));
        const int64_t head = head_raw < dim_size_ ? head_raw : dim_size_;
        const int64_t body_vecs = (dim_size_ - head) / kVec;
        const int64_t tail_start = head + body_vecs * kVec;
        for (int64_t idx = team_tid; idx < head; idx += kPass1Threads) {
          sum_value += to_f32(go_row[idx]);
        }
        const vec_t* vec_go = reinterpret_cast<const vec_t*>(go_row + head);
        int64_t i = team_tid;
        for (; i + 7 * kPass1Threads < body_vecs; i += 8 * kPass1Threads) {
          const vec_t v0 = vec_go[i];
          const vec_t v1 = vec_go[i + kPass1Threads];
          const vec_t v2 = vec_go[i + 2 * kPass1Threads];
          const vec_t v3 = vec_go[i + 3 * kPass1Threads];
          const vec_t v4 = vec_go[i + 4 * kPass1Threads];
          const vec_t v5 = vec_go[i + 5 * kPass1Threads];
          const vec_t v6 = vec_go[i + 6 * kPass1Threads];
          const vec_t v7 = vec_go[i + 7 * kPass1Threads];
#pragma unroll
          for (int j = 0; j < kVec; ++j) {
            sum_value += to_f32(v0[j]);
          }
#pragma unroll
          for (int j = 0; j < kVec; ++j) {
            sum_value += to_f32(v1[j]);
          }
#pragma unroll
          for (int j = 0; j < kVec; ++j) {
            sum_value += to_f32(v2[j]);
          }
#pragma unroll
          for (int j = 0; j < kVec; ++j) {
            sum_value += to_f32(v3[j]);
          }
#pragma unroll
          for (int j = 0; j < kVec; ++j) {
            sum_value += to_f32(v4[j]);
          }
#pragma unroll
          for (int j = 0; j < kVec; ++j) {
            sum_value += to_f32(v5[j]);
          }
#pragma unroll
          for (int j = 0; j < kVec; ++j) {
            sum_value += to_f32(v6[j]);
          }
#pragma unroll
          for (int j = 0; j < kVec; ++j) {
            sum_value += to_f32(v7[j]);
          }
        }
        for (; i < body_vecs; i += kPass1Threads) {
          const vec_t v = vec_go[i];
#pragma unroll
          for (int j = 0; j < kVec; ++j) {
            sum_value += to_f32(v[j]);
          }
        }
        for (int64_t idx = tail_start + team_tid; idx < dim_size_;
             idx += kPass1Threads) {
          sum_value += to_f32(go_row[idx]);
        }
      } else {
        for (int64_t i = team_tid; i < dim_size_; i += kPass1Threads) {
          sum_value += to_f32(go_row[i]);
        }
      }

      const float sg_sum =
          sycl::reduce_over_group(sg, sum_value, sycl::plus<float>());
      if (sg_lid == 0u) {
        slm_row_sum_[sg_id] = sg_sum;
      }
      sycl::group_barrier(item.get_group());
      if (sg_id == 0u) {
        if (sg_lid < 8u) {
          sycl::atomic_ref<
              float,
              sycl::memory_order::relaxed,
              sycl::memory_scope::device,
              sycl::access::address_space::global_space>(
              sync_[team_id].sg_sums[slot][team_wg * 8u + sg_lid])
              .store(slm_row_sum_[sg_lid]);
        }
        sycl::group_barrier(sg);
        if (sg_lid == 0u) {
          sycl::atomic_ref<
              uint32_t,
              sycl::memory_order::acq_rel,
              sycl::memory_scope::device,
              sycl::access::address_space::global_space>
              arr_ref(sync_[team_id].arrived);
          sycl::atomic_ref<
              uint32_t,
              sycl::memory_order::acq_rel,
              sycl::memory_scope::device,
              sycl::access::address_space::global_space>
              epoch_ref(sync_[team_id].epoch);
          const uint32_t prev = arr_ref.fetch_add(1u);
          if (prev + 1u == kTeamWGs) {
            arr_ref.store(0u, sycl::memory_order::relaxed);
            epoch_ref.store(target_epoch, sycl::memory_order::release);
          } else {
            while (epoch_ref.load(sycl::memory_order::acquire) !=
                   target_epoch) {
            }
          }
        }
        sycl::group_barrier(sg);
        const float v = sycl::atomic_ref<
                            float,
                            sycl::memory_order::relaxed,
                            sycl::memory_scope::device,
                            sycl::access::address_space::global_space>(
                            sync_[team_id].sg_sums[slot][sg_lid])
                            .load();
        const float rsum = sycl::reduce_over_group(sg, v, sycl::plus<float>());
        if (sg_lid == 0u) {
          slm_row_sum_[8] = rsum;
        }
      }
      cur_epoch = target_epoch;
      sycl::group_barrier(item.get_group());
      const float row_sum = slm_row_sum_[8];

      const int64_t p2_tid = static_cast<int64_t>(team_wg * kWG + tid);
      constexpr int64_t p2_stride = kPass2Threads;
      const int64_t peel =
          compute_row_peel<inscalar_t, outscalar_t, is_same_dtype>(
              go_row, out_row, gi_row, dim_size_);
      const int64_t body_vecs = (dim_size_ - peel) / kVec;
      const int64_t tail_start = peel + body_vecs * kVec;

      for (int64_t idx = p2_tid; idx < peel; idx += p2_stride) {
        gi_row[idx] = from_f32<inscalar_t>(
            to_f32(go_row[idx]) - sycl::exp(to_f32(out_row[idx])) * row_sum);
      }
      const sycl::uint4* go_vec64 =
          reinterpret_cast<const sycl::uint4*>(go_row + peel);
      const sycl::uint4* out_vec64 =
          reinterpret_cast<const sycl::uint4*>(out_row + peel);
      inscalar_t* gi_body = gi_row + peel;
      int64_t v = p2_tid;
      for (; v + 3 * p2_stride < body_vecs; v += 4 * p2_stride) {
        const sycl::uint4 vgo0 = go_vec64[v];
        const sycl::uint4 vout0 = out_vec64[v];
        const sycl::uint4 vgo1 = go_vec64[v + p2_stride];
        const sycl::uint4 vout1 = out_vec64[v + p2_stride];
        const sycl::uint4 vgo2 = go_vec64[v + 2 * p2_stride];
        const sycl::uint4 vout2 = out_vec64[v + 2 * p2_stride];
        const sycl::uint4 vgo3 = go_vec64[v + 3 * p2_stride];
        const sycl::uint4 vout3 = out_vec64[v + 3 * p2_stride];
        store_eval_uint4<inscalar_t, outscalar_t, is_same_dtype>(
            gi_body + v * kVec, vgo0, vout0, row_sum);
        store_eval_uint4<inscalar_t, outscalar_t, is_same_dtype>(
            gi_body + (v + p2_stride) * kVec, vgo1, vout1, row_sum);
        store_eval_uint4<inscalar_t, outscalar_t, is_same_dtype>(
            gi_body + (v + 2 * p2_stride) * kVec, vgo2, vout2, row_sum);
        store_eval_uint4<inscalar_t, outscalar_t, is_same_dtype>(
            gi_body + (v + 3 * p2_stride) * kVec, vgo3, vout3, row_sum);
      }
      for (; v < body_vecs; v += p2_stride) {
        store_eval_uint4<inscalar_t, outscalar_t, is_same_dtype>(
            gi_body + v * kVec, go_vec64[v], out_vec64[v], row_sum);
      }
      for (int64_t idx = tail_start + p2_tid; idx < dim_size_;
           idx += p2_stride) {
        gi_row[idx] = from_f32<inscalar_t>(
            to_f32(go_row[idx]) - sycl::exp(to_f32(out_row[idx])) * row_sum);
      }
    }
  }
};

// Path C1: 1 sub-group size 32 subgroup per row (WG=128 = 4 rows/WG), 0 SLM, 0
// barriers
template <typename inscalar_t, typename outscalar_t, bool is_same_dtype>
struct LseBwdSG1PassKernel {
  static constexpr uint32_t kWG = 128;
  static constexpr uint32_t kRowsPerWG = kWG / 32;
  static constexpr uint32_t kVec = 16 / sizeof(outscalar_t);
  static constexpr uint32_t kMaxVecs = (sizeof(outscalar_t) == 2) ? 2 : 1;
  static constexpr uint32_t kMaxS = kMaxVecs * kVec;

  inscalar_t* gradInput_;
  const outscalar_t* output_;
  const outscalar_t* gradOutput_;
  int64_t dim_size_;
  int64_t outer_size_;

  SYCL_REQD_SUB_GROUP_SIZE(32) void operator()(sycl::nd_item<1> item) const {
    auto sg = item.get_sub_group();
    const uint32_t sg_id = static_cast<uint32_t>(sg.get_group_linear_id());
    const uint32_t sg_lid = static_cast<uint32_t>(sg.get_local_linear_id());
    const int64_t row =
        static_cast<int64_t>(item.get_group(0)) * kRowsPerWG + sg_id;
    if (row >= outer_size_) {
      return;
    }

    const int64_t row_off = row * dim_size_;
    const outscalar_t* go_row = gradOutput_ + row_off;
    const outscalar_t* out_row = output_ + row_off;
    inscalar_t* gi_row = gradInput_ + row_off;
    const uint32_t dim_u32 = static_cast<uint32_t>(dim_size_);

    const bool vec_ok = ((reinterpret_cast<uintptr_t>(go_row) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out_row) & 15u) == 0u) &&
        (is_same_dtype ? ((reinterpret_cast<uintptr_t>(gi_row) & 15u) == 0u)
                       : ((reinterpret_cast<uintptr_t>(gi_row) & 7u) == 0u)) &&
        ((dim_u32 % kVec) == 0u);

    if (vec_ok) {
      sycl::uint4 vgo[kMaxVecs];
      sycl::uint4 vout[kMaxVecs];
      float local_sum = 0.0f;
#pragma unroll
      for (uint32_t u = 0; u < kMaxVecs; ++u) {
        const uint32_t elem_idx = (u * 32u + sg_lid) * kVec;
        if (elem_idx < dim_u32) {
          vgo[u] = *reinterpret_cast<const sycl::uint4*>(go_row + elem_idx);
          vout[u] = *reinterpret_cast<const sycl::uint4*>(out_row + elem_idx);
          local_sum += sum_uint4<outscalar_t>(vgo[u]);
        }
      }
      const float row_sum = sg_reduce_sum32(sg, local_sum);
#pragma unroll
      for (uint32_t u = 0; u < kMaxVecs; ++u) {
        const uint32_t elem_idx = (u * 32u + sg_lid) * kVec;
        if (elem_idx < dim_u32) {
          store_eval_uint4<inscalar_t, outscalar_t, is_same_dtype>(
              gi_row + elem_idx, vgo[u], vout[u], row_sum);
        }
      }
    } else {
      float r_go[kMaxS];
      float r_out[kMaxS];
      float local_sum = 0.0f;
#pragma unroll
      for (uint32_t s = 0; s < kMaxS; ++s) {
        const uint32_t idx = sg_lid + s * 32u;
        if (idx < dim_u32) {
          const float g = to_f32(go_row[idx]);
          r_go[s] = g;
          r_out[s] = to_f32(out_row[idx]);
          local_sum += g;
        }
      }
      const float row_sum = sg_reduce_sum32(sg, local_sum);
#pragma unroll
      for (uint32_t s = 0; s < kMaxS; ++s) {
        const uint32_t idx = sg_lid + s * 32u;
        if (idx < dim_u32) {
          gi_row[idx] =
              from_f32<inscalar_t>(r_go[s] - sycl::exp(r_out[s]) * row_sum);
        }
      }
    }
  }
};

// Path C2: 1 WG of kWGSize (128 or 256) threads per row, 1 uint4/thread, 1
// barrier
template <
    uint32_t kWGSize,
    typename inscalar_t,
    typename outscalar_t,
    bool is_same_dtype>
struct LseBwdWG1PassKernel : public __SYCL_KER_CONFIG_CONVENTION__ {
  static constexpr uint32_t kWG = kWGSize;
  static constexpr uint32_t kSubgroups = kWG / 32;
  static constexpr uint32_t kVec = 16 / sizeof(outscalar_t);

  inscalar_t* gradInput_;
  const outscalar_t* output_;
  const outscalar_t* gradOutput_;
  int64_t dim_size_;
  sycl_local_acc_t<float, 1> slm_sum_;

  void sycl_ker_config_convention(sycl::handler& cgh) {
    slm_sum_ = sycl_local_acc_t<float, 1>(sycl::range<1>(kSubgroups), cgh);
  }

  SYCL_REQD_SUB_GROUP_SIZE(32) void operator()(sycl::nd_item<1> item) const {
    const int64_t row = static_cast<int64_t>(item.get_group(0));
    const uint32_t tid = static_cast<uint32_t>(item.get_local_id(0));
    auto sg = item.get_sub_group();
    const uint32_t sg_id = static_cast<uint32_t>(sg.get_group_linear_id());
    const uint32_t sg_lid = static_cast<uint32_t>(sg.get_local_linear_id());

    const int64_t row_off = row * dim_size_;
    const outscalar_t* go_row = gradOutput_ + row_off;
    const outscalar_t* out_row = output_ + row_off;
    inscalar_t* gi_row = gradInput_ + row_off;
    const uint32_t dim_u32 = static_cast<uint32_t>(dim_size_);

    const bool vec_ok = ((reinterpret_cast<uintptr_t>(go_row) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out_row) & 15u) == 0u) &&
        (is_same_dtype ? ((reinterpret_cast<uintptr_t>(gi_row) & 15u) == 0u)
                       : ((reinterpret_cast<uintptr_t>(gi_row) & 7u) == 0u)) &&
        ((dim_u32 % kVec) == 0u);

    if (vec_ok) {
      sycl::uint4 vgo{};
      sycl::uint4 vout{};
      float local_sum = 0.0f;
      const uint32_t elem_idx = tid * kVec;
      if (elem_idx < dim_u32) {
        vgo = *reinterpret_cast<const sycl::uint4*>(go_row + elem_idx);
        vout = *reinterpret_cast<const sycl::uint4*>(out_row + elem_idx);
        local_sum = sum_uint4<outscalar_t>(vgo);
      }
      local_sum = sg_reduce_sum32(sg, local_sum);
      if (sg_lid == 0u) {
        slm_sum_[sg_id] = local_sum;
      }
      sycl::group_barrier(item.get_group());
      float row_sum = (sg_lid < kSubgroups) ? slm_sum_[sg_lid] : 0.0f;
      row_sum = sg_reduce_sum32(sg, row_sum);

      if (elem_idx < dim_u32) {
        store_eval_uint4<inscalar_t, outscalar_t, is_same_dtype>(
            gi_row + elem_idx, vgo, vout, row_sum);
      }
    } else {
      float r_go[kVec];
      float r_out[kVec];
      float local_sum = 0.0f;
#pragma unroll
      for (uint32_t s = 0; s < kVec; ++s) {
        const uint32_t idx = tid + s * kWG;
        if (idx < dim_u32) {
          const float g = to_f32(go_row[idx]);
          r_go[s] = g;
          r_out[s] = to_f32(out_row[idx]);
          local_sum += g;
        }
      }
      local_sum = sg_reduce_sum32(sg, local_sum);
      if (sg_lid == 0u) {
        slm_sum_[sg_id] = local_sum;
      }
      sycl::group_barrier(item.get_group());
      float row_sum = (sg_lid < kSubgroups) ? slm_sum_[sg_lid] : 0.0f;
      row_sum = sg_reduce_sum32(sg, row_sum);

#pragma unroll
      for (uint32_t s = 0; s < kVec; ++s) {
        const uint32_t idx = tid + s * kWG;
        if (idx < dim_u32) {
          gi_row[idx] =
              from_f32<inscalar_t>(r_go[s] - sycl::exp(r_out[s]) * row_sum);
        }
      }
    }
  }
};

template <typename inscalar_t, typename outscalar_t, bool is_same_dtype>
inline void dispatch_lsb(
    at::Tensor& grad_input,
    const at::Tensor& out,
    const at::Tensor& grad,
    int64_t outer_size,
    int64_t dim_size) {
  auto& q = getCurrentSYCLQueue();
  inscalar_t* gi_ptr = grad_input.mutable_data_ptr<inscalar_t>();
  const outscalar_t* out_ptr = out.const_data_ptr<outscalar_t>();
  const outscalar_t* go_ptr = grad.const_data_ptr<outscalar_t>();

  constexpr int64_t kVec = 16 / sizeof(outscalar_t);
  constexpr int64_t kSGMaxDim =
      (sizeof(outscalar_t) == 2) ? (64 * kVec) : (32 * kVec);
  const int64_t row_bytes =
      dim_size * static_cast<int64_t>(sizeof(outscalar_t));
  const uint32_t max_cu =
      q.get_device().get_info<sycl::info::device::max_compute_units>();

  if (dim_size <= kSGMaxDim && outer_size >= 1024) {
    using Ker = LseBwdSG1PassKernel<inscalar_t, outscalar_t, is_same_dtype>;
    const int64_t num_wgs =
        (outer_size + Ker::kRowsPerWG - 1) / Ker::kRowsPerWG;
    Ker ker{};
    ker.gradInput_ = gi_ptr;
    ker.output_ = out_ptr;
    ker.gradOutput_ = go_ptr;
    ker.dim_size_ = dim_size;
    ker.outer_size_ = outer_size;
    sycl_kernel_submit(
        num_wgs * static_cast<int64_t>(Ker::kWG),
        static_cast<int64_t>(Ker::kWG),
        q,
        ker);
  } else if (dim_size <= 128 * kVec) {
    using Ker =
        LseBwdWG1PassKernel<128, inscalar_t, outscalar_t, is_same_dtype>;
    Ker ker{};
    ker.gradInput_ = gi_ptr;
    ker.output_ = out_ptr;
    ker.gradOutput_ = go_ptr;
    ker.dim_size_ = dim_size;
    sycl_kernel_submit(
        outer_size * static_cast<int64_t>(Ker::kWG),
        static_cast<int64_t>(Ker::kWG),
        q,
        ker);
  } else if (dim_size <= 256 * kVec) {
    using Ker =
        LseBwdWG1PassKernel<256, inscalar_t, outscalar_t, is_same_dtype>;
    Ker ker{};
    ker.gradInput_ = gi_ptr;
    ker.output_ = out_ptr;
    ker.gradOutput_ = go_ptr;
    ker.dim_size_ = dim_size;
    sycl_kernel_submit(
        outer_size * static_cast<int64_t>(Ker::kWG),
        static_cast<int64_t>(Ker::kWG),
        q,
        ker);
  } else if (
      row_bytes >= 768 * 1024 && outer_size >= 5 && max_cu >= 64u &&
      at::xpu::getKernelMaxWorkGroupSize<
          LseBwdTeamLargeRowKernel<inscalar_t, outscalar_t, is_same_dtype>>() >=
          256) {
    using Ker =
        LseBwdTeamLargeRowKernel<inscalar_t, outscalar_t, is_same_dtype>;
    const uint32_t max_safe_teams =
        std::max<uint32_t>(1u, max_cu / (4u * Ker::kTeamWGs));
    const uint32_t num_teams = std::min<uint32_t>(5u, max_safe_teams);
    at::Tensor sync_buf = at::zeros(
        {static_cast<int64_t>(num_teams * sizeof(TeamSync) / sizeof(int32_t))},
        grad.options().dtype(at::kInt));
    const int64_t total_wgs = static_cast<int64_t>(num_teams) * Ker::kTeamWGs;
    Ker ker{};
    ker.gradInput_ = gi_ptr;
    ker.output_ = out_ptr;
    ker.gradOutput_ = go_ptr;
    ker.sync_ =
        reinterpret_cast<TeamSync*>(sync_buf.mutable_data_ptr<int32_t>());
    ker.dim_size_ = dim_size;
    ker.outer_size_ = outer_size;
    ker.num_teams_ = num_teams;
    sycl_kernel_submit(
        total_wgs * static_cast<int64_t>(Ker::kWG),
        static_cast<int64_t>(Ker::kWG),
        q,
        ker);
  } else {
    using Ker = LseBwdRow2PassKernel<inscalar_t, outscalar_t, is_same_dtype>;
    const int64_t max_wg = at::xpu::getKernelMaxWorkGroupSize<Ker>();
    const int64_t local_size = std::max<int64_t>(
        1, std::min<int64_t>((dim_size + kVec - 1) / kVec, max_wg));
    const int64_t num_wgs = (row_bytes >= 256 * 1024)
        ? std::min<int64_t>(outer_size, 20)
        : outer_size;

    Ker ker{};
    ker.gradInput_ = gi_ptr;
    ker.output_ = out_ptr;
    ker.gradOutput_ = go_ptr;
    ker.dim_size_ = dim_size;
    ker.outer_size_ = outer_size;
    ker.local_size_ = static_cast<int>(local_size);
    sycl_kernel_submit(num_wgs * local_size, local_size, q, ker);
  }
}

inline bool try_log_softmax_backward(
    const Tensor& grad_output,
    const Tensor& output,
    int64_t dim_,
    bool half_to_float,
    const Tensor& grad_input) {
  if (output.numel() == 0) {
    return true;
  }
  if (!at::native::canUse32BitIndexMath(grad_output) ||
      !at::native::canUse32BitIndexMath(output) ||
      !at::native::canUse32BitIndexMath(grad_input) ||
      grad_input.is_alias_of(grad_output) || grad_input.is_alias_of(output)) {
    return false;
  }
  const auto st = grad_input.scalar_type();
  if (st != at::ScalarType::Float && st != at::ScalarType::BFloat16 &&
      st != at::ScalarType::Half) {
    return false;
  }

  const int64_t ndim_check = grad_output.dim() == 0 ? 1 : grad_output.dim();
  const int64_t dim = at::maybe_wrap_dim(dim_, ndim_check);
  TORCH_CHECK(
      dim >= 0 && dim < ndim_check,
      "dim must be non-negative and less than input dimensions");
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

  const bool gi_contig = grad_input.is_contiguous();
  at::Tensor gi =
      gi_contig ? grad_input : at::empty(grad.sizes(), grad_input.options());

  switch (gi.scalar_type()) {
    case at::ScalarType::Float:
      dispatch_lsb<float, float, true>(gi, out, grad, outer_size, dim_size);
      break;
    case at::ScalarType::BFloat16:
      if (!half_to_float) {
        dispatch_lsb<at::BFloat16, at::BFloat16, true>(
            gi, out, grad, outer_size, dim_size);
      } else {
        dispatch_lsb<at::BFloat16, float, false>(
            gi, out, grad, outer_size, dim_size);
      }
      break;
    case at::ScalarType::Half:
      if (!half_to_float) {
        dispatch_lsb<at::Half, at::Half, true>(
            gi, out, grad, outer_size, dim_size);
      } else {
        dispatch_lsb<at::Half, float, false>(
            gi, out, grad, outer_size, dim_size);
      }
      break;
    default:
      return false;
  }

  if (!gi_contig) {
    grad_input.copy_(gi);
  }
  return true;
}

} // namespace log_smx_bwd_opt

void _softmax_kernel(
    const Tensor& input,
    const int64_t dim,
    const bool half_to_float,
    const Tensor& output) {
  if (smx_fwd_opt::try_softmax_fwd(input, dim, half_to_float, output)) {
    return;
  }
  return host_softmax<false>(input.contiguous(), dim, half_to_float, output);
}

void _log_softmax_kernel(
    const Tensor& input,
    const int64_t dim,
    const bool half_to_float,
    const Tensor& output) {
  if (log_smx_fwd_opt::try_log_softmax_fwd(input, dim, half_to_float, output)) {
    return;
  }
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
  if (log_smx_bwd_opt::try_log_softmax_backward(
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
