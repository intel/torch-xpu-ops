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

#include <ATen/AccumulateType.h>
#include <ATen/core/Array.h>
#include <ATen/core/Tensor.h>
#include <ATen/detail/FunctionTraits.h>
#include <ATen/native/xpu/sycl/MemoryAccess.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/zeros.h>
#include <ATen/xpu/XPUContext.h>
#include <comm/SYCLContext.h>
#include <comm/XPUMathCompat.h>

namespace at {
namespace native {
namespace xpu {

using namespace at::native::memory;
using namespace at::xpu;

// The device max work-group size is allowed for launching Norm kernels, only if
// SIMD is 32. Related kernels include fused_norm_kernel_impl and
// row_wise_moments_kernel_impl. Don't change SIMD, unless refactor the kernels.
constexpr int SIMD = 32;

template <
    typename accscalar_t,
    typename reduce_op,
    typename item_t,
    typename local_shared_t>
static inline void norm_group_reduce(
    item_t item,
    int sub_group_num,
    accscalar_t& sum1,
    accscalar_t& sum2,
    const local_shared_t& local_data1,
    const local_shared_t& local_data2,
    reduce_op bin_op) {
  auto sg = item.get_sub_group();

  // dynamic get SIMD width result in big performance drop
  // uint32_t SIMD = sg.get_local_range()[0];
#pragma unroll
  for (int i = 1; i < SIMD; i <<= 1) {
    sum1 = bin_op(
        sum1, static_cast<accscalar_t>(sycl::shift_group_left(sg, sum1, i)));
    sum2 = bin_op(
        sum2, static_cast<accscalar_t>(sycl::shift_group_left(sg, sum2, i)));
  }
  if (sub_group_num == 1) {
    sum1 = sycl::group_broadcast(sg, sum1, 0);
    sum2 = sycl::group_broadcast(sg, sum2, 0);
    return;
  }

  uint32_t sg_local_id = sg.get_local_linear_id();
  uint32_t sg_id = sg.get_group_linear_id();
  // reduce internal each subgroup, each subgroup will generate one result
  // there are WGroupSize/subGroupSize elements after this step
  if (sg_local_id == 0) {
    local_data1[sg_id] = sum1;
    local_data2[sg_id] = sum2;
  }
  sycl::group_barrier(item.get_group());

  // use one subgroup to reduce WGroupSize/subGroupSize elements
  // into the final result
  if (sg_id == 0) {
    sum1 = 0;
    sum2 = 0;
    if ((int)sg_local_id < sub_group_num) {
      sum1 = accscalar_t(local_data1[sg_local_id]);
      sum2 = accscalar_t(local_data2[sg_local_id]);
    }
    for (int i = sg_local_id + SIMD; i < sub_group_num; i += SIMD) {
      sum1 = bin_op(sum1, static_cast<accscalar_t>(local_data1[i]));
      sum2 = bin_op(sum2, static_cast<accscalar_t>(local_data2[i]));
    }
#pragma unroll
    for (int i = 1; i < SIMD; i <<= 1) {
      sum1 = bin_op(
          sum1, static_cast<accscalar_t>(sycl::shift_group_left(sg, sum1, i)));
      sum2 = bin_op(
          sum2, static_cast<accscalar_t>(sycl::shift_group_left(sg, sum2, i)));
      if (i >= ((sub_group_num + 1) >> 1))
        break;
    }

    // the 0th WI (the 0th WI in the 0th sub_group) generate the final result
    if (sg_local_id == 0) {
      local_data1[0] = sum1;
      local_data2[0] = sum2;
    }
  }
  sycl::group_barrier(item.get_group());

  sum1 = local_data1[0];
  sum2 = local_data2[0];
}

template <
    int vec_size,
    typename accscalar_t,
    bool rms_norm,
    typename reduce_op,
    typename item_t,
    typename local_shared_t>
static inline void norm_group_reduce_row(
    item_t item,
    accscalar_t input1[vec_size],
    accscalar_t input2[vec_size],
    const local_shared_t& local_data1,
    const local_shared_t& local_data2,
    int block_row,
    int workgroup_size,
    reduce_op bin_op) {
  auto local_row_id = item.get_local_id(1);
  auto local_col_id = item.get_local_id(2);

#pragma unroll(vec_size)
  for (int j = 0; j < vec_size; ++j) {
    const size_t local_index =
        (local_row_id * workgroup_size + local_col_id) * vec_size + j;
    local_data1[local_index] = input1[j];
    if constexpr (!rms_norm) {
      local_data2[local_index] = input2[j];
    }
  }
  sycl::group_barrier(item.get_group());

  int k = 1;
  while (k < block_row) {
    if (local_row_id % (k << 1) == 0 && local_row_id + k < block_row) {
#pragma unroll(vec_size)
      for (int j = 0; j < vec_size; ++j) {
        const size_t local_index =
            (local_row_id * workgroup_size + local_col_id) * vec_size + j;
        const size_t local_index_k =
            ((local_row_id + k) * workgroup_size + local_col_id) * vec_size + j;

        local_data1[local_index] =
            bin_op(local_data1[local_index], local_data1[local_index_k]);
        if constexpr (!rms_norm) {
          local_data2[local_index] =
              bin_op(local_data2[local_index], local_data2[local_index_k]);
        }
      }
    }
    k *= 2;
    sycl::group_barrier(item.get_group());
  }
}

template <
    typename accscalar_t,
    typename index_t,
    bool rms_norm,
    typename reduce_op,
    typename item_t,
    typename local_shared_t,
    typename local_shared_bool_t>
static void norm_global_reduce(
    item_t item,
    int workgroup_num_foreach,
    int workgroup_size,
    int sub_group_num,
    accscalar_t& sum1,
    accscalar_t& sum2,
    accscalar_t* scratchpad_ptr,
    int* semaphores_ptr,
    const local_shared_t& local_data1,
    const local_shared_t& local_data2,
    const local_shared_bool_t& last_workgroup,
    reduce_op bin_op) {
  index_t local_id = item.get_local_id(2);
  index_t group_id = item.get_group(0);
  index_t group_id_foreach = item.get_group(1);

  if (local_id == 0) {
    if constexpr (rms_norm) {
      auto idx = group_id * workgroup_num_foreach + group_id_foreach;
      scratchpad_ptr[idx] = sum2;
    } else {
      auto idx = group_id * workgroup_num_foreach * 2 + group_id_foreach;
      scratchpad_ptr[idx] = sum1;
      scratchpad_ptr[workgroup_num_foreach + idx] = sum2;
    }
  }
  sycl::group_barrier(item.get_group());

  if (local_id == 0) {
    sycl_atomic_ref_rlx_dev_global_t<int> count(semaphores_ptr[group_id]);
    int prev_groups_finished = count.fetch_add(1, sycl_mem_odr_acq_rel);
    last_workgroup[0] = (prev_groups_finished == workgroup_num_foreach - 1);
  }
  sycl::group_barrier(item.get_group());

  // use the last workgroup for reduction
  if (last_workgroup[0]) {
    // Only local_id 0 acquired; fence so the whole workgroup sees the stores.
    sycl::atomic_fence(sycl_mem_odr_acq, sycl_mem_scp_dev);
    if constexpr (rms_norm) {
      sum2 = accscalar_t(0);
      for (int i = local_id; i < workgroup_num_foreach; i += workgroup_size) {
        auto idx = group_id * workgroup_num_foreach + i;
        sum2 = bin_op(sum2, scratchpad_ptr[idx]);
      }
      sum2 = sycl::reduce_over_group(
          item.get_group(), sum2, sycl::plus<accscalar_t>());
    } else {
      sum1 = accscalar_t(0);
      sum2 = accscalar_t(0);
      for (int i = local_id; i < workgroup_num_foreach; i += workgroup_size) {
        auto idx = group_id * workgroup_num_foreach * 2 + i;
        sum1 = bin_op(sum1, scratchpad_ptr[idx]);
        sum2 = bin_op(sum2, scratchpad_ptr[workgroup_num_foreach + idx]);
      }
      norm_group_reduce<accscalar_t>(
          item, sub_group_num, sum1, sum2, local_data1, local_data2, bin_op);
    }
  }
}

class NormConfig {
 public:
  NormConfig(
      int batch_size,
      int problem_size,
      int problem_dim,
      int element_size_bytes)
      : batch_size(batch_size),
        problem_size(problem_size),
        problem_dim(problem_dim),
        element_size_bytes(element_size_bytes) {
    get_max_vec_size();
    if (problem_dim == 1) {
      get_workgroup_size();
      workgroup_work_size =
          (problem_size + workgroup_num_foreach - 1) / workgroup_num_foreach;
    } else {
      get_workgroup_size_row();
    }
  }

  int batch_size;
  int problem_size;
  int workgroup_work_size;
  int problem_dim;
  int element_size_bytes;
  int max_vec_size;

  int block_row;
  int workgroup_num;
  int workgroup_num_foreach;
  int workgroup_size;
  int sub_group_num;

  int* semaphores_ptr = nullptr;
  void* scratchpad_ptr = nullptr;
  int sub_group_num_global = 1;

  template <bool rms_norm>
  void init_global_reduce(
      const Tensor& X,
      Tensor& semaphores,
      Tensor& scratchpad) {
    if (workgroup_num_foreach > 1) {
      int semaphores_size = workgroup_num;
      semaphores = at::zeros(semaphores_size, X.options().dtype(kInt));
      const auto kAccType =
          (X.scalar_type() == kHalf || X.scalar_type() == kBFloat16)
          ? kFloat
          : X.scalar_type();
      // Every slot is written before it is read, so no zero-init.
      int scratchpad_size =
          (rms_norm ? 1 : 2) * workgroup_num * workgroup_num_foreach;
      scratchpad = at::empty(scratchpad_size, X.options().dtype(kAccType));
      semaphores_ptr = semaphores.data_ptr<int>();
      scratchpad_ptr = scratchpad.data_ptr();
      sub_group_num_global = (workgroup_num_foreach + SIMD - 1) / SIMD;
    }
  }

  void get_max_vec_size() {
    int64_t total_resource = at::xpu::getDeviceMaxWorkItems();

    constexpr int float4_size = sizeof(float) * 4;
    max_vec_size = float4_size / element_size_bytes;
    while ((max_vec_size >> 1) * total_resource >=
               (batch_size * problem_size) &&
           (max_vec_size >> 1) >= 1) {
      max_vec_size = max_vec_size >> 1;
    }
  }

  // get resource size for Reduce problem [batch_size, problem_size]
  // the reduce is performed on problem_size dimension
  void get_workgroup_size() {
    int max_workgroup_size = at::xpu::getDeviceMaxWorkGroupSize();
    int total_resource = at::xpu::getDeviceMaxWorkItems();
    workgroup_num = total_resource / max_workgroup_size;
    int max_workgroup_num_foreach = 1;
    workgroup_size = max_workgroup_size;

    // To keep high occupancy, we should activate at least workgroup_num number
    // of WG if batch_size is larger than workgroup_num, use only one WG to
    // process problem_size elements if batch_size is smaller than
    // workgroup_num, use workgroup_num_foreach to process Plan elements
    while (workgroup_num > batch_size) {
      workgroup_num = workgroup_num >> 1;
      max_workgroup_num_foreach = max_workgroup_num_foreach << 1;
    }
    workgroup_num_foreach = (problem_size + workgroup_size * max_vec_size - 1) /
        (workgroup_size * max_vec_size);
    workgroup_num_foreach =
        std::min(workgroup_num_foreach, max_workgroup_num_foreach);
    // Reduce will waste the EU resource, then
    // minimize the workgroup_size and maximize the workgroup_num
    while (workgroup_num << 1 <= batch_size && (workgroup_size >> 1) >= SIMD) {
      workgroup_num = workgroup_num << 1;
      workgroup_size = workgroup_size >> 1;
    }

    // Workgroup_num should larger or equal to batch_size
    workgroup_num = std::max(workgroup_num, int(batch_size));
    // At least one subgroup for reduce
    sub_group_num = (workgroup_size + SIMD - 1) / SIMD;
  }

  void get_workgroup_size_row() {
    // enlarge the occupancy, compute the least workgroup_num
    int max_workgroup_size = at::xpu::getDeviceMaxWorkGroupSize();
    int total_resource = at::xpu::getDeviceMaxWorkItems();
    workgroup_num = total_resource / max_workgroup_size;

    int max_block_row = max_workgroup_size / SIMD;
    block_row = 1;
    while ((block_row << 2) <= batch_size &&
           (block_row << 1) <= max_block_row) {
      block_row = block_row << 1;
    }
    workgroup_size = max_workgroup_size / block_row;

    // maximize the vec_size
    constexpr int float4_size = sizeof(float) * 4;
    max_vec_size = float4_size / element_size_bytes;
    while ((max_vec_size >> 1) * workgroup_num * workgroup_size >=
               problem_size &&
           (max_vec_size >> 1) >= 1) {
      max_vec_size = max_vec_size >> 1;
    }

    // maximize the workgroup_size, and minimize the block_row
    while ((workgroup_size >> 1) * workgroup_num * max_vec_size >
               problem_size &&
           (workgroup_size >> 1) >= SIMD) {
      workgroup_size = workgroup_size >> 1;
    }
    while ((workgroup_size << 1) * workgroup_num * max_vec_size <=
               problem_size &&
           (workgroup_size << 1) <= max_workgroup_size) {
      workgroup_size = workgroup_size << 1;
    }
    block_row = max_workgroup_size / workgroup_size;

    workgroup_num = (problem_size + workgroup_size * max_vec_size - 1) /
        (workgroup_size * max_vec_size);
  }
};

template <typename scalar_t, typename mean_t, typename weight_t, bool rms_norm>
class NormBackward {
 public:
  using accscalar_t = acc_type_device<scalar_t, kXPU>;
  NormBackward(
      const scalar_t* X_data,
      const scalar_t* dY_data,
      scalar_t* dX_data,
      const mean_t* mean_data,
      const mean_t* var_data,
      const weight_t* gamma_data,
      accscalar_t* a_data,
      accscalar_t* b_data)
      : X_data(X_data),
        dY_data(dY_data),
        dX_data(dX_data),
        mean_data(mean_data),
        var_data(var_data),
        gamma_data(gamma_data),
        a_data(a_data),
        b_data(b_data) {}

  const scalar_t* X_data;
  const scalar_t* dY_data;
  scalar_t* dX_data;
  const mean_t* mean_data;
  const mean_t* var_data;
  const weight_t* gamma_data;
  accscalar_t* a_data;
  accscalar_t* b_data;

  int get_rowwise_reduce_vec_size(int problem_size, int vec_size) {
    vec_size = std::min(
        vec_size,
        can_vectorize_up_to<scalar_t>(reinterpret_cast<const char*>(X_data)));
    vec_size = std::min(
        vec_size,
        can_vectorize_up_to<scalar_t>(reinterpret_cast<const char*>(dY_data)));
    if (gamma_data) {
      vec_size = std::min(
          vec_size,
          can_vectorize_up_to<weight_t>(
              reinterpret_cast<const char*>(gamma_data)));
    }

    while (problem_size % vec_size != 0) {
      vec_size = vec_size >> 1;
    }
    return vec_size;
  }

  int get_update_vec_size(int problem_size, int vec_size) {
    vec_size = std::min(
        vec_size,
        can_vectorize_up_to<scalar_t>(reinterpret_cast<const char*>(X_data)));
    vec_size = std::min(
        vec_size,
        can_vectorize_up_to<scalar_t>(reinterpret_cast<const char*>(dY_data)));
    vec_size = std::min(
        vec_size,
        can_vectorize_up_to<scalar_t>(reinterpret_cast<char*>(dX_data)));
    if (gamma_data) {
      vec_size = std::min(
          vec_size,
          can_vectorize_up_to<weight_t>(
              reinterpret_cast<const char*>(gamma_data)));
    }

    while (problem_size % vec_size != 0) {
      vec_size = vec_size >> 1;
    }
    return vec_size;
  }

  int get_eltwise_update_vec_size(int vec_size) {
    vec_size = std::min(
        vec_size,
        can_vectorize_up_to<scalar_t>(reinterpret_cast<char*>(X_data)));
    vec_size = std::min(
        vec_size,
        can_vectorize_up_to<scalar_t>(reinterpret_cast<char*>(dY_data)));
    vec_size = std::min(
        vec_size,
        can_vectorize_up_to<scalar_t>(reinterpret_cast<char*>(dX_data)));
    return vec_size;
  }

  template <typename nd_item_id>
  void reduce_project(
      nd_item_id item_id,
      accscalar_t sum1,
      accscalar_t sum2,
      const NormConfig& cfg) const {
    auto group_id = item_id.get_group(0);
    if constexpr (!rms_norm) {
      a_data[group_id] = sum1;
    }
    b_data[group_id] = sum2;
  };
};

template <
    typename scalar_t,
    typename mean_t,
    typename weight_t,
    typename index_t,
    typename accscalar_t,
    int vec_size,
    template <typename, typename, typename, bool>
    class Norm,
    bool rms_norm>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::sub_group_size<SIMD>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<3>))
void fused_norm_kernel_impl(
    Norm<scalar_t, mean_t, weight_t, rms_norm> norm,
    NormConfig cfg) {
  using vec_t = at::native::memory::aligned_vector<scalar_t, vec_size>;
  using weight_vec_t = at::native::memory::aligned_vector<weight_t, vec_size>;
  auto item_id = syclext::this_work_item::get_nd_item<3>();
  size_t offset = (size_t)cfg.sub_group_num;
  accscalar_t* local_sum1 =
      (accscalar_t*)syclexp::get_work_group_scratch_memory();
  accscalar_t* local_sum2 = (accscalar_t*)(local_sum1 + offset);
  accscalar_t sum1 = 0;
  accscalar_t sum2 = 0;
  norm.template reduce_combine<vec_size, vec_t, weight_vec_t, index_t>(
      item_id, cfg, sum1, sum2);

  if constexpr (rms_norm) {
    sum2 = sycl::reduce_over_group(
        item_id.get_group(), sum2, sycl::plus<accscalar_t>());
  } else {
    norm_group_reduce<accscalar_t>(
        item_id,
        cfg.sub_group_num,
        sum1,
        sum2,
        local_sum1,
        local_sum2,
        [](accscalar_t a, accscalar_t b) { return a + b; });
  }
  norm.template update<vec_size, index_t, vec_t, weight_vec_t>(
      item_id, cfg, sum1, sum2);
}

template <
    typename scalar_t,
    typename mean_t,
    typename weight_t,
    typename index_t,
    int vec_size,
    template <typename, typename, typename, bool>
    class Norm,
    bool rms_norm>
void launch_vectorized_fused_norm_kernel(
    Norm<scalar_t, mean_t, weight_t, rms_norm>& norm,
    const NormConfig& cfg) {
  using accscalar_t = acc_type_device<scalar_t, kXPU>;
  sycl::range<3> local_range{
      1, (size_t)cfg.workgroup_num_foreach, (size_t)cfg.workgroup_size};
  sycl::range<3> global_range{
      (size_t)cfg.workgroup_num,
      (size_t)cfg.workgroup_num_foreach,
      (size_t)cfg.workgroup_size};
  int slm_sz = 2 * cfg.sub_group_num * sizeof(accscalar_t);
  sycl_kernel_submit<fused_norm_kernel_impl<
      scalar_t,
      mean_t,
      weight_t,
      index_t,
      accscalar_t,
      vec_size,
      Norm,
      rms_norm>>(
      global_range, local_range, getCurrentXPUStream(), slm_sz, norm, cfg);
}

template <
    typename scalar_t,
    typename mean_t,
    typename weight_t,
    template <typename, typename, typename, bool>
    class Norm,
    bool rms_norm>
void vectorized_fused_norm_kernel(
    Norm<scalar_t, mean_t, weight_t, rms_norm>& norm,
    const NormConfig& config,
    bool can_use_32bit_index) {
  int vec_size =
      norm.get_update_vec_size(config.workgroup_work_size, config.max_vec_size);
#define VECTORIZE_KERNEL(vec_size)         \
  {                                        \
    if (can_use_32bit_index) {             \
      launch_vectorized_fused_norm_kernel< \
          scalar_t,                        \
          mean_t,                          \
          weight_t,                        \
          uint32_t,                        \
          vec_size,                        \
          Norm,                            \
          rms_norm>(norm, config);         \
    } else {                               \
      launch_vectorized_fused_norm_kernel< \
          scalar_t,                        \
          mean_t,                          \
          weight_t,                        \
          uint64_t,                        \
          vec_size,                        \
          Norm,                            \
          rms_norm>(norm, config);         \
    }                                      \
    break;                                 \
  }

  switch (vec_size) {
    case 8: {
      VECTORIZE_KERNEL(8);
    }
    case 4: {
      VECTORIZE_KERNEL(4);
    }
    case 2: {
      VECTORIZE_KERNEL(2);
    }
    default: {
      VECTORIZE_KERNEL(1);
    }
  }
#undef VECTORIZE_KERNEL
}

template <
    typename scalar_t,
    typename mean_t,
    typename weight_t,
    typename index_t,
    typename accscalar_t,
    int vec_size,
    template <typename, typename, typename, bool>
    class Norm,
    bool rms_norm>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::sub_group_size<SIMD>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<3>))
void row_wise_moments_kernel_impl(
    Norm<scalar_t, mean_t, weight_t, rms_norm> norm,
    NormConfig cfg) {
  using vec_t = at::native::memory::aligned_vector<scalar_t, vec_size>;
  using weight_vec_t = at::native::memory::aligned_vector<weight_t, vec_size>;
  auto item_id = syclext::this_work_item::get_nd_item<3>();
  index_t local_id = item_id.get_local_id(2);
  size_t offset = (size_t)cfg.sub_group_num;
  accscalar_t* local_sum1 =
      (accscalar_t*)syclexp::get_work_group_scratch_memory();
  accscalar_t* local_sum2 = (accscalar_t*)(local_sum1 + offset);
  bool* last_workgroup = (bool*)(local_sum2 + offset);

  accscalar_t sum1 = 0;
  accscalar_t sum2 = 0;
  norm.template reduce_combine<vec_size, vec_t, weight_vec_t, index_t>(
      item_id, cfg, sum1, sum2);
  if constexpr (rms_norm) {
    sum2 = sycl::reduce_over_group(
        item_id.get_group(), sum2, sycl::plus<accscalar_t>());
  } else {
    norm_group_reduce<accscalar_t>(
        item_id,
        cfg.sub_group_num,
        sum1,
        sum2,
        local_sum1,
        local_sum2,
        [](accscalar_t a, accscalar_t b) { return a + b; });
  }
  if (cfg.workgroup_num_foreach > 1) {
    norm_global_reduce<accscalar_t, index_t, rms_norm>(
        item_id,
        cfg.workgroup_num_foreach,
        cfg.workgroup_size,
        cfg.sub_group_num_global,
        sum1,
        sum2,
        static_cast<accscalar_t*>(cfg.scratchpad_ptr),
        cfg.semaphores_ptr,
        local_sum1,
        local_sum2,
        last_workgroup,
        [](accscalar_t a, accscalar_t b) { return a + b; });
    if (last_workgroup[0] && local_id == 0) {
      norm.reduce_project(item_id, sum1, sum2, cfg);
    }
  } else {
    if (local_id == 0) {
      norm.reduce_project(item_id, sum1, sum2, cfg);
    }
  }
}

template <
    typename scalar_t,
    typename mean_t,
    typename weight_t,
    typename index_t,
    int vec_size,
    template <typename, typename, typename, bool>
    class Norm,
    bool rms_norm>
void launch_rowwise_moments_kernel(
    Norm<scalar_t, mean_t, weight_t, rms_norm>& norm,
    NormConfig& cfg) {
  using accscalar_t = acc_type_device<scalar_t, kXPU>;

  sycl::range<3> local_range{1, 1, (size_t)cfg.workgroup_size};
  sycl::range<3> global_range{
      (size_t)cfg.workgroup_num,
      (size_t)cfg.workgroup_num_foreach,
      (size_t)cfg.workgroup_size};
  int slm_sz = 2 * cfg.sub_group_num * sizeof(accscalar_t) + sizeof(bool);

  sycl_kernel_submit<row_wise_moments_kernel_impl<
      scalar_t,
      mean_t,
      weight_t,
      index_t,
      accscalar_t,
      vec_size,
      Norm,
      rms_norm>>(
      global_range, local_range, getCurrentXPUStream(), slm_sz, norm, cfg);
}

template <
    typename scalar_t,
    typename mean_t,
    typename weight_t,
    template <typename, typename, typename, bool>
    class Norm,
    bool rms_norm>
void rowwise_moments_kernel(
    Norm<scalar_t, mean_t, weight_t, rms_norm>& norm,
    NormConfig& config,
    bool can_use_32bit_index) {
  int vec_size = norm.get_rowwise_reduce_vec_size(
      config.workgroup_work_size, config.max_vec_size);
#define VECTORIZE_KERNEL(vec_size)   \
  {                                  \
    if (can_use_32bit_index) {       \
      launch_rowwise_moments_kernel< \
          scalar_t,                  \
          mean_t,                    \
          weight_t,                  \
          uint32_t,                  \
          vec_size,                  \
          Norm,                      \
          rms_norm>(norm, config);   \
    } else {                         \
      launch_rowwise_moments_kernel< \
          scalar_t,                  \
          mean_t,                    \
          weight_t,                  \
          uint64_t,                  \
          vec_size,                  \
          Norm,                      \
          rms_norm>(norm, config);   \
    }                                \
    break;                           \
  }
  switch (vec_size) {
    case 8: {
      VECTORIZE_KERNEL(8);
    }
    case 4: {
      VECTORIZE_KERNEL(4);
    }
    case 2: {
      VECTORIZE_KERNEL(2);
    }
    default: {
      VECTORIZE_KERNEL(1);
    }
  }
#undef VECTORIZE_KERNEL
}

template <
    typename scalar_t,
    typename mean_t,
    typename weight_t,
    typename index_t,
    int vec_size,
    template <typename, typename, typename, bool>
    class Norm,
    bool rms_norm>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<3>))
void norm_update_kernel_impl(
    Norm<scalar_t, mean_t, weight_t, rms_norm> norm,
    NormConfig cfg) {
  using vec_t = at::native::memory::aligned_vector<scalar_t, vec_size>;
  using weight_vec_t = at::native::memory::aligned_vector<weight_t, vec_size>;
  auto item_id = syclext::this_work_item::get_nd_item<3>();
  norm.template update<vec_size, index_t, vec_t, weight_vec_t>(item_id, cfg);
}

template <
    typename scalar_t,
    typename mean_t,
    typename weight_t,
    typename index_t,
    int vec_size,
    template <typename, typename, typename, bool>
    class Norm,
    bool rms_norm>
void launch_norm_update_kernel(
    Norm<scalar_t, mean_t, weight_t, rms_norm>& norm,
    const NormConfig& cfg) {
  // input: [M][N]
  // gamma, beta: [M]
  // mean, var: [N]

  sycl::range<3> local_range{1, 1, (size_t)cfg.workgroup_size};
  sycl::range<3> global_range{
      (size_t)cfg.workgroup_num,
      (size_t)cfg.workgroup_num_foreach,
      (size_t)cfg.workgroup_size};

  sycl_kernel_submit<norm_update_kernel_impl<
      scalar_t,
      mean_t,
      weight_t,
      index_t,
      vec_size,
      Norm,
      rms_norm>>(
      global_range, local_range, getCurrentXPUStream(), 0, norm, cfg);
}

template <
    typename scalar_t,
    typename mean_t,
    typename weight_t,
    template <typename, typename, typename, bool>
    class Norm,
    bool rms_norm>
void norm_update_kernel(
    Norm<scalar_t, mean_t, weight_t, rms_norm>& norm,
    const NormConfig& config,
    bool can_use_32bit_index) {
  int vec_size =
      norm.get_update_vec_size(config.workgroup_work_size, config.max_vec_size);

#define VECTORIZE_KERNEL(vec_size) \
  {                                \
    if (can_use_32bit_index) {     \
      launch_norm_update_kernel<   \
          scalar_t,                \
          mean_t,                  \
          weight_t,                \
          uint32_t,                \
          vec_size,                \
          Norm,                    \
          rms_norm>(norm, config); \
    } else {                       \
      launch_norm_update_kernel<   \
          scalar_t,                \
          mean_t,                  \
          weight_t,                \
          uint64_t,                \
          vec_size,                \
          Norm,                    \
          rms_norm>(norm, config); \
    }                              \
    break;                         \
  }

  switch (vec_size) {
    case 8: {
      VECTORIZE_KERNEL(8);
    }
    case 4: {
      VECTORIZE_KERNEL(4);
    }
    case 2: {
      VECTORIZE_KERNEL(2);
    }
    case 1: {
      VECTORIZE_KERNEL(1);
    }
  }
#undef VECTORIZE_KERNEL
}

} // namespace xpu
} // namespace native
} // namespace at
