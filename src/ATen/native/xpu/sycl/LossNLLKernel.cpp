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
#include <ATen/TensorUtils.h>
#include <ATen/core/Reduction.h>
#include <ATen/core/Tensor.h>
#include <ATen/xpu/XPUContext.h>
#include <comm/SYCLContext.h>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#else
#include <ATen/ops/empty.h>
#endif

#include <ATen/native/Resize.h>
#include <ATen/native/TensorIterator.h>
#include <ATen/native/xpu/sycl/KernelUtils.h>
#include <ATen/native/xpu/sycl/Loops.h>
#include <ATen/native/xpu/sycl/LossNLLKernel.h>

#include <comm/TensorInfo.h>

namespace at::native::xpu {

#define CHECK_INDEX_IN_CLASS(INDEX, N_CLASSES)           \
  if constexpr (std::is_unsigned_v<decltype(INDEX)>) {   \
    SYCL_KERNEL_ASSERT(INDEX < N_CLASSES);               \
  } else {                                               \
    SYCL_KERNEL_ASSERT(INDEX >= 0 && INDEX < N_CLASSES); \
  }

int nll_loss_threads(int64_t nframe) {
  return std::clamp(
      1 << static_cast<int64_t>(std::round(std::log2(nframe / 16))), 32, 1024);
}

using namespace at::xpu;

template <typename scalar_t, typename index_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void nll_loss_forward_no_reduce_kernel(
    int64_t batch_size,
    PackedTensorAccessor64<scalar_t, 2> input,
    const index_t* target,
    scalar_t* output,
    const scalar_t* weights,
    int64_t n_classes,
    int64_t ignore_index) {
  auto item = syclext::this_work_item::get_nd_item<1>();
  XPU_KERNEL_LOOP(item, index, batch_size) {
    index_t cur_target = target[index];
    if (cur_target == ignore_index) {
      output[index] = static_cast<scalar_t>(0);
      continue;
    }
    CHECK_INDEX_IN_CLASS(cur_target, n_classes);
    auto cur_weight =
        weights != nullptr ? weights[cur_target] : static_cast<scalar_t>(1);
    output[index] = -cur_weight * input[index][cur_target];
  }
}

template <typename scalar_t, typename index_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void nll_loss_forward_reduce1d_kernel(
    scalar_t* output,
    scalar_t* total_weight,
    const scalar_t* input,
    const index_t* target,
    const scalar_t* weights,
    bool size_average,
    int64_t n_classes,
    int64_t ignore_index) {
  auto item = syclext::this_work_item::get_nd_item<1>();
  SYCL_KERNEL_ASSERT(item.get_local_id(0) == 0 && item.get_group(0) == 0);

  const index_t t = *target;
  if (t != ignore_index) {
    CHECK_INDEX_IN_CLASS(t, n_classes);
    const auto cur_weight = weights != nullptr ? weights[t] : scalar_t{1};
    *total_weight = cur_weight;

    if (size_average) {
      // If we try to normalize a zero then we return a NaN
      if (cur_weight == 0) {
        *output = std::numeric_limits<scalar_t>::quiet_NaN();
      } else {
        *output = -input[t];
      }
    } else {
      *output = -cur_weight * input[t];
    }
  } else {
    *output = scalar_t{0};
    *total_weight = scalar_t{0};
  }
}

namespace nll_loss_detail {

constexpr int kSubgroupSize16 = 16;
constexpr int kSubgroupSize32 = 32;
constexpr int64_t kReduce2dILP = 8;
// Minimum per-row gather span (bytes) to enable batched gather prefetch; small
// vocabulary rows already hit nearby cache sectors without extra unrolling.
constexpr int64_t kMinIlpRowSpanBytes = 4096;

inline int select_subgroup_size(const at::xpu::DeviceProp* dev_prop) {
  const auto& sg_sizes = dev_prop->sub_group_sizes;
  auto supports = [&](size_t s) {
    return std::find(sg_sizes.begin(), sg_sizes.end(), s) != sg_sizes.end();
  };
  // Prefer subgroup size 32 on {16, 32} architectures and subgroup size 16 on
  // {8, 16, 32} architectures; fall back to whichever of {32, 16} is supported.
  if (supports(kSubgroupSize32) && !supports(8)) {
    return kSubgroupSize32;
  }
  if (supports(kSubgroupSize16)) {
    return kSubgroupSize16;
  }
  return kSubgroupSize32;
}

template <auto* KernelFn, int kSubgroupSize>
inline int64_t select_max_work_group_size(
    at::DeviceIndex dev_id,
    int64_t xve_per_core) {
  const int64_t kernel_max_wg = static_cast<int64_t>(
      at::xpu::getKernelMaxWorkGroupSize<KernelFn>(dev_id));
  // One subgroup per XVE in an Xe-core naturally sizes the work-group across
  // architectures, while two_level_limit guarantees the cross-subgroup
  // reduction fits in a single subgroup (num_subgroups <= kSubgroupSize).
  const int64_t preferred_wg =
      static_cast<int64_t>(kSubgroupSize) * xve_per_core;
  const int64_t two_level_limit =
      static_cast<int64_t>(kSubgroupSize) * static_cast<int64_t>(kSubgroupSize);
  const int64_t bounded =
      std::min({kernel_max_wg, preferred_wg, two_level_limit});
  return std::max<int64_t>(
      kSubgroupSize, (bounded / kSubgroupSize) * kSubgroupSize);
}

inline int64_t select_single_wg_size(
    int64_t nframe,
    int64_t max_wg_size,
    int subgroup_size) {
  int64_t wg_size = subgroup_size;
  while (wg_size < max_wg_size && wg_size < nframe) {
    wg_size *= 2;
  }
  return std::min(wg_size, max_wg_size);
}

} // namespace nll_loss_detail

// Multi-work-group 2D NLL loss reduction Stage 1.
// Distributes gather rows across work-groups scaled to device resident XVE
// thread capacity. When `kILP > 1`, batches `kILP` target/input loads per
// work-item to hide random-gather DRAM latency on large-vocabulary tables.
// Merges within each subgroup and across subgroups via Shared Local Memory
// (SLM). When `partials != nullptr`, writes interleaved `(loss, weight)` pairs
// at `partials[2 * wg_id]` and `partials[2 * wg_id + 1]`.
template <
    typename scalar_t,
    typename index_t,
    typename accscalar_t,
    int kSubgroupSize,
    int kILP = 1>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::sub_group_size<kSubgroupSize>))
void nll_loss_forward_reduce2d_stage1_kernel(
    scalar_t* RESTRICT output,
    scalar_t* RESTRICT total_weight,
    const scalar_t* RESTRICT input,
    const index_t* RESTRICT target,
    const scalar_t* RESTRICT weights,
    accscalar_t* RESTRICT partials,
    int64_t nframe,
    int64_t in_stride0,
    int64_t in_stride1,
    int64_t n_classes,
    int64_t ignore_index,
    bool size_average) {
  auto item = syclext::this_work_item::get_nd_item<1>();
  const int64_t wg_id = static_cast<int64_t>(item.get_group(0));
  const int64_t wg_size = static_cast<int64_t>(item.get_local_range(0));
  const bool has_weight = (weights != nullptr);

  accscalar_t loss_acc = accscalar_t{0};
  accscalar_t weight_acc = accscalar_t{0};
  uint64_t valid_count = 0;

  if constexpr (kILP == 1) {
    XPU_KERNEL_LOOP_TYPE(item, row, nframe, int64_t) {
      const index_t cur_target = target[row];
      if (cur_target != ignore_index) {
        CHECK_INDEX_IN_CLASS(cur_target, n_classes);
        const int64_t target_col = static_cast<int64_t>(cur_target);
        const int64_t offset = row * in_stride0 + target_col * in_stride1;
        if (has_weight) {
          const scalar_t cur_weight = weights[target_col];
          loss_acc -= static_cast<accscalar_t>(input[offset] * cur_weight);
          weight_acc += static_cast<accscalar_t>(cur_weight);
        } else {
          loss_acc -= static_cast<accscalar_t>(input[offset]);
          valid_count += 1;
        }
      }
    }
  } else {
    const int64_t num_wgs = static_cast<int64_t>(item.get_group_range(0));
    const int64_t local_id = static_cast<int64_t>(item.get_local_id(0));
    const int64_t tile_size = wg_size * kILP;
    const int64_t tile_stride = num_wgs * tile_size;

    for (int64_t tile_base = wg_id * tile_size; tile_base < nframe;
         tile_base += tile_stride) {
      const int64_t row_base = tile_base + local_id;
      index_t targets[kILP];
      bool is_valid[kILP];
#pragma unroll
      for (int u = 0; u < kILP; ++u) {
        const int64_t row = row_base + u * wg_size;
        const bool in_bounds = row < nframe;
        const index_t cur_target =
            in_bounds ? target[row] : static_cast<index_t>(0);
        targets[u] = cur_target;
        is_valid[u] = in_bounds && (cur_target != ignore_index);
      }
      scalar_t vals[kILP];
      scalar_t weights_loaded[kILP];
#pragma unroll
      for (int u = 0; u < kILP; ++u) {
        if (is_valid[u]) {
          const index_t cur_target = targets[u];
          CHECK_INDEX_IN_CLASS(cur_target, n_classes);
          const int64_t row = row_base + u * wg_size;
          const int64_t target_col = static_cast<int64_t>(cur_target);
          const int64_t offset = row * in_stride0 + target_col * in_stride1;
          vals[u] = input[offset];
          if (has_weight) {
            weights_loaded[u] = weights[target_col];
          }
        }
      }
#pragma unroll
      for (int u = 0; u < kILP; ++u) {
        if (is_valid[u]) {
          if (has_weight) {
            const scalar_t cur_weight = weights_loaded[u];
            loss_acc -= static_cast<accscalar_t>(vals[u] * cur_weight);
            weight_acc += static_cast<accscalar_t>(cur_weight);
          } else {
            loss_acc -= static_cast<accscalar_t>(vals[u]);
            valid_count += 1;
          }
        }
      }
    }
  }

  if (!has_weight) {
    weight_acc = static_cast<accscalar_t>(valid_count);
  }

  auto sg = item.get_sub_group();
  loss_acc = sycl::reduce_over_group(sg, loss_acc, sycl::plus<accscalar_t>{});
  weight_acc =
      sycl::reduce_over_group(sg, weight_acc, sycl::plus<accscalar_t>{});

  const uint32_t sg_id = sg.get_group_linear_id();
  const uint32_t sg_local_id = sg.get_local_linear_id();
  const uint32_t num_subgroups = static_cast<uint32_t>(wg_size / kSubgroupSize);

  accscalar_t wg_loss = loss_acc;
  accscalar_t wg_weight = weight_acc;
  if (num_subgroups > 1) {
    auto* slm =
        static_cast<accscalar_t*>(syclexp::get_work_group_scratch_memory());
    if (sg_local_id == 0) {
      slm[sg_id] = loss_acc;
      slm[num_subgroups + sg_id] = weight_acc;
    }
    sycl::group_barrier(item.get_group());
    if (sg_id != 0) {
      return;
    }
    wg_loss = (sg_local_id < num_subgroups) ? slm[sg_local_id] : accscalar_t{0};
    wg_weight = (sg_local_id < num_subgroups) ? slm[num_subgroups + sg_local_id]
                                              : accscalar_t{0};
    wg_loss = sycl::reduce_over_group(sg, wg_loss, sycl::plus<accscalar_t>{});
    wg_weight =
        sycl::reduce_over_group(sg, wg_weight, sycl::plus<accscalar_t>{});
  }

  if (sg_id == 0 && sg_local_id == 0) {
    if (partials == nullptr) {
      *total_weight = static_cast<scalar_t>(wg_weight);
      *output =
          static_cast<scalar_t>(size_average ? (wg_loss / wg_weight) : wg_loss);
    } else {
      // Interleaved (loss, weight) pair layout consumed by Stage 2.
      partials[2 * wg_id] = wg_loss;
      partials[2 * wg_id + 1] = wg_weight;
    }
  }
}

// Stage 2: Single-subgroup reduction over Stage 1 interleaved (loss, weight)
// work-group partials.
template <typename scalar_t, typename accscalar_t, int kSubgroupSize>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::sub_group_size<kSubgroupSize>))
void nll_loss_forward_reduce2d_stage2_kernel(
    const accscalar_t* RESTRICT partials,
    scalar_t* RESTRICT output,
    scalar_t* RESTRICT total_weight,
    int64_t num_partials,
    bool size_average) {
  auto item = syclext::this_work_item::get_nd_item<1>();
  auto sg = item.get_sub_group();
  const int64_t sg_local_id = static_cast<int64_t>(sg.get_local_linear_id());
  accscalar_t tot_loss = accscalar_t{0};
  accscalar_t tot_weight = accscalar_t{0};
  for (int64_t idx = sg_local_id; idx < num_partials; idx += kSubgroupSize) {
    tot_loss += partials[2 * idx];
    tot_weight += partials[2 * idx + 1];
  }
  tot_loss = sycl::reduce_over_group(sg, tot_loss, sycl::plus<accscalar_t>{});
  tot_weight =
      sycl::reduce_over_group(sg, tot_weight, sycl::plus<accscalar_t>{});
  if (sg_local_id == 0) {
    *total_weight = static_cast<scalar_t>(tot_weight);
    *output = static_cast<scalar_t>(
        size_average ? (tot_loss / tot_weight) : tot_loss);
  }
}

template <typename scalar_t, typename index_t, int kSubgroupSize>
static void launch_nll_loss_forward_reduce2d(
    const Tensor& output,
    const Tensor& total_weight,
    const Tensor& input,
    const Tensor& target,
    const Tensor& weight,
    int64_t n_classes,
    int64_t ignore_index,
    bool size_average,
    at::xpu::XPUStream stream,
    const at::xpu::DeviceProp* dev_prop) {
  using accscalar_t = at::acc_type_device<scalar_t, kXPU>;
  constexpr auto stage1_kfn = nll_loss_forward_reduce2d_stage1_kernel<
      scalar_t,
      index_t,
      accscalar_t,
      kSubgroupSize,
      1>;
  constexpr auto stage1_ilp_kfn = nll_loss_forward_reduce2d_stage1_kernel<
      scalar_t,
      index_t,
      accscalar_t,
      kSubgroupSize,
      nll_loss_detail::kReduce2dILP>;
  constexpr auto stage2_kfn = nll_loss_forward_reduce2d_stage2_kernel<
      scalar_t,
      accscalar_t,
      kSubgroupSize>;

  const auto dev_id = stream.device_index();
  const int64_t nframe = input.size(0);
  // Legacy API name: getDeviceEUCountPerXeCore returns XVE count per Xe-core.
  const int64_t xve_per_core = std::max<int64_t>(
      1, static_cast<int64_t>(at::xpu::getDeviceEUCountPerXeCore(dev_id)));
  const int64_t max_wg_size_base =
      nll_loss_detail::select_max_work_group_size<stage1_kfn, kSubgroupSize>(
          dev_id, xve_per_core);

  const int64_t row_span_bytes =
      std::max(
          std::abs(input.stride(0)), n_classes * std::abs(input.stride(1))) *
      static_cast<int64_t>(sizeof(scalar_t));
  const bool use_ilp =
      (row_span_bytes >= nll_loss_detail::kMinIlpRowSpanBytes) &&
      (nframe > max_wg_size_base * nll_loss_detail::kReduce2dILP);
  const int64_t max_wg_size = use_ilp
      ? nll_loss_detail::
            select_max_work_group_size<stage1_ilp_kfn, kSubgroupSize>(
                dev_id, xve_per_core)
      : max_wg_size_base;

  int64_t wg_size = max_wg_size;
  int64_t num_wgs = 1;
  // Keep small/mid batches (up to 4 rows per work-item in one work-group) on
  // the single-launch path to avoid partials allocation and Stage 2 overhead.
  constexpr int64_t kSingleWgRowsPerItem = 4;
  if (!use_ilp && nframe <= max_wg_size * kSingleWgRowsPerItem) {
    wg_size = nll_loss_detail::select_single_wg_size(
        nframe, max_wg_size, kSubgroupSize);
  } else {
    const int64_t xe_cores = std::max<int64_t>(
        1, static_cast<int64_t>(at::xpu::getDeviceXeCoreCount(dev_id)));
    // Legacy API name: gpu_hw_threads_per_eu returns XVE threads per XVE.
    const int64_t xve_threads = std::max<int64_t>(
        1, static_cast<int64_t>(dev_prop->gpu_hw_threads_per_eu));
    const int64_t num_subgroups = std::max<int64_t>(1, wg_size / kSubgroupSize);
    const int64_t max_work_groups = std::max<int64_t>(
        1, (xe_cores * xve_per_core * xve_threads) / num_subgroups);
    const int64_t tile_size =
        use_ilp ? (wg_size * nll_loss_detail::kReduce2dILP) : wg_size;
    num_wgs = std::clamp<int64_t>(
        at::ceil_div(nframe, tile_size), 1, max_work_groups);
  }

  Tensor partials;
  accscalar_t* partials_ptr = nullptr;
  if (num_wgs > 1) {
    constexpr auto acc_dtype = c10::CppTypeToScalarType<accscalar_t>::value;
    // Two elements per work-group: interleaved (loss, weight) pairs.
    partials = at::empty({num_wgs * 2}, input.options().dtype(acc_dtype));
    partials_ptr = partials.mutable_data_ptr<accscalar_t>();
  }

  const int64_t num_subgroups = wg_size / kSubgroupSize;
  const size_t slm_bytes =
      static_cast<size_t>(2 * num_subgroups) * sizeof(accscalar_t);
  const scalar_t* weight_ptr =
      weight.defined() ? weight.const_data_ptr<scalar_t>() : nullptr;
  if (use_ilp) {
    sycl_kernel_submit<stage1_ilp_kfn>(
        num_wgs * wg_size,
        wg_size,
        stream,
        slm_bytes,
        output.mutable_data_ptr<scalar_t>(),
        total_weight.mutable_data_ptr<scalar_t>(),
        input.const_data_ptr<scalar_t>(),
        target.const_data_ptr<index_t>(),
        weight_ptr,
        partials_ptr,
        nframe,
        input.stride(0),
        input.stride(1),
        n_classes,
        ignore_index,
        size_average);
  } else {
    sycl_kernel_submit<stage1_kfn>(
        num_wgs * wg_size,
        wg_size,
        stream,
        slm_bytes,
        output.mutable_data_ptr<scalar_t>(),
        total_weight.mutable_data_ptr<scalar_t>(),
        input.const_data_ptr<scalar_t>(),
        target.const_data_ptr<index_t>(),
        weight_ptr,
        partials_ptr,
        nframe,
        input.stride(0),
        input.stride(1),
        n_classes,
        ignore_index,
        size_average);
  }

  if (num_wgs > 1) {
    sycl_kernel_submit<stage2_kfn>(
        kSubgroupSize,
        kSubgroupSize,
        stream,
        0,
        partials_ptr,
        output.mutable_data_ptr<scalar_t>(),
        total_weight.mutable_data_ptr<scalar_t>(),
        num_wgs,
        size_average);
  }
}

template <typename scalar_t, typename index_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void nll_loss_backward_no_reduce_kernel(
    int batch_size,
    const index_t* target,
    PackedTensorAccessor64<const scalar_t, 1> grad_output,
    PackedTensorAccessor64<scalar_t, 2> grad_input,
    const scalar_t* weights,
    int64_t n_classes,
    int64_t ignore_index) {
  auto item = syclext::this_work_item::get_nd_item<1>();
  XPU_KERNEL_LOOP(item, index, batch_size) {
    index_t cur_target = target[index];
    if (cur_target == ignore_index) {
      continue;
    }
    CHECK_INDEX_IN_CLASS(cur_target, n_classes);
    scalar_t weight =
        weights != nullptr ? weights[cur_target] : static_cast<scalar_t>(1);
    grad_input[index][cur_target] = -weight * grad_output[index];
  }
}

template <typename scalar_t, typename index_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void nll_loss_backward_reduce1d_kernel(
    scalar_t* grad_input,
    const scalar_t* grad_output,
    const scalar_t* weights,
    const index_t* target,
    const scalar_t* total_weight,
    bool size_average,
    int64_t n_classes,
    int64_t ignore_index) {
  auto item = syclext::this_work_item::get_nd_item<1>();
  SYCL_KERNEL_ASSERT(item.get_local_id(0) == 0 && item.get_group(0) == 0);
  const index_t t = *target;
  if (t != ignore_index) {
    CHECK_INDEX_IN_CLASS(t, n_classes);
    const auto grad =
        -(size_average ? *grad_output / *total_weight : *grad_output);
    grad_input[t] = weights != nullptr ? weights[t] * grad : grad;
  }
}

template <typename T>
struct bwd_index_type {
  using type = T;
};
template <>
struct bwd_index_type<uint8_t> {
  using type = int;
};
template <>
struct bwd_index_type<int64_t> {
  using type = uint64_t;
};

template <typename scalar_t, typename index_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void nll_loss_backward_reduce2d_kernel(
    scalar_t* grad_input,
    const scalar_t* grad_output,
    const index_t* target,
    const scalar_t* weights,
    const scalar_t* total_weight,
    bool size_average,
    int nframe,
    int ndim,
    int64_t n_classes,
    int64_t ignore_index) {
  auto item = syclext::this_work_item::get_nd_item<1>();
  auto local_id = item.get_local_id(0);
  auto local_range = item.get_local_range(0);
  using bwd_index_t = typename bwd_index_type<index_t>::type;
  const auto grad =
      -(size_average ? *grad_output / *total_weight : *grad_output);

  for (int i = local_id; i < nframe; i += local_range) {
    const index_t t = target[i];
    if (t != ignore_index) {
      CHECK_INDEX_IN_CLASS(t, n_classes);
      const bwd_index_t index = static_cast<bwd_index_t>(i) * ndim + t;
      if constexpr (!std::is_unsigned_v<decltype(index)>) {
        SYCL_KERNEL_ASSERT(index >= 0);
      }
      grad_input[index] = weights != nullptr ? weights[t] * grad : grad;
    }
  }
}

#define AT_DISPATCH_NLL_LOSS_INDEX_TYPES(TYPE, NAME, ...) \
  AT_DISPATCH_SWITCH(                                     \
      TYPE,                                               \
      NAME,                                               \
      AT_PRIVATE_CASE_TYPE_USING_HINT(                    \
          at::ScalarType::Byte, index_t, __VA_ARGS__)     \
          AT_PRIVATE_CASE_TYPE_USING_HINT(                \
              at::ScalarType::Long, index_t, __VA_ARGS__))

void nll_loss_forward_kernel(
    const Tensor& output,
    const Tensor& total_weight,
    const Tensor& input_,
    const Tensor& target_,
    const Tensor& weight,
    int64_t reduction,
    int64_t ignore_index) {
  auto target = *target_.expect_contiguous();

  int64_t n_classes = input_.size(-1);
  int64_t n_dims = input_.dim();
  int64_t batch_size = n_dims == 1 ? 1 : input_.size(0);

  auto weight_ = weight.defined() ? weight.contiguous() : weight;

  if (weight_.defined()) {
    TORCH_CHECK(
        input_.scalar_type() == weight_.scalar_type(),
        "expected scalar type ",
        input_.scalar_type(),
        " but found ",
        weight_.scalar_type());
  }

  if (reduction == at::Reduction::None && n_dims == 2) {
    at::native::resize_output(output, {batch_size});
    total_weight.zero_();
    if (batch_size == 0) {
      // This guards from unnecessary operations and launching SYCL kernel with
      // 0 blocks.
      return;
    }

    auto input = *input_.expect_contiguous();
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half,
        at::ScalarType::BFloat16,
        input.scalar_type(),
        "nll_loss_forward_no_reduce_xpu_kernel",
        [&] {
          AT_DISPATCH_NLL_LOSS_INDEX_TYPES(
              target.scalar_type(),
              "nll_loss_forward_no_reduce_xpu_kernel_index",
              [&] {
                sycl_kernel_submit<
                    nll_loss_forward_no_reduce_kernel<scalar_t, index_t>>(
                    xpuKernelLoopGroupRange(batch_size, 1024) * 1024,
                    1024,
                    getCurrentXPUStream(),
                    0,
                    batch_size,
                    input.packed_accessor64<scalar_t, 2>(),
                    target.const_data_ptr<index_t>(),
                    output.mutable_data_ptr<scalar_t>(),
                    weight_.defined() ? weight_.const_data_ptr<scalar_t>()
                                      : nullptr,
                    n_classes,
                    ignore_index);
              });
        });
    return;
  }

  // produce scalar outputs for the reduction case
  at::native::resize_output(output, {});
  total_weight.resize_({});

  if (target.numel() == 0) {
    if (reduction == at::Reduction::Mean) {
      output.fill_(std::numeric_limits<double>::quiet_NaN());
    } else {
      output.zero_();
    }
    total_weight.zero_();
    return;
  }

  if (n_dims == 1) {
    auto input = *input_.expect_contiguous();
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half,
        at::ScalarType::BFloat16,
        input.scalar_type(),
        "nll_loss_forward_reduce_xpu_kernel_1d",
        [&] {
          AT_DISPATCH_NLL_LOSS_INDEX_TYPES(
              target.scalar_type(),
              "nll_loss_forward_reduce_xpu_kernel_1d_index",
              [&] {
                sycl_kernel_submit<
                    nll_loss_forward_reduce1d_kernel<scalar_t, index_t>>(
                    1,
                    1,
                    getCurrentXPUStream(),
                    0,
                    output.mutable_data_ptr<scalar_t>(),
                    total_weight.mutable_data_ptr<scalar_t>(),
                    input.const_data_ptr<scalar_t>(),
                    target.const_data_ptr<index_t>(),
                    weight_.defined() ? weight_.const_data_ptr<scalar_t>()
                                      : nullptr,
                    reduction == at::Reduction::Mean,
                    n_classes,
                    ignore_index);
              });
        });

  } else if (n_dims == 2) {
    const auto stream = getCurrentXPUStream();
    const auto* dev_prop = at::xpu::getDeviceProperties(stream.device_index());
    const int subgroup_size = nll_loss_detail::select_subgroup_size(dev_prop);
    const bool size_average = (reduction == at::Reduction::Mean);

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half,
        at::ScalarType::BFloat16,
        input_.scalar_type(),
        "nll_loss_forward_reduce_xpu_kernel_2d",
        [&] {
          AT_DISPATCH_NLL_LOSS_INDEX_TYPES(
              target.scalar_type(),
              "nll_loss_forward_reduce_xpu_kernel_2d_index",
              [&] {
                if (subgroup_size == nll_loss_detail::kSubgroupSize32) {
                  launch_nll_loss_forward_reduce2d<
                      scalar_t,
                      index_t,
                      nll_loss_detail::kSubgroupSize32>(
                      output,
                      total_weight,
                      input_,
                      target,
                      weight_,
                      n_classes,
                      ignore_index,
                      size_average,
                      stream,
                      dev_prop);
                } else {
                  launch_nll_loss_forward_reduce2d<
                      scalar_t,
                      index_t,
                      nll_loss_detail::kSubgroupSize16>(
                      output,
                      total_weight,
                      input_,
                      target,
                      weight_,
                      n_classes,
                      ignore_index,
                      size_average,
                      stream,
                      dev_prop);
                }
              });
        });
  }
}

void nll_loss_backward_kernel(
    const Tensor& grad_input_,
    const Tensor& grad_output_,
    const Tensor& input_,
    const Tensor& target_,
    const Tensor& total_weight,
    const Tensor& weight,
    int64_t reduction,
    int64_t ignore_index) {
  auto target = *target_.expect_contiguous();
  auto input = *input_.expect_contiguous();
  auto grad_input = *grad_input_.expect_contiguous();
  auto grad_output = *grad_output_.expect_contiguous();

  int64_t n_dims = input.dim();
  int64_t n_classes = input.size(-1);
  int64_t batch_size = n_dims == 1 ? 1 : input.size(0);

  auto weight_ = weight.defined() ? weight.contiguous() : weight;

  if (reduction == at::Reduction::None && n_dims == 2) {
    if (batch_size == 0) {
      return;
    }

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half,
        at::ScalarType::BFloat16,
        input.scalar_type(),
        "nll_loss_backward_no_reduce_xpu_kernel",
        [&] {
          AT_DISPATCH_NLL_LOSS_INDEX_TYPES(
              target.scalar_type(),
              "nll_loss_backward_no_reduce_xpu_kernel_index",
              [&] {
                sycl_kernel_submit<
                    nll_loss_backward_no_reduce_kernel<scalar_t, index_t>>(
                    xpuKernelLoopGroupRange(batch_size, 1024) * 1024,
                    1024,
                    getCurrentXPUStream(),
                    0,
                    batch_size,
                    target.const_data_ptr<index_t>(),
                    grad_output.packed_accessor64<const scalar_t, 1>(),
                    grad_input.packed_accessor64<scalar_t, 2>(),
                    weight.defined() ? weight_.const_data_ptr<scalar_t>()
                                     : nullptr,
                    n_classes,
                    ignore_index);
              });
        });
    return;
  }

  if (n_dims == 1) {
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half,
        at::ScalarType::BFloat16,
        input.scalar_type(),
        "nll_loss_backward_reduce_xpu_kernel_1d",
        [&] {
          AT_DISPATCH_NLL_LOSS_INDEX_TYPES(
              target.scalar_type(),
              "nll_loss_backward_reduce_xpu_kernel_1d_index",
              [&] {
                sycl_kernel_submit<
                    nll_loss_backward_reduce1d_kernel<scalar_t, index_t>>(
                    sycl::range<1>(1),
                    sycl::range<1>(1),
                    getCurrentXPUStream(),
                    0,
                    grad_input.mutable_data_ptr<scalar_t>(),
                    grad_output.const_data_ptr<scalar_t>(),
                    weight.defined() ? weight_.const_data_ptr<scalar_t>()
                                     : nullptr,
                    target.const_data_ptr<index_t>(),
                    total_weight.const_data_ptr<scalar_t>(),
                    reduction == at::Reduction::Mean,
                    n_classes,
                    ignore_index);
              });
        });
  } else {
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half,
        at::ScalarType::BFloat16,
        input.scalar_type(),
        "nll_loss_backward_reduce_xpu_kernel_2d",
        [&] {
          AT_DISPATCH_NLL_LOSS_INDEX_TYPES(
              target.scalar_type(),
              "nll_loss_backward_reduce_xpu_kernel_2d_index",
              [&] {
                sycl_kernel_submit<
                    nll_loss_backward_reduce2d_kernel<scalar_t, index_t>>(
                    nll_loss_threads(input.size(0)),
                    nll_loss_threads(input.size(0)),
                    getCurrentXPUStream(),
                    0,
                    grad_input.mutable_data_ptr<scalar_t>(),
                    grad_output.const_data_ptr<scalar_t>(),
                    target.const_data_ptr<index_t>(),
                    weight.defined() ? weight_.const_data_ptr<scalar_t>()
                                     : nullptr,
                    total_weight.const_data_ptr<scalar_t>(),
                    reduction == at::Reduction::Mean,
                    input.size(0),
                    input.size(1),
                    n_classes,
                    ignore_index);
              });
        });
  }
}

#undef AT_DISPATCH_NLL_LOSS_INDEX_TYPES
} // namespace at::native::xpu
