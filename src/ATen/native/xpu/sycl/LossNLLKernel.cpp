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

inline int select_subgroup_size(const at::xpu::DeviceProp* dev_prop) {
  const auto& sub_group_sizes = dev_prop->sub_group_sizes;
  if (sub_group_sizes.empty()) {
    return kSubgroupSize32;
  }
  // sub_group_sizes is sorted ascending: index 1 picks subgroup size 32 on
  // {16, 32} devices and subgroup size 16 on {8, 16, 32} devices.
  const int preferred = static_cast<int>(
      sub_group_sizes.size() > 1 ? sub_group_sizes[1] : sub_group_sizes[0]);
  return preferred <= kSubgroupSize16 ? kSubgroupSize16 : kSubgroupSize32;
}

template <auto* KernelFn, typename accscalar_t, int kSubgroupSize>
inline int64_t select_max_work_group_size(at::DeviceIndex dev_id) {
  const int64_t kernel_max_wg = static_cast<int64_t>(
      at::xpu::getKernelMaxWorkGroupSize<KernelFn>(dev_id));
  // two_level_limit guarantees the cross-subgroup reduction fits in a single
  // subgroup (num_subgroups <= kSubgroupSize).
  const int64_t two_level_limit =
      static_cast<int64_t>(kSubgroupSize) * static_cast<int64_t>(kSubgroupSize);
  const int64_t dev_slm_bytes =
      static_cast<int64_t>(at::xpu::getDeviceLocalMemSize(dev_id));
  const int64_t slm_max_subgroups = std::max<int64_t>(
      1, dev_slm_bytes / static_cast<int64_t>(2 * sizeof(accscalar_t)));
  const int64_t slm_limit =
      slm_max_subgroups * static_cast<int64_t>(kSubgroupSize);
  const int64_t bounded =
      std::min({kernel_max_wg, two_level_limit, slm_limit});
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

// 2D NLL loss reduction kernel: accumulates in registers, reads strided 2D
// inputs directly, and merges within each subgroup and across subgroups via
// Shared Local Memory (SLM).
template <
    typename scalar_t,
    typename index_t,
    typename accscalar_t,
    int kSubgroupSize>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::sub_group_size<kSubgroupSize>))
void nll_loss_forward_reduce2d_stage1_kernel(
    scalar_t* RESTRICT output,
    scalar_t* RESTRICT total_weight,
    const scalar_t* RESTRICT input,
    const index_t* RESTRICT target,
    const scalar_t* RESTRICT weights,
    int64_t nframe,
    int64_t in_stride0,
    int64_t in_stride1,
    int64_t n_classes,
    int64_t ignore_index,
    bool size_average) {
  auto item = syclext::this_work_item::get_nd_item<1>();
  const int64_t local_id = static_cast<int64_t>(item.get_local_id(0));
  const int64_t wg_size = static_cast<int64_t>(item.get_local_range(0));
  const bool has_weight = (weights != nullptr);

  accscalar_t loss_acc = accscalar_t{0};
  accscalar_t weight_acc = accscalar_t{0};
  uint64_t valid_count = 0;

  for (int64_t row = local_id; row < nframe; row += wg_size) {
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
    *total_weight = static_cast<scalar_t>(wg_weight);
    *output =
        static_cast<scalar_t>(size_average ? (wg_loss / wg_weight) : wg_loss);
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
    at::xpu::XPUStream stream) {
  using accscalar_t = at::acc_type_device<scalar_t, kXPU>;
  constexpr auto stage1_kfn = nll_loss_forward_reduce2d_stage1_kernel<
      scalar_t,
      index_t,
      accscalar_t,
      kSubgroupSize>;

  const auto dev_id = stream.device_index();
  const int64_t nframe = input.size(0);
  const int64_t max_wg_size = nll_loss_detail::
      select_max_work_group_size<stage1_kfn, accscalar_t, kSubgroupSize>(
          dev_id);
  const int64_t wg_size = nll_loss_detail::select_single_wg_size(
      nframe, max_wg_size, kSubgroupSize);

  const int64_t num_subgroups = wg_size / kSubgroupSize;
  const size_t slm_bytes =
      static_cast<size_t>(2 * num_subgroups) * sizeof(accscalar_t);
  sycl_kernel_submit<stage1_kfn>(
      wg_size,
      wg_size,
      stream,
      slm_bytes,
      output.mutable_data_ptr<scalar_t>(),
      total_weight.mutable_data_ptr<scalar_t>(),
      input.const_data_ptr<scalar_t>(),
      target.const_data_ptr<index_t>(),
      weight.defined() ? weight.const_data_ptr<scalar_t>() : nullptr,
      nframe,
      input.stride(0),
      input.stride(1),
      n_classes,
      ignore_index,
      size_average);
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
                      stream);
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
                      stream);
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
