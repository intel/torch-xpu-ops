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
#include <ATen/Functions.h>
#include <ATen/TensorUtils.h>
#include <ATen/core/Reduction.h>
#include <ATen/core/Tensor.h>
#include <comm/SYCLContext.h>
#include <comm/xpu_aten.h>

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

// Multi-work-group 2D NLL loss reduction Stage 1.
// Distributes gather rows across work-groups scaled to device compute units
// and batches kILP=8 target/input loads per work-item to hide random-gather
// DRAM latency, then merges within each subgroup and across subgroups with
// a single Shared Local Memory (SLM) barrier.
template <
    typename scalar_t,
    typename index_t,
    typename accscalar_t,
    bool Weighted,
    bool ContigRow,
    bool SingleWG>
struct NllLossForwardReduce2dStage1Kernel
    : public __SYCL_KER_CONFIG_CONVENTION__ {
  static constexpr int64_t kWorkGroupSize = 256;
  static constexpr int64_t kSubgroupSize = 32;
  static constexpr int64_t kNumSubgroups = kWorkGroupSize / kSubgroupSize;
  static constexpr int64_t kILP = 8;
  static constexpr int64_t kTileSize = kWorkGroupSize * kILP;

  [[sycl::reqd_sub_group_size(kSubgroupSize)]] void operator()(
      sycl::nd_item<1> item) const {
    const int64_t wg_id = static_cast<int64_t>(item.get_group(0));
    const int64_t local_id = static_cast<int64_t>(item.get_local_id(0));
    const int64_t tile_stride = num_wgs_ * kTileSize;

    accscalar_t loss_acc = accscalar_t{0};
    accscalar_t weight_acc = accscalar_t{0};
    uint64_t valid_count = 0;

    for (int64_t tile_base = wg_id * kTileSize; tile_base < nframe_;
         tile_base += tile_stride) {
      const int64_t row_base = tile_base + local_id;
      if (tile_base + (kTileSize - 1) < nframe_) {
        index_t targets[kILP];
#pragma unroll
        for (int u = 0; u < kILP; ++u) {
          targets[u] = target_[row_base + u * kWorkGroupSize];
        }
        scalar_t vals[kILP];
        scalar_t weights_loaded[kILP];
        bool is_valid[kILP];
#pragma unroll
        for (int u = 0; u < kILP; ++u) {
          const index_t cur_target = targets[u];
          const bool valid = (cur_target != ignore_index_);
          is_valid[u] = valid;
          if (valid) {
            CHECK_INDEX_IN_CLASS(cur_target, n_classes_);
            const int64_t row = row_base + u * kWorkGroupSize;
            const int64_t target_col = static_cast<int64_t>(cur_target);
            const int64_t offset = ContigRow
                ? (row * in_stride0_ + target_col)
                : (row * in_stride0_ + target_col * in_stride1_);
            vals[u] = input_[offset];
            if constexpr (Weighted) {
              weights_loaded[u] = weights_[target_col];
            }
          } else {
            vals[u] = scalar_t{0};
            if constexpr (Weighted) {
              weights_loaded[u] = scalar_t{0};
            }
          }
        }
#pragma unroll
        for (int u = 0; u < kILP; ++u) {
          if (is_valid[u]) {
            if constexpr (Weighted) {
              const scalar_t cur_weight = weights_loaded[u];
              loss_acc -= static_cast<accscalar_t>(vals[u] * cur_weight);
              weight_acc += static_cast<accscalar_t>(cur_weight);
            } else {
              loss_acc -= static_cast<accscalar_t>(vals[u]);
              valid_count += 1;
            }
          }
        }
      } else {
#pragma unroll
        for (int u = 0; u < kILP; ++u) {
          const int64_t row = row_base + u * kWorkGroupSize;
          if (row < nframe_) {
            const index_t cur_target = target_[row];
            if (cur_target != ignore_index_) {
              CHECK_INDEX_IN_CLASS(cur_target, n_classes_);
              const int64_t target_col = static_cast<int64_t>(cur_target);
              const int64_t offset = ContigRow
                  ? (row * in_stride0_ + target_col)
                  : (row * in_stride0_ + target_col * in_stride1_);
              if constexpr (Weighted) {
                const scalar_t cur_weight = weights_[target_col];
                loss_acc -=
                    static_cast<accscalar_t>(input_[offset] * cur_weight);
                weight_acc += static_cast<accscalar_t>(cur_weight);
              } else {
                loss_acc -= static_cast<accscalar_t>(input_[offset]);
                valid_count += 1;
              }
            }
          }
        }
      }
    }

    if constexpr (!Weighted) {
      weight_acc = static_cast<accscalar_t>(valid_count);
    }

    auto sg = item.get_sub_group();
    loss_acc = sycl::reduce_over_group(sg, loss_acc, sycl::plus<accscalar_t>{});
    weight_acc =
        sycl::reduce_over_group(sg, weight_acc, sycl::plus<accscalar_t>{});

    const uint32_t sg_id = sg.get_group_linear_id();
    const uint32_t sg_local_id = sg.get_local_linear_id();
    if (sg_local_id == 0) {
      slm_[sg_id] = loss_acc;
      slm_[kNumSubgroups + sg_id] = weight_acc;
    }
    sycl::group_barrier(item.get_group());

    if (sg_id == 0) {
      accscalar_t wg_loss =
          (sg_local_id < kNumSubgroups) ? slm_[sg_local_id] : accscalar_t{0};
      accscalar_t wg_weight = (sg_local_id < kNumSubgroups)
          ? slm_[kNumSubgroups + sg_local_id]
          : accscalar_t{0};
      wg_loss = sycl::reduce_over_group(sg, wg_loss, sycl::plus<accscalar_t>{});
      wg_weight =
          sycl::reduce_over_group(sg, wg_weight, sycl::plus<accscalar_t>{});

      if (sg_local_id == 0) {
        if constexpr (SingleWG) {
          *total_weight_ = static_cast<scalar_t>(wg_weight);
          *output_ = static_cast<scalar_t>(
              size_average_ ? (wg_loss / wg_weight) : wg_loss);
        } else {
          partials_[2 * wg_id] = wg_loss;
          partials_[2 * wg_id + 1] = wg_weight;
        }
      }
    }
  }

  void sycl_ker_config_convention(sycl::handler& cgh) {
    slm_ = sycl_local_acc_t<accscalar_t, 1>(2 * kNumSubgroups, cgh);
  }

  scalar_t* RESTRICT output_;
  scalar_t* RESTRICT total_weight_;
  const scalar_t* RESTRICT input_;
  const index_t* RESTRICT target_;
  const scalar_t* RESTRICT weights_;
  accscalar_t* RESTRICT partials_;
  int64_t nframe_;
  int64_t in_stride0_;
  int64_t in_stride1_;
  int64_t n_classes_;
  int64_t ignore_index_;
  int64_t num_wgs_;
  bool size_average_;
  sycl_local_acc_t<accscalar_t, 1> slm_;
};

// Stage 2: Single-subgroup reduction over Stage 1 work-group partials.
template <typename scalar_t, typename accscalar_t>
struct NllLossForwardReduce2dStage2Kernel {
  static constexpr int64_t kSubgroupSize = 32;

  [[sycl::reqd_sub_group_size(kSubgroupSize)]] void operator()(
      sycl::nd_item<1> item) const {
    auto sg = item.get_sub_group();
    const int64_t sg_local_id = static_cast<int64_t>(sg.get_local_linear_id());
    accscalar_t tot_loss = accscalar_t{0};
    accscalar_t tot_weight = accscalar_t{0};
    for (int64_t idx = sg_local_id; idx < num_partials_; idx += kSubgroupSize) {
      tot_loss += partials_[2 * idx];
      tot_weight += partials_[2 * idx + 1];
    }
    tot_loss = sycl::reduce_over_group(sg, tot_loss, sycl::plus<accscalar_t>{});
    tot_weight =
        sycl::reduce_over_group(sg, tot_weight, sycl::plus<accscalar_t>{});
    if (sg_local_id == 0) {
      *total_weight_ = static_cast<scalar_t>(tot_weight);
      *output_ = static_cast<scalar_t>(
          size_average_ ? (tot_loss / tot_weight) : tot_loss);
    }
  }

  const accscalar_t* RESTRICT partials_;
  scalar_t* RESTRICT output_;
  scalar_t* RESTRICT total_weight_;
  int64_t num_partials_;
  bool size_average_;
};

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
    const int64_t nframe = input_.size(0);
    const int64_t in_stride0 = input_.stride(0);
    const int64_t in_stride1 = input_.stride(1);
    const bool has_weight = weight_.defined();
    const int64_t max_work_groups = std::max<int64_t>(
        1,
        at::xpu::getDeviceProperties(stream.device_index())->max_compute_units);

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
                using accscalar_t = at::acc_type_device<scalar_t, kXPU>;
                using Stage1Ref = NllLossForwardReduce2dStage1Kernel<
                    scalar_t,
                    index_t,
                    accscalar_t,
                    false,
                    true,
                    true>;
                constexpr int64_t kTileSize = Stage1Ref::kTileSize;
                const int64_t num_wgs = std::clamp<int64_t>(
                    (nframe + kTileSize - 1) / kTileSize, 1, max_work_groups);
                Tensor partials;
                accscalar_t* partials_ptr = nullptr;
                if (num_wgs > 1) {
                  const auto acc_dtype = std::is_same_v<accscalar_t, double>
                      ? at::kDouble
                      : at::kFloat;
                  partials = at::empty(
                      {num_wgs * 2}, input_.options().dtype(acc_dtype));
                  partials_ptr = partials.mutable_data_ptr<accscalar_t>();
                }
                auto launch_stage1 = [&](auto w_tag, auto c_tag, auto s_tag) {
                  constexpr bool W = decltype(w_tag)::value;
                  constexpr bool C = decltype(c_tag)::value;
                  constexpr bool SingleWG = decltype(s_tag)::value;
                  using Stage1Kernel = NllLossForwardReduce2dStage1Kernel<
                      scalar_t,
                      index_t,
                      accscalar_t,
                      W,
                      C,
                      SingleWG>;
                  Stage1Kernel kfn{};
                  kfn.output_ = output.mutable_data_ptr<scalar_t>();
                  kfn.total_weight_ = total_weight.mutable_data_ptr<scalar_t>();
                  kfn.input_ = input_.const_data_ptr<scalar_t>();
                  kfn.target_ = target.const_data_ptr<index_t>();
                  kfn.weights_ =
                      has_weight ? weight_.const_data_ptr<scalar_t>() : nullptr;
                  kfn.partials_ = partials_ptr;
                  kfn.nframe_ = nframe;
                  kfn.in_stride0_ = in_stride0;
                  kfn.in_stride1_ = in_stride1;
                  kfn.n_classes_ = n_classes;
                  kfn.ignore_index_ = ignore_index;
                  kfn.num_wgs_ = num_wgs;
                  kfn.size_average_ = (reduction == at::Reduction::Mean);
                  sycl_kernel_submit(
                      num_wgs * Stage1Kernel::kWorkGroupSize,
                      Stage1Kernel::kWorkGroupSize,
                      stream,
                      kfn);
                };
                auto dispatch_layout = [&](auto s_tag) {
                  if (has_weight) {
                    if (in_stride1 == 1) {
                      launch_stage1(std::true_type{}, std::true_type{}, s_tag);
                    } else {
                      launch_stage1(std::true_type{}, std::false_type{}, s_tag);
                    }
                  } else {
                    if (in_stride1 == 1) {
                      launch_stage1(std::false_type{}, std::true_type{}, s_tag);
                    } else {
                      launch_stage1(
                          std::false_type{}, std::false_type{}, s_tag);
                    }
                  }
                };
                if (num_wgs == 1) {
                  dispatch_layout(std::true_type{});
                } else {
                  dispatch_layout(std::false_type{});
                  using Stage2Kernel =
                      NllLossForwardReduce2dStage2Kernel<scalar_t, accscalar_t>;
                  Stage2Kernel stage2{
                      partials_ptr,
                      output.mutable_data_ptr<scalar_t>(),
                      total_weight.mutable_data_ptr<scalar_t>(),
                      num_wgs,
                      reduction == at::Reduction::Mean};
                  sycl_kernel_submit(
                      Stage2Kernel::kSubgroupSize,
                      Stage2Kernel::kSubgroupSize,
                      stream,
                      stage2);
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
