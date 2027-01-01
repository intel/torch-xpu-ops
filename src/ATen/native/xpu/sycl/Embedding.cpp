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

#include <ATen/Dispatch_v2.h>
#include <ATen/native/TensorIterator.h>
#include <ATen/native/xpu/sycl/EmbeddingBackwardKernel.h>
#include <ATen/native/xpu/sycl/SYCLGroupAlgorithm.h>
#include <ATen/native/xpu/sycl/pstl/PSTLFunctions.h>
#include <ATen/xpu/XPUContext.h>
#include <comm/SYCLHelpers.h>

#include <ATen/native/xpu/sycl/EmbeddingKernels.h>
namespace at ::native::xpu {

template <typename index_t>
struct EmbeddingDenseBackwardEqFunctor {
  auto operator()(index_t a, index_t b) const {
    return a == b;
  }
};

Tensor embedding_dense_backward_kernel(
    const Tensor& grad_,
    const Tensor& indices_,
    int64_t num_weights,
    int64_t padding_idx,
    bool scale_grad_by_freq) {
  auto grad_arg = TensorArg(grad_, "grad", 1);
  auto indices_arg = TensorArg(indices_, "indices", 1);
  checkScalarTypes("embedding_backward", indices_arg, {kLong, kInt});
  checkSameGPU("embedding_backward", grad_arg, indices_arg);

  auto indices = indices_.contiguous();

  auto num_indices = indices.numel();
  auto grad = grad_.contiguous().view({num_indices, grad_.size(-1)});
  if (num_indices == 0 || grad_.size(-1) == 0) {
    return at::zeros({num_weights, grad_.size(-1)}, grad_.options());
  }

  // The sort-and-segment path below reads a data-dependent value back to the host
  // (EmbeddingBackwardKernel.h, num_of_partial_segments), which is not supported during
  // SYCL graph capture and blocks torch.xpu.graph / make_graphed_callables for embedding
  // backward. index_add_ does the same accumulate-by-index with no sort and no host read,
  // so it captures. Half/bfloat16 accumulate in float32 (matching the sort kernel's
  // acc_type) then cast back. Keep the existing path when frequency scaling or
  // deterministic algorithms are requested.
  if (!scale_grad_by_freq && !at::globalContext().deterministicAlgorithms()) {
    const auto grad_dtype = grad_.scalar_type();
    const bool low_prec = (grad_dtype == at::kHalf || grad_dtype == at::kBFloat16);
    const auto acc_dtype = low_prec ? at::kFloat : grad_dtype;
    auto grad_weight =
        at::zeros({num_weights, grad_.size(-1)}, grad_.options().dtype(acc_dtype));
    grad_weight.index_add_(0, indices.view(-1), low_prec ? grad.to(acc_dtype) : grad);
    if (padding_idx >= 0) {
      grad_weight[padding_idx].zero_();
    }
    return low_prec ? grad_weight.to(grad_dtype) : grad_weight;
  }

  auto sorted_indices =
      at::empty_like(indices, LEGACY_CONTIGUOUS_MEMORY_FORMAT);
  auto orig_indices = at::empty_like(indices, LEGACY_CONTIGUOUS_MEMORY_FORMAT);
  Tensor count;

  Tensor grad_weight;

  AT_DISPATCH_V2(
      grad.scalar_type(),
      "embedding_backward",
      AT_WRAP([&]() {
        AT_DISPATCH_INDEX_TYPES(
            indices.scalar_type(), "embedding_backward", [&] {
              // TODO: port pstl functions
              index_t* sorted_begin = sorted_indices.data_ptr<index_t>();
              index_t* orig_begin = orig_indices.data_ptr<index_t>();
              {
                sorted_indices.copy_(indices);
                pstl::itoa(orig_begin, orig_begin + num_indices, (index_t)0);
                pstl::sort<index_t, index_t>(
                    indices.const_data_ptr<index_t>(),
                    sorted_begin,
                    orig_begin,
                    num_indices,
                    false);
              }

              if (scale_grad_by_freq) {
                count = at::empty_like(sorted_indices);
                index_t* count_begin = count.data_ptr<index_t>();
                // Take the maximum of each count per unique key:
                // sorted: 2 5 5 5 7 7 8 9 9
                //  count: 1 3 3 3 2 2 1 2 2
                //
                EmbeddingDenseBackwardEqFunctor<index_t> f;
                pstl::count_by_segment<index_t, index_t, index_t>(
                    sorted_begin, sorted_begin + num_indices, count_begin, f);
              }
              grad_weight =
                  embedding_backward_deterministic_kernel<scalar_t, index_t>(
                      grad,
                      orig_indices,
                      sorted_indices,
                      count,
                      num_weights,
                      padding_idx);
            });
      }),
      AT_EXPAND(AT_FLOATING_TYPES),
      kHalf,
      kBFloat16);
  return grad_weight;
}

template <typename scalar_t, typename accscalar_t, typename index_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void renorm_kernel(
    scalar_t* weights,
    index_t* indices,
    accscalar_t max_norm,
    accscalar_t norm_type,
    int64_t dim,
    int64_t weights_stride0,
    int64_t weights_stride1,
    int64_t num_unique_indices) {
  auto item = syclext::this_work_item::get_nd_item<1>();
  int tid = item.get_local_linear_id();
  int sgSize = item.get_local_range(0);
  auto group_idx = item.get_group(0);
  if (group_idx >= num_unique_indices) {
    return;
  }

  int base_index = indices[group_idx] * weights_stride0;

  accscalar_t v = static_cast<accscalar_t>(0);
  for (int i = tid; i < dim; i += sgSize) {
    auto x =
        static_cast<accscalar_t>(weights[base_index + i * weights_stride1]);
    if (norm_type == 1) {
      v += std::abs(x);
    } else if (norm_type == 2) {
      v += x * x;
    } else {
      v += std::pow(x, norm_type);
    }
  }

  char* slm = static_cast<char*>(syclexp::get_work_group_scratch_memory());
  auto smem_ = reinterpret_cast<accscalar_t*>(slm);

  v = GroupReduceSumSGSizeEqualstoNumSG(item, v, smem_);

  if (tid == 0) {
    smem_[0] = std::pow(v, static_cast<accscalar_t>(1.0 / norm_type));
  }
  sycl::group_barrier(item.get_group());

  if (smem_[0] > max_norm) {
    auto factor = static_cast<scalar_t>(
        max_norm / (smem_[0] + std::numeric_limits<accscalar_t>::epsilon()));
    for (int i = tid; i < dim; i += sgSize) {
      weights[base_index + i * weights_stride1] *= factor;
    }
  }
}

template <typename scalar_t, typename accscalar_t, typename index_t>
void embedding_renorm_template(
    scalar_t* weights,
    index_t* indices,
    accscalar_t max_norm,
    accscalar_t norm_type,
    int64_t dim,
    int64_t weights_stride0,
    int64_t weights_stride1,
    int64_t num_unique_indices) {
  const int64_t work_group_size = at::xpu::getDeviceMaxSubGroupSize() *
      at::xpu::getDeviceEUCountPerXeCore();
  constexpr auto kfn = renorm_kernel<scalar_t, accscalar_t, index_t>;
  sycl_kernel_submit<kfn>(
      work_group_size * num_unique_indices,
      work_group_size,
      at::xpu::getCurrentXPUStream(),
      (work_group_size / 8) * sizeof(accscalar_t),
      weights,
      indices,
      max_norm,
      norm_type,
      dim,
      weights_stride0,
      weights_stride1,
      num_unique_indices);
}
struct EmbeddingRenormCmpFunctor {
  template <typename T>
  bool operator()(T lhs, T rhs) const {
    if (lhs != rhs) {
      return false;
    }
    return true;
  }
};

Tensor& embedding_renorm_kernel(
    Tensor& self,
    const Tensor& indices,
    double max_norm,
    double norm_type) {
  auto self_arg = TensorArg(self, "self", 1);
  auto indices_arg = TensorArg(indices, "indices", 1);
  checkDim("embedding_renorm_", self_arg, 2);
  checkSameGPU("embedding_renorm", self_arg, indices_arg);
  AT_DISPATCH_INDEX_TYPES(
      indices.scalar_type(), "embedding_renorm_xpu_", [&]() {
        auto num_indices = indices.numel();
        auto indices_contig = std::get<0>(indices.sort()).contiguous();
        auto unique_indices = indices_contig;
        int64_t num_unique_indices;
        EmbeddingRenormCmpFunctor f;
        num_unique_indices =
            pstl::unique<index_t, index_t>(
                unique_indices.data_ptr<index_t>(),
                unique_indices.data_ptr<index_t>() + num_indices,
                f) -
            unique_indices.data_ptr<index_t>();

        // Row width must come from size(1); stride(0) differs from it for a
        // zero-width or otherwise non-contiguous weight.
        int dim = self.size(1);

        AT_DISPATCH_V2(
            self.scalar_type(),
            "embedding_renorm_xpu_",
            AT_WRAP([&] {
              using accscalar_t = acc_type_device<scalar_t, kXPU>;
              embedding_renorm_template(
                  self.data_ptr<scalar_t>(),
                  unique_indices.data_ptr<index_t>(),
                  static_cast<accscalar_t>(max_norm),
                  static_cast<accscalar_t>(norm_type),
                  dim,
                  self.stride(0),
                  self.stride(1),
                  num_unique_indices);
            }),
            AT_EXPAND(AT_FLOATING_TYPES),
            kHalf,
            kBFloat16);
      });
  return self;
}

} // namespace at::native::xpu
