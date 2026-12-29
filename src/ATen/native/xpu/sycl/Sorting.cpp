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

#include <ATen/xpu/XPUContext.h>
#include <comm/Macros.h>
// clang-format off
DISABLE_RETURN_TYPE_WARNING_BEGIN
// clang-format on

#include <ATen/Dispatch.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/NumericUtils.h>
#include <ATen/core/TensorBase.h>
#include <ATen/native/CanUse32BitIndexMath.h>
#include <ATen/native/TensorIterator.h>
#include <ATen/native/xpu/sycl/SortingCommon.h>
#include <ATen/native/xpu/sycl/SortingKernels.h>
#include <ATen/native/xpu/sycl/SortingRadixSelect.h>
#include <c10/macros/Macros.h>

#include <ATen/native/xpu/sycl/Sorting.h>
#include <ATen/ops/empty_strided.h>

namespace at::native::xpu {

template <typename key_t, typename value_t, typename func_t>
inline void host_kvsort(
    key_t* kbegin,
    key_t* kend,
    value_t* vbegin,
    const func_t& fn) {
  for (auto kit = kbegin, vit = vbegin; kit != kend; kit++, vit++) {
    for (auto kit_ = kit, vit_ = vit; kit_ != kend; kit_++, vit_++) {
      if (!fn(*kit, *kit_)) {
        std::swap(*kit, *kit_);
        std::swap(*vit, *vit_);
      }
    }
  }
}

std::vector<int64_t> infer_dense_strides_dim_last(
    const Tensor& self,
    int64_t dim) {
  int64_t ndim = self.dim();
  // sort the strides in descending order according to its value,
  // keeping dim the last.
  std::vector<int64_t> strides = self.strides().vec();
  strides[dim] = -1;
  std::vector<int64_t> original_dim(ndim);
  for (int64_t i = 0; i < ndim; i++) {
    original_dim[i] = i;
  }
  host_kvsort(
      strides.data(),
      strides.data() + ndim,
      original_dim.data(),
      std::greater<int64_t>());
  // generate contiguous strides on permuted dims
  std::vector<int64_t> new_strides(ndim);
  std::vector<int64_t> new_strides_unsort(ndim);
  int64_t cumprod = 1;
  for (int64_t i = 0; i < ndim; i++) {
    new_strides[ndim - 1 - i] = cumprod;
    cumprod *= self.sizes()[original_dim[ndim - 1 - i]];
  }
  // unsort new strides
  for (int64_t i = 0; i < ndim; i++) {
    new_strides_unsort[original_dim[i]] = new_strides[i];
  }
  return new_strides_unsort;
}

void sort_stable_kernel(
    const TensorBase& self_base,
    const TensorBase& values_base,
    const TensorBase& indices_base,
    int64_t dim,
    bool descending,
    bool stable) {
  // Macro for converting `TensorBase` -> `Tensor` without
  // reference count bumps.
#define TOTENSOR(BASE, VAR)           \
  OptionalTensorRef opt_##BASE(BASE); \
  const Tensor& VAR = *opt_##BASE;

  // Converting TensorBase into Tensor.
  // We will need Tensor's methods from this point onwards.
  TOTENSOR(self_base, self);
  TOTENSOR(values_base, values);
  TOTENSOR(indices_base, indices);

  bool is_non_overlapping_and_dense = self.is_non_overlapping_and_dense();
  int64_t numel = self.numel();
  int64_t nsort = self.sizes()[dim];

  TORCH_CHECK(
      nsort <= std::numeric_limits<int>::max(),
      "The dimension being sorted can not have more than INT_MAX elements.");
  const auto self_dtype = self.dtype();
  TORCH_CHECK(
      self_dtype != ScalarType::ComplexFloat &&
          self_dtype != ScalarType::ComplexDouble,
      "Sort currently does not support complex dtypes on XPU.");

  Tensor self_;
  bool newself = false;
  if (is_non_overlapping_and_dense && self.stride(dim) == 1) {
    self_ = self;
  } else {
    auto new_strides_unsort = infer_dense_strides_dim_last(self, dim);
    self_ = at::empty_strided(self.sizes(), new_strides_unsort, self.options());
    self_.copy_(self);
    newself = true;
  }

  c10::MaybeOwned<Tensor> values_tmp, indices_tmp;
  if (values.strides() == self_.strides() &&
      (newself || get_overlap_status(self, values) == MemOverlapStatus::No)) {
    values_tmp = c10::MaybeOwned<Tensor>::borrowed(values);
  } else {
    values_tmp = c10::MaybeOwned<Tensor>::owned(
        at::empty_strided(self_.sizes(), self_.strides(), self_.options()));
  }
  const Tensor& values_tensor = *values_tmp;

  if (indices.strides() != self_.strides()) {
    indices_tmp = c10::MaybeOwned<Tensor>::owned(at::empty_strided(
        self_.sizes(), self_.strides(), self_.options().dtype(kLong)));
  } else {
    indices_tmp = c10::MaybeOwned<Tensor>::borrowed(indices);
  }
  const Tensor& indices_tensor = *indices_tmp;

  if (numel == 0) {
    return;
  }

  AT_DISPATCH_ALL_TYPES_AND3(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      at::ScalarType::Bool,
      self_.scalar_type(),
      "sort_stable_kernel",
      [&]() {
        const scalar_t* self_ptr = self_.const_data_ptr<scalar_t>();
        int nsegments = numel / nsort;
        segmented_sort_pairs<scalar_t, int64_t>(
            self_ptr,
            values_tensor.data_ptr<scalar_t>(),
            nullptr,
            indices_tensor.data_ptr<int64_t>(),
            nsegments,
            nsort,
            descending);
      });

  if (!values_tmp->is_same(values)) {
    values.copy_(*values_tmp);
  }
  if (!indices_tmp->is_same(indices)) {
    indices.copy_(*indices_tmp);
  }
}

// Size of shared memory (in number of ints) reserved as scratch space for
// radixSelect.
constexpr int RADIX_SELECT_SMEM_SIZE = 32;

template <typename scalar_t, typename index_t, int Dim>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void gather_median_kernel_func(
    TensorInfo<scalar_t, index_t> values,
    TensorInfo<int64_t, index_t> indices,
    TensorInfo<const scalar_t, index_t> input,
    index_t inputSliceSize,
    index_t numInputSlices,
    index_t inputWithinSliceStride,
    bool ignore_nan,
    const scalar_t* in_data,
    scalar_t* values_data,
    int64_t* indices_data) {
  auto item = syclext::this_work_item::get_nd_item<1>();

  int* smem = static_cast<int*>(syclexp::get_work_group_scratch_memory());
  // The first RADIX_SELECT_SMEM_SIZE ints of smem are reserved for radixSelect.
  // The remaining space in SLM holds an index_t counter.
  index_t* num_nan = reinterpret_cast<index_t*>(smem + RADIX_SELECT_SMEM_SIZE);

  index_t slice = item.get_group_linear_id();

  // Finds the start offset for our slice
  index_t valuesSliceStartIndex =
      IndexToOffset<scalar_t, index_t, Dim>::get(slice, values);
  index_t indicesSliceStartIndex =
      IndexToOffset<int64_t, index_t, Dim>::get(slice, indices);
  index_t inputSliceStartIndex =
      IndexToOffset<const scalar_t, index_t, Dim>::get(slice, input);

  scalar_t* valuesSliceStart = values_data + valuesSliceStartIndex;
  int64_t* indicesSliceStart = indices_data + indicesSliceStartIndex;
  const scalar_t* inputSliceStart = in_data + inputSliceStartIndex;

  index_t nan_count = 0;
  for (index_t i = item.get_local_id(0); i < inputSliceSize;
       i += item.get_local_range(0)) {
    scalar_t val = inputSliceStart[i * inputWithinSliceStride];
    nan_count += at::_isnan(val) ? 1 : 0;
  }

  // Counts number of nan values
  // This code performs a parallel sum reduction
  if (item.get_local_id(0) == 0) {
    num_nan[0] = 0;
  }

  sycl::group_barrier(item.get_group());
  if (nan_count > 0) {
    atomicAdd(static_cast<sycl_local_ptr<index_t>>(num_nan), nan_count);
  }
  sycl::group_barrier(item.get_group());

  // For torch.median, if we found nan set k to last index so the computed
  // value is nan, otherwise set k to the middle element of the non-nan
  // values
  index_t k = (!ignore_nan && num_nan[0] > 0)
      ? inputSliceSize - 1
      : (inputSliceSize - num_nan[0] - 1) / 2;

  // Find the median
  scalar_t median = static_cast<scalar_t>(0);
  radixSelect<
      scalar_t,
      typename TopKTypeConfig<scalar_t>::RadixType,
      index_t,
      false>(
      inputSliceStart,
      k + 1,
      inputSliceSize,
      inputWithinSliceStride,
      smem,
      &median,
      item);

  // Find the first index of the median value; atomicMin makes the choice
  // among duplicates deterministic.
  // Reuses the index_t slot at smem + RADIX_SELECT_SMEM_SIZE (previously used
  // for num_nan, which is no longer needed after radixSelect).
  index_t* min_index_ptr =
      reinterpret_cast<index_t*>(smem + RADIX_SELECT_SMEM_SIZE);
  if (item.get_local_id(0) == 0) {
    min_index_ptr[0] = inputSliceSize;
  }
  sycl::group_barrier(item.get_group());

  sycl_atomic_ref_rlx_wg_local_t<index_t> min_index_ref(*min_index_ptr);

  for (index_t i = item.get_local_id(0); i < inputSliceSize;
       i += item.get_local_range(0)) {
    if (i >= min_index_ref.load()) {
      break;
    }
    scalar_t val = inputSliceStart[i * inputWithinSliceStride];
    if (val == median || (at::_isnan(val) && at::_isnan(median))) {
      min_index_ref.fetch_min(i);
      break;
    }
  }
  sycl::group_barrier(item.get_group());

  if (item.get_local_id(0) == 0) {
    valuesSliceStart[0] = median;
    indicesSliceStart[0] = static_cast<int64_t>(min_index_ptr[0]);
  }
}

template <typename scalar_t, typename index_t, int Dim>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void gather_kth_value_kernel_func(
    TensorInfo<scalar_t, index_t> values,
    TensorInfo<int64_t, index_t> indices,
    TensorInfo<const scalar_t, index_t> input,
    index_t inputSliceSize,
    index_t numInputSlices,
    index_t inputWithinSliceStride,
    index_t k,
    const scalar_t* in_data,
    scalar_t* values_data,
    int64_t* indices_data) {
  auto item = syclext::this_work_item::get_nd_item<1>();

  int* smem = static_cast<int*>(syclexp::get_work_group_scratch_memory());

  index_t slice = item.get_group_linear_id();

  // Finds the start offset for our slice
  index_t valuesSliceStartIndex =
      IndexToOffset<scalar_t, index_t, Dim>::get(slice, values);
  index_t indicesSliceStartIndex =
      IndexToOffset<int64_t, index_t, Dim>::get(slice, indices);
  index_t inputSliceStartIndex =
      IndexToOffset<const scalar_t, index_t, Dim>::get(slice, input);

  scalar_t* valuesSliceStart = values_data + valuesSliceStartIndex;
  int64_t* indicesSliceStart = indices_data + indicesSliceStartIndex;
  const scalar_t* inputSliceStart = in_data + inputSliceStartIndex;

  // Find the k-th highest element in our input
  scalar_t kValue = static_cast<scalar_t>(0);
  radixSelect<
      scalar_t,
      typename TopKTypeConfig<scalar_t>::RadixType,
      index_t,
      false>(
      inputSliceStart,
      k,
      inputSliceSize,
      inputWithinSliceStride,
      smem,
      &kValue,
      item);

  // Find the index of the k-th highest element
  index_t kValueIndex = 0;
  bool foundKValue = false;

  for (index_t i = item.get_local_id(0); i < inputSliceSize;
       i += item.get_local_range(0)) {
    bool inRange = (i < inputSliceSize);
    scalar_t v = inRange ? inputSliceStart[i * inputWithinSliceStride]
                         : static_cast<scalar_t>(0);
    bool isKValue =
        inRange && ((v == kValue) || (at::_isnan(v) && at::_isnan(kValue)));
    if (isKValue) {
      kValueIndex = i;
      foundKValue = true;
      break;
    }
  }

  if (foundKValue) {
    valuesSliceStart[0] = kValue;
    indicesSliceStart[0] = kValueIndex;
  }
}

// kernel to find the median, and its index, of the values along dimension dim
template <typename scalar_t, typename index_t, int Dim>
void gatherMedian(
    TensorInfo<scalar_t, index_t> values,
    TensorInfo<int64_t, index_t> indices,
    TensorInfo<const scalar_t, index_t> input,
    index_t inputSliceSize,
    index_t numInputSlices,
    index_t inputWithinSliceStride,
    bool ignore_nan) {
  // Shared memory for the subroutine RadixSelect. Note that RadixSelect
  // converts the floating point type to int with the same relative ordering.

  auto values_data = values.data;
  auto indices_data = indices.data;
  auto in_data = input.data;

  int64_t local_size = at::xpu::getKernelMaxWorkGroupSize<
      gather_median_kernel_func<scalar_t, index_t, Dim>>();
  int slm_size = RADIX_SELECT_SMEM_SIZE * sizeof(int) + sizeof(index_t);
  sycl_kernel_submit<gather_median_kernel_func<scalar_t, index_t, Dim>>(
      numInputSlices * local_size,
      local_size,
      getCurrentXPUStream(),
      slm_size,
      values,
      indices,
      input,
      inputSliceSize,
      numInputSlices,
      inputWithinSliceStride,
      ignore_nan,
      in_data,
      values_data,
      indices_data);
}

// Finds the rank k element, and its index, of the values along dimension dim
template <typename scalar_t, typename index_t, int Dim>
void gatherKthValue(
    TensorInfo<const scalar_t, index_t> input,
    index_t inputSliceSize,
    index_t k,
    index_t numInputSlices,
    index_t inputWithinSliceStride,
    TensorInfo<scalar_t, index_t> kthValue,
    TensorInfo<int64_t, index_t> indices) {
  // Shared memory for the subroutine RadixSelect. Note that RadixSelect
  // converts the floating point type to int with the same relative ordering.

  auto values_data = kthValue.data;
  auto indices_data = indices.data;
  auto in_data = input.data;

  int64_t local_size = at::xpu::getKernelMaxWorkGroupSize<
      gather_kth_value_kernel_func<scalar_t, index_t, Dim>>();
  int slm_size = RADIX_SELECT_SMEM_SIZE * sizeof(int);
  sycl_kernel_submit<gather_kth_value_kernel_func<scalar_t, index_t, Dim>>(
      numInputSlices * local_size,
      local_size,
      getCurrentXPUStream(),
      slm_size,
      kthValue,
      indices,
      input,
      inputSliceSize,
      numInputSlices,
      inputWithinSliceStride,
      k,
      in_data,
      values_data,
      indices_data);
}

struct MedianLauncher {
  bool ignore_nan;

  MedianLauncher(bool ignore_nan) : ignore_nan(ignore_nan) {}

  template <typename scalar_t, typename index_t, int all_dims>
  inline void launch(
      TensorInfo<scalar_t, index_t> values_info,
      int collapse_values_dim,
      TensorInfo<int64_t, index_t> indices_info,
      int collapse_indices_dim,
      TensorInfo<const scalar_t, index_t> self_info,
      int collapse_self_dim,
      int64_t num_slices,
      int64_t slice_size) {
    gatherMedian<scalar_t, index_t, all_dims>(
        values_info,
        indices_info,
        self_info,
        slice_size,
        num_slices,
        self_info.strides[collapse_self_dim],
        ignore_nan);
  }
};

struct KthValueLauncher {
  int64_t k;

  KthValueLauncher(int64_t k) : k(k) {}

  template <typename scalar_t, typename index_t, int all_dims>
  inline void launch(
      TensorInfo<scalar_t, index_t> values_info,
      int collapse_values_dim,
      TensorInfo<int64_t, index_t> indices_info,
      int collapse_indices_dim,
      TensorInfo<const scalar_t, index_t> self_info,
      int collapse_self_dim,
      int64_t num_slices,
      int64_t slice_size) {
    gatherKthValue<scalar_t, index_t, all_dims>(
        self_info,
        slice_size,
        k,
        num_slices,
        /* The actual dimension that the k-selection is running in */
        /* may have changed from collapseDims() */
        self_info.strides[collapse_self_dim],
        values_info,
        indices_info);
  }
};

void launch_median_kernel(
    const TensorBase& vals,
    const TensorBase& inds,
    const TensorBase& self,
    int64_t dim,
    bool ignore_nan) {
  // return;
  AT_DISPATCH_ALL_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      self.scalar_type(),
      "median_out_impl_xpu",
      [&] {
        if (canUse32BitIndexMath(vals) && canUse32BitIndexMath(inds) &&
            canUse32BitIndexMath(self)) {
          run_launcher<scalar_t, uint32_t>(
              vals, inds, self, dim, MedianLauncher(ignore_nan));
        } else {
          run_launcher<scalar_t, uint64_t>(
              vals, inds, self, dim, MedianLauncher(ignore_nan));
        }
      });
}

void launch_kthvalue_kernel(
    const TensorBase& values,
    const TensorBase& indices,
    const TensorBase& self,
    int64_t dim,
    int64_t k) {
  AT_DISPATCH_ALL_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      self.scalar_type(),
      "kthvalue_xpu",
      [&] {
        AT_DISPATCH_INDEX_TYPES(
            canUse32BitIndexMath(self) && canUse32BitIndexMath(values) &&
                    canUse32BitIndexMath(indices)
                ? ScalarType::Int
                : ScalarType::Long,
            "kth_value_launcher_xpu",
            [&] {
              run_launcher<scalar_t, index_t>(
                  values, indices, self, dim, KthValueLauncher(k));
            });
      });
}

} // namespace at::native::xpu

// clang-format off
DISABLE_RETURN_TYPE_WARNING_END
// clang-format on
