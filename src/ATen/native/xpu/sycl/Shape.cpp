/*
 * Copyright 2020-2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 */

#include <ATen/Dispatch_v2.h>
#include <ATen/NumericUtils.h>
#include <ATen/WrapDimUtils.h>
#include <ATen/ceil_div.h>
#include <ATen/native/CanUse32BitIndexMath.h>
#include <ATen/native/Resize.h>
#include <ATen/native/TensorIterator.h>
#include <ATen/native/TensorShape.h>
#include <ATen/native/TypeProperties.h>
#include <ATen/native/xpu/sycl/IntegerDivider.h>
#include <ATen/native/xpu/sycl/MemoryAccessUtils.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/core/MemoryFormat.h>
#include <c10/util/SmallVector.h>
#include <comm/SYCLContext.h>
#include <comm/xpu_aten.h>

#include <ATen/ops/cat_native.h>
#include <ATen/ops/copy_native.h>
#include <ATen/ops/narrow.h>
#include <ATen/ops/size_native.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <numeric>

#include <ATen/native/xpu/sycl/Philox4x32.h>
#include <ATen/native/xpu/sycl/ShapeKernels.h>

namespace at::native::xpu {

constexpr int CAT_ARRAY_BATCH_SIZE = 64;
constexpr int CAT_ARRAY_BATCH_SIZE_STRIDED = 16;
constexpr int CAT_ARRAY_MAX_INPUT_DIMS = 4;
constexpr int ALIGNED_VEC_LOAD_BYTES_16 = 16;
constexpr int ALIGNED_VEC_LOAD_BYTES_8 = 8;

inline bool is_aligned_vec4(const void* ptr) {
  auto iptr = reinterpret_cast<uintptr_t>(ptr);
  return !(iptr % alignof(uint4));
}

inline bool is_aligned_to(const void* ptr, int64_t bytes) {
  return !(reinterpret_cast<uintptr_t>(ptr) % static_cast<uintptr_t>(bytes));
}

inline std::tuple<sycl::range<2>, sycl::range<2>> getCatRange(
    unsigned int max_elements_per_tensor,
    ptrdiff_t nTensors) {
  constexpr unsigned int items_per_group = 256;
  constexpr unsigned int elements_per_item = 8;

  unsigned int max_items = ceil_div(max_elements_per_tensor, elements_per_item);
  unsigned int item_groups = ceil_div(max_items, items_per_group);

  // One wave is enough to saturate the tile. The kernel is grid-strided, so
  // additional groups do not increase parallelism and can increase idle work
  // for smaller tensors in the batch.
  const unsigned int max_item_groups = static_cast<unsigned int>(
      at::xpu::getDeviceMaxWorkItems() / items_per_group);
  item_groups = std::min(max_item_groups, item_groups);

  sycl::range<2> global_range(
      (long long)nTensors, items_per_group * item_groups);
  sycl::range<2> local_range(1, items_per_group);
  return std::make_tuple(global_range, local_range);
}

template <typename T, int aligned_vec_load_bytes>
inline std::tuple<sycl::range<2>, sycl::range<2>> getCatRangeContig(
    unsigned int max_elements_per_tensor,
    ptrdiff_t nTensors) {
  constexpr unsigned int items_per_group = 256;
  constexpr unsigned int min_aligned_vec_per_item = 1;

  unsigned int elements_per_item =
      aligned_vec_load_bytes / sizeof(T) * min_aligned_vec_per_item;
  unsigned int max_items = ceil_div(max_elements_per_tensor, elements_per_item);
  unsigned int item_groups = ceil_div(max_items, items_per_group);

  const unsigned int max_item_groups = static_cast<unsigned int>(
      at::xpu::getDeviceMaxWorkItems() / items_per_group);
  item_groups = std::min(max_item_groups, item_groups);

  sycl::range<2> global_range(
      (long long)nTensors, item_groups * items_per_group);
  sycl::range<2> local_range(1, items_per_group);
  return std::make_tuple(global_range, local_range);
}

// Similar to any other IndexToOffset calculation for copying along a given
// dimension.
template <typename IndexType, int Dims>
struct CatArrIndexToOffset {
  static inline IndexType compute(
      const IndexType tensorSize[Dims],
      const IndexType tensorStride[Dims],
      const IndexType dimSize,
      const unsigned int concatDim,
      IndexType linearIndex) {
    // linearIndex is not really linear index, but instead the offset in
    // input tensor. If the input tensor is contiguous, then this offset
    // is the linear index, but if the input tensor is channels last, then
    // it is the linear index of the permuted contiguous tensor
    IndexType offset = 0;

#pragma unroll
    for (int i = Dims - 1; i >= 1; --i) {
      IndexType curDimSize = i == concatDim ? dimSize : tensorSize[i];
      IndexType nextDimIndex = linearIndex / curDimSize;
      IndexType curDimIndex = linearIndex - curDimSize * nextDimIndex;
      IndexType curDimOffset = curDimIndex * tensorStride[i];
      offset += curDimOffset;
      linearIndex = nextDimIndex;
    }

    return offset + linearIndex * tensorStride[0];
  }
};

template <typename IndexType, unsigned int MaxDims>
struct TensorSizeStride {
  IndexType tensorSize[MaxDims];
  IndexType tensorStride[MaxDims];
};

// pass meta data directly through kernel argument instead of pin memory
// In contiguous case, we will not need stride_size, setting it as 1 as
// placeholder to pass compile.
template <typename T, typename IndexType, int n, int stride_size>
struct CatArrInputTensorMetadata {
  const T* input[n];
  IndexType offset[n];
  IndexType dimSize[n];
  IndexType nElements[n];
  bool isContiguous[n];
  TensorSizeStride<IndexType, CAT_ARRAY_MAX_INPUT_DIMS>
      tensorStride[stride_size];
};

template <
    typename T,
    typename IndexType,
    int Dims,
    int batch_size,
    int stride_size>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<2>))
void cat_array_batched_copy_kernel_impl(
    T* output,
    CatArrInputTensorMetadata<T, IndexType, batch_size, stride_size> inputs,
    TensorSizeStride<IndexType, CAT_ARRAY_MAX_INPUT_DIMS> os,
    const int concatDim,
    IndexType dimStride) {
  auto item = syclext::this_work_item::get_nd_item<2>();
  IndexType tid =
      item.get_group(1) * item.get_local_range(1) + item.get_local_id(1);
  IndexType nElements = inputs.nElements[item.get_group(0)];
  TensorSizeStride<IndexType, CAT_ARRAY_MAX_INPUT_DIMS> ins = stride_size > 1
      ? inputs.tensorStride[item.get_group(0)]
      : inputs.tensorStride[0];
  bool isContig = inputs.isContiguous[item.get_group(0)];

  if (tid >= nElements)
    return;

  const T* data = inputs.input[item.get_group(0)];
  IndexType offset = inputs.offset[item.get_group(0)];
  IndexType dimSize = inputs.dimSize[item.get_group(0)];
  IndexType dataOffset = offset * dimStride;

  IndexType stride = item.get_group_range(1) * item.get_local_range(1);

  while (tid < nElements) {
    IndexType elementOffset = CatArrIndexToOffset<IndexType, Dims>::compute(
        os.tensorSize, os.tensorStride, dimSize, concatDim, tid);
    if (isContig) {
      output[dataOffset + elementOffset] = data[tid];
    } else {
      IndexType inElementOffset = CatArrIndexToOffset<IndexType, Dims>::compute(
          ins.tensorSize, ins.tensorStride, dimSize, concatDim, tid);
      output[dataOffset + elementOffset] = data[inElementOffset];
    }
    tid += stride;
  }
}

template <
    typename T,
    typename IndexType,
    int Dims,
    int batch_size,
    int stride_size>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<2>))
void cat_array_batched_copy_contig_kernel_impl(
    T* output,
    CatArrInputTensorMetadata<T, IndexType, batch_size, stride_size> inputs,
    TensorSizeStride<IndexType, CAT_ARRAY_MAX_INPUT_DIMS> os,
    const int concatDim,
    IndexType dimStride,
    std::array<bool, batch_size> aligingCacheLineEligibility) {
  auto item = syclext::this_work_item::get_nd_item<2>();
  IndexType tid =
      item.get_group(1) * item.get_local_range(1) + item.get_local_id(1);
  IndexType nElements = inputs.nElements[item.get_group(0)];

  const bool mayUseSliceCopy = aligingCacheLineEligibility[item.get_group(0)];

  const T* data = inputs.input[item.get_group(0)];
  IndexType offset = inputs.offset[item.get_group(0)];
  IndexType dimSize = inputs.dimSize[item.get_group(0)];
  IndexType dataOffset = offset * dimStride;

  if (tid >= nElements && !mayUseSliceCopy) {
    return;
  }

  IndexType stride = item.get_group_range(1) * item.get_local_range(1);
  // Optimize path for sub-dword aligned shapes: cache line aligned
  if constexpr (sizeof(T) == 2) {
    if (mayUseSliceCopy) {
      const IndexType sliceSize = dimSize * dimStride;
      const IndexType outputSliceSize = os.tensorSize[concatDim] * dimStride;
      const auto subgroup = item.get_sub_group();
      const IndexType subgroupSize = subgroup.get_local_range()[0];
      const IndexType sliceAlignmentBytes = subgroupSize * sizeof(T);

      // Require over 95% subgroup utilization: n / (n + 1) > 0.95, so
      // ceil(sliceSize / subgroupSize) >= 20.
      if (static_cast<int64_t>(sliceSize) >
          static_cast<int64_t>(subgroupSize) * 19) {
        const IndexType logicalSubgroupsPerSlice =
            ceil_div(sliceSize, subgroupSize) + 1;
        const IndexType lane = subgroup.get_local_id()[0];
        const IndexType logicalSubgroupCount =
            (nElements / sliceSize) * logicalSubgroupsPerSlice;
        const IndexType launchedSubgroupCount =
            item.get_group_range(1) * subgroup.get_group_range()[0];
        IndexType logicalSubgroupIndex =
            item.get_group(1) * subgroup.get_group_range()[0] +
            subgroup.get_group_id()[0];
        const uintptr_t mask = sliceAlignmentBytes - 1;
        while (logicalSubgroupIndex < logicalSubgroupCount) {
          const IndexType slice =
              logicalSubgroupIndex / logicalSubgroupsPerSlice;
          const IndexType logicalSubgroupInSlice =
              logicalSubgroupIndex - slice * logicalSubgroupsPerSlice;
          const IndexType inputBase = slice * sliceSize;
          const IndexType outputBase = dataOffset + slice * outputSliceSize;
          const auto outputAddress =
              reinterpret_cast<uintptr_t>(output + outputBase);
          const IndexType prefix = ((-outputAddress) & mask) / sizeof(T);
          if (logicalSubgroupInSlice == 0) {
            if (lane < prefix) {
              output[outputBase + lane] = data[inputBase + lane];
            }
          } else {
            const IndexType elementOffsetInSlice =
                (logicalSubgroupInSlice - 1) * subgroupSize + lane + prefix;
            if (elementOffsetInSlice < sliceSize) {
              output[outputBase + elementOffsetInSlice] =
                  data[inputBase + elementOffsetInSlice];
            }
          }
          logicalSubgroupIndex += launchedSubgroupCount;
        }
        return;
      }
    }
  }

  while (tid < nElements) {
    IndexType elementOffset = CatArrIndexToOffset<IndexType, Dims>::compute(
        os.tensorSize, os.tensorStride, dimSize, concatDim, tid);
    output[dataOffset + elementOffset] = data[tid];
    tid += stride;
  }
}

/*
  Specialized implementation of the CatArrayBatchedCopy written to generate wide
  memory loads to improve memory bandwidth throughput.
*/

template <
    typename T,
    typename IndexType,
    int Dims,
    int batch_size,
    int stride_size,
    int aligned_vec_load_bytes>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<2>))
void cat_array_batched_copy_aligned_k_contig_kernel_impl(
    T* output,
    CatArrInputTensorMetadata<T, IndexType, batch_size, stride_size> inputs,
    TensorSizeStride<IndexType, CAT_ARRAY_MAX_INPUT_DIMS> os,
    const int concatDim,
    IndexType dimStride) {
  auto item = syclext::this_work_item::get_nd_item<2>();
  // Use 8-byte vector loads for 2-byte element types to reduce register
  // pressure. Fall back to 16-byte loads so kILP stays positive for supported
  // element types wider than the requested load width (for example,
  // ComplexDouble).
  constexpr int kILP = aligned_vec_load_bytes / sizeof(T) > 0
      ? aligned_vec_load_bytes / sizeof(T)
      : ALIGNED_VEC_LOAD_BYTES_16 / sizeof(T);

  IndexType inputOffset =
      (item.get_group(1) * item.get_local_range(1) + item.get_local_id(1)) *
      kILP;
  IndexType inputStride =
      item.get_group_range(1) * item.get_local_range(1) * kILP;

  IndexType nElements = inputs.nElements[item.get_group(0)];
  if (inputOffset >= nElements) {
    return;
  }

  const T* data = inputs.input[item.get_group(0)];
  IndexType offset = inputs.offset[item.get_group(0)];
  IndexType dimSize = inputs.dimSize[item.get_group(0)];
  IndexType dataOffset = offset * dimStride;

  IndexType v_elementOffset[kILP];

  while (inputOffset + kILP <= nElements) {
    for (int i = 0; i < kILP; ++i) {
      v_elementOffset[i] = CatArrIndexToOffset<IndexType, Dims>::compute(
          os.tensorSize, os.tensorStride, dimSize, concatDim, inputOffset + i);
    }

    using LT = memory::aligned_vector<T, kILP>;
    LT vec_data = const_cast<const LT*>((const LT*)(data + inputOffset))[0];

#pragma unroll
    for (int i = 0; i < kILP; ++i) {
      output[dataOffset + v_elementOffset[i]] = vec_data.val[i];
    }

    inputOffset += inputStride;
  }

  // Handle remaining tail in case nElements does not divide
  // exactly to kILP

  while (inputOffset < nElements) {
    v_elementOffset[0] = CatArrIndexToOffset<IndexType, Dims>::compute(
        os.tensorSize, os.tensorStride, dimSize, concatDim, inputOffset);
    output[dataOffset + v_elementOffset[0]] = data[inputOffset];
    inputOffset++;
  }
}

// Like CatArrayBatchedCopy_alignedK_contig, but vectorizes both loads and
// stores. When each input slice and the output row pitch are multiples of the
// vector width, each input vector maps to one contiguous output vector. This
// allows a single wide store and a simple direct output-offset calculation.
template <
    typename T,
    typename IndexType,
    int batch_size,
    int stride_size,
    int aligned_vec_load_bytes>
struct CatArrayBatchedCopy_vectorized {
  void operator()(sycl::nd_item<2> item) const {
    static_assert(
        aligned_vec_load_bytes % sizeof(T) == 0,
        "the vector width must be a whole number of elements");
    constexpr int kILP = aligned_vec_load_bytes / sizeof(T);
    using LT = memory::aligned_vector<T, kILP>;

    const IndexType group = item.get_group(0);

    // Exact: the host guarantees whole vectors per slice.
    const IndexType nVectors = inputs.nElements[group] / kILP;

    IndexType vectorIndex =
        item.get_group(1) * item.get_local_range(1) + item.get_local_id(1);

    const IndexType inputSliceVectors =
        inputs.dimSize[group] * dimStride / kILP;
    const IndexType outputSliceVectors = outputDimSize * dimStride / kILP;
    const IndexType outputOffsetVectors =
        inputs.offset[group] * dimStride / kILP;
    const IndexType stride = item.get_group_range(1) * item.get_local_range(1);

    const LT* in = reinterpret_cast<const LT*>(inputs.input[group]);
    LT* out = reinterpret_cast<LT*>(output);

    while (vectorIndex < nVectors) {
      const IndexType outerIndex = vectorIndex / inputSliceVectors;
      const IndexType innerIndex = vectorIndex - outerIndex * inputSliceVectors;
      out[outerIndex * outputSliceVectors + outputOffsetVectors + innerIndex] =
          in[vectorIndex];
      vectorIndex += stride;
    }
  }

  CatArrayBatchedCopy_vectorized(
      T* output,
      CatArrInputTensorMetadata<T, IndexType, batch_size, stride_size> inputs,
      IndexType outputDimSize,
      IndexType dimStride)
      : output(output),
        inputs(inputs),
        outputDimSize(outputDimSize),
        dimStride(dimStride) {}

 private:
  T* output;
  CatArrInputTensorMetadata<T, IndexType, batch_size, stride_size> inputs;
  IndexType outputDimSize;
  IndexType dimStride;
};

template <typename scalar_t, int batch_size, int stride_size>
void parallel_cat(
    const Tensor& out,
    const MaterializedITensorListRef& inputs,
    int64_t dimension,
    int nDims,
    c10::MemoryFormat memory_format) {
  // First, let's set up our kernel parameters. We start with a raw pointer to
  // the storage for the output Tensor.
  scalar_t* data = (scalar_t*)(out.mutable_data_ptr());
  CatArrInputTensorMetadata<scalar_t, unsigned int, batch_size, stride_size>
      catMetaData;
  TensorSizeStride<unsigned int, CAT_ARRAY_MAX_INPUT_DIMS> outputParam;

  // Next, let's initialize the size, stride arrays for the output Tensor.
  if (memory_format == c10::MemoryFormat::Contiguous) {
    for (int i = 0; i < nDims; ++i) {
      outputParam.tensorSize[i] = out.size(i);
      outputParam.tensorStride[i] = out.stride(i);
    }
  } else if (
      memory_format == c10::MemoryFormat::ChannelsLast ||
      memory_format == c10::MemoryFormat::ChannelsLast3d) {
    // permute the semantics of dims from NCHW to NHWC so that the input
    // tensor is now contiguous
    outputParam.tensorSize[0] = out.size(0);
    outputParam.tensorStride[0] = out.stride(0);
    for (int i = 1; i < nDims - 1; ++i) {
      outputParam.tensorSize[i] = out.size(i + 1);
      outputParam.tensorStride[i] = out.stride(i + 1);
    }
    outputParam.tensorSize[nDims - 1] = out.size(1);
    outputParam.tensorStride[nDims - 1] = out.stride(1);
  } else {
    TORCH_CHECK(false, "unsupported memory format");
  }

  // If all batches are contiguous we can call a specialized implementation
  // which requires the input tensor addresses to be aligned to a
  // 16 Byte boundary.
  constexpr int kAlignedKernelBytes = 16;

  const int64_t logical_dimension = dimension;
  int64_t mapped_dimension = logical_dimension;
  if (memory_format != c10::MemoryFormat::Contiguous) {
    switch (mapped_dimension) {
      case 0:
        break;
      case 1:
        mapped_dimension = nDims - mapped_dimension;
        break;
      default:
        mapped_dimension--;
    }
  }
  bool isOutputAligned = is_aligned_vec4(data) &&
      (logical_dimension == 0 ||
       (outputParam.tensorStride[mapped_dimension] * sizeof(scalar_t)) %
               kAlignedKernelBytes ==
           0);

  // Cache per-input geometry for vectorization, sorting, batching, and metadata
  // setup. Empty tensors are handled here to avoid querying an invalid
  // dimension.
  constexpr size_t kInlineInputs = 8;
  const unsigned nInputs = static_cast<unsigned>(inputs.size());
  c10::SmallVector<int64_t, kInlineInputs> nElements(nInputs);
  c10::SmallVector<int64_t, kInlineInputs> dimSize(nInputs);
  // Keep output offsets in the original input order, independent of batching
  // order.
  c10::SmallVector<int64_t, kInlineInputs> inputOffset(nInputs);
  c10::SmallVector<unsigned, kInlineInputs> order(nInputs);
  {
    int64_t running = 0;
    for (unsigned k = 0; k < nInputs; ++k) {
      const Tensor& input = inputs[k].get();
      nElements[k] = input.numel();
      dimSize[k] = nElements[k] > 0 ? input.size(logical_dimension) : 0;
      inputOffset[k] = running;
      running += dimSize[k];
      order[k] = k;
    }
    // Sort inputs by size so tensors with similar workloads are batched
    // together, reducing idle work from smaller tensors in the same launch.
    std::stable_sort(order.begin(), order.end(), [&](unsigned a, unsigned b) {
      return nElements[a] > nElements[b];
    });
  }

  // Vectorized stores must stay within each input slice. Require both input
  // slice sizes and the output slice size to be multiples of the vector width,
  // so all slice offsets remain aligned.
  const int64_t dimStride = outputParam.tensorStride[mapped_dimension];
  const int64_t outputSliceBytes =
      static_cast<int64_t>(outputParam.tensorSize[mapped_dimension]) *
      dimStride * static_cast<int64_t>(sizeof(scalar_t));
  auto fitsVector = [&](int64_t bytes) {
    if (bytes < static_cast<int64_t>(sizeof(scalar_t)) ||
        !is_aligned_to(data, bytes) || outputSliceBytes % bytes != 0) {
      return false;
    }
    for (unsigned k = 0; k < nInputs; ++k) {
      if ((dimSize[k] * dimStride * static_cast<int64_t>(sizeof(scalar_t))) %
              bytes !=
          0) {
        return false;
      }
    }
    return true;
  };
  // The strided instantiation cannot address its inputs linearly.
  const int64_t vectorBytes = stride_size > 1 ? 0
      : fitsVector(ALIGNED_VEC_LOAD_BYTES_16) ? ALIGNED_VEC_LOAD_BYTES_16
      : fitsVector(ALIGNED_VEC_LOAD_BYTES_8)  ? ALIGNED_VEC_LOAD_BYTES_8
                                              : 0;

  // Process inputs in size-sorted batches.
  int batchCounter = 0;
  unsigned i = 0;
  while (i < nInputs) {
    // The first input is the largest in this batch.
    const int64_t batchMax = nElements[order[i]];
    // All remaining inputs are empty, so there is nothing left to launch.
    if (batchMax == 0)
      break;

    // Grow the batch while idle work stays within the useful-work budget.
    int64_t usefulElements = batchMax;
    int64_t idleElements = 0;
    unsigned batchEnd = i + 1;
    while (batchEnd < nInputs &&
           (batchEnd - i) < static_cast<unsigned>(batch_size)) {
      const int64_t n = nElements[order[batchEnd]];
      if (n == 0)
        break;
      // Limit batching when the padding overhead becomes too large. Smaller
      // tensors leave idle elements up to batchMax; stop once idle work exceeds
      // useful work.
      if (idleElements + (batchMax - n) > usefulElements + n)
        break;
      idleElements += batchMax - n;
      usefulElements += n;
      ++batchEnd;
    }
    const unsigned batchStart = i;
    // Advance before dispatch since LAUNCH_VECTORIZED may continue the loop,
    // which would otherwise skip the cursor update.
    i = batchEnd;

    bool isContig = true;
    bool isAligned = true;
    // OR input addresses so a single alignment check covers the whole batch.
    uintptr_t inputAddressBits = 0;
    // Inputs are sorted by size, so batchMax is the batch maximum.
    const unsigned int max_elements_per_tensor =
        static_cast<unsigned int>(batchMax);
    for (batchCounter = 0; batchStart + batchCounter < batchEnd;
         ++batchCounter) {
      const unsigned inputIndex = order[batchStart + batchCounter];
      catMetaData.input[batchCounter] = static_cast<const scalar_t*>(
          inputs[inputIndex].get().const_data_ptr());
      catMetaData.offset[batchCounter] = inputOffset[inputIndex];
      catMetaData.dimSize[batchCounter] = dimSize[inputIndex];
      catMetaData.nElements[batchCounter] = nElements[inputIndex];

      // If at least one of the inputs is not aligned, we can't call the
      // CatArrayBatchedCopy_alignedK_contig
      isAligned &= is_aligned_vec4(catMetaData.input[batchCounter]);
      inputAddressBits |=
          reinterpret_cast<uintptr_t>(catMetaData.input[batchCounter]);

      if (stride_size > 1) {
        auto strides = inputs[inputIndex].get().strides();
        auto sizes = inputs[inputIndex].get().sizes();
        if (memory_format == c10::MemoryFormat::Contiguous) {
          for (int j = 0; j < nDims; j++) {
            catMetaData.tensorStride[batchCounter].tensorSize[j] = sizes[j];
            catMetaData.tensorStride[batchCounter].tensorStride[j] = strides[j];
          }
        } else {
          catMetaData.tensorStride[batchCounter].tensorSize[0] = sizes[0];
          catMetaData.tensorStride[batchCounter].tensorStride[0] = strides[0];
          for (int j = 1; j < nDims - 1; ++j) {
            catMetaData.tensorStride[batchCounter].tensorSize[j] = sizes[j + 1];
            catMetaData.tensorStride[batchCounter].tensorStride[j] =
                strides[j + 1];
          }
          catMetaData.tensorStride[batchCounter].tensorSize[nDims - 1] =
              sizes[1];
          catMetaData.tensorStride[batchCounter].tensorStride[nDims - 1] =
              strides[1];
        }
        catMetaData.isContiguous[batchCounter] = false;
        isContig = false;
      } else {
        catMetaData.isContiguous[batchCounter] = true;
      }
    }

// Independent of Dims, so dispatched ahead of the HANDLE_CASE switch.
#define LAUNCH_VECTORIZED(VEC_BYTES)                                       \
  {                                                                        \
    sycl::range<2> vecGroup, vecRange;                                     \
    std::tie(vecRange, vecGroup) = getCatRangeContig<scalar_t, VEC_BYTES>( \
        max_elements_per_tensor, batchCounter);                            \
    CatArrayBatchedCopy_vectorized<                                        \
        scalar_t,                                                          \
        unsigned int,                                                      \
        batch_size,                                                        \
        stride_size,                                                       \
        VEC_BYTES>                                                         \
        kfn(data,                                                          \
            catMetaData,                                                   \
            outputParam.tensorSize[mapped_dimension],                      \
            outputParam.tensorStride[mapped_dimension]);                   \
    auto& q = getCurrentSYCLQueue();                                       \
    sycl_kernel_submit(vecRange, vecGroup, q, kfn);                        \
    continue;                                                              \
  }

    if (isContig && vectorBytes > 0 &&
        !(inputAddressBits % static_cast<uintptr_t>(vectorBytes))) {
      if constexpr (ALIGNED_VEC_LOAD_BYTES_16 % sizeof(scalar_t) == 0) {
        if (vectorBytes == ALIGNED_VEC_LOAD_BYTES_16)
          LAUNCH_VECTORIZED(ALIGNED_VEC_LOAD_BYTES_16);
      }
      if constexpr (ALIGNED_VEC_LOAD_BYTES_8 % sizeof(scalar_t) == 0) {
        if (vectorBytes == ALIGNED_VEC_LOAD_BYTES_8)
          LAUNCH_VECTORIZED(ALIGNED_VEC_LOAD_BYTES_8);
      }
    }
#undef LAUNCH_VECTORIZED

    sycl::range<2> applyGroup, catRange;
    if (isContig && sizeof(scalar_t) > 2) {
      std::tie(catRange, applyGroup) =
          getCatRangeContig<scalar_t, ALIGNED_VEC_LOAD_BYTES_16>(
              max_elements_per_tensor, batchCounter);
    } else if (isContig && sizeof(scalar_t) == 2) {
      std::tie(catRange, applyGroup) =
          getCatRangeContig<scalar_t, ALIGNED_VEC_LOAD_BYTES_8>(
              max_elements_per_tensor, batchCounter);
    } else {
      std::tie(catRange, applyGroup) =
          getCatRange(max_elements_per_tensor, batchCounter);
    }

// Template Declarations for dim = 1, 2, 3, 4
#define HANDLE_CASE(DIMS)                                                   \
  if (isContig && isAligned && isOutputAligned && sizeof(scalar_t) > 2 &&   \
      sizeof(scalar_t) <= 8) {                                              \
    auto& q = getCurrentSYCLQueue();                                        \
    sycl_kernel_submit<cat_array_batched_copy_aligned_k_contig_kernel_impl< \
        scalar_t,                                                           \
        unsigned int,                                                       \
        DIMS,                                                               \
        batch_size,                                                         \
        stride_size,                                                        \
        ALIGNED_VEC_LOAD_BYTES_16>>(                                        \
        catRange,                                                           \
        applyGroup,                                                         \
        q,                                                                  \
        0,                                                                  \
        data,                                                               \
        catMetaData,                                                        \
        outputParam,                                                        \
        mapped_dimension,                                                   \
        outputParam.tensorStride[mapped_dimension]);                        \
  } else if (                                                               \
      isContig && isAligned && isOutputAligned && sizeof(scalar_t) == 2) {  \
    auto& q = getCurrentSYCLQueue();                                        \
    sycl_kernel_submit<cat_array_batched_copy_aligned_k_contig_kernel_impl< \
        scalar_t,                                                           \
        unsigned int,                                                       \
        DIMS,                                                               \
        batch_size,                                                         \
        stride_size,                                                        \
        ALIGNED_VEC_LOAD_BYTES_8>>(                                         \
        catRange,                                                           \
        applyGroup,                                                         \
        q,                                                                  \
        0,                                                                  \
        data,                                                               \
        catMetaData,                                                        \
        outputParam,                                                        \
        mapped_dimension,                                                   \
        outputParam.tensorStride[mapped_dimension]);                        \
  } else if (isContig) {                                                    \
    auto& q = getCurrentSYCLQueue();                                        \
    std::array<bool, batch_size> aligingCacheLineEligibility{};             \
    if constexpr (sizeof(scalar_t) == 2) {                                  \
      constexpr int64_t minElementsForSliceCopy = 1 << 20;                  \
      if (max_elements_per_tensor >= minElementsForSliceCopy) {             \
        const bool enableCriSliceCopy =                                     \
            q.get_device().ext_oneapi_architecture_is(                      \
                syclexp::architecture::intel_gpu_cri);                      \
        if (enableCriSliceCopy) {                                           \
          for (int slot = 0; slot < batchCounter; ++slot) {                 \
            if (catMetaData.nElements[slot] < minElementsForSliceCopy) {    \
              break;                                                        \
            }                                                               \
            const auto outputAddress = reinterpret_cast<uintptr_t>(data) +  \
                catMetaData.offset[slot] * dimStride * sizeof(scalar_t);    \
            const int64_t sliceBytes =                                      \
                catMetaData.dimSize[slot] * dimStride * sizeof(scalar_t);   \
            aligingCacheLineEligibility[slot] = sliceBytes % 4 != 0 ||      \
                outputSliceBytes % 4 != 0 || outputAddress % 4 != 0;        \
          }                                                                 \
        }                                                                   \
      }                                                                     \
    }                                                                       \
    sycl_kernel_submit<cat_array_batched_copy_contig_kernel_impl<           \
        scalar_t,                                                           \
        unsigned int,                                                       \
        DIMS,                                                               \
        batch_size,                                                         \
        stride_size>>(                                                      \
        catRange,                                                           \
        applyGroup,                                                         \
        q,                                                                  \
        0,                                                                  \
        data,                                                               \
        catMetaData,                                                        \
        outputParam,                                                        \
        mapped_dimension,                                                   \
        outputParam.tensorStride[mapped_dimension],                         \
        aligingCacheLineEligibility);                                       \
  } else {                                                                  \
    auto& q = getCurrentSYCLQueue();                                        \
    sycl_kernel_submit<cat_array_batched_copy_kernel_impl<                  \
        scalar_t,                                                           \
        unsigned int,                                                       \
        DIMS,                                                               \
        batch_size,                                                         \
        stride_size>>(                                                      \
        catRange,                                                           \
        applyGroup,                                                         \
        q,                                                                  \
        0,                                                                  \
        data,                                                               \
        catMetaData,                                                        \
        outputParam,                                                        \
        mapped_dimension,                                                   \
        outputParam.tensorStride[mapped_dimension]);                        \
  }

    switch (nDims) {
      case 1:
        HANDLE_CASE(1);
        break;
      case 2:
        HANDLE_CASE(2);
        break;
      case 3:
        HANDLE_CASE(3);
        break;
      case 4:
        HANDLE_CASE(4);
        break;
    }

#undef HANDLE_CASE
  }
}

// The kernels are templated on an opaque, self-aligned type of the correct
// size to avoid redundant kernels for different types of the same size.
template <unsigned N>
struct alignas(N) OpaqueType {
  char data[N];
};

// kCatMaxInputs: each input adds 48 B to CatParams; 32 inputs take 1624 B,
// within the 2 KB kernel-argument limit (max 25 inputs in tested models).
// kCatMaxDims: max rank after merging contiguous dims is 5 in tested models.
// TODO: refine these two limits. Cases exceeding them fall back to the
// existing cat kernels.
constexpr int kCatMaxDims = 6;
constexpr int kCatMaxInputs = 32;
constexpr int kCatGroupSize = 256;
// Output vectors per work-item of the SLM kernel (amortizes its setup).
constexpr int kCatChunk = 2;
// Below this output size, register-based metadata selection
// is faster than SLM staging
constexpr int64_t kCatSmallBytes = int64_t(12) << 20;

struct CatInputMeta {
  uint64_t ptr;
  int32_t begin; // first output coordinate of this input along the cat dim
  int32_t end; // one past its last one
  int32_t stride[kCatMaxDims];
  int32_t vec_ok; // its V-unit vectors are aligned contiguous loads
};

// Output dims in memory order (dim 0 innermost) after merging neighbours;
// dim-0 sizes and offsets and all strides are in units of U bytes.
template <int N>
struct CatParams {
  int ndim = 0;
  int cat_dim = 0;
  int ninputs = 0;
  uint32_t nvec = 0;
  at::detail::IntDivider<uint32_t> size[kCatMaxDims];
  CatInputMeta in[N];
};

// Splits output unit index e into outer coordinates c[1..ndim) and returns
// the dim-0 one. Static loop bounds keep c in registers.
template <int N>
inline int32_t cat_decompose(const CatParams<N>& p, uint32_t e, uint32_t* c) {
  const auto qr = p.size[0].divmod(e);
  uint32_t r = qr.div;
#pragma unroll
  for (int d = 1; d < kCatMaxDims; ++d) {
    if (d == p.ndim - 1) {
      c[d] = r;
    } else if (d < p.ndim) {
      const auto q = p.size[d].divmod(r);
      c[d] = q.mod;
      r = q.div;
    }
  }
  return qr.mod;
}

// Moves c to the next dim-0 row, whose first unit is e.
template <int N>
inline void cat_next_row(const CatParams<N>& p, uint32_t e, uint32_t* c) {
  if (p.ndim > 1 && c[1] + 1 < p.size[1].divisor) {
    ++c[1];
  } else {
    cat_decompose(p, e, c);
  }
}

// Output-driven cat gathers V units of U bytes per vector and
// writes them with an aligned store, avoiding partial cache-line
// writes caused by narrow input slices.
// kRegInputs > 0: branch-free register metadata selection,
// avoiding private memory from dynamic indexing.
// kRegInputs == 0: metadata staged in SLM.
// kWrap: allow output vectors to cross row boundaries.
template <int U, int V, bool kWrap, int kRegInputs>
struct CatGather {
  using T = OpaqueType<U>;
  using VecT = memory::aligned_vector<T, V>;
  static constexpr bool kReg = kRegInputs > 0;
  static constexpr int N = kReg ? kRegInputs : kCatMaxInputs;

  const CatParams<N>& p_;

  // Start of the outer coordinates' row in input m. Coordinates are taken
  // relative to the input (cat coordinate minus begin), so the offset stays
  // within the input's 32-bit indexable extent.
  const T* row_base(const CatInputMeta& m, const uint32_t* c) const {
    int32_t off = 0;
#pragma unroll
    for (int d = 1; d < kCatMaxDims; ++d) {
      if (d < p_.ndim) {
        const int32_t x =
            static_cast<int32_t>(c[d]) - (d == p_.cat_dim ? m.begin : 0);
        off += x * m.stride[d];
      }
    }
    return reinterpret_cast<const T*>(m.ptr) + off;
  }

  CatInputMeta meta(const CatInputMeta* slm, int k) const {
    if constexpr (kReg) {
      CatInputMeta m{};
#pragma unroll
      for (int j = 0; j < N; ++j) {
        const uint32_t mask = 0u - static_cast<uint32_t>(k == j);
        const CatInputMeta& s = p_.in[j];
        m.ptr |= s.ptr & (0ull - static_cast<uint64_t>(k == j));
        m.begin |= s.begin & mask;
        m.end |= s.end & mask;
#pragma unroll
        for (int d = 0; d < kCatMaxDims; ++d) {
          m.stride[d] |= s.stride[d] & mask;
        }
        m.vec_ok |= s.vec_ok & mask;
      }
      return m;
    } else {
      return slm[k];
    }
  }

  // Input holding cat coordinate x.
  int find(const CatInputMeta* slm, int32_t x) const {
    int k = 0;
    if constexpr (kReg) {
#pragma unroll
      for (int j = 1; j < N; ++j) {
        k += (j < p_.ninputs && x >= p_.in[j].begin) ? 1 : 0;
      }
    } else {
      for (int j = 1; j < p_.ninputs; ++j) {
        k += x >= slm[j].begin ? 1 : 0;
      }
    }
    return k;
  }

  // slm is only read on the SLM path; the register path (kReg) passes nullptr.
  VecT gather(const CatInputMeta* slm, uint32_t vid) const {
    const int32_t n0 = p_.size[0].divisor;
    uint32_t c[kCatMaxDims];
    int32_t x = cat_decompose(p_, vid * V, c);
    VecT v;
    if (p_.cat_dim == 0) {
      // Several inputs per row: switch input when x leaves the current one.
      int k = find(slm, x);
      CatInputMeta m = meta(slm, k);
      const T* base = row_base(m, c);
      if (m.vec_ok && x + V <= m.end && ((x - m.begin) & (V - 1)) == 0) {
        return *reinterpret_cast<const VecT*>(base + (x - m.begin));
      }
#pragma unroll
      for (int i = 0; i < V; ++i) {
        if (kWrap && x == n0) {
          x = 0;
          cat_next_row(p_, vid * V + i, c);
          k = 0;
          m = meta(slm, k);
          base = row_base(m, c);
        } else if (x >= m.end) {
          m = meta(slm, ++k);
          base = row_base(m, c);
        }
        v[i] = base[(x - m.begin) * m.stride[0]];
        ++x;
      }
      return v;
    }
    // The cat dim is an outer dim: one input per row. Its coordinate is read
    // with static indices (a dynamic index would put c in private memory).
    auto lookup = [&](CatInputMeta& m) {
      uint32_t cc = 0;
#pragma unroll
      for (int d = 1; d < kCatMaxDims; ++d) {
        cc = d == p_.cat_dim ? c[d] : cc;
      }
      m = meta(slm, find(slm, cc));
      return row_base(m, c);
    };
    CatInputMeta m;
    const T* base = lookup(m);
    if (m.vec_ok) {
      return *reinterpret_cast<const VecT*>(base + x);
    }
#pragma unroll
    for (int i = 0; i < V; ++i) {
      if (kWrap && x == n0) {
        x = 0;
        cat_next_row(p_, vid * V + i, c);
        base = lookup(m);
      }
      v[i] = base[x * m.stride[0]];
      ++x;
    }
    return v;
  }
};

// N must equal CatGather<U, V, kWrap, kRegInputs>::N.
template <int U, int V, bool kWrap, int kRegInputs, int N>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void cat_gather_kernel(void* out_ptr, CatParams<N> p) {
  using G = CatGather<U, V, kWrap, kRegInputs>;
  static_assert(G::N == N);
  auto item = syclext::this_work_item::get_nd_item<1>();
  const G g{p};
  auto* out = static_cast<typename G::VecT*>(out_ptr);
  if constexpr (G::kReg) {
    const uint32_t vid = item.get_global_linear_id();
    if (vid < p.nvec) {
      out[vid] = g.gather(nullptr, vid);
    }
  } else {
    const int lid = item.get_local_linear_id();
    const int lsize = item.get_local_range(0);
    auto* meta =
        static_cast<CatInputMeta*>(syclexp::get_work_group_scratch_memory());
#pragma unroll
    for (int k = 0; k < G::N; ++k) {
      if (lid == 0 && k < p.ninputs) {
        meta[k] = p.in[k];
      }
    }
    sycl::group_barrier(item.get_group());
    // Each work-group writes kCatChunk consecutive blocks of lsize vectors.
    const uint32_t span = static_cast<uint32_t>(lsize) * kCatChunk;
    const uint32_t first =
        static_cast<uint32_t>(item.get_group_linear_id()) * span;
    const uint32_t last = p.nvec - first < span ? p.nvec : first + span;
    for (uint32_t vid = first + lid; vid < last; vid += lsize) {
      out[vid] = g.gather(meta, vid);
    }
  }
}

// Stack along the last dim: K inputs each give one unit per output row of K
// units (cat_dim 0, size[0] == K). A work-item writes R rows (16 bytes) with
// one R-unit load per input, interleaved in registers; the gather kernel
// would load unit by unit.
template <int U, int R, int K>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void cat_interleave_kernel(void* out_ptr, CatParams<K> p) {
  using T = OpaqueType<U>;
  auto item = syclext::this_work_item::get_nd_item<1>();
  const uint32_t vid = item.get_global_linear_id();
  if (vid >= p.nvec) {
    return;
  }
  uint32_t c[kCatMaxDims];
  cat_decompose(p, vid * (R * K), c);
  memory::aligned_vector<T, R * K> v;
#pragma unroll
  for (int k = 0; k < K; ++k) {
    const CatInputMeta& m = p.in[k];
    int32_t off = 0;
#pragma unroll
    for (int d = 1; d < kCatMaxDims; ++d) {
      if (d < p.ndim) {
        off += static_cast<int32_t>(c[d]) * m.stride[d];
      }
    }
    const T* src = reinterpret_cast<const T*>(m.ptr) + off;
    memory::aligned_vector<T, R> r;
    if (m.vec_ok) {
      r = *reinterpret_cast<const memory::aligned_vector<T, R>*>(src);
    } else {
#pragma unroll
      for (int j = 0; j < R; ++j) {
        r[j] = src[j * m.stride[1]];
      }
    }
#pragma unroll
    for (int j = 0; j < R; ++j) {
      v[j * K + k] = r[j];
    }
  }
  static_cast<decltype(v)*>(out_ptr)[vid] = v;
}

namespace {

inline int64_t cat_addr(const Tensor& t) {
  return static_cast<int64_t>(reinterpret_cast<uintptr_t>(t.const_data_ptr()));
}

// Host-side description of a cat for the kernels above: the non-empty inputs,
// the output dims in memory order after merging (dim 0 innermost), each
// input's strides and range along the cat dim. After cat_to_units, dim-0
// sizes and offsets and all strides are in units of u bytes.
struct CatLayout {
  c10::SmallVector<const Tensor*, kCatMaxInputs> in;
  int nin = 0;
  int nd = 0;
  int cat_dim = -1;
  int64_t size[kCatMaxDims];
  int64_t stride[kCatMaxInputs][kCatMaxDims];
  int64_t begin[kCatMaxInputs + 1] = {0};
  int64_t u = 0;
  int64_t out_addr = 0;
  int64_t total_bytes = 0;
};

// Output store of each work-item of cat_gather_kernel.
struct CatVector {
  int64_t bytes;
  int64_t units; // V
  bool wrap; // may run across output rows
};

// Collects the non-empty inputs. False if the output or an input cannot use
// the kernels.
bool cat_collect_inputs(
    const MaterializedITensorListRef& inputs,
    const Tensor& out,
    CatLayout& layout) {
  const int64_t ndim = out.dim();
  if (ndim == 0 || !out.is_non_overlapping_and_dense() ||
      !canUse32BitIndexMath(out)) {
    return false;
  }
  for (const Tensor& t : inputs) {
    if (t.numel() == 0) {
      continue;
    }
    if (layout.in.size() == kCatMaxInputs || t.dim() != ndim ||
        !canUse32BitIndexMath(t)) {
      return false;
    }
    layout.in.push_back(&t);
  }
  layout.nin = layout.in.size();
  layout.out_addr = cat_addr(out);
  layout.total_bytes = out.numel() * out.element_size();
  return layout.nin > 0;
}

// Walks the output dims innermost first and merges neighbours that are
// contiguous with each other in every input. The cat dim may absorb the dims
// inside it (its offsets scale by their size) but not those outside it. False
// if more than kCatMaxDims dims remain.
bool cat_merge_dims(const Tensor& out, int64_t dim, CatLayout& layout) {
  const auto& in = layout.in;
  auto& size = layout.size;
  auto& stride = layout.stride;
  int& nd = layout.nd;
  c10::SmallVector<int64_t, kCatMaxDims> order(out.dim());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
    return out.stride(a) < out.stride(b);
  });
  int64_t prev = -1;
  int64_t cat_inner = 1;
  for (const int64_t d : order) {
    const int64_t n = out.size(d);
    if (n == 1) {
      continue;
    }
    bool merge = nd > 0 && prev != dim;
    for (int k = 0; k < layout.nin && merge; ++k) {
      // An input of size 1 along the cat dim may have any stride there.
      merge = (d == dim && in[k]->size(d) == 1) ||
          in[k]->stride(d) == stride[k][nd - 1] * size[nd - 1];
    }
    prev = d;
    if (merge) {
      if (d == dim) {
        layout.cat_dim = nd - 1;
        cat_inner = size[nd - 1];
      }
      size[nd - 1] *= n;
      continue;
    }
    if (nd == kCatMaxDims) {
      return false;
    }
    layout.cat_dim = d == dim ? nd : layout.cat_dim;
    size[nd] = n;
    for (int k = 0; k < layout.nin; ++k) {
      // A size-1 input's cat-dim stride is arbitrary and never read (its
      // coordinate is 0): 1 keeps an innermost cat dim contiguous, 0 adds no
      // unit or vector constraint.
      stride[k][nd] = d == dim && in[k]->size(d) == 1 ? (nd == 0 ? 1 : 0)
                                                      : in[k]->stride(d);
    }
    ++nd;
  }
  if (layout.cat_dim < 0) {
    return false;
  }
  for (int k = 0; k < layout.nin; ++k) {
    layout.begin[k + 1] = layout.begin[k] + in[k]->size(dim) * cat_inner;
  }
  return true;
}

// U is the largest power of two (up to 16 bytes) that divides all byte
// offsets used by the kernel. Larger units require contiguous inner dims.
// The layout is rescaled to U-byte units.
// Each output vector is written with a single aligned U * V-byte store,
// where V is selected by cat_pick_vector. Input data is loaded as a single
// U * V-byte vector when contiguous, aligned, and within one input row;
// otherwise, it is gathered using V individual U-byte loads.
void cat_to_units(const Tensor& out, CatLayout& layout) {
  const int nin = layout.nin;
  const int nd = layout.nd;
  const bool cat0 = layout.cat_dim == 0;
  const int64_t es = out.element_size();
  bool inner_contiguous = true;
  int64_t bits = 16 | layout.out_addr | layout.size[0] * es;
  for (int k = 0; k < nin; ++k) {
    inner_contiguous &= layout.stride[k][0] == 1;
    bits |= cat_addr(*layout.in[k]) | (cat0 ? layout.begin[k] * es : 0);
    for (int d = 1; d < nd; ++d) {
      bits |= layout.stride[k][d] * es;
    }
  }
  layout.u = inner_contiguous ? bits & -bits : es;
  const int64_t q = layout.u / es;
  layout.size[0] /= q;
  for (int k = 0; k <= nin; ++k) {
    layout.begin[k] /= cat0 ? q : 1;
  }
  for (int k = 0; k < nin; ++k) {
    for (int d = 1; d < nd; ++d) {
      layout.stride[k][d] /= q;
    }
  }
}

// Store width: 16 or 8 bytes that end on output row boundaries, else 16
// bytes running across rows. Up to 4 inputs with units of at least 8 bytes
// store one unit, so that every vector is a single aligned load.
CatVector cat_pick_vector(const CatLayout& layout) {
  const int64_t u = layout.u;
  const int64_t out_addr = layout.out_addr;
  int64_t vec_bytes = u;
  bool wrap = false;
  if (u < 16 && !(layout.nin <= 4 && u >= 8)) {
    for (const int64_t b : {16, 8}) {
      if (layout.size[0] * u % b == 0 && out_addr % b == 0) {
        vec_bytes = std::max(b, u);
        break;
      }
    }
    if (vec_bytes < 8 && layout.total_bytes % 16 == 0 && out_addr % 16 == 0) {
      vec_bytes = 16;
      wrap = true;
    }
  }
  return {vec_bytes, vec_bytes / u, wrap};
}

// Up to 4 inputs: metadata in registers when every vector is one unit (one
// lookup each) or the output is small and stored in 16-byte vectors. Else 0
// (SLM).
int cat_reg_inputs(const CatLayout& layout, const CatVector& vec) {
  const bool use_reg = layout.nin <= 4 &&
      (vec.units == 1 ? layout.u >= 8
                      : vec.bytes == 16 && layout.total_bytes < kCatSmallBytes);
  return !use_reg ? 0 : (vec.units == 1 && layout.nin <= 2) ? 2 : 4;
}

template <int N>
void cat_fill_params(
    CatParams<N>& p,
    const CatLayout& layout,
    const CatVector& vec) {
  p.ndim = layout.nd;
  p.cat_dim = layout.cat_dim;
  p.ninputs = layout.nin;
  p.nvec = static_cast<uint32_t>(layout.total_bytes / vec.bytes);
  for (int d = 0; d < layout.nd; ++d) {
    p.size[d] = at::detail::IntDivider<uint32_t>(layout.size[d]);
  }
  for (int k = 0; k < layout.nin; ++k) {
    CatInputMeta& m = p.in[k];
    m = CatInputMeta{};
    m.ptr = static_cast<uint64_t>(cat_addr(*layout.in[k]));
    m.begin = static_cast<int32_t>(layout.begin[k]);
    m.end = static_cast<int32_t>(layout.begin[k + 1]);
    m.vec_ok = !vec.wrap && layout.stride[k][0] == 1 && m.ptr % vec.bytes == 0;
    for (int d = 0; d < layout.nd; ++d) {
      m.stride[d] = static_cast<int32_t>(layout.stride[k][d]);
      m.vec_ok &= d == 0 || layout.stride[k][d] % vec.units == 0;
    }
  }
}

template <int U, int R, int K>
void launch_cat_interleave(const Tensor& out, const CatLayout& layout) {
  CatParams<K> p{};
  p.ndim = layout.nd;
  p.nvec = static_cast<uint32_t>(layout.total_bytes / (U * R * K));
  for (int d = 0; d < layout.nd; ++d) {
    p.size[d] = at::detail::IntDivider<uint32_t>(layout.size[d]);
  }
  for (int k = 0; k < K; ++k) {
    CatInputMeta& m = p.in[k];
    m = CatInputMeta{};
    m.ptr = static_cast<uint64_t>(cat_addr(*layout.in[k]));
    m.vec_ok = layout.stride[k][1] == 1 && m.ptr % (R * U) == 0;
    for (int d = 0; d < layout.nd; ++d) {
      m.stride[d] = static_cast<int32_t>(layout.stride[k][d]);
      m.vec_ok &= d < 2 || layout.stride[k][d] % R == 0;
    }
  }
  sycl_kernel_submit<cat_interleave_kernel<U, R, K>>(
      ceil_div<int64_t>(p.nvec, kCatGroupSize) * kCatGroupSize,
      kCatGroupSize,
      getCurrentSYCLQueue(),
      0,
      out.mutable_data_ptr(),
      p);
}

// Interleave: every input gives one unit per row (e.g. stack along the last
// dim). Launches cat_interleave_kernel and returns true if it applies.
bool cat_try_interleave(const Tensor& out, const CatLayout& layout) {
  const int nin = layout.nin;
  const int64_t u = layout.u;
  const int64_t rows = 16 / (nin * u);
  if (layout.cat_dim != 0 || layout.size[0] != nin || layout.nd < 2 ||
      (nin != 2 && nin != 4) || rows * nin * u != 16 || rows < 2 ||
      layout.size[1] % rows != 0 || layout.out_addr % 16 != 0) {
    return false;
  }
  switch (u * 8 + nin) {
    case 2 * 8 + 2:
      launch_cat_interleave<2, 4, 2>(out, layout);
      return true;
    case 2 * 8 + 4:
      launch_cat_interleave<2, 2, 4>(out, layout);
      return true;
    case 4 * 8 + 2:
      launch_cat_interleave<4, 2, 2>(out, layout);
      return true;
  }
  return false;
}

template <int U, int V, bool kWrap, int kRegInputs>
void launch_cat_gather(
    const Tensor& out,
    const CatLayout& layout,
    const CatVector& vec) {
  constexpr int N = CatGather<U, V, kWrap, kRegInputs>::N;
  // Zeroed: the register blend in meta() reads all N entries.
  CatParams<N> p{};
  cat_fill_params(p, layout, vec);
  const int64_t per_group = kCatGroupSize * (kRegInputs ? 1 : kCatChunk);
  const int64_t groups = ceil_div<int64_t>(p.nvec, per_group);
  const int slm_bytes = kRegInputs ? 0 : N * sizeof(CatInputMeta);
  sycl_kernel_submit<cat_gather_kernel<U, V, kWrap, kRegInputs, N>>(
      groups * kCatGroupSize,
      kCatGroupSize,
      getCurrentSYCLQueue(),
      slm_bytes,
      out.mutable_data_ptr(),
      p);
}

// Register metadata for up to 2 or 4 inputs (reg_inputs), else SLM. Vectors
// may run across rows (wrap) only if they are 16 bytes of several units.
template <int U, int V>
void launch_cat(
    const Tensor& out,
    const CatLayout& layout,
    const CatVector& vec,
    int reg_inputs) {
  if constexpr (V == 1 && U >= 8) {
    if (reg_inputs) {
      return reg_inputs == 2
          ? launch_cat_gather<U, V, false, 2>(out, layout, vec)
          : launch_cat_gather<U, V, false, 4>(out, layout, vec);
    }
  }
  // Rows wrap only for units below 8 bytes, and V > 1 with 8-byte units
  // means more than 4 inputs, which use SLM. 8-byte vectors of smaller
  // units always use SLM.
  if constexpr (V > 1 && U < 8 && U * V == 16) {
    if (vec.wrap) {
      return reg_inputs ? launch_cat_gather<U, V, true, 4>(out, layout, vec)
                        : launch_cat_gather<U, V, true, 0>(out, layout, vec);
    }
    if (reg_inputs) {
      return launch_cat_gather<U, V, false, 4>(out, layout, vec);
    }
  }
  launch_cat_gather<U, V, false, 0>(out, layout, vec);
}

// Launches cat_gather_kernel for the layout's unit and the vector width.
// False if no kernel is instantiated for them: 1-byte units and unvectorized
// 2- or 4-byte units are rare and use the fallback.
bool cat_dispatch_gather(
    const Tensor& out,
    const CatLayout& layout,
    const CatVector& vec) {
  const int reg_inputs = cat_reg_inputs(layout, vec);
#define CAT_CASE(U, V)                              \
  case U * 32 + V:                                  \
    launch_cat<U, V>(out, layout, vec, reg_inputs); \
    return true;
  switch (layout.u * 32 + vec.units) {
    CAT_CASE(2, 4)
    CAT_CASE(2, 8)
    CAT_CASE(4, 2)
    CAT_CASE(4, 4)
    CAT_CASE(8, 1)
    CAT_CASE(8, 2)
    CAT_CASE(16, 1)
  }
#undef CAT_CASE
  return false;
}

// Cat of same-dtype `inputs` along `dim` into the dense `out` with
// cat_interleave_kernel or cat_gather_kernel. Returns false if unsupported.
bool cat_output_driven(
    const MaterializedITensorListRef& inputs,
    int64_t dim,
    const Tensor& out) {
  CatLayout layout;
  if (!cat_collect_inputs(inputs, out, layout) ||
      !cat_merge_dims(out, dim, layout)) {
    return false;
  }
  cat_to_units(out, layout);
  if (cat_try_interleave(out, layout)) {
    return true;
  }
  return cat_dispatch_gather(out, layout, cat_pick_vector(layout));
}

} // namespace

void cat_out_kernel(
    const ITensorListRef& tensors,
    int64_t dim,
    int64_t valid,
    bool all_contiguous,
    bool all_same_dtype,
    bool all_same_sizes_and_stride,
    MemoryFormat memory_format,
    const Tensor& result) {
  if (result.numel() == 0) {
    return;
  }

  auto materialized = tensors.materialize();

  if (all_same_dtype &&
      materialized[valid].get().scalar_type() == result.scalar_type() &&
      cat_output_driven(materialized, dim, result)) {
    return;
  }

  const bool all32BitIndexable = std::all_of(
      materialized.begin(), materialized.end(), [](const Tensor& t) {
        return canUse32BitIndexMath(t);
      });

  int nDims = materialized[valid].get().dim();

  // We support the contiguous inputs and non-contiguous input (<=4 dims) in
  // different ways For contiguous input, we don't need to pass stride meta data
  // to kernel through constant memory. Therefore, we could pass more inputs to
  // threads. For non-contiguous, we reduce the number of inputs passed to
  // kernel due to the limitation of constant memory.

  if (materialized.size() > 1 && result.dim() <= CAT_ARRAY_MAX_INPUT_DIMS &&
      canUse32BitIndexMath(result) && all_contiguous && all32BitIndexable &&
      all_same_dtype &&
      (materialized[valid].get().scalar_type() == result.scalar_type())) {
    if (isBitsType(result.scalar_type())) {
      AT_DISPATCH_BIT_TYPES(result.scalar_type(), "cat_xpu", [&]() {
        using dtype = OpaqueType<sizeof(scalar_t)>;
        parallel_cat<dtype, CAT_ARRAY_BATCH_SIZE, 1>(
            result, materialized, dim, nDims, memory_format);
      });
    } else {
      AT_DISPATCH_V2(
          result.scalar_type(),
          "cat_xpu",
          AT_WRAP([&]() {
            using dtype = OpaqueType<sizeof(scalar_t)>;
            parallel_cat<dtype, CAT_ARRAY_BATCH_SIZE, 1>(
                result, materialized, dim, nDims, memory_format);
          }),
          AT_EXPAND(AT_ALL_TYPES_AND_COMPLEX),
          kComplexHalf,
          kBComplex32,
          kHalf,
          kBool,
          kBFloat16,
          AT_EXPAND(AT_FLOAT8_TYPES),
          AT_EXPAND(AT_BAREBONES_UNSIGNED_TYPES),
          kFloat4_e2m1fn_x2);
    }
  } else if (
      materialized.size() > 1 && result.dim() <= CAT_ARRAY_MAX_INPUT_DIMS &&
      canUse32BitIndexMath(result) && nDims <= CAT_ARRAY_MAX_INPUT_DIMS &&
      all32BitIndexable && all_same_dtype &&
      (materialized[valid].get().scalar_type() == result.scalar_type()) &&
      (memory_format == c10::MemoryFormat::Contiguous ||
       memory_format == c10::MemoryFormat::ChannelsLast)) {
    if (isBitsType(result.scalar_type())) {
      AT_DISPATCH_BIT_TYPES(result.scalar_type(), "cat_xpu", [&]() {
        using dtype = OpaqueType<sizeof(scalar_t)>;
        parallel_cat<
            dtype,
            CAT_ARRAY_BATCH_SIZE_STRIDED,
            CAT_ARRAY_BATCH_SIZE_STRIDED>(
            result, materialized, dim, nDims, memory_format);
      });
    } else {
      AT_DISPATCH_V2(
          result.scalar_type(),
          "cat_xpu",
          AT_WRAP([&]() {
            using dtype = OpaqueType<sizeof(scalar_t)>;
            parallel_cat<
                dtype,
                CAT_ARRAY_BATCH_SIZE_STRIDED,
                CAT_ARRAY_BATCH_SIZE_STRIDED>(
                result, materialized, dim, nDims, memory_format);
          }),
          AT_EXPAND(AT_ALL_TYPES_AND_COMPLEX),
          kComplexHalf,
          kBComplex32,
          kHalf,
          kBool,
          kBFloat16,
          AT_EXPAND(AT_FLOAT8_TYPES),
          AT_EXPAND(AT_BAREBONES_UNSIGNED_TYPES),
          kFloat4_e2m1fn_x2);
    }
  } else {
    int64_t offset = 0;
    for (const Tensor& t : materialized) {
      if (cat_should_skip_tensor(t))
        continue;
      int64_t dimSize = t.size(dim);
      Tensor nt = at::narrow(result, dim, offset, dimSize);
      nt.copy_(t, /*non_blocking=*/false);
      offset += dimSize;
    }
  }
}

} // namespace at::native::xpu
