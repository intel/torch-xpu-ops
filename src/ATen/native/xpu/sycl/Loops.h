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

#include <ATen/OpMathType.h>
#include <ATen/ceil_div.h>
#include <ATen/core/TensorBody.h>
#include <ATen/detail/FunctionTraits.h>
#include <ATen/native/TensorIterator.h>
#include <ATen/native/TensorIteratorDynamicCasting.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/core/DeviceGuard.h>

#include <ATen/native/xpu/sycl/ElementwiseInvoke.h>
#include <ATen/native/xpu/sycl/MemoryAccess.h>
#include <ATen/native/xpu/sycl/OffsetCalculator.h>
#include <comm/SYCLContext.h>

#if defined(_MSC_VER)
#define XPU_NO_UNIQUE_ADDRESS [[msvc::no_unique_address]]
#else
#define XPU_NO_UNIQUE_ADDRESS [[no_unique_address]]
#endif

using namespace at::xpu;

namespace at {
namespace native {
namespace xpu {

template <int item_work_size, typename func_t, typename policy_t>
inline void elementwise_kernel_helper(func_t f, policy_t policy) {
  using traits = function_traits<func_t>;
  using return_t = typename traits::result_type;
  using args_t = typename traits::ArgsTuple;

  return_t results[item_work_size];
  args_t args[item_work_size];

  // load
  policy.load(args);

  // compute
#pragma unroll
  for (int i = 0; i < item_work_size; i++) {
    if (policy.check_inbounds(i)) {
      results[i] = std::apply(f, args[i]);
    }
  }

  // store
  policy.store(results);
}

template <
    typename func_t,
    typename array_t,
    typename in_calc_t,
    typename out_calc_t,
    typename loader_t,
    typename storer_t>
struct UnrolledElementwiseKernel {
  static constexpr int item_work_size = 4;

  void operator()(sycl::nd_item<1> item) const {
    int grpsz = item.get_local_range(0);
    int grpid = item.get_group(0);
    int lid = item.get_local_id(0);
    int remaining = numel_ - item_work_size * grpsz * grpid;
    auto policy = at::native::memory::policies::unroll<
        item_work_size,
        array_t,
        in_calc_t,
        out_calc_t,
        loader_t,
        storer_t>(data_, remaining, ic_, oc_, l_, s_, lid, grpid, grpsz);
    elementwise_kernel_helper<item_work_size>(f_, policy);
  };

  UnrolledElementwiseKernel(
      int numel,
      func_t f,
      array_t data,
      in_calc_t ic,
      out_calc_t oc,
      loader_t l,
      storer_t s)
      : numel_(numel), f_(f), data_(data), ic_(ic), oc_(oc), l_(l), s_(s) {}

 private:
  int numel_;
  func_t f_;
  array_t data_;
  in_calc_t ic_;
  out_calc_t oc_;
  loader_t l_;
  storer_t s_;
};

template <
    int vec_size,
    typename func_t,
    typename array_t,
    typename in_calc_t,
    bool full_tile,
    int work_group_size = 0>
struct VectorizedElementwiseKernel {
  template <int width>
  static inline void apply(
      const func_t& f,
      array_t data,
      in_calc_t ic,
      uint32_t lid,
      uint32_t grpid,
      uint32_t grpsz) {
    auto policy = memory::policies::vectorized<width, array_t, in_calc_t>(
        data, ic, lid, grpid, grpsz);
    elementwise_kernel_helper<width>(f, policy);
  }

  void operator()(sycl::nd_item<1> item) const {
    const uint32_t grpsz =
        work_group_size ? work_group_size : item.get_local_range(0);
    const uint32_t grpid = item.get_group(0);
    const uint32_t lid = item.get_local_id(0);
    if constexpr (full_tile) {
      apply<vec_size>(f_, data_, ic_, lid, grpid, grpsz);
    } else {
      const uint32_t numel = numel_;
      if (grpid * grpsz + lid < numel / vec_size) {
        apply<vec_size>(f_, data_, ic_, lid, grpid, grpsz);
      }
      // The last group's first numel % vec_size work-items handle the tail.
      // With group 0 and size 1, apply<1> uses the absolute element index.
      if (grpid == numel / (vec_size * grpsz) && lid < numel % vec_size) {
        apply<1>(f_, data_, ic_, (numel / vec_size) * vec_size + lid, 0, 1);
      }
    }
  }

  VectorizedElementwiseKernel(
      int numel,
      const func_t& f,
      array_t data,
      in_calc_t ic)
      : f_(f), data_(data), ic_(ic) {
    if constexpr (!full_tile) {
      numel_ = numel;
    }
  }

 private:
  XPU_NO_UNIQUE_ADDRESS std::conditional_t<full_tile, std::tuple<>, int> numel_;
  XPU_NO_UNIQUE_ADDRESS func_t f_;
  array_t data_;
  XPU_NO_UNIQUE_ADDRESS in_calc_t ic_;
};

template <
    int num_outputs,
    typename func_t,
    typename array_t,
    typename in_calc_t,
    typename out_calc_t>
struct UnrolledElementwiseForMultiOutputsKernel {
  static constexpr int item_work_size = 4;

  void operator()(sycl::nd_item<1> item_id) const {
    int grpsz = item_id.get_local_range(0);
    int grpid = item_id.get_group(0);
    int lid = item_id.get_local_id(0);
    int remaining = numel_ - item_work_size * grpsz * grpid;
    auto policy = at::native::memory::policies::multi_outputs_unroll<
        item_work_size,
        array_t,
        in_calc_t,
        out_calc_t,
        num_outputs>(data_, remaining, ic_, oc_, lid, grpid, grpsz);
    elementwise_kernel_helper<item_work_size>(f_, policy);
  };

  UnrolledElementwiseForMultiOutputsKernel(
      int numel,
      func_t f,
      array_t data,
      in_calc_t ic,
      out_calc_t oc)
      : numel_(numel), f_(f), data_(data), ic_(ic), oc_(oc) {}

 private:
  int numel_;
  func_t f_;
  array_t data_;
  in_calc_t ic_;
  out_calc_t oc_;
};

template <
    int num_outputs,
    typename func_t,
    typename array_t,
    typename in_calc_t,
    typename out_calc_t>
struct UnrolledElementwiseKernelForMultiOutputs {
  static constexpr int item_work_size = 4;

  void operator()(sycl::nd_item<1> item) const {
    int grpsz = item.get_local_range(0);
    int grpid = item.get_group(0);
    int lid = item.get_local_id(0);
    int remaining = numel_ - item_work_size * grpsz * grpid;
    auto policy = at::native::memory::policies::multi_outputs_unroll<
        item_work_size,
        array_t,
        in_calc_t,
        out_calc_t,
        num_outputs>(data_, remaining, ic_, oc_, lid, grpid, grpsz);
    elementwise_kernel_helper<item_work_size>(f_, policy);
  };

  UnrolledElementwiseKernelForMultiOutputs(
      int numel,
      func_t f,
      array_t data,
      in_calc_t ic,
      out_calc_t oc)
      : numel_(numel), f_(f), data_(data), ic_(ic), oc_(oc) {}

 private:
  int numel_;
  func_t f_;
  array_t data_;
  in_calc_t ic_;
  out_calc_t oc_;
};

template <int vec_size, typename func_t>
struct ElementwiseGroupRangeKernel {
  void operator()(sycl::nd_item<1> item) const {
    int wg_sz = item.get_local_range(0);
    int group_work_size = wg_sz * vec_size;
    int idx = group_work_size * item.get_group(0) + item.get_local_id(0);
#pragma unroll
    for (int i = 0; i < vec_size; i++) {
      if (idx < numel_) {
        f_(idx);
        idx += wg_sz;
      }
    }
  };

  ElementwiseGroupRangeKernel(int numel, func_t f) : numel_(numel), f_(f) {}

 private:
  int numel_;
  func_t f_;
};

template <typename func_t>
struct ElementwiseGlobalRangeKernel {
  void operator()(sycl::nd_item<1> item) const {
    int linear_idx =
        item.get_group(0) * item.get_local_range(0) + item.get_local_id(0);
    for (int idx = linear_idx; idx < numel_;
         idx += item.get_group_range(0) * item.get_local_range(0)) {
      if (idx < numel_) {
        f_(idx);
      }
    }
  };

  ElementwiseGlobalRangeKernel(int numel, func_t f) : numel_(numel), f_(f) {}

 private:
  int numel_;
  func_t f_;
};

template <
    typename arg0_t,
    int ntensors,
    typename offset_calc_t,
    typename func_t>
struct LegacyKernelScalarFunctor {
  void operator()(int idx) const {
    auto offsets = offset_calc_.get(idx);
    arg0_t* out = (arg0_t*)(data_[0] + offsets[0]);
    *out = invoke(f_, &data_.data[1], &offsets.data[1], 1);
  }

  LegacyKernelScalarFunctor(
      at::detail::Array<char*, ntensors> data,
      offset_calc_t offset_calc,
      const func_t f)
      : data_(data), offset_calc_(offset_calc), f_(f) {}

 private:
  at::detail::Array<char*, ntensors> data_;
  offset_calc_t offset_calc_;
  const func_t f_;
};

template <
    typename arg0_t,
    int ntensors,
    typename offset_calc_t,
    typename func_t>
struct LegacyKernelWithCastScalarFunctor {
  void operator()(int idx) const {
    auto offsets = offset_calc_.get(idx);
    void* out = data_[0] + offsets[0];
    arg0_t result =
        invoke(f_, &data_.data[1], &offsets.data[1], &dtypes_.data[1], 1);
    c10::cast_and_store<arg0_t>(dtypes_[0], out, result);
  }

  LegacyKernelWithCastScalarFunctor(
      at::detail::Array<char*, ntensors> data,
      at::detail::Array<ScalarType, ntensors> dtypes,
      offset_calc_t offset_calc,
      const func_t f)
      : data_(data), dtypes_(dtypes), offset_calc_(offset_calc), f_(f) {}

 private:
  at::detail::Array<char*, ntensors> data_;
  at::detail::Array<ScalarType, ntensors> dtypes_;
  offset_calc_t offset_calc_;
  const func_t f_;
};

template <int vec_size, typename func_t>
static void launch_legacy_group_range_kernel(int64_t N, const func_t& f) {
  TORCH_INTERNAL_ASSERT(N >= 0 && N <= std::numeric_limits<int32_t>::max());
  if (N == 0) {
    return;
  }

  auto ker = ElementwiseGroupRangeKernel<vec_size, func_t>(N, f);

  int64_t wg_sz = at::xpu::getDeviceMaxSubGroupSize() *
      at::xpu::getDeviceEUCountPerXeCore();
  int64_t num_wg = ceil_div<int64_t>(N, wg_sz * vec_size);
  sycl_kernel_submit(wg_sz * num_wg, wg_sz, getCurrentSYCLQueue(), ker);
}

template <typename func_t>
static void launch_legacy_global_range_kernel(int64_t N, const func_t& f) {
  TORCH_INTERNAL_ASSERT(N >= 0 && N <= std::numeric_limits<int32_t>::max());
  if (N == 0) {
    return;
  }

  auto ker = ElementwiseGlobalRangeKernel<func_t>(N, f);

  int64_t wg_sz = at::xpu::getDeviceMaxSubGroupSize() *
      at::xpu::getDeviceEUCountPerXeCore();
  int64_t num_wg = ceil_div<int64_t>(N, wg_sz);
  int64_t hw_max_num_wg = at::xpu::getDeviceMaxWorkItems() / wg_sz;
  num_wg = num_wg > hw_max_num_wg ? hw_max_num_wg : num_wg;
  sycl_kernel_submit(wg_sz * num_wg, wg_sz, getCurrentSYCLQueue(), ker);
}

template <
    typename func_t,
    typename array_t,
    typename in_calc_t,
    typename out_calc_t,
    typename loader_t,
    typename storer_t>
static inline void launch_unrolled_kernel(
    int64_t N,
    const func_t& f,
    array_t data,
    in_calc_t ic,
    out_calc_t oc,
    loader_t l,
    storer_t s) {
  TORCH_INTERNAL_ASSERT(N > 0 && N <= std::numeric_limits<int32_t>::max());

  auto ker = UnrolledElementwiseKernel(N, f, data, ic, oc, l, s);
  using ker_t = decltype(ker);

  int64_t wg_sz = at::xpu::getDeviceMaxSubGroupSize() *
      at::xpu::getDeviceEUCountPerXeCore();
  int64_t num_wg = ceil_div<int64_t>(N, wg_sz * ker_t::item_work_size);
  sycl_kernel_submit(wg_sz * num_wg, wg_sz, getCurrentSYCLQueue(), ker);
}

constexpr int max_scalar_size_(std::tuple<>) {
  return 0;
}

template <typename scalar_t, typename... types>
constexpr int max_scalar_size_(std::tuple<scalar_t, types...>) {
  return std::max<int>(
      sizeof(scalar_t), max_scalar_size_(std::tuple<types...>{}));
}

template <typename func_t>
constexpr static inline int max_scalar_size() {
  using traits = function_traits<func_t>;
  using args_t = typename traits::ArgsTuple;
  constexpr auto size = max_scalar_size_(args_t{});
  using return_t = typename traits::result_type;
  return std::max<int>(sizeof(return_t), size);
}

// Density is relative to TI's reordered/coalesced iteration dimensions, not
// the tensor's logical memory format. Alignment remains path-specific.
static inline bool has_dense_output(
    const TensorIteratorBase& iter,
    int64_t element_size) {
  int64_t expected = element_size;
  for (int dim = 0; dim < iter.ndim(); ++dim) {
    if (iter.shape()[dim] != 1 && iter.strides(0)[dim] != expected) {
      return false;
    }
    expected *= iter.shape()[dim];
  }
  return true;
}

// Conservative bounding-range overlap check for broadcast inputs.
// Requires the output to be dense in iteration order.
static inline bool overlaps_dense_output(
    const TensorIteratorBase& iter,
    const void* output,
    uintptr_t input_begin,
    uintptr_t input_end) {
  const auto output_begin = reinterpret_cast<uintptr_t>(output);
  const auto output_end = output_begin + iter.numel() * iter.element_size(0);
  return input_begin < output_end && output_begin < input_end;
}

static inline bool broadcast_overlaps_output(
    const TensorIteratorBase& iter,
    const void* output,
    int input,
    bool broadcast_only = false) {
  const auto strides = iter.strides(input);
  const auto input_begin = reinterpret_cast<uintptr_t>(iter.data_ptr(input));
  auto input_end = input_begin + iter.element_size(input);
  bool broadcast = !broadcast_only;
  for (int dim = 0; dim < iter.ndim(); ++dim) {
    broadcast |= iter.shape()[dim] > 1 && strides[dim] == 0;
    input_end += (iter.shape()[dim] - 1) * strides[dim];
  }
  return broadcast &&
      overlaps_dense_output(iter, output, input_begin, input_end);
}

template <typename func_t, typename array_t, typename in_calc_t>
static inline void launch_vectorized_kernel(
    int64_t N,
    const func_t& f,
    array_t data,
    in_calc_t input_calc,
    int vec_size) {
  constexpr auto max_scalar_bytes = max_scalar_size<func_t>();
  // Common wg_sz from getDeviceMaxSubGroupSize() * getDeviceEUCountPerXeCore()
  // (e.g., 32 * 8 on PVC/BMG), specialized for compile-time offset math.
  constexpr int specialized_wg_size = 256;
  TORCH_INTERNAL_ASSERT(N > 0 && N <= std::numeric_limits<int32_t>::max());
  using traits = function_traits<func_t>;
  int64_t wg_sz = at::xpu::getDeviceMaxSubGroupSize() *
      at::xpu::getDeviceEUCountPerXeCore();

#define VEC_KER(vec_size)                                           \
  {                                                                 \
    TORCH_CHECK(max_scalar_bytes* vec_size <= 16);                  \
    if constexpr (max_scalar_bytes * vec_size <= 16) {              \
      auto submit = [&](auto group_size) {                          \
        auto launch = [&](auto full_tile) {                         \
          auto ker = VectorizedElementwiseKernel<                   \
              vec_size,                                             \
              func_t,                                               \
              array_t,                                              \
              in_calc_t,                                            \
              decltype(full_tile)::value,                           \
              decltype(group_size)::value>(N, f, data, input_calc); \
          int64_t num_wg = ceil_div<int64_t>(N, wg_sz * vec_size);  \
          sycl_kernel_submit(                                       \
              wg_sz* num_wg, wg_sz, getCurrentSYCLQueue(), ker);    \
        };                                                          \
        if (N % (wg_sz * vec_size) == 0) {                          \
          launch(std::true_type{});                                 \
        } else {                                                    \
          launch(std::false_type{});                                \
        }                                                           \
      };                                                            \
      if (wg_sz == specialized_wg_size) {                           \
        submit(std::integral_constant<int, specialized_wg_size>{}); \
      } else {                                                      \
        submit(std::integral_constant<int, 0>{});                   \
      }                                                             \
    }                                                               \
  }

  switch (vec_size) {
    case 16:
      VEC_KER(16);
      break;
    case 8:
      VEC_KER(8);
      break;
    case 4:
      VEC_KER(4);
      break;
    case 2:
      VEC_KER(2);
      break;
    case 1: {
      auto input_calc = TrivialOffsetCalculator<traits::arity>();
      auto output_calc = TrivialOffsetCalculator<1>();
      auto loader = memory::LoadWithoutCast();
      auto storer = memory::StoreWithoutCast();

      auto ker = UnrolledElementwiseKernel(
          N, f, data, input_calc, output_calc, loader, storer);
      using ker_t = decltype(ker);

      int64_t num_wg = ceil_div<int64_t>(N, wg_sz * ker_t::item_work_size);
      sycl_kernel_submit(wg_sz * num_wg, wg_sz, getCurrentSYCLQueue(), ker);
      break;
    }
    default:
      TORCH_INTERNAL_ASSERT(false, "Unexpected vectorization size");
  }
}

template <
    int num_outputs,
    typename func_t,
    typename array_t,
    typename in_calc_t,
    typename out_calc_t>
static inline void launch_unrolled_kernel_for_multi_outputs(
    int64_t N,
    const func_t& f,
    array_t data,
    in_calc_t ic,
    out_calc_t oc) {
  TORCH_INTERNAL_ASSERT(N > 0 && N <= std::numeric_limits<int32_t>::max());

  auto ker = UnrolledElementwiseForMultiOutputsKernel<
      num_outputs,
      func_t,
      array_t,
      in_calc_t,
      out_calc_t>(N, f, data, ic, oc);
  using ker_t = decltype(ker);

  int64_t wg_sz = at::xpu::getDeviceMaxSubGroupSize() *
      at::xpu::getDeviceEUCountPerXeCore();
  int64_t num_wg = ceil_div<int64_t>(N, ker_t::item_work_size * wg_sz);
  sycl_kernel_submit(wg_sz * num_wg, wg_sz, getCurrentSYCLQueue(), ker);
}

template <typename func_t, typename data_t>
static inline bool can_vectorize_for_non_contigouous(
    TensorIteratorBase& iter,
    const data_t& data,
    int& vec_size) {
  // Only optimizing non conitguous cases here
  if (iter.is_contiguous())
    return false;
  // Fastest moving dimension should be contiguous
  if (!iter.has_contiguous_first_dim())
    return false;
  // Output should be contiguous
  if (!iter.tensor(0).is_contiguous())
    return false;
  vec_size = memory::can_vectorize_up_to<func_t>(data);
  if (vec_size <= 1)
    return false;
  for (int i = 0; i < iter.ntensors(); i++) {
    // Checking each row has enough alignments
    auto strides = iter.strides(i);
    for (int dim = 1; dim < (int)strides.size(); dim++) {
      int64_t base_of_row = strides[dim];
      int64_t vec_size_in_bytes = strides[0] * vec_size;
      while (base_of_row % vec_size_in_bytes) {
        vec_size >>= 1;
        if (vec_size <= 1)
          return false;
      }
    }
  }
  return vec_size > 1;
}

// Where the inputs of the vector starting at output element `first` are, for
// BroadcastElementwiseKernel: in a one-dimensional iterator the dense input
// follows the output and the broadcast input is a single element.
struct SingleElementBroadcast {
  template <int broadcast_arg>
  at::detail::Array<uint32_t, 2> get(uint32_t first) const {
    at::detail::Array<uint32_t, 2> offsets;
    offsets[broadcast_arg] = 0;
    offsets[1 - broadcast_arg] = first;
    return offsets;
  }
  uint32_t numel;
};

// Otherwise each innermost row of the broadcast input is a single element.
struct InnerBroadcast {
  template <int broadcast_arg>
  OffsetCalculator<2>::offset_type get(uint32_t first) const {
    if (calc.dims != 2) {
      return calc.get(first);
    }
    const auto& divider = calc.sizes_[0];
    const uint32_t row = divider.div(first);
    constexpr int dense_arg = 1 - broadcast_arg;
    OffsetCalculator<2>::offset_type offsets;
    offsets[broadcast_arg] = row * calc.strides_[1][broadcast_arg];
    // This equals row * pitch + column, including zero outer pitch. The
    // difference and addition use unsigned offsets in element units.
    offsets[dense_arg] =
        first + row * (calc.strides_[1][dense_arg] - divider.divisor);
    return offsets;
  }
  uint32_t numel;
  OffsetCalculator<2> calc;
};

// Vectorize binary operations with a dense output and one inner-broadcast
// input. Each vector stays within a row and reuses one broadcast element.
// Specialize the broadcast position while preserving operand order.
template <int vec_size, int broadcast_arg, typename func_t, typename layout_t>
struct BroadcastElementwiseKernel {
  // Fix the group size at 256 so the index calculation uses a constant.
  static constexpr int work_group_size = 256;
  using traits = function_traits<func_t>;
  using dense_t =
      std::decay_t<typename traits::template arg<1 - broadcast_arg>::type>;
  using broadcast_t =
      std::decay_t<typename traits::template arg<broadcast_arg>::type>;
  using return_t = typename traits::result_type;

  return_t apply(dense_t value, broadcast_t broadcast) const {
    if constexpr (broadcast_arg == 0) {
      return f_(broadcast, value);
    } else {
      return f_(value, broadcast);
    }
  }

  void operator()(sycl::nd_item<1> item) const {
    const uint32_t index = uint32_t(item.get_group(0)) * work_group_size +
        uint32_t(item.get_local_id(0));
    const uint32_t vectors = layout_.numel / vec_size;
    if (index < vectors) {
      const auto offsets =
          layout_.template get<broadcast_arg>(index * vec_size);
      const auto values =
          memory::load_vector<vec_size>(dense_ + offsets[1 - broadcast_arg], 0);
      const broadcast_t broadcast =
          c10::load(broadcast_ + offsets[broadcast_arg]);
      memory::aligned_vector<return_t, vec_size> results;
#pragma unroll
      for (int j = 0; j < vec_size; ++j) {
        results.val[j] = apply(values.val[j], broadcast);
      }
      reinterpret_cast<memory::aligned_vector<return_t, vec_size>*>(
          output_)[index] = results;
    } else if constexpr (std::is_same_v<layout_t, SingleElementBroadcast>) {
      if (index < vectors + layout_.numel % vec_size) {
        const uint32_t k = vectors * (vec_size - 1) + index;
        output_[k] = apply(c10::load(dense_ + k), c10::load(broadcast_));
      }
    }
  }

  BroadcastElementwiseKernel(
      const dense_t* dense,
      const broadcast_t* broadcast,
      return_t* output,
      const func_t& f,
      const layout_t& layout)
      : dense_(dense),
        broadcast_(broadcast),
        output_(output),
        f_(f),
        layout_(layout) {}

 private:
  const dense_t* dense_;
  const broadcast_t* broadcast_;
  return_t* output_;
  func_t f_;
  layout_t layout_;
};

template <typename func_t, int broadcast_arg, bool single_element>
struct BroadcastLaunchConfig {
  using traits = function_traits<func_t>;
  using dense_t =
      std::decay_t<typename traits::template arg<1 - broadcast_arg>::type>;
  using broadcast_t =
      std::decay_t<typename traits::template arg<broadcast_arg>::type>;
  using output_t = typename traits::result_type;
  static constexpr int dense_bytes = sizeof(dense_t);
  static constexpr int output_bytes = sizeof(output_t);
  static constexpr int min_bytes = std::min(dense_bytes, output_bytes);
  static constexpr int max_bytes = std::max(dense_bytes, output_bytes);
  // The narrowest streamed operand uses at least four bytes per vector.
  static constexpr int min_vec = std::max(1, 4 / min_bytes);
  // Prefer up to 16 bytes per vector for the widest streamed operand.
  static constexpr int max_vec = std::max(min_vec, 16 / max_bytes);
  // Broadcast rows gain from vectors only when a streamed operand is narrower
  // than 8 bytes; otherwise the generic kernel already accesses 8 bytes per
  // work-item, and its grid-stride loop suits long write streams.
  static constexpr bool vectorize_rows = min_bytes < 8;

  static constexpr int dense = 2 - broadcast_arg;

  template <int vec_size, typename array_t, typename layout_t>
  static void submit_kernel(
      const func_t& f,
      const array_t& data,
      const layout_t& layout) {
    const int64_t numel = layout.numel;
    using kernel_t =
        BroadcastElementwiseKernel<vec_size, broadcast_arg, func_t, layout_t>;
    constexpr int64_t wg_size = kernel_t::work_group_size;
    int64_t items = numel / vec_size;
    if constexpr (single_element) {
      items += numel % vec_size;
    }
    sycl_kernel_submit(
        ceil_div(items, wg_size) * wg_size,
        wg_size,
        getCurrentSYCLQueue(),
        kernel_t(
            reinterpret_cast<const dense_t*>(data[dense]),
            reinterpret_cast<const broadcast_t*>(data[broadcast_arg + 1]),
            reinterpret_cast<output_t*>(data[0]),
            f,
            layout));
  }

  template <int vec_size, typename array_t>
  static bool check_vector_alignment(
      const TensorIteratorBase& iter,
      const array_t& data) {
    constexpr int vec_bytes = vec_size * dense_bytes;
    if (reinterpret_cast<uintptr_t>(data[0]) % (vec_size * output_bytes) != 0 ||
        reinterpret_cast<uintptr_t>(data[dense]) % vec_bytes != 0) {
      return false;
    }
    if constexpr (!single_element) {
      if (iter.shape()[0] % vec_size != 0) {
        return false;
      }
      const int ndim = iter.ndim();
      for (int dim = 1; dim < ndim; ++dim) {
        if (iter.strides(dense)[dim] % vec_bytes != 0) {
          return false;
        }
      }
    }
    return true;
  }

  template <int vec_size, typename array_t>
  static bool launch_vector(
      TensorIteratorBase& iter,
      const func_t& f,
      const array_t& data,
      int64_t numel) {
    if (!check_vector_alignment<vec_size>(iter, data)) {
      if constexpr (vec_size > 2 && vec_size > min_vec) {
        return launch_vector<vec_size / 2>(iter, f, data, numel);
      }
      return false;
    }
    if constexpr (single_element) {
      submit_kernel<vec_size>(f, data, SingleElementBroadcast{uint32_t(numel)});
    } else {
      submit_kernel<vec_size>(
          f,
          data,
          InnerBroadcast{
              uint32_t(numel), make_input_offset_calculator<2>(iter)});
    }
    return true;
  }

  template <typename array_t>
  static bool dispatch(
      TensorIteratorBase& iter,
      const func_t& f,
      const array_t& data,
      int64_t numel) {
    if constexpr (max_vec < 2 || (!single_element && !vectorize_rows)) {
      return false;
    } else {
      // A broadcast input stored in the output would be read while written.
      if (iter.strides(broadcast_arg + 1)[0] != 0 ||
          iter.strides(dense)[0] != iter.element_size(dense) ||
          broadcast_overlaps_output(iter, data[0], broadcast_arg + 1)) {
        return false;
      }
      if constexpr (!single_element) {
        if (broadcast_overlaps_output(iter, data[0], dense, true)) {
          return false;
        }
      }
      return launch_vector<max_vec>(iter, f, data, numel);
    }
  }
};

// Pack a device scalar or a single innermost stride-zero operand.
template <typename func_t, typename array_t>
static inline bool try_launch_broadcast_kernel(
    TensorIteratorBase& iter,
    const func_t& f,
    const array_t& data,
    int64_t numel,
    bool dense_output) {
  static_assert(function_traits<func_t>::arity == 2);
  if (numel < 2 || !dense_output) {
    return false;
  }
  if (iter.ndim() == 1) {
    return BroadcastLaunchConfig<func_t, 0, true>::dispatch(
               iter, f, data, numel) ||
        BroadcastLaunchConfig<func_t, 1, true>::dispatch(iter, f, data, numel);
  }
  return BroadcastLaunchConfig<func_t, 0, false>::dispatch(
             iter, f, data, numel) ||
      BroadcastLaunchConfig<func_t, 1, false>::dispatch(iter, f, data, numel);
}

template <typename func_t, bool enable_broadcast_vec = true>
void gpu_kernel_impl_nocast(TensorIteratorBase& iter, const func_t& f) {
  using traits = function_traits<func_t>;
  using arg0_t = typename traits::result_type;
  constexpr int ntensors = traits::arity + 1;

  TORCH_INTERNAL_ASSERT(iter.can_use_32bit_indexing());
  TORCH_INTERNAL_ASSERT(iter.ninputs() == traits::arity);
  TORCH_INTERNAL_ASSERT(iter.noutputs() == 1);
  TORCH_INTERNAL_ASSERT(!needs_dynamic_casting<func_t>::check(iter));

  at::detail::Array<char*, ntensors> data;
  for (int i = 0; i < ntensors; i++) {
    data[i] = (char*)iter.data_ptr(i);
  }

  int64_t numel = iter.numel();
  bool contiguous = iter.is_contiguous();
  bool latency_case = numel <= static_cast<int64_t>(
                                   at::xpu::getDeviceMaxSubGroupSize() *
                                   at::xpu::getDeviceEUCountPerXeCore()) *
          4; /* on tuning for different data types */

  int vec_size;
  if (contiguous) {
    auto input_calc = TrivialOffsetCalculator<traits::arity>();
    vec_size = memory::can_vectorize_up_to<func_t>(data);
    launch_vectorized_kernel(numel, f, data, input_calc, vec_size);
    return;
  } else {
    if constexpr (traits::arity == 2) {
      if (try_launch_broadcast_kernel(
              iter, f, data, numel, has_dense_output(iter, sizeof(arg0_t)))) {
        return;
      }
    }
    if constexpr (enable_broadcast_vec) {
      if (!latency_case &&
          can_vectorize_for_non_contigouous<func_t>(iter, data, vec_size)) {
        auto input_calc = make_input_offset_calculator<traits::arity>(iter);
        launch_vectorized_kernel(numel, f, data, input_calc, vec_size);
        return;
      }
    }
  }

  auto offset_calc = ::make_offset_calculator<traits::arity + 1>(iter);
  launch_legacy_global_range_kernel(
      numel,
      LegacyKernelScalarFunctor<
          arg0_t,
          ntensors,
          decltype(offset_calc),
          func_t>(data, offset_calc, f));
}

template <typename func_t, bool enable_broadcast_vec = true>
void gpu_kernel_impl(TensorIteratorBase& iter, const func_t& f) {
  if (!needs_dynamic_casting<func_t>::check(iter)) {
    return gpu_kernel_impl_nocast<func_t, enable_broadcast_vec>(iter, f);
  }
  using traits = function_traits<func_t>;
  using arg0_t = typename traits::result_type;
  constexpr int ntensors = traits::arity + 1;

  TORCH_INTERNAL_ASSERT(iter.can_use_32bit_indexing());
  TORCH_INTERNAL_ASSERT(iter.ninputs() == traits::arity);
  TORCH_INTERNAL_ASSERT(iter.noutputs() == 1);

  at::detail::Array<char*, ntensors> data;
  for (int i = 0; i < ntensors; i++) {
    data[i] = (char*)iter.data_ptr(i);
  }

  int64_t numel = iter.numel();

  // Fast path for mixed fp32/bf16/fp16 elementwise ops using a compact
  // 3-case switch (LoadWithCastFP/StoreWithCastFP) to avoid register
  // spilling from the generic large ScalarType switch (see #4904).
  // fp_result (compile-time) ensures the functor output type is exactly
  // float32 (excluding double, bool, etc);
  // dtype(0)==Float (runtime) guarantees the output pointer is float*
  // as StoreWithCastFP expects.
  constexpr bool fp_result = std::is_same_v<arg0_t, float>;
  bool use_fp_cast = fp_result && (iter.dtype(0) == at::ScalarType::Float);
  if (use_fp_cast) {
    for (int i = 1; i < ntensors; i++) {
      auto dt = iter.dtype(i);
      if (dt != at::ScalarType::Float && dt != at::ScalarType::Half &&
          dt != at::ScalarType::BFloat16) {
        use_fp_cast = false;
        break;
      }
    }
  }

  bool contiguous = iter.is_contiguous();

  if (contiguous) {
    if (use_fp_cast) {
      auto loader = memory::LoadWithCastFP<traits::arity>(iter);
      auto storer = memory::StoreWithCastFP<1>();
      auto input_offset_calculator = TrivialOffsetCalculator<traits::arity>();
      auto output_offset_calculator = TrivialOffsetCalculator<1>();
      launch_unrolled_kernel(
          numel,
          f,
          data,
          input_offset_calculator,
          output_offset_calculator,
          loader,
          storer);
    } else {
      auto loader = memory::LoadWithCast<traits::arity>(iter);
      auto storer = memory::StoreWithCast<1>(iter);
      auto input_offset_calculator = TrivialOffsetCalculator<traits::arity>();
      auto output_offset_calculator = TrivialOffsetCalculator<1>();
      launch_unrolled_kernel(
          numel,
          f,
          data,
          input_offset_calculator,
          output_offset_calculator,
          loader,
          storer);
    }
  } else {
    at::detail::Array<ScalarType, ntensors> dtypes;
    for (int i = 0; i < ntensors; i++) {
      dtypes[i] = iter.dtype(i);
    }
    auto offset_calc = ::make_offset_calculator<traits::arity + 1>(iter);
    constexpr int unroll_factor = sizeof(arg0_t) > 4 ? 2 : 4;
    launch_legacy_group_range_kernel<unroll_factor>(
        numel,
        LegacyKernelWithCastScalarFunctor<
            arg0_t,
            ntensors,
            decltype(offset_calc),
            func_t>(data, dtypes, offset_calc, f));
  }
}

template <typename func_t>
void gpu_kernel_nocast(TensorIteratorBase& iter, const func_t& f) {
  for (int arg = 0; arg < iter.ntensors(); arg++) {
    TORCH_INTERNAL_ASSERT(
        iter.device(arg).is_xpu(),
        "argument ",
        arg,
        ": expected an XPU device but found ",
        iter.device(arg));
  }

  if (iter.numel() == 0) {
    return;
  }

  if (!iter.can_use_32bit_indexing()) {
    for (auto& sub_iter : iter.with_32bit_indexing()) {
      gpu_kernel_nocast(sub_iter, f);
    }
    return;
  }

  gpu_kernel_impl_nocast(iter, f);
}

template <typename func_t, bool enable_broadcast_vec = true>
void gpu_kernel(TensorIteratorBase& iter, const func_t& f) {
  for (int arg = 0; arg < iter.ntensors(); arg++) {
    TORCH_INTERNAL_ASSERT(
        iter.device(arg).is_xpu(),
        "argument ",
        arg,
        ": expected an XPU device but found ",
        iter.device(arg));
  }

  if (iter.numel() == 0) {
    return;
  }

  if (!iter.can_use_32bit_indexing()) {
    for (auto& sub_iter : iter.with_32bit_indexing()) {
      // Broadcasting vectorization is disabled for sub-iterators to prevent
      // potential output offset calculation issues.
      gpu_kernel<func_t, false>(sub_iter, f);
    }
    return;
  }

  gpu_kernel_impl<func_t, enable_broadcast_vec>(iter, f);
}

template <typename arg1_t, typename arg2_t, typename return_t, typename func_t>
struct AUnaryFunctor {
  using traits = function_traits<func_t>;
  using opmath_arg1_t = typename traits::template arg<0>::type;
  return_t operator()(arg2_t b) const {
    return f(a, b);
  }
  AUnaryFunctor(func_t f_, opmath_arg1_t a_) : f(f_), a(a_) {}

 private:
  XPU_NO_UNIQUE_ADDRESS func_t f;
  opmath_arg1_t a;
};

template <typename arg1_t, typename arg2_t, typename return_t, typename func_t>
struct BUnaryFunctor {
  using traits = function_traits<func_t>;
  using opmath_arg2_t = typename traits::template arg<1>::type;
  return_t operator()(arg1_t a) const {
    return f(a, b);
  }
  BUnaryFunctor(func_t f_, opmath_arg2_t b_) : f(f_), b(b_) {}

 private:
  XPU_NO_UNIQUE_ADDRESS func_t f;
  opmath_arg2_t b;
};

template <typename arg1_t, typename arg2_t, typename return_t, typename func_t>
struct BinaryFunctor {
  return_t operator()(arg1_t a, arg2_t b) const {
    return f(a, b);
  }
  BinaryFunctor(func_t f_) : f(f_) {}

 private:
  func_t f;
};

template <
    typename arg1_t,
    typename arg2_t = arg1_t,
    typename return_t = arg1_t,
    typename func_t>
void opmath_gpu_kernel_with_scalars(TensorIteratorBase& iter, const func_t& f) {
  TORCH_INTERNAL_ASSERT(iter.ntensors() == 3);

  using traits = function_traits<func_t>;
  using opmath_arg1_t = typename traits::template arg<0>::type;
  using opmath_arg2_t = typename traits::template arg<1>::type;
  static_assert(
      traits::arity == 2,
      "gpu_kernel_with_scalars only supports two input arguments");

  if (iter.is_cpu_scalar(1)) {
    AUnaryFunctor<arg1_t, arg2_t, return_t, func_t> af(
        f, iter.scalar_value<opmath_arg1_t>(1));
    iter.remove_operand(1);
    const OptionalDeviceGuard device_guard(iter.device(1));
    gpu_kernel(iter, af);
  } else if (iter.is_cpu_scalar(2)) {
    BUnaryFunctor<arg1_t, arg2_t, return_t, func_t> bf(
        f, iter.scalar_value<opmath_arg2_t>(2));
    iter.remove_operand(2);
    gpu_kernel(iter, bf);
  } else {
    gpu_kernel(iter, BinaryFunctor<arg1_t, arg2_t, return_t, func_t>(f));
  }
}

template <typename scalar_t, typename return_t = scalar_t, typename func_t>
void opmath_symmetric_gpu_kernel_with_scalars(
    TensorIteratorBase& iter,
    const func_t& f) {
  // Use symmetric property of the functor to reduce number of kernels,
  // requires f(a, b) == f(b, a)
  TORCH_INTERNAL_ASSERT(iter.ntensors() == 3);

  using traits = function_traits<func_t>;
  using opmath_arg_t = typename traits::template arg<0>::type;
  static_assert(
      traits::arity == 2,
      "gpu_kernel_with_scalars only supports two input arguments");
  static_assert(
      std::is_same_v<opmath_arg_t, typename traits::template arg<1>::type>,
      "f is not symmetric");

  OptionalDeviceGuard device_guard;
  opmath_arg_t scalar_val{};

  if (iter.is_cpu_scalar(1)) {
    scalar_val = iter.scalar_value<opmath_arg_t>(1);
    iter.remove_operand(1);

    device_guard.reset_device(iter.device(1));
  } else if (iter.is_cpu_scalar(2)) {
    scalar_val = iter.scalar_value<opmath_arg_t>(2);
    iter.remove_operand(2);
  }

  if (iter.ninputs() == 2) {
    gpu_kernel(iter, BinaryFunctor<scalar_t, scalar_t, return_t, func_t>(f));
  } else {
    AUnaryFunctor<scalar_t, scalar_t, return_t, func_t> unary_f(f, scalar_val);
    gpu_kernel(iter, unary_f);
  }
}

// Legacy variant that assumes that func_t has the correct types
// that we expect to load from memory
template <typename func_t>
void gpu_kernel_with_scalars(TensorIteratorBase& iter, const func_t& f) {
  using traits = function_traits<func_t>;
  static_assert(
      traits::arity == 2,
      "gpu_kernel_with_scalars only supports two input arguments");
  using arg1_t = typename traits::template arg<0>::type;
  using arg2_t = typename traits::template arg<1>::type;
  using return_t = typename traits::result_type;
  opmath_gpu_kernel_with_scalars<arg1_t, arg2_t, return_t, func_t>(iter, f);
}

template <typename func_t>
void gpu_kernel_multiple_outputs_impl(
    TensorIteratorBase& iter,
    const func_t& f) {
  using traits = function_traits<func_t>;
  using output_t = typename traits::result_type;
  constexpr int num_outputs = std::tuple_size_v<output_t>;
  constexpr int num_inputs = traits::arity;
  constexpr int ntensors = num_outputs + num_inputs;

  TORCH_INTERNAL_ASSERT(iter.can_use_32bit_indexing());
  TORCH_INTERNAL_ASSERT(iter.ntensors() == ntensors);

  at::detail::Array<char*, ntensors> data;
  for (int i = 0; i < ntensors; i++) {
    data[i] = (char*)iter.data_ptr(i);
  }

  int64_t numel = iter.numel();

  if (iter.is_contiguous()) {
    auto input_calc = TrivialOffsetCalculator<num_inputs>();
    auto output_calc = TrivialOffsetCalculator<num_outputs>();
    launch_unrolled_kernel_for_multi_outputs<num_outputs>(
        numel, f, data, input_calc, output_calc);
  } else {
    auto input_calc = make_input_offset_calculator<num_inputs>(iter);
    auto output_calc = make_output_offset_calculator<num_outputs>(iter);
    launch_unrolled_kernel_for_multi_outputs<num_outputs>(
        numel, f, data, input_calc, output_calc);
  }
}

template <typename func_t>
void gpu_kernel_multiple_outputs(TensorIteratorBase& iter, const func_t& f) {
  for (int arg = 0; arg < iter.ntensors(); arg++) {
    TORCH_INTERNAL_ASSERT(iter.device(arg).is_xpu());
  }

  if (iter.numel() == 0) {
    return;
  }

  if (!iter.can_use_32bit_indexing()) {
    for (auto& sub_iter : iter.with_32bit_indexing()) {
      gpu_kernel_multiple_outputs(sub_iter, f);
    }
    return;
  }

  gpu_kernel_multiple_outputs_impl(iter, f);
}

} // namespace xpu
} // namespace native
} // namespace at

#undef XPU_NO_UNIQUE_ADDRESS
