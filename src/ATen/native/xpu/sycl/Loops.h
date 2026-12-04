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

template <int vec_size, typename func_t, typename... inputs_t>
static inline void apply_and_store_vector(
    const func_t& f,
    typename function_traits<func_t>::result_type* output,
    int64_t index,
    const inputs_t&... inputs) {
  using output_t = typename function_traits<func_t>::result_type;
  memory::aligned_vector<output_t, vec_size> results;
#pragma unroll
  for (int i = 0; i < vec_size; ++i) {
    results.val[i] = f(inputs.val[i]...);
  }
  reinterpret_cast<memory::aligned_vector<output_t, vec_size>*>(output)[index] =
      results;
}

template <typename output_t>
constexpr int mixed_broadcast_vec_size = sizeof(output_t) <= 2 ? 8 : 4;

template <typename low_t, int float_mask, typename func_t>
struct MixedDtypeScalarBroadcastKernel {
  static constexpr int work_group_size = 256;
  using traits = function_traits<func_t>;
  using output_t = typename traits::result_type;
  static constexpr int arity = traits::arity;
  static constexpr int vec_size = mixed_broadcast_vec_size<output_t>;

  template <size_t i>
  static constexpr bool broadcast = (float_mask & (1 << i)) != 0;

  template <size_t i>
  using storage_t = std::conditional_t<broadcast<i>, float, low_t>;

  template <size_t i>
  using arg_t = typename traits::template arg<i>::type;

  template <size_t i>
  static arg_t<i> convert_input(storage_t<i> value) {
    if constexpr (
        std::is_same_v<storage_t<i>, float> && std::is_same_v<arg_t<i>, Half>) {
      // Materialize rounded Half bits: the SYCL compiler can otherwise elide
      // the conversion when the functor immediately widens the value to FP32.
      return Half(
          c10::detail::fp16_ieee_from_fp32_value(value), Half::from_bits());
    }
    return c10::convert<arg_t<i>>(value);
  }

  template <size_t i>
  const storage_t<i>* input_ptr(uint32_t index) const {
    return reinterpret_cast<const storage_t<i>*>(data[i + 1]) +
        (broadcast<i> ? 0 : index);
  }

  template <size_t i>
  auto load_vector(uint32_t first) const {
    const auto* input = input_ptr<i>(first);
    memory::aligned_vector<arg_t<i>, vec_size> values;
    if constexpr (broadcast<i>) {
      const auto value = convert_input<i>(c10::load(input));
#pragma unroll
      for (int j = 0; j < vec_size; ++j) {
        values.val[j] = value;
      }
    } else {
      const auto loaded = memory::load_vector<vec_size>(input, 0);
#pragma unroll
      for (int j = 0; j < vec_size; ++j) {
        values.val[j] = convert_input<i>(loaded.val[j]);
      }
    }
    return values;
  }

  template <size_t... i>
  void apply(uint32_t vector_index, std::index_sequence<i...>) const {
    auto* output = reinterpret_cast<output_t*>(data[0]);
    const uint32_t first = vector_index * vec_size;
    if (vector_index < numel / vec_size) {
      apply_and_store_vector<vec_size>(
          f, output, vector_index, load_vector<i>(first)...);
    } else {
      for (uint32_t index = first; index < numel; ++index) {
        output[index] = f(convert_input<i>(c10::load(input_ptr<i>(index)))...);
      }
    }
  }

  void operator()(sycl::nd_item<1> item) const {
    const uint32_t vector_index =
        static_cast<uint32_t>(item.get_group(0)) * work_group_size +
        static_cast<uint32_t>(item.get_local_id(0));
    apply(vector_index, std::make_index_sequence<arity>{});
  }

  at::detail::Array<char*, arity + 1> data;
  func_t f;
  uint32_t numel;
};

template <typename low_t, int mask = 1, typename func_t>
static inline void launch_mixed_scalar_broadcast(
    TensorIteratorBase& iter,
    const func_t& f,
    int float_mask) {
  constexpr int arity = function_traits<func_t>::arity;
  if (float_mask == mask) {
    using kernel_t = MixedDtypeScalarBroadcastKernel<low_t, mask, func_t>;
    at::detail::Array<char*, arity + 1> data;
    for (int i = 0; i <= arity; ++i) {
      data[i] = static_cast<char*>(iter.data_ptr(i));
    }
    constexpr int wg = kernel_t::work_group_size;
    const auto numel = static_cast<uint32_t>(iter.numel());
    const auto groups = ceil_div<int64_t>(numel, wg * kernel_t::vec_size);
    sycl_kernel_submit(
        groups * wg, wg, getCurrentSYCLQueue(), kernel_t{data, f, numel});
  } else if constexpr (mask + 1 < (1 << arity) - 1) {
    launch_mixed_scalar_broadcast<low_t, mask + 1>(iter, f, float_mask);
  }
}

template <typename T>
constexpr bool is_mixed_float_type = std::is_same_v<T, float> ||
    std::is_same_v<T, Half> || std::is_same_v<T, BFloat16>;

template <typename args_t>
struct MixedDtypeArgs;

template <typename... args_t>
struct MixedDtypeArgs<std::tuple<args_t...>> {
  static constexpr bool supported = (is_mixed_float_type<args_t> && ...);
  template <typename T>
  static constexpr bool all = (std::is_same_v<args_t, T> && ...);
};

// In a coalesced 1D iterator, broadcast every FP32 operand and vectorize
// the dense FP16 or BF16 operands and the output.
template <typename func_t>
static inline bool try_launch_mixed_scalar_broadcast(
    TensorIteratorBase& iter,
    const func_t& f) {
  using traits = function_traits<func_t>;
  using output_t = typename traits::result_type;
  using args = MixedDtypeArgs<typename traits::ArgsTuple>;
  constexpr int arity = traits::arity;
  if constexpr (
      (arity == 2 || arity == 3) && args::supported &&
      (is_mixed_float_type<output_t> || std::is_same_v<output_t, bool>)) {
    if (iter.ndim() != 1 || iter.numel() < 4 ||
        iter.dtype(0) != c10::CppTypeToScalarType<output_t>::value) {
      return false;
    }
    auto aligned_dense = [&](int operand) {
      const auto bytes = iter.element_size(operand);
      const auto address = reinterpret_cast<uintptr_t>(iter.data_ptr(operand));
      return iter.strides(operand)[0] == bytes &&
          address % (bytes * mixed_broadcast_vec_size<output_t>) == 0;
    };
    if (!aligned_dense(0)) {
      return false;
    }
    int float_mask = 0;
    ScalarType low_dtype = ScalarType::Undefined;
    for (int i = 1; i <= arity; ++i) {
      const auto dtype = iter.dtype(i);
      if (dtype == kFloat) {
        if (iter.strides(i)[0] != 0 ||
            broadcast_overlaps_output(iter, iter.data_ptr(0), i)) {
          return false;
        }
        float_mask |= 1 << (i - 1);
      } else {
        if ((dtype != kHalf && dtype != kBFloat16) ||
            (low_dtype != ScalarType::Undefined && low_dtype != dtype) ||
            !aligned_dense(i)) {
          return false;
        }
        low_dtype = dtype;
      }
    }
    if (float_mask == 0 || low_dtype == ScalarType::Undefined) {
      return false;
    }
    if (low_dtype == kHalf) {
      if constexpr (!args::template all<BFloat16>) {
        launch_mixed_scalar_broadcast<Half>(iter, f, float_mask);
        return true;
      }
    } else if constexpr (!args::template all<Half>) {
      launch_mixed_scalar_broadcast<BFloat16>(iter, f, float_mask);
      return true;
    }
  }
  return false;
}

template <typename func_t, bool enable_broadcast_vec = true>
void gpu_kernel_impl(TensorIteratorBase& iter, const func_t& f) {
  if (!needs_dynamic_casting<func_t>::check(iter)) {
    return gpu_kernel_impl_nocast<func_t, enable_broadcast_vec>(iter, f);
  }
  if constexpr (enable_broadcast_vec) {
    if (try_launch_mixed_scalar_broadcast(iter, f)) {
      return;
    }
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

template <typename func_t, bool vectorize_split_rows = true>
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
      gpu_kernel_impl_nocast<func_t, vectorize_split_rows>(sub_iter, f);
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

template <typename func_t>
bool opmath_gpu_kernel_with_mixed_types(
    TensorIteratorBase& iter,
    const func_t& f) {
  const auto lhs = iter.dtype(1);
  const auto rhs = iter.dtype(2);
  const bool float_first = lhs == kFloat;
  const auto low_dtype = float_first ? rhs : lhs;
  if (iter.dtype(0) != kFloat || (!float_first && rhs != kFloat) ||
      (low_dtype != kHalf && low_dtype != kBFloat16) ||
      !iter.device(1).is_xpu() || !iter.device(2).is_xpu()) {
    return false;
  }

  // Keep the casting fallback when a broadcast input overlaps the output.
  if (iter.numel() > 1 && !iter.is_contiguous() &&
      has_dense_output(iter, sizeof(float))) {
    const auto* output = iter.data_ptr(0);
    if (broadcast_overlaps_output(iter, output, 1, /*broadcast_only=*/true) ||
        broadcast_overlaps_output(iter, output, 2, /*broadcast_only=*/true)) {
      return false;
    }
  }

  auto launch = [&](auto low) {
    using low_t = decltype(low);
    if (float_first) {
      using op_t = BinaryFunctor<float, low_t, float, func_t>;
      gpu_kernel_nocast<op_t, false>(iter, op_t(f));
    } else {
      using op_t = BinaryFunctor<low_t, float, float, func_t>;
      gpu_kernel_nocast<op_t, false>(iter, op_t(f));
    }
  };
  if (low_dtype == kHalf) {
    launch(Half{});
  } else {
    launch(BFloat16{});
  }
  return true;
}

template <
    typename arg1_t,
    typename arg2_t,
    typename return_t,
    bool enable_mixed_types = true,
    typename func_t>
void opmath_gpu_kernel_binary(TensorIteratorBase& iter, const func_t& f) {
  using traits = function_traits<func_t>;
  using float_pair = std::tuple<float, float>;
  if constexpr (
      enable_mixed_types &&
      std::is_same_v<std::tuple<arg1_t, arg2_t>, float_pair> &&
      std::is_same_v<typename traits::ArgsTuple, float_pair> &&
      std::is_same_v<return_t, float> &&
      std::is_same_v<typename traits::result_type, float>) {
    if (opmath_gpu_kernel_with_mixed_types(iter, f)) {
      return;
    }
  }
  gpu_kernel(iter, BinaryFunctor<arg1_t, arg2_t, return_t, func_t>(f));
}

template <
    typename arg1_t,
    typename arg2_t = arg1_t,
    typename return_t = arg1_t,
    typename func_t,
    bool enable_mixed_types = true>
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
    opmath_gpu_kernel_binary<arg1_t, arg2_t, return_t, enable_mixed_types>(
        iter, f);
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
    opmath_gpu_kernel_binary<scalar_t, scalar_t, return_t>(iter, f);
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
  opmath_gpu_kernel_with_scalars<arg1_t, arg2_t, return_t, func_t, false>(
      iter, f);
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
