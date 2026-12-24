/*
 * Copyright 2020-2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 */

// #define TORCH_ASSERT_ONLY_METHOD_OPERATORS

#define TORCH_ASSERT_ONLY_METHOD_OPERATORS

#include <ATen/Dispatch_v2.h>
#include <ATen/WrapDimUtilsMulti.h>
#include <ATen/ceil_div.h>
#include <ATen/native/CanUse32BitIndexMath.h>
#include <ATen/native/xpu/sycl/IntegerDivider.h>
#include <ATen/native/xpu/sycl/MemoryAccess.h>
#include <ATen/native/xpu/sycl/OffsetCalculator.h>
#include <ATen/ops/empty_like.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/util/irange.h>
#include <comm/SYCLContext.h>

#include <algorithm>

#include <ATen/native/xpu/sycl/TensorTransformationsKernels.h>

namespace at::native::xpu {

template <int N>
struct alignas(N) OpaqueType {
  char data[N];
};

template <typename func_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void elementwise_sub_kernel(
    int loops,
    int total_n_elems,
    func_t f,
    int total_work_items) {
  auto item = syclext::this_work_item::get_nd_item<1>();
  int idx = item.get_global_linear_id();

  for (int i = 0; i < loops; ++i) {
    if (idx < total_n_elems) {
      f(idx);
      idx += total_work_items;
    }
  }
}

template <typename func_t>
void elementwise_kernel(int total_n_elems, func_t f) {
  constexpr auto kfn = elementwise_sub_kernel<func_t>;

  int64_t max_wg_size = at::xpu::getKernelMaxWorkGroupSize<kfn>();
  const int64_t target_global_size = at::xpu::getDeviceMaxWorkItems();
  int work_group_size =
      total_n_elems > max_wg_size ? max_wg_size : total_n_elems;
  const int max_work_group_num = target_global_size / work_group_size;
  int total_group_num = (total_n_elems + work_group_size - 1) / work_group_size;
  int work_group_num = total_group_num < max_work_group_num
      ? total_group_num
      : max_work_group_num;
  // work item in each work group calculates loops' elements
  int loops = total_group_num / work_group_num + 1;

  int total_work_items = work_group_size * work_group_num;

  sycl_kernel_submit<kfn>(
      sycl::range<1>(total_work_items),
      sycl::range<1>(work_group_size),
      getCurrentXPUStream(),
      0,
      loops,
      total_n_elems,
      f,
      total_work_items);
}

template <typename func_t>
static void launch_kernel(int total_n_elems, func_t f) {
  TORCH_INTERNAL_ASSERT(
      total_n_elems >= 0 &&
      total_n_elems <= std::numeric_limits<int32_t>::max());
  elementwise_kernel<func_t>(total_n_elems, f);
}

template <typename scalar_t, typename offset_calc_t>
struct FlipKernelImplLoopFunctor {
  void operator()(const int i) const {
    const auto offsets = offset_calc.get(i);
    // offsets can be negative here, but it's fine
    scalar_t* const RESTRICT out_data =
        reinterpret_cast<scalar_t*>(out_ptr + offsets[0]);
    const scalar_t* const RESTRICT in_data =
        reinterpret_cast<const scalar_t*>(in_ptr + offsets[1]);
    *out_data = *in_data;
  }

  FlipKernelImplLoopFunctor(
      char* const RESTRICT out_ptr,
      const char* const RESTRICT in_ptr,
      const offset_calc_t offset_calc)
      : out_ptr(out_ptr), in_ptr(in_ptr), offset_calc(offset_calc) {}

 private:
  char* const RESTRICT out_ptr;
  const char* const RESTRICT in_ptr;
  // Not const: icpx treats a class with a const class-type member as not
  // trivially copyable, which SYCL set_arg requires for free-function args.
  offset_calc_t offset_calc;
};

template <typename scalar_t>
void flip_kernel_impl(TensorIterator& iter) {
  if (!iter.can_use_32bit_indexing()) {
    for (auto& sub_iter : iter.with_32bit_indexing()) {
      flip_kernel_impl<scalar_t>(sub_iter);
    }
    return;
  }

  char* const RESTRICT out_ptr = reinterpret_cast<char*>(iter.data_ptr(0));
  const char* const RESTRICT in_ptr =
      reinterpret_cast<const char*>(iter.data_ptr(1));

  auto offset_calc = make_offset_calculator<2, /*signed_strides=*/true>(iter);

  FlipKernelImplLoopFunctor<scalar_t, decltype(offset_calc)> loop(
      out_ptr, in_ptr, offset_calc);
  launch_kernel(iter.numel(), loop);
}

void flip_kernel(TensorIterator& iter, bool quantized) {
  if (quantized) {
    TORCH_CHECK(false, "XPU current does not flip for quantized tensor");
  }
  AT_DISPATCH_V2(
      iter.dtype(),
      "flip_xpu",
      AT_WRAP([&] {
        using dtype = OpaqueType<sizeof(scalar_t)>;
        flip_kernel_impl<dtype>(iter);
      }),
      AT_EXPAND(AT_ALL_TYPES_AND_COMPLEX),
      AT_EXPAND(AT_FLOAT8_TYPES),
      AT_EXPAND(AT_BAREBONES_UNSIGNED_TYPES),
      kComplexHalf,
      kBComplex32,
      kHalf,
      kBool,
      kBFloat16);
}

// Shifted copy used by roll_kernel: out[c] = in[(c + shift) mod size].
constexpr int kShiftedCopyMaxDims = 6;
// 256 gave the best overall time among 128/256/512/1024 in our tests.
constexpr int kShiftedCopyGroupSize = 256;

// Output dims in memory order (dim 0 innermost) after merging neighbours;
// sizes, strides and shifts are in units of U bytes for dim 0.
struct ShiftedCopyParams {
  int ndim = 0;
  uint32_t nvec = 0;
  at::detail::IntDivider<uint32_t> size[kShiftedCopyMaxDims];
  int32_t shift[kShiftedCopyMaxDims] = {};
  int32_t stride[kShiftedCopyMaxDims] = {}; // input strides
};

// Splits unit index e into outer coordinates c[1..]; returns the dim-0 one.
// Loops have static bounds so that c stays in registers.
inline uint32_t shifted_copy_decompose(
    const ShiftedCopyParams& p,
    uint32_t e,
    uint32_t* c) {
  const auto qr = p.size[0].divmod(e);
  uint32_t r = qr.div;
#pragma unroll
  for (int d = 1; d < kShiftedCopyMaxDims; ++d) {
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
inline void shifted_copy_next_row(
    const ShiftedCopyParams& p,
    uint32_t e,
    uint32_t* c) {
  if (p.ndim > 1 && c[1] + 1 < p.size[1].divisor) {
    ++c[1];
  } else {
    shifted_copy_decompose(p, e, c);
  }
}

// x and shift are both below size (< 2^31), so their unsigned sum cannot
// overflow, while a signed one can.
inline int32_t shifted_copy_src(const ShiftedCopyParams& p, int d, uint32_t x) {
  const uint32_t s = x + static_cast<uint32_t>(p.shift[d]);
  const uint32_t n = p.size[d].divisor;
  return static_cast<int32_t>(s >= n ? s - n : s);
}

inline int32_t shifted_copy_row_offset(
    const ShiftedCopyParams& p,
    const uint32_t* c) {
  int32_t off = 0;
#pragma unroll
  for (int d = 1; d < kShiftedCopyMaxDims; ++d) {
    if (d < p.ndim) {
      off += shifted_copy_src(p, d, c[d]) * p.stride[d];
    }
  }
  return off;
}

// out[c] = in[(c + shift) mod size] along every dim. Each work-item writes V
// consecutive output units of U bytes as one aligned store and gathers them
// from the input, so sub-group stores cover whole cache lines and all dims
// are handled in a single pass. kWrap: a vector may run past the end of an
// output row (V does not divide the row length).
template <int U, int V, bool kWrap>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void shifted_copy_kernel(
    const OpaqueType<U>* in,
    OpaqueType<U>* out,
    ShiftedCopyParams p) {
  using VecT = memory::aligned_vector<OpaqueType<U>, V>;
  auto item = syclext::this_work_item::get_nd_item<1>();
  const uint32_t vid = item.get_global_linear_id();
  if (vid >= p.nvec) {
    return;
  }
  uint32_t c[kShiftedCopyMaxDims];
  uint32_t x = shifted_copy_decompose(p, vid * V, c);
  int32_t off = shifted_copy_row_offset(p, c);
  // U is the input's alignment, so with V > 1 the units are loaded one by
  // one; the store is still one aligned vector.
  VecT v;
#pragma unroll
  for (int i = 0; i < V; ++i) {
    if (kWrap && x == p.size[0].divisor) {
      x = 0;
      shifted_copy_next_row(p, vid * V + i, c);
      off = shifted_copy_row_offset(p, c);
    }
    v[i] = in[off + shifted_copy_src(p, 0, x) * p.stride[0]];
    ++x;
  }
  reinterpret_cast<VecT*>(out)[vid] = v;
}

namespace {

template <int U, int V, bool kWrap>
void launch_shifted_copy(
    const Tensor& input,
    Tensor& output,
    const ShiftedCopyParams& p) {
  using T = OpaqueType<U>;
  constexpr auto kfn = shifted_copy_kernel<U, V, kWrap>;
  // Queried once per instantiation: the query costs microseconds per call.
  static const int64_t wg = std::min<int64_t>(
      kShiftedCopyGroupSize, at::xpu::getKernelMaxWorkGroupSize<kfn>());
  const int64_t groups = ceil_div<int64_t>(p.nvec, wg);
  sycl_kernel_submit<kfn>(
      sycl::range<1>(groups * wg),
      sycl::range<1>(wg),
      getCurrentXPUStream(),
      0,
      static_cast<const T*>(input.const_data_ptr()),
      static_cast<T*>(output.mutable_data_ptr()),
      p);
}

// Returns the contiguous out[c] = in[(c + shift) mod size], `shift[d]` in
// [0, size(d)), or an undefined tensor if the shape is unsupported. Support
// is decided before the output is allocated.
Tensor shifted_copy(const Tensor& input, IntArrayRef shift) {
  const int64_t ndim = input.dim();
  // Also covers the output: same numel, contiguous.
  if (ndim == 0 || !canUse32BitIndexMath(input)) {
    return Tensor();
  }

  // Walk the contiguous output's dims innermost first. A dim is merged into
  // the inner one when that is not shifted and the input is contiguous across
  // both; shifting the merged dim by shift * inner size is the same.
  int64_t size[kShiftedCopyMaxDims], stride[kShiftedCopyMaxDims],
      sh[kShiftedCopyMaxDims];
  int nd = 0;
  for (int64_t d = ndim - 1; d >= 0; --d) {
    const int64_t n = input.size(d);
    if (n == 1) {
      continue;
    }
    if (nd > 0 && sh[nd - 1] == 0 &&
        input.stride(d) == stride[nd - 1] * size[nd - 1]) {
      sh[nd - 1] = shift[d] * size[nd - 1];
      size[nd - 1] *= n;
      continue;
    }
    if (nd == kShiftedCopyMaxDims) {
      return Tensor();
    }
    size[nd] = n;
    stride[nd] = input.stride(d);
    sh[nd] = shift[d];
    ++nd;
  }
  if (nd == 0) {
    size[0] = stride[0] = 1;
    sh[0] = 0;
    nd = 1;
  }

  Tensor output = at::empty_like(input, LEGACY_CONTIGUOUS_MEMORY_FORMAT);
  // Unit: the largest power of two (<= 16 bytes) dividing every byte offset
  // the kernel forms, so it moves U-byte units instead of elements. Needs a
  // contiguous inner dim.
  const int64_t es = output.element_size();
  const auto in_addr =
      static_cast<int64_t>(reinterpret_cast<uintptr_t>(input.const_data_ptr()));
  const auto out_addr = static_cast<int64_t>(
      reinterpret_cast<uintptr_t>(output.const_data_ptr()));
  int64_t u = es;
  if (stride[0] == 1) {
    int64_t bits = 16 | in_addr | out_addr | size[0] * es | sh[0] * es;
    for (int d = 1; d < nd; ++d) {
      bits |= stride[d] * es;
    }
    u = bits & -bits;
    const int64_t k = u / es;
    size[0] /= k;
    sh[0] /= k;
    for (int d = 1; d < nd; ++d) {
      stride[d] /= k;
    }
  }
  // Store width: one unit if it is at least 8 bytes, else 16 or 8 bytes that
  // end on output row boundaries, else 16 bytes running across rows.
  const int64_t total_bytes = output.numel() * es;
  int64_t vec_bytes = u;
  bool wrap = false;
  if (u < 8) {
    for (const int64_t b : {16, 8}) {
      if (size[0] * u % b == 0 && out_addr % b == 0) {
        vec_bytes = b;
        break;
      }
    }
    if (vec_bytes == u && total_bytes % 16 == 0 && out_addr % 16 == 0) {
      vec_bytes = 16;
      wrap = true;
    }
  }
  const int64_t v = vec_bytes / u;

  ShiftedCopyParams p;
  p.ndim = nd;
  p.nvec = static_cast<uint32_t>(total_bytes / vec_bytes);
  for (int d = 0; d < nd; ++d) {
    p.size[d] = at::detail::IntDivider<uint32_t>(size[d]);
    p.shift[d] = static_cast<int32_t>(sh[d]);
    p.stride[d] = static_cast<int32_t>(stride[d]);
  }

#define SHIFTED_COPY_CASE(U, V)                            \
  case U * 32 + V:                                         \
    if constexpr (V > 1) {                                 \
      if (wrap) {                                          \
        launch_shifted_copy<U, V, true>(input, output, p); \
        return output;                                     \
      }                                                    \
    }                                                      \
    launch_shifted_copy<U, V, false>(input, output, p);    \
    return output;
  switch (u * 32 + v) {
    SHIFTED_COPY_CASE(1, 1)
    SHIFTED_COPY_CASE(1, 8)
    SHIFTED_COPY_CASE(1, 16)
    SHIFTED_COPY_CASE(2, 1)
    SHIFTED_COPY_CASE(2, 4)
    SHIFTED_COPY_CASE(2, 8)
    SHIFTED_COPY_CASE(4, 1)
    SHIFTED_COPY_CASE(4, 2)
    SHIFTED_COPY_CASE(4, 4)
    SHIFTED_COPY_CASE(8, 1)
    SHIFTED_COPY_CASE(16, 1)
  }
#undef SHIFTED_COPY_CASE
  TORCH_INTERNAL_ASSERT(false, "shifted_copy: unexpected unit ", u, ", ", v);
}

} // namespace

Tensor roll_kernel(const Tensor& input, IntArrayRef shifts, IntArrayRef dims) {
  // Rolling dim d by `shift` reads input coordinate (i - shift) mod size.
  c10::SmallVector<int64_t, kShiftedCopyMaxDims> start(input.dim(), 0);
  for (const auto i : c10::irange(dims.size())) {
    const int64_t d = maybe_wrap_dim(dims[i], input.dim());
    const int64_t n = input.size(d);
    start[d] = ((start[d] - shifts[i]) % n + n) % n;
  }
  return shifted_copy(input, start);
}

} // namespace at::native::xpu
