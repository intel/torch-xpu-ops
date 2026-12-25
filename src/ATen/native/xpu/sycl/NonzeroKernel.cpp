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
#include <ATen/ceil_div.h>
#include <ATen/core/Tensor.h>
#include <ATen/native/xpu/sycl/IntegerDivider.h>
#include <ATen/native/xpu/sycl/KernelUtils.h>
#include <ATen/native/xpu/sycl/MemoryAccessUtils.h>
#include <ATen/xpu/XPUContext.h>

#include <comm/Memory.h>
#include <comm/SYCLHelpers.h>
#include <comm/TensorInfo.h>

#include <ATen/native/xpu/sycl/NonzeroKernel.h>
#include <ATen/xpu/EmptyTensor.h>

namespace at::native::xpu {

// Count nonzeros per segment, then each work-group writes the coordinates of
// its segment at the offset given by the counts before it. nonzero reads the
// total back to size the output; nonzero_static pads with fill_value instead.

constexpr int NONZERO_SG_SIZE = 32;
// Elements per work-item per tile.
constexpr int NONZERO_ITEMS = 16;
constexpr int NONZERO_CHUNK = NONZERO_SG_SIZE * NONZERO_ITEMS;

template <typename T>
inline bool nonzero_is_nonzero(T v) {
  return v != T(0);
}

// Bitmask of nonzero elements among data[i, i + V), clipped to end.
template <typename T, int V>
inline uint32_t nonzero_mask(const T* data, int64_t i, int64_t end) {
  uint32_t bits = 0;
  if (i + V <= end) {
    auto v = *reinterpret_cast<const memory::aligned_vector<T, V>*>(data + i);
#pragma unroll
    for (int j = 0; j < V; j++) {
      bits |= uint32_t(nonzero_is_nonzero(v[j])) << j;
    }
  } else {
    for (int j = 0; j < V && i + j < end; j++) {
      bits |= uint32_t(nonzero_is_nonzero(data[i + j])) << j;
    }
  }
  return bits;
}

// Coordinate d of output row `slot` goes to out[slot * slot_stride + d *
// dim_stride].
struct NonzeroIndexer {
  int num_dim;
  bool use_32bit;
  int64_t slot_stride;
  int64_t dim_stride;
  at::detail::IntDivider<uint32_t> div[XPU_MAX_TENSORINFO_DIMS];
  int64_t sizes[XPU_MAX_TENSORINFO_DIMS];

  inline void store(int64_t* out, int64_t slot, int64_t i) const {
    if (num_dim == 1) {
      out[slot] = i;
      return;
    }
    int64_t* row = out + slot * slot_stride;
    if (use_32bit) {
      uint32_t q = static_cast<uint32_t>(i);
      for (int d = num_dim - 1; d > 0; d--) {
        auto dm = div[d].divmod(q);
        row[d * dim_stride] = dm.mod;
        q = dm.div;
      }
      row[0] = q;
    } else {
      for (int d = num_dim - 1; d > 0; d--) {
        row[d * dim_stride] = i % sizes[d];
        i /= sizes[d];
      }
      row[0] = i;
    }
  }
};

template <typename T, int V>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void nonzero_count_kernel_impl(
    const T* data,
    int64_t N,
    int64_t seg_size,
    int64_t* counts) {
  auto item = syclext::this_work_item::get_nd_item<1>();
  const int64_t group_id = item.get_group_linear_id();
  const int64_t local_id = item.get_local_linear_id();
  const int64_t wg_size = item.get_local_range(0);
  const int64_t begin = group_id * seg_size;
  const int64_t end = std::min(begin + seg_size, N);

  int count = 0;
  int64_t i = begin + local_id * V;
  for (; i + V <= end; i += wg_size * V) {
    auto v = *reinterpret_cast<const memory::aligned_vector<T, V>*>(data + i);
#pragma unroll
    for (int j = 0; j < V; j++) {
      count += nonzero_is_nonzero(v[j]) ? 1 : 0;
    }
  }
  for (; i < end; i++) {
    count += nonzero_is_nonzero(data[i]) ? 1 : 0;
  }
  const int64_t total = sycl::reduce_over_group(
      item.get_group(), int64_t(count), sycl::plus<int64_t>());
  if (local_id == 0) {
    counts[group_id] = total;
  }
}

// Coordinates are staged in SLM so the global stores are contiguous.
template <typename T, int V>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::sub_group_size<NONZERO_SG_SIZE>))
void nonzero_write_kernel_impl(
    const T* data,
    int64_t N,
    int64_t seg_size,
    const int64_t* counts,
    int64_t counts_per_group,
    int64_t num_counts,
    int64_t* out,
    int64_t size,
    bool fill,
    int64_t fill_value,
    NonzeroIndexer indexer) {
  constexpr int SG = NONZERO_SG_SIZE;
  constexpr int R = NONZERO_ITEMS / V;
  auto item = syclext::this_work_item::get_nd_item<1>();
  auto group = item.get_group();
  auto sg = item.get_sub_group();
  const int64_t group_id = item.get_group_linear_id();
  const int64_t local_id = item.get_local_linear_id();
  const int64_t wg_size = item.get_local_range(0);
  const int lane = sg.get_local_linear_id();
  const int sg_id = sg.get_group_linear_id();
  const int num_sg = sg.get_group_linear_range();

  // num_counts <= wg_size.
  const int64_t c = local_id < num_counts ? counts[local_id] : 0;
  int64_t offset = sycl::reduce_over_group(
      group,
      local_id < group_id * counts_per_group ? c : int64_t(0),
      sycl::plus<int64_t>());
  if (fill) {
    const int64_t total =
        sycl::reduce_over_group(group, c, sycl::plus<int64_t>());
    const int64_t n = size * indexer.num_dim;
    for (int64_t k = std::min(total, size) * indexer.num_dim +
             item.get_global_linear_id();
         k < n;
         k += item.get_global_range(0)) {
      out[k] = fill_value;
    }
  }
  if (offset >= size) {
    return;
  }

  char* slm = static_cast<char*>(syclexp::get_work_group_scratch_memory());
  int* sg_counts = reinterpret_cast<int*>(slm);
  uint16_t* staged =
      reinterpret_cast<uint16_t*>(slm + 2 * num_sg * sizeof(int)) +
      sg_id * NONZERO_CHUNK;

  const int64_t begin = group_id * seg_size;
  const int64_t end = std::min(begin + seg_size, N);
  int buf = 0;
  for (int64_t tile = begin; tile < end; tile += wg_size * NONZERO_ITEMS) {
    const int64_t chunk = tile + int64_t(sg_id) * NONZERO_CHUNK;
    uint32_t bits[R];
    int count = 0;
#pragma unroll
    for (int r = 0; r < R; r++) {
      bits[r] = nonzero_mask<T, V>(data, chunk + r * SG * V + lane * V, end);
      count += sycl::popcount(bits[r]);
    }
    count = sycl::reduce_over_group(sg, count, sycl::plus<int>());
    int* cur = sg_counts + buf * num_sg;
    if (lane == 0) {
      cur[sg_id] = count;
    }
    sycl::group_barrier(group);

    const int x = lane < num_sg ? cur[lane] : 0;
    const int tile_count = sycl::reduce_over_group(sg, x, sycl::plus<int>());
    const int sg_offset =
        sycl::reduce_over_group(sg, lane < sg_id ? x : 0, sycl::plus<int>());

    int pos = 0;
#pragma unroll
    for (int r = 0; r < R; r++) {
      const int cr = sycl::popcount(bits[r]);
      int p = pos + sycl::exclusive_scan_over_group(sg, cr, sycl::plus<int>());
      pos += sycl::reduce_over_group(sg, cr, sycl::plus<int>());
      uint32_t b = bits[r];
      while (b) {
        const int j = sycl::ctz(b);
        b &= b - 1;
        staged[p++] = static_cast<uint16_t>(r * SG * V + lane * V + j);
      }
    }
    sycl::group_barrier(sg);
    const int64_t sg_slot = offset + sg_offset;
    for (int k = lane; k < pos; k += SG) {
      const int64_t slot = sg_slot + k;
      if (slot < size) {
        indexer.store(out, slot, chunk + staged[k]);
      }
    }
    sycl::group_barrier(sg);

    offset += tile_count;
    buf ^= 1;
    if (offset >= size) {
      break;
    }
  }
}

// Pads out[min(total, size) * num_dim, n) with 32-byte stores.
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void nonzero_static_fill_kernel_impl(
    const int64_t* counts,
    int64_t num_counts,
    int64_t* out,
    int64_t size,
    int64_t num_dim,
    int64_t fill_value) {
  constexpr int FV = 4;
  using vec_t = memory::aligned_vector<int64_t, FV>;
  auto item = syclext::this_work_item::get_nd_item<1>();
  const int64_t local_id = item.get_local_linear_id();
  int64_t c = 0;
  for (int64_t k = local_id; k < num_counts; k += item.get_local_range(0)) {
    c += counts[k];
  }
  const int64_t total =
      sycl::reduce_over_group(item.get_group(), c, sycl::plus<int64_t>());
  const int64_t n = size * num_dim;
  const int64_t start = std::min(total, size) * num_dim;
  // [a0, a1) is the 32-byte aligned middle.
  const int64_t mis = (reinterpret_cast<uintptr_t>(out) / sizeof(int64_t)) % FV;
  const int64_t a0 = std::min(n, start + (FV - (start + mis) % FV) % FV);
  const int64_t a1 = std::max(a0, n - (n + mis) % FV);
  const int64_t gid = item.get_global_linear_id();
  const int64_t stride = item.get_global_range(0);
  if (gid < a0 - start) {
    out[start + gid] = fill_value;
  }
  if (gid < n - a1) {
    out[a1 + gid] = fill_value;
  }
  vec_t v;
#pragma unroll
  for (int j = 0; j < FV; j++) {
    v[j] = fill_value;
  }
  for (int64_t k = a0 + gid * FV; k < a1; k += stride * FV) {
    *reinterpret_cast<vec_t*>(out + k) = v;
  }
}

// One segment per write work-group; each segment is counted by `split` count
// work-groups.
struct NonzeroPlan {
  int64_t wg_size;
  int64_t seg_size;
  int64_t num_groups;
  int64_t split;
};

template <typename T, int V>
NonzeroPlan nonzero_plan(int64_t N) {
  constexpr int SG = NONZERO_SG_SIZE;
  // The write kernel reads one sub-group count per lane: wg <= SG * SG.
  int64_t wg_size = std::min<int64_t>(
      {static_cast<int64_t>(at::xpu::getKernelMaxWorkGroupSize<
                            nonzero_count_kernel_impl<T, V>>()),
       static_cast<int64_t>(at::xpu::getKernelMaxWorkGroupSize<
                            nonzero_write_kernel_impl<T, V>>()),
       int64_t(SG) * SG});
  wg_size = wg_size / SG * SG;
  const int64_t tile_size = wg_size * NONZERO_ITEMS;
  // Every write work-group reads all counts: num_groups <= wg_size.
  const int64_t max_groups =
      std::min(xpuKernelLoopGroupRange(N, wg_size), wg_size);
  const int64_t tiles_per_group =
      at::ceil_div(at::ceil_div(N, tile_size), max_groups);
  const int64_t seg_size = tiles_per_group * tile_size;
  const int64_t num_groups = at::ceil_div(N, seg_size);

  // Split large segments over more count work-groups.
  int64_t split = 1;
  while (split < NONZERO_ITEMS && seg_size / (split * 2) >= (1 << 18) &&
         num_groups * split * 2 <= wg_size) {
    split *= 2;
  }
  return {wg_size, seg_size, num_groups, split};
}

template <typename T, int V>
Tensor nonzero_count(
    const T* data,
    int64_t N,
    const NonzeroPlan& plan,
    const TensorOptions& options) {
  Tensor counts = at::empty({plan.num_groups * plan.split}, options);
  sycl_kernel_submit<nonzero_count_kernel_impl<T, V>>(
      counts.numel() * plan.wg_size,
      plan.wg_size,
      getCurrentXPUStream().queue(),
      0,
      data,
      N,
      plan.seg_size / plan.split,
      counts.data_ptr<int64_t>());
  return counts;
}

template <typename T, int V>
void nonzero_write(
    const T* data,
    int64_t N,
    IntArrayRef shape,
    const NonzeroPlan& plan,
    const Tensor& counts,
    int64_t* out,
    int64_t size,
    int64_t slot_stride,
    int64_t dim_stride,
    bool fill,
    int64_t fill_value) {
  constexpr int SG = NONZERO_SG_SIZE;
  NonzeroIndexer indexer;
  indexer.num_dim = shape.size();
  indexer.use_32bit = N <= std::numeric_limits<int32_t>::max();
  indexer.slot_stride = slot_stride;
  indexer.dim_stride = dim_stride;
  for (int64_t d = 0; d < indexer.num_dim; d++) {
    indexer.sizes[d] = shape[d];
    if (indexer.use_32bit) {
      indexer.div[d] =
          at::detail::IntDivider<uint32_t>(static_cast<uint32_t>(shape[d]));
    }
  }
  const int64_t slm_bytes = 2 * (plan.wg_size / SG) * sizeof(int) +
      plan.wg_size * NONZERO_ITEMS * sizeof(uint16_t);
  sycl_kernel_submit<nonzero_write_kernel_impl<T, V>>(
      plan.num_groups * plan.wg_size,
      plan.wg_size,
      getCurrentXPUStream().queue(),
      slm_bytes,
      data,
      N,
      plan.seg_size,
      counts.const_data_ptr<int64_t>(),
      plan.split,
      counts.numel(),
      out,
      size,
      fill,
      fill_value,
      indexer);
}

// out is a contiguous {size, dim} tensor.
template <typename T, int V>
void nonzero_static_launch(
    const T* data,
    int64_t N,
    IntArrayRef shape,
    int64_t size,
    int64_t fill_value,
    Tensor& out) {
  const int64_t num_dim = shape.size();
  int64_t* out_ptr = out.data_ptr<int64_t>();
  const NonzeroPlan plan = nonzero_plan<T, V>(N);
  Tensor counts = nonzero_count<T, V>(data, N, plan, out.options());

  // Large pad regions get a separate fill kernel.
  const bool fill_in_write = size * num_dim <= (int64_t(1) << 22);
  nonzero_write<T, V>(
      data,
      N,
      shape,
      plan,
      counts,
      out_ptr,
      size,
      num_dim,
      1,
      fill_in_write,
      fill_value);

  if (!fill_in_write) {
    const int64_t fill_wg_size =
        at::xpu::getKernelMaxWorkGroupSize<nonzero_static_fill_kernel_impl>();
    // ~1M work-items in flight.
    const int64_t fill_groups = std::min<int64_t>(
        at::ceil_div(int64_t(1) << 20, fill_wg_size),
        at::ceil_div(at::ceil_div(size * num_dim, int64_t(4)), fill_wg_size));
    sycl_kernel_submit<nonzero_static_fill_kernel_impl>(
        fill_groups * fill_wg_size,
        fill_wg_size,
        getCurrentXPUStream().queue(),
        0,
        counts.const_data_ptr<int64_t>(),
        counts.numel(),
        out_ptr,
        size,
        num_dim,
        fill_value);
  }
}

// The output is {nnz, dim} with strides {1, nnz}, as on CUDA.
template <typename T, int V>
void nonzero_launch(const T* data, int64_t N, IntArrayRef shape, Tensor& out) {
  const int64_t num_dim = shape.size();
  const NonzeroPlan plan = nonzero_plan<T, V>(N);
  Tensor counts = nonzero_count<T, V>(data, N, plan, out.options());

  std::vector<int64_t> counts_h(counts.numel());
  ::xpu::sycl::memcpyDeviceToHost(
      counts_h.data(),
      counts.const_data_ptr<int64_t>(),
      counts_h.size() * sizeof(int64_t),
      /* async */ false,
      /* hctx */ nullptr);
  int64_t nnz = 0;
  for (int64_t c : counts_h) {
    nnz += c;
  }

  const bool need_to_copy = out.dim() == 2 && out.sizes()[0] == nnz &&
      out.sizes()[1] == num_dim && !out.t().is_contiguous();
  Tensor out_ = need_to_copy
      ? Tensor(at::detail::empty_xpu({num_dim, nnz}, out.options()))
      : out.resize_({num_dim, nnz});
  if (nnz > 0 && num_dim > 0) {
    nonzero_write<T, V>(
        data,
        N,
        shape,
        plan,
        counts,
        out_.data_ptr<int64_t>(),
        nnz,
        1,
        nnz,
        false,
        0);
  }
  if (need_to_copy) {
    out.copy_(out_.t());
  } else {
    out.set_(out_.t());
  }
}

// is_static: nonzero_static with `size` and `fill_value`; otherwise nonzero.
template <typename scalar_t>
void nonzero_template(
    const Tensor& self_,
    bool is_static,
    int64_t size,
    int64_t fill_value,
    Tensor& out) {
  // bool is read as bytes so that any nonzero byte counts as true.
  using T =
      std::conditional_t<std::is_same_v<scalar_t, bool>, uint8_t, scalar_t>;
  constexpr int V = 16 / sizeof(T);
  Tensor self = self_.contiguous();
  const T* data = reinterpret_cast<const T*>(self.const_data_ptr<scalar_t>());
  const int64_t N = self.numel();
  if (reinterpret_cast<uintptr_t>(data) % (V * sizeof(T)) == 0) {
    if (is_static) {
      nonzero_static_launch<T, V>(data, N, self.sizes(), size, fill_value, out);
    } else {
      nonzero_launch<T, V>(data, N, self.sizes(), out);
    }
  } else {
    if (is_static) {
      nonzero_static_launch<T, 1>(data, N, self.sizes(), size, fill_value, out);
    } else {
      nonzero_launch<T, 1>(data, N, self.sizes(), out);
    }
  }
}

void nonzero_static_kernel(
    const Tensor& self,
    int64_t size,
    int64_t fill_value,
    Tensor& out) {
  // Requires numel > 0, dim > 0, size > 0 and a contiguous {size, dim} out.
  AT_DISPATCH_V2(
      self.scalar_type(),
      "nonzero_static_xpu",
      AT_WRAP([&] {
        nonzero_template<scalar_t>(self, true, size, fill_value, out);
      }),
      AT_EXPAND(AT_ALL_TYPES_AND_COMPLEX),
      kComplexHalf,
      kBComplex32,
      kBool,
      kBFloat16,
      kHalf);
}

void nonzero_kernel(const Tensor& self, Tensor& out) {
  // Requires numel > 0.
  AT_DISPATCH_V2(
      self.scalar_type(),
      "nonzero_xpu",
      AT_WRAP([&] { nonzero_template<scalar_t>(self, false, 0, 0, out); }),
      AT_EXPAND(AT_ALL_TYPES_AND_COMPLEX),
      kComplexHalf,
      kBComplex32,
      kBool,
      kBFloat16,
      kHalf);
}

} // namespace at::native::xpu
