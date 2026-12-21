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
#include <ATen/native/xpu/sycl/Reduce.h>
#include <ATen/xpu/XPUContext.h>

#include <ATen/native/xpu/sycl/pstl/PSTLFunctions.h>
#include <comm/Memory.h>
#include <comm/SYCLHelpers.h>
#include <comm/TensorInfo.h>

#include <ATen/native/xpu/sycl/NonzeroKernel.h>
#include <ATen/xpu/EmptyTensor.h>

namespace at::native::xpu {

// 0/1 int64 mask: global_mask[i] = 1 iff data[i] != 0.
// For bool, use volatile int to prevent the compiler from eliminating the load.
template <typename scalar_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void is_nonzero_kernel_impl(
    const scalar_t* data_ptr,
    int64_t* global_mask_ptr,
    int64_t valid_length) {
  auto item = syclext::this_work_item::get_nd_item<1>();
  const auto item_id = item.get_global_linear_id();
  if (item_id >= static_cast<size_t>(valid_length)) {
    return;
  }

  if constexpr (std::is_same_v<scalar_t, bool>) {
    volatile int in = static_cast<int>(data_ptr[item_id]);
    global_mask_ptr[item_id] = static_cast<int64_t>(in != 0);
  } else {
    global_mask_ptr[item_id] =
        static_cast<int64_t>(data_ptr[item_id] != scalar_t(0));
  }
}

// Work-group-level reduction: counts nonzeros in [data, data+N).
// Each work-group writes its partial count to partial_sums[group_id].
template <typename scalar_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void count_nonzeros_kernel_impl(
    const scalar_t* data,
    int64_t N,
    int64_t* partial_sums,
    int64_t wg_size) {
  auto item = syclext::this_work_item::get_nd_item<1>();
  const auto local_id = item.get_local_linear_id();
  const auto global_id = item.get_global_linear_id();

  int64_t* local_buf =
      static_cast<int64_t*>(syclexp::get_work_group_scratch_memory());

  if constexpr (std::is_same_v<scalar_t, bool>) {
    int64_t val = 0;
    if (global_id < static_cast<size_t>(N)) {
      volatile int in = static_cast<int>(data[global_id]);
      val = static_cast<int64_t>(in != 0);
    }
    local_buf[local_id] = val;
  } else {
    local_buf[local_id] = static_cast<int64_t>(
        global_id < static_cast<size_t>(N) && data[global_id] != scalar_t(0));
  }
  sycl::group_barrier(item.get_group());

  for (int64_t stride = wg_size / 2; stride > 0; stride >>= 1) {
    if (local_id < static_cast<size_t>(stride))
      local_buf[local_id] += local_buf[local_id + stride];
    sycl::group_barrier(item.get_group());
  }

  if (local_id == 0)
    partial_sums[item.get_group_linear_id()] = local_buf[0];
}

struct DivisorSizes {
  int64_t divisor[XPU_MAX_TENSORINFO_DIMS];
  int64_t sizes[XPU_MAX_TENSORINFO_DIMS];
};

// For each nonzero element, converts its flat index to per-dimension indices
// and writes them directly into the output buffer (layout: dim-major, i.e.
// out_ptr[d * num_nonzeros + slot]).
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void scatter_to_out_kernel_impl(
    const int64_t* global_mask_ptr,
    const int64_t* target_pos_ptr,
    int64_t* out_ptr,
    int64_t valid_length,
    int64_t chunk_start,
    int64_t global_offset,
    int64_t num_nonzeros,
    int64_t num_dim,
    DivisorSizes divisor_sizes) {
  auto item = syclext::this_work_item::get_nd_item<1>();
  const auto item_id = item.get_global_linear_id();
  if (item_id >= static_cast<size_t>(valid_length)) {
    return;
  }
  if (global_mask_ptr[item_id] != 0) {
    // target_pos is the inclusive prefix sum of global_mask, so
    // target_pos[i]-1 is this element's rank among nonzeros in the chunk.
    // global_offset shifts it to the correct position in the full output.
    const int64_t slot = global_offset + target_pos_ptr[item_id] - 1;
    const int64_t flat_idx = chunk_start + static_cast<int64_t>(item_id);
    for (int64_t d = 0; d < num_dim; d++) {
      out_ptr[d * num_nonzeros + slot] =
          flat_idx / divisor_sizes.divisor[d] % divisor_sizes.sizes[d];
    }
  }
}

// Predicate for pstl::copy_if: returns true if self_begin_[x] != 0.
template <typename scalar_t>
struct CopyIfFunc {
  bool operator()(int64_t x) const {
    if constexpr (std::is_same_v<scalar_t, bool>) {
      volatile int in = static_cast<int>(self_begin_[x]);
      return in != 0;
    } else {
      return self_begin_[x] != scalar_t(0);
    }
  }
  CopyIfFunc(const scalar_t* self_begin) : self_begin_(self_begin) {}

 private:
  const scalar_t* self_begin_;
};

// Converts flat nonzero indices to per-dimension coordinates.
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void flatten_idx_to_real_idx_kernel_impl(
    int64_t N,
    const int64_t num_nonzeros,
    int64_t* out_begin,
    int64_t* idx_flat_begin,
    DivisorSizes divisor_sizes) {
  sycl::nd_item<1> item = syclext::this_work_item::get_nd_item<1>();
  auto global_id = item.get_global_linear_id();

  if (global_id < static_cast<size_t>(N)) {
    auto* divisor = divisor_sizes.divisor;
    auto* sizes = divisor_sizes.sizes;
    auto dim = global_id / num_nonzeros;
    auto index = global_id % num_nonzeros;

    out_begin[global_id] = (idx_flat_begin[index] / divisor[dim]) % sizes[dim];
  }
}

template <typename scalar_t>
void nonzero_template(const Tensor& self_, Tensor& out) {
  Tensor self = self_.contiguous();

  const int64_t num_dim = self.dim();
  const int64_t N = self.numel();
  const scalar_t* self_data = self.const_data_ptr<scalar_t>();
  auto long_options = out.options().dtype(at::kLong).memory_format(
      LEGACY_CONTIGUOUS_MEMORY_FORMAT);

  // Threshold below which the single-pass copy_if approach is used.
  // For N <= scatter_chunk_size the O(N) scratch allocation is acceptable
  // and avoids the overhead of the two-pass chunked algorithm.
  const int64_t scatter_chunk_size = int64_t(1) << 25;

  if (N <= scatter_chunk_size) {
    // ---- Fast path: single-pass via pstl::copy_if ----
    Tensor idx_flat = at::empty({N}, long_options);
    int64_t* idx_flat_begin = idx_flat.data_ptr<int64_t>();
    int64_t* range_begin = nullptr;

    CopyIfFunc<scalar_t> f(self_data);
    auto idx_flat_end =
        pstl::copy_if<int64_t>(range_begin, range_begin + N, idx_flat_begin, f);
    auto num_nonzeros = std::distance(idx_flat_begin, idx_flat_end);

    bool need_to_copy = out.dim() == 2 && out.sizes()[0] == num_nonzeros &&
        out.sizes()[1] == num_dim && !out.t().is_contiguous();
    Tensor out_ = need_to_copy
        ? Tensor(at::detail::empty_xpu({num_dim, num_nonzeros}, out.options()))
        : out.resize_({num_dim, num_nonzeros});

    if (num_nonzeros > 0 && num_dim > 0) {
      int64_t* out_begin = out_.data_ptr<int64_t>();

      // preload sizes tensor for index calculation
      DivisorSizes divisor_sizes;
      divisor_sizes.sizes[num_dim - 1] = self.size(num_dim - 1);
      divisor_sizes.divisor[num_dim - 1] = 1;
      for (auto d = num_dim - 2; d >= 0; d--) {
        divisor_sizes.sizes[d] = self.size(d);
        divisor_sizes.divisor[d] =
            divisor_sizes.sizes[d + 1] * divisor_sizes.divisor[d + 1];
      }

      const int64_t total = num_nonzeros * num_dim;

      const auto wg_sz = std::min<int64_t>(
          at::xpu::getKernelMaxWorkGroupSize<
              flatten_idx_to_real_idx_kernel_impl>(),
          total);
      const auto num_wg = at::ceil_div(total, wg_sz);

      sycl_kernel_submit<flatten_idx_to_real_idx_kernel_impl>(
          wg_sz * num_wg,
          wg_sz,
          getCurrentXPUStream(),
          0,
          total,
          num_nonzeros,
          out_begin,
          idx_flat_begin,
          divisor_sizes);
    }

    if (need_to_copy) {
      out.copy_(out_.t());
    } else {
      out.set_(out_.t());
    }
    return;
  }

  // ---- Memory-efficient path: chunked two-pass (for large tensors) ----
  const int64_t num_chunks = at::ceil_div(N, scatter_chunk_size);

  // ---- Pass 1: count nonzeros per chunk via work-group reduction ----
  // The count reduction halves the work-group, so it must be a power of two.
  const int64_t count_wg_size =
      last_pow2(at::xpu::getKernelMaxWorkGroupSize<
                count_nonzeros_kernel_impl<scalar_t>>());

  // Pre-allocate a single device buffer wide enough to hold every WG's partial
  // sum for every chunk. All count kernels are enqueued without blocking so
  // only one device to host transfer is needed at the end.
  const int64_t max_wgs_per_chunk =
      at::ceil_div(scatter_chunk_size, count_wg_size);
  Tensor all_partial_sums =
      at::empty({num_chunks * max_wgs_per_chunk}, long_options);
  int64_t* all_partial_sums_ptr = all_partial_sums.data_ptr<int64_t>();

  std::vector<int64_t> chunk_wgs(num_chunks);

  for (int64_t ci = 0; ci < num_chunks; ci++) {
    const int64_t start = ci * scatter_chunk_size;
    const int64_t this_chunk = std::min(scatter_chunk_size, N - start);
    const int64_t num_wgs = at::ceil_div(this_chunk, count_wg_size);
    chunk_wgs[ci] = num_wgs;

    sycl_kernel_submit<count_nonzeros_kernel_impl<scalar_t>>(
        num_wgs * count_wg_size,
        count_wg_size,
        getCurrentXPUStream(),
        count_wg_size * sizeof(int64_t),
        self_data + start,
        this_chunk,
        all_partial_sums_ptr + ci * max_wgs_per_chunk,
        count_wg_size);
  }

  // Single device to host sync: retrieve all partial sums at once.
  const int64_t total_partial_sums = num_chunks * max_wgs_per_chunk;
  std::vector<int64_t> psums(total_partial_sums);
  ::xpu::sycl::memcpyDeviceToHost(
      psums.data(),
      all_partial_sums_ptr,
      total_partial_sums * sizeof(int64_t),
      /* async */ false,
      /* hctx */ nullptr);

  std::vector<int64_t> chunk_counts(num_chunks);
  std::vector<int64_t> chunk_offsets(num_chunks);
  int64_t num_nonzeros = 0;

  for (int64_t ci = 0; ci < num_chunks; ci++) {
    chunk_offsets[ci] = num_nonzeros;
    const int64_t* row = psums.data() + ci * max_wgs_per_chunk;
    int64_t count = 0;
    for (int64_t wi = 0; wi < chunk_wgs[ci]; wi++)
      count += row[wi];
    chunk_counts[ci] = count;
    num_nonzeros += count;
  }

  // ---- Allocate output (dim-major layout: {num_dim, num_nonzeros}) ----
  bool need_to_copy = out.dim() == 2 && out.sizes()[0] == num_nonzeros &&
      out.sizes()[1] == num_dim && !out.t().is_contiguous();
  Tensor out_ = need_to_copy
      ? Tensor(at::detail::empty_xpu({num_dim, num_nonzeros}, out.options()))
      : out.resize_({num_dim, num_nonzeros});

  // Precompute per-dimension sizes and divisors for flat-to-multi-dim
  // conversion.
  DivisorSizes divisor_sizes;
  if (num_dim > 0) {
    divisor_sizes.sizes[num_dim - 1] = self.size(num_dim - 1);
    divisor_sizes.divisor[num_dim - 1] = 1;
    for (auto d = num_dim - 2; d >= 0; d--) {
      divisor_sizes.sizes[d] = self.size(d);
      divisor_sizes.divisor[d] =
          divisor_sizes.sizes[d + 1] * divisor_sizes.divisor[d + 1];
    }
  }

  // ---- Pass 2: scatter per-dim indices into the output tensor ----
  // global_mask and target_pos are reusable scratch buffers capped at
  // actual_chunk_size so small tensors don't pay the full 256 MB each.
  const int64_t actual_chunk_size = std::min(scatter_chunk_size, N);
  Tensor global_mask = at::empty({actual_chunk_size}, long_options);
  Tensor target_pos = at::empty({actual_chunk_size}, long_options);
  int64_t* global_mask_ptr = global_mask.data_ptr<int64_t>();
  int64_t* target_pos_ptr = target_pos.data_ptr<int64_t>();
  int64_t* out_ptr =
      (num_nonzeros > 0 && num_dim > 0) ? out_.data_ptr<int64_t>() : nullptr;

  if (out_ptr != nullptr) {
    const int64_t max_mask_wg_size =
        at::xpu::getKernelMaxWorkGroupSize<is_nonzero_kernel_impl<scalar_t>>();
    const int64_t max_scatter_wg_size =
        at::xpu::getKernelMaxWorkGroupSize<scatter_to_out_kernel_impl>();
    for (int64_t ci = 0; ci < num_chunks; ci++) {
      if (chunk_counts[ci] == 0)
        continue;

      const int64_t start = ci * scatter_chunk_size;
      const int64_t this_chunk = std::min(scatter_chunk_size, N - start);

      // Fill global_mask[0..this_chunk): 1 where element is nonzero, 0
      // elsewhere.

      const int64_t mask_wg_size = std::min(max_mask_wg_size, this_chunk);
      const int64_t num_wgs = at::ceil_div(this_chunk, mask_wg_size);

      sycl_kernel_submit<is_nonzero_kernel_impl<scalar_t>>(
          num_wgs * mask_wg_size,
          mask_wg_size,
          getCurrentXPUStream(),
          0,
          self_data + start,
          global_mask_ptr,
          this_chunk);

      // Inclusive prefix sum of global_mask to target_pos[i] = number of
      // nonzeros in [0..i] of this chunk. Used by
      // scatter_to_out_kernel_impl to compute each nonzero's output slot:
      // slot = global_offset + target_pos[i] - 1.
      pstl::inclusive_scan<int64_t>(
          global_mask_ptr,
          global_mask_ptr + this_chunk,
          target_pos_ptr,
          int64_t(0));

      const int64_t scatter_wg_size = std::min(max_scatter_wg_size, this_chunk);
      const int64_t num_wgs1 = at::ceil_div(this_chunk, scatter_wg_size);

      sycl_kernel_submit<scatter_to_out_kernel_impl>(
          num_wgs1 * scatter_wg_size,
          scatter_wg_size,
          getCurrentXPUStream(),
          0,
          global_mask_ptr,
          target_pos_ptr,
          out_ptr,
          this_chunk,
          start,
          chunk_offsets[ci],
          num_nonzeros,
          num_dim,
          divisor_sizes);
    }
  }

  if (need_to_copy) {
    out.copy_(out_.t());
  } else {
    out.set_(out_.t());
  }
}

// nonzero_static keeps the nonzero count on the device so the host never
// synchronizes: count per segment -> each work-group derives its output offset
// from the counts and writes its coordinates -> pad [count, size) with
// fill_value.

constexpr int NONZERO_STATIC_SG_SIZE = 32;
// Elements per work-item per tile, as ITEMS_PER_THREAD of CUDA's flag_kernel.
constexpr int NONZERO_STATIC_ITEMS = 16;
// Elements of one sub-group per tile.
constexpr int NONZERO_STATIC_CHUNK =
    NONZERO_STATIC_SG_SIZE * NONZERO_STATIC_ITEMS;

template <typename T>
inline bool nonzero_static_is_nonzero(T v) {
  return v != T(0);
}

// Bitmask of nonzero elements among data[i, i + V), clipped to end.
template <typename T, int V>
inline uint32_t nonzero_static_mask(const T* data, int64_t i, int64_t end) {
  uint32_t bits = 0;
  if (i + V <= end) {
    auto v = *reinterpret_cast<const memory::aligned_vector<T, V>*>(data + i);
#pragma unroll
    for (int j = 0; j < V; j++) {
      bits |= uint32_t(nonzero_static_is_nonzero(v[j])) << j;
    }
  } else {
    for (int j = 0; j < V && i + j < end; j++) {
      bits |= uint32_t(nonzero_static_is_nonzero(data[i + j])) << j;
    }
  }
  return bits;
}

struct NonzeroStaticIndexer {
  int num_dim;
  bool use_32bit;
  at::detail::IntDivider<uint32_t> div[XPU_MAX_TENSORINFO_DIMS];
  int64_t sizes[XPU_MAX_TENSORINFO_DIMS];

  inline void store(int64_t* out, int64_t slot, int64_t i) const {
    if (num_dim == 1) {
      out[slot] = i;
      return;
    }
    int64_t* row = out + slot * num_dim;
    if (use_32bit) {
      uint32_t q = static_cast<uint32_t>(i);
      for (int d = num_dim - 1; d > 0; d--) {
        auto dm = div[d].divmod(q);
        row[d] = dm.mod;
        q = dm.div;
      }
      row[0] = q;
    } else {
      for (int d = num_dim - 1; d > 0; d--) {
        row[d] = i % sizes[d];
        i /= sizes[d];
      }
      row[0] = i;
    }
  }
};

template <typename T, int V>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void nonzero_static_count_kernel_impl(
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
      count += nonzero_static_is_nonzero(v[j]) ? 1 : 0;
    }
  }
  for (; i < end; i++) {
    count += nonzero_static_is_nonzero(data[i]) ? 1 : 0;
  }
  const int64_t total = sycl::reduce_over_group(
      item.get_group(), int64_t(count), sycl::plus<int64_t>());
  if (local_id == 0) {
    counts[group_id] = total;
  }
}

// Same tiles as the count kernel. Per tile, each sub-group owns a contiguous
// chunk; sub-group counts are exchanged through SLM (double-buffered, one
// work-group barrier per tile), and coordinates are staged in SLM so the
// global stores are contiguous.
template <typename T, int V>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY(
    (syclexp::sub_group_size<NONZERO_STATIC_SG_SIZE>))
void nonzero_static_write_kernel_impl(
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
    NonzeroStaticIndexer indexer) {
  constexpr int SG = NONZERO_STATIC_SG_SIZE;
  constexpr int R = NONZERO_STATIC_ITEMS / V;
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
  // offset is uniform within the work-group, so the early exits are too.
  if (offset >= size) {
    return;
  }

  char* slm = static_cast<char*>(syclexp::get_work_group_scratch_memory());
  int* sg_counts = reinterpret_cast<int*>(slm);
  uint16_t* staged =
      reinterpret_cast<uint16_t*>(slm + 2 * num_sg * sizeof(int)) +
      sg_id * NONZERO_STATIC_CHUNK;

  const int64_t begin = group_id * seg_size;
  const int64_t end = std::min(begin + seg_size, N);
  int buf = 0;
  for (int64_t tile = begin; tile < end;
       tile += wg_size * NONZERO_STATIC_ITEMS) {
    const int64_t chunk = tile + int64_t(sg_id) * NONZERO_STATIC_CHUNK;
    uint32_t bits[R];
    int count = 0;
#pragma unroll
    for (int r = 0; r < R; r++) {
      bits[r] =
          nonzero_static_mask<T, V>(data, chunk + r * SG * V + lane * V, end);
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

template <typename T, int V>
void nonzero_static_launch(
    const T* data,
    int64_t N,
    IntArrayRef shape,
    int64_t size,
    int64_t fill_value,
    Tensor& out) {
  constexpr int SG = NONZERO_STATIC_SG_SIZE;
  sycl::queue queue = getCurrentXPUStream().queue();
  const int64_t num_dim = shape.size();
  int64_t* out_ptr = out.data_ptr<int64_t>();

  // The write kernel reads one sub-group count per lane: wg <= SG * SG.
  int64_t wg_size = std::min<int64_t>(
      {static_cast<int64_t>(at::xpu::getKernelMaxWorkGroupSize<
                            nonzero_static_count_kernel_impl<T, V>>()),
       static_cast<int64_t>(at::xpu::getKernelMaxWorkGroupSize<
                            nonzero_static_write_kernel_impl<T, V>>()),
       int64_t(SG) * SG});
  wg_size = wg_size / SG * SG;
  const int64_t tile_size = wg_size * NONZERO_STATIC_ITEMS;
  // Every write work-group reads all counts: num_groups <= wg_size.
  const int64_t max_groups =
      std::min(xpuKernelLoopGroupRange(N, wg_size), wg_size);
  const int64_t tiles_per_group =
      at::ceil_div(at::ceil_div(N, tile_size), max_groups);
  const int64_t seg_size = tiles_per_group * tile_size;
  const int64_t num_groups = at::ceil_div(N, seg_size);

  // Large inputs: split each segment over more count work-groups to keep more
  // reads in flight, each still covering at least 256K elements.
  int64_t split = 1;
  while (split < NONZERO_STATIC_ITEMS && seg_size / (split * 2) >= (1 << 18) &&
         num_groups * split * 2 <= wg_size) {
    split *= 2;
  }
  const int64_t num_counts = num_groups * split;
  Tensor counts = at::empty({num_counts}, out.options());
  int64_t* counts_ptr = counts.data_ptr<int64_t>();

  sycl_kernel_submit<nonzero_static_count_kernel_impl<T, V>>(
      num_counts * wg_size,
      wg_size,
      queue,
      0,
      data,
      N,
      seg_size / split,
      counts_ptr);

  NonzeroStaticIndexer indexer;
  indexer.num_dim = num_dim;
  indexer.use_32bit = N <= std::numeric_limits<int32_t>::max();
  for (int64_t d = 0; d < num_dim; d++) {
    indexer.sizes[d] = shape[d];
    if (indexer.use_32bit) {
      indexer.div[d] =
          at::detail::IntDivider<uint32_t>(static_cast<uint32_t>(shape[d]));
    }
  }
  // A large pad region gets its own kernel with a wider grid; a small one is
  // padded by the write kernel.
  const bool fill_in_write = size * num_dim <= (int64_t(1) << 22);
  const int64_t slm_bytes = 2 * (wg_size / SG) * sizeof(int) +
      wg_size * NONZERO_STATIC_ITEMS * sizeof(uint16_t);
  sycl_kernel_submit<nonzero_static_write_kernel_impl<T, V>>(
      num_groups * wg_size,
      wg_size,
      queue,
      slm_bytes,
      data,
      N,
      seg_size,
      counts_ptr,
      split,
      num_counts,
      out_ptr,
      size,
      fill_in_write,
      fill_value,
      indexer);

  if (!fill_in_write) {
    const int64_t fill_wg_size =
        at::xpu::getKernelMaxWorkGroupSize<nonzero_static_fill_kernel_impl>();
    // About 1M work-items in flight saturate store bandwidth.
    const int64_t fill_groups = std::min<int64_t>(
        at::ceil_div(int64_t(1) << 20, fill_wg_size),
        at::ceil_div(at::ceil_div(size * num_dim, int64_t(4)), fill_wg_size));
    sycl_kernel_submit<nonzero_static_fill_kernel_impl>(
        fill_groups * fill_wg_size,
        fill_wg_size,
        queue,
        0,
        counts_ptr,
        num_counts,
        out_ptr,
        size,
        num_dim,
        fill_value);
  }
}

template <typename scalar_t>
void nonzero_static_template(
    const Tensor& self_,
    int64_t size,
    int64_t fill_value,
    Tensor& out) {
  // bool is read as bytes so that any nonzero byte counts as true.
  using T =
      std::conditional_t<std::is_same_v<scalar_t, bool>, uint8_t, scalar_t>;
  constexpr int V = 16 / sizeof(T);
  Tensor self = self_.contiguous();
  const T* data = reinterpret_cast<const T*>(self.const_data_ptr<scalar_t>());
  if (reinterpret_cast<uintptr_t>(data) % (V * sizeof(T)) == 0) {
    nonzero_static_launch<T, V>(
        data, self.numel(), self.sizes(), size, fill_value, out);
  } else {
    nonzero_static_launch<T, 1>(
        data, self.numel(), self.sizes(), size, fill_value, out);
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
        nonzero_static_template<scalar_t>(self, size, fill_value, out);
      }),
      AT_EXPAND(AT_ALL_TYPES_AND_COMPLEX),
      kComplexHalf,
      kBComplex32,
      kBool,
      kBFloat16,
      kHalf);
}

void nonzero_kernel(const Tensor& self, Tensor& out) {
  AT_DISPATCH_V2(
      self.scalar_type(),
      "nonzero_xpu",
      AT_WRAP([&] { nonzero_template<scalar_t>(self, out); }),
      AT_EXPAND(AT_ALL_TYPES_AND_COMPLEX),
      kComplexHalf,
      kBComplex32,
      kBool,
      kBFloat16,
      kHalf);
}
} // namespace at::native::xpu
