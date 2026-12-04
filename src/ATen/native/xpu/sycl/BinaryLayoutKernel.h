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

#include <ATen/detail/FunctionTraits.h>
#include <ATen/native/TensorIterator.h>
#include <ATen/native/xpu/sycl/MemoryAccessUtils.h>
#include <ATen/native/xpu/sycl/OffsetCalculator.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/util/CallOnce.h>
#include <c10/util/Load.h>
#include <c10/util/llvmMathExtras.h>
#include <comm/SYCLContext.h>

#include <algorithm>
#include <type_traits>
#include <vector>

namespace at::native::xpu {

template <typename scalar_t>
struct BinaryLayoutPointers {
  scalar_t* output;
  const scalar_t* direct;
  const scalar_t* transposed;
};

struct BinaryLayoutDescriptor {
  uint32_t rows = 0, cols = 0, leading = 0, batches = 1;
  int batch_dims = 0;
  bool direct_first = false;
  at::detail::IntDivider<uint32_t> batch_div[MAX_DIMS];
  uint32_t output_stride[MAX_DIMS] = {}, direct_stride[MAX_DIMS] = {},
           transposed_stride[MAX_DIMS] = {};

  template <typename scalar_t>
  C10_ALWAYS_INLINE BinaryLayoutPointers<scalar_t> tile_pointers(
      BinaryLayoutPointers<scalar_t> data,
      uint32_t batch,
      uint32_t row,
      uint32_t col) const {
    uint32_t output = row * cols + col;
    uint32_t direct = output;
    uint32_t transposed = col * leading + row;
#pragma unroll
    for (int dim = 0; dim < MAX_DIMS; ++dim) {
      if (dim < batch_dims) {
        const auto coordinate = batch_div[dim].divmod(batch);
        batch = coordinate.div;
        output += coordinate.mod * output_stride[dim];
        direct += coordinate.mod * direct_stride[dim];
        transposed += coordinate.mod * transposed_stride[dim];
      }
    }
    return {
        data.output + output,
        data.direct + direct,
        data.transposed + transposed};
  }
};

// The tiled kernel stages the transposed input in column-major order.
struct BinaryLayoutTile {
  // Eight FP16/BF16 elements let one work-item use a single aligned 16-byte
  // load or store when the layout permits.
  static constexpr uint32_t chunk = 8;
  static constexpr uint32_t sg_size = 32;
  uint32_t rows = 0, cols = 0, slm_pitch = 0, chunks = 0;
  uint32_t row_tiles = 0, col_tiles = 0;
  at::detail::IntDivider<uint32_t> div_rows, div_cols;
  int transposed_width = 0, output_width = 0;
  bool batch_fast = false;
};

// Recognizes O = f(D, T) or f(T, D) where the output O and the direct input D
// are row-major rows x cols matrices (C axes contiguous, then R axes), the
// transposed input T is column-major with leading dimension `leading`, and
// the remaining slower axes are independently strided batches. TI axes are
// ordered fastest first; size-1 axes are dropped and the output must be dense
// in this order.
static inline bool make_binary_layout_descriptor(
    const TensorIteratorBase& iter,
    BinaryLayoutDescriptor& result) {
  // 32-bit indexing also bounds every element offset below INT32_MAX.
  if (iter.noutputs() != 1 || iter.ninputs() != 2 ||
      !iter.can_use_32bit_indexing() || iter.ndim() > MAX_DIMS ||
      iter.numel() <= 0) {
    return false;
  }
  const int64_t element = iter.element_size(0);
  if (iter.element_size(1) != element || iter.element_size(2) != element) {
    return false;
  }
  uint32_t size[MAX_DIMS], stride[2][MAX_DIMS];
  int dims = 0;
  int64_t output_stride_bytes = element;
  for (int dim = 0; dim < iter.ndim(); ++dim) {
    if (iter.shape()[dim] == 1) {
      continue;
    }
    if (iter.strides(0)[dim] != output_stride_bytes) {
      return false;
    }
    output_stride_bytes *= iter.shape()[dim];
    for (int input = 0; input < 2; ++input) {
      const int64_t bytes = iter.strides(input + 1)[dim];
      if (bytes < 0 || bytes % element) {
        return false;
      }
      stride[input][dims] = bytes / element;
    }
    size[dims++] = iter.shape()[dim];
  }
  if (dims < 2) {
    return false;
  }
  // T is the input whose fastest axis is strided. C axes: stride cols in D
  // (and O), leading * cols in T; R axes: cols * rows in D, rows in T, with
  // each T column within `leading`. Later axes are batches.
  const int direct = stride[0][0] == 1 ? 0 : 1, transposed = 1 - direct;
  const uint64_t leading = stride[transposed][0];
  uint64_t cols = 1, rows = 1;
  int dim = 0;
  for (; dim < dims && stride[direct][dim] == cols &&
       stride[transposed][dim] == leading * cols;
       ++dim) {
    cols *= size[dim];
  }
  for (; dim < dims && stride[direct][dim] == cols * rows &&
       stride[transposed][dim] == rows && rows * size[dim] <= leading;
       ++dim) {
    rows *= size[dim];
  }
  if (rows < 2 || cols < 2) {
    return false;
  }
  // An input may share the output's memory only as the output itself (an
  // in-place direct operand). Compare storage byte ranges, not Storage
  // identity: separate Storages (from_blob, DLPack) can alias one allocation.
  // TI subiterators keep the full tensors, so this also excludes RAW hazards
  // across 32-bit splits.
  const auto& out = iter.tensor(0);
  const auto out_begin = reinterpret_cast<uintptr_t>(out.storage().data());
  const auto out_end = out_begin + out.storage().nbytes();
  for (int arg = 1; arg < 3; ++arg) {
    const auto& in = iter.tensor(arg);
    const auto in_begin = reinterpret_cast<uintptr_t>(in.storage().data());
    if (in_begin < out_end && out_begin < in_begin + in.storage().nbytes() &&
        !(arg == direct + 1 && iter.data_ptr(arg) == iter.data_ptr(0) &&
          out.const_data_ptr() == in.const_data_ptr() &&
          out.sizes() == in.sizes() && out.strides() == in.strides())) {
      return false;
    }
  }
  result.rows = rows;
  result.cols = cols;
  result.leading = leading;
  result.direct_first = direct == 0;
  result.batch_dims = dims - dim;
  uint32_t output_stride = rows * cols;
  for (int b = 0; b < result.batch_dims; ++b) {
    const uint32_t extent = size[dim + b];
    result.batch_div[b] = at::detail::IntDivider<uint32_t>(extent);
    result.batches *= extent;
    result.output_stride[b] = output_stride;
    result.direct_stride[b] = stride[direct][dim + b];
    result.transposed_stride[b] = stride[transposed][dim + b];
    output_stride *= extent;
  }
  return true;
}

static inline BinaryLayoutTile make_binary_layout_tile(
    const TensorIteratorBase& iter,
    const BinaryLayoutDescriptor& d) {
  constexpr auto chunk = BinaryLayoutTile::chunk;
  const int direct = d.direct_first ? 1 : 2;
  const auto element = iter.element_size(0);
  auto alignment = [&](int arg, const uint32_t* batch_strides) {
    auto address = reinterpret_cast<uintptr_t>(iter.data_ptr(arg));
    for (int b = 0; b < d.batch_dims; ++b) {
      address |= batch_strides[b] * element;
    }
    return address;
  };
  const auto transposed_alignment = alignment(3 - direct, d.transposed_stride);
  const auto output_alignment =
      alignment(0, d.output_stride) | alignment(direct, d.direct_stride);
  // An aligned chunk stays within one line or spans contiguous full lines.
  auto width = [&](uintptr_t alignment,
                   uint32_t inner,
                   uint32_t stride,
                   uint32_t outer) {
    for (int v = chunk; v > 1; v /= 2) {
      const bool lines = inner % chunk == 0 && stride % v == 0;
      const bool run = inner == stride && (outer * stride) % v == 0;
      if (alignment % (v * element) == 0 && (lines || run)) {
        return v;
      }
    }
    return 0;
  };
  // Sweep a few broadcast batches fastest to reuse each transposed tile.
  const bool batch_fast = d.batch_dims > 0 && d.batches <= 64 &&
      std::all_of(d.transposed_stride,
                  d.transposed_stride + d.batch_dims,
                  [](uint32_t stride) { return stride == 0; });
  auto make_tile = [&](uint32_t rows, uint32_t cols) {
    BinaryLayoutTile t;
    t.rows = rows;
    t.cols = cols;
    t.row_tiles = (d.rows + rows - 1) / rows;
    t.col_tiles = (d.cols + cols - 1) / cols;
    t.chunks = (rows * cols + chunk - 1) / chunk;
    t.transposed_width = width(transposed_alignment, rows, d.leading, cols);
    t.output_width = width(output_alignment, cols, d.cols, rows);
    // Add a word to even 32-bit strides to reduce SLM bank conflicts.
    t.slm_pitch = rows % 4 == 0 ? rows + 2 : rows;
    t.div_rows = at::detail::IntDivider<uint32_t>(rows);
    t.div_cols = at::detail::IntDivider<uint32_t>(cols);
    t.batch_fast = batch_fast;
    return t;
  };

  // A full 32x64 tile uses 256 work-items and keeps short output rows together.
  // Larger tiles gave no consistent speedup in local tests.
  constexpr uint32_t regular_rows = 32, regular_cols = 64;
  // Of the whole-axis caps tested locally (128, 256, 512, 1024 work-items),
  // 512 gave the lowest geometric mean kernel time.
  constexpr uint32_t max_whole_axis_work_group_size = 512;
  constexpr uint32_t max_tile_elements = max_whole_axis_work_group_size * chunk;
  auto fitting_extent = [](uint32_t axis) {
    return 1u << c10::llvm::Log2_32(max_tile_elements / axis);
  };

  // Cover all rows when the tile can still fit the regular column width.
  if (d.rows <= max_tile_elements / regular_cols) {
    return make_tile(d.rows, std::min(d.cols, fitting_extent(d.rows)));
  }
  const uint32_t cols = std::min(d.cols, regular_cols);
  // Cover all columns to avoid a partial tile when both sides vectorize.
  if (d.cols <= max_tile_elements && d.cols % cols != 0) {
    const auto t = make_tile(fitting_extent(d.cols), d.cols);
    if (t.transposed_width == chunk && t.output_width == chunk) {
      return t;
    }
  }
  // For narrow matrices, extend the tile along rows to fill a subgroup.
  uint32_t rows = regular_rows;
  while (rows * cols < BinaryLayoutTile::sg_size * chunk &&
         2 * rows <= d.rows) {
    rows *= 2;
  }
  return make_tile(rows, cols);
}

template <typename scalar_t>
struct BinaryLayoutTransfer {
  static constexpr int chunk = BinaryLayoutTile::chunk;
  using chunk_t = memory::aligned_vector<scalar_t, chunk>;

  struct Side {
    uint32_t stride, outer, inner, tile_inner;
    int width;
  };

  struct Position {
    uint32_t outer, inner;

    void advance(uint32_t tile_inner) {
      if (++inner == tile_inner) {
        inner = 0;
        ++outer;
      }
    }
  };

  template <int width, bool store, typename ptr_t>
  static void move_vectors(ptr_t* p, chunk_t& values) {
    using vec_t = memory::aligned_vector<scalar_t, width>;
#pragma unroll
    for (int k = 0; k < chunk; k += width) {
      if constexpr (store) {
        vec_t v;
#pragma unroll
        for (int j = 0; j < width; ++j) {
          v[j] = values[k + j];
        }
        *reinterpret_cast<vec_t*>(p + k) = v;
      } else {
        const auto v = memory::load_vector<width>(p + k, 0);
#pragma unroll
        for (int j = 0; j < width; ++j) {
          values[k + j] = v[j];
        }
      }
    }
  }

  template <bool store, typename ptr_t>
  static void move_chunk(
      ptr_t* p,
      const Side& side,
      Position pos,
      uint32_t start,
      chunk_t& values) {
    // A chunk must stay within one valid line or within the valid prefix
    // of a tile made of contiguous full lines.
    const bool full = side.tile_inner % chunk == 0
        ? pos.outer < side.outer && pos.inner + chunk <= side.inner
        : start + chunk <= side.outer * side.inner;
    if (side.width && full) {
      p += pos.outer * side.stride + pos.inner;
      if (side.width == 8) {
        move_vectors<8, store>(p, values);
      } else if (side.width == 4) {
        move_vectors<4, store>(p, values);
      } else {
        move_vectors<2, store>(p, values);
      }
      return;
    }
#pragma unroll
    for (int j = 0; j < chunk; ++j) {
      if (j > 0) {
        pos.advance(side.tile_inner);
      }
      const bool valid = pos.outer < side.outer && pos.inner < side.inner;
      const uint32_t offset = pos.outer * side.stride + pos.inner;
      if constexpr (store) {
        if (valid) {
          p[offset] = values[j];
        }
      } else {
        values[j] = valid ? c10::load(p + offset) : scalar_t(0);
      }
    }
  }
};

// Each work-item stages a chunk along the transposed input's contiguous axis,
// then reads a chunk in output order after the work-group barrier.
template <int sg_size, typename scalar_t, typename func_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<3>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::sub_group_size<sg_size>))
void layout_binary_tiled_kernel(
    BinaryLayoutDescriptor d,
    BinaryLayoutTile t,
    BinaryLayoutPointers<scalar_t> data,
    const func_t f) {
  using transfer_t = BinaryLayoutTransfer<scalar_t>;
  using chunk_t = typename transfer_t::chunk_t;
  constexpr int chunk = transfer_t::chunk;
  const auto item = syclext::this_work_item::get_nd_item<3>();
  auto* slm = static_cast<scalar_t*>(syclexp::get_work_group_scratch_memory());
  const uint32_t g0 = item.get_group(0);
  const uint32_t g1 = item.get_group(1);
  const uint32_t g2 = item.get_group(2);
  const uint32_t row_start = (t.batch_fast ? g0 : g1) * t.rows;
  const uint32_t col_start = (t.batch_fast ? g1 : g2) * t.cols;
  const uint32_t batch = t.batch_fast ? g2 : g0;
  const uint32_t rows = sycl::min(t.rows, d.rows - row_start);
  const uint32_t cols = sycl::min(t.cols, d.cols - col_start);
  const uint32_t lid = item.get_local_id(2);
  const bool active = lid < t.chunks;
  const uint32_t start = lid * chunk;
  const uint32_t area = t.rows * t.cols;
  const typename transfer_t::Side direct{
      d.cols, rows, cols, t.cols, t.output_width};
  const typename transfer_t::Side transposed{
      d.leading, cols, rows, t.rows, t.transposed_width};
  const auto rc = t.div_cols.divmod(start);
  const auto cr = t.div_rows.divmod(start);
  const typename transfer_t::Position direct_pos{rc.div, rc.mod};
  const typename transfer_t::Position transposed_pos{cr.div, cr.mod};

  const auto tile = d.tile_pointers(data, batch, row_start, col_start);
  chunk_t dv;
  if (active) {
    chunk_t tv;
    transfer_t::template move_chunk<false>(
        tile.direct, direct, direct_pos, start, dv);
    transfer_t::template move_chunk<false>(
        tile.transposed, transposed, transposed_pos, start, tv);
    const uint32_t pad = t.slm_pitch - t.rows;
    if (t.rows % chunk == 0) {
      const uint32_t s = start + cr.div * pad;
#pragma unroll
      for (int j = 0; j < chunk; ++j) {
        slm[s + j] = tv[j];
      }
    } else {
#pragma unroll
      for (int j = 0; j < chunk; ++j) {
        if (start + j < area) {
          slm[start + j + (pad ? t.div_rows.div(start + j) * pad : 0)] = tv[j];
        }
      }
    }
  }
  sycl::group_barrier(item.get_group());
  if (!active) {
    return;
  }

  auto pos = direct_pos;
  chunk_t results;
#pragma unroll
  for (int j = 0; j < chunk; ++j) {
    if (j > 0) {
      pos.advance(t.cols);
    }
    if (pos.outer < rows && pos.inner < cols) {
      const scalar_t v = slm[pos.inner * t.slm_pitch + pos.outer];
      results[j] = f(d.direct_first ? dv[j] : v, d.direct_first ? v : dv[j]);
    }
  }
  transfer_t::template move_chunk<true>(
      tile.output, direct, direct_pos, start, results);
}

template <auto* kernel>
inline size_t binary_layout_kernel_max_work_group_size(DeviceIndex device) {
  struct KernelLimit {
    c10::once_flag initialized;
    size_t max_work_group_size;
  };
  static std::vector<KernelLimit> limits(c10::xpu::device_count());
  auto& limit = limits[device];
  c10::call_once(limit.initialized, [&] {
    limit.max_work_group_size =
        at::xpu::getKernelMaxWorkGroupSize<kernel>(device);
  });
  return limit.max_work_group_size;
}

template <typename func_t>
static inline bool try_launch_layout_conflict_binary_kernel(
    const TensorIteratorBase& iter,
    const func_t& f) {
  using traits = function_traits<func_t>;
  static_assert(traits::arity == 2);
  using scalar_t = typename traits::result_type;
  using first_t = std::decay_t<typename traits::template arg<0>::type>;
  using second_t = std::decay_t<typename traits::template arg<1>::type>;
  constexpr bool is_low_precision = std::is_same_v<scalar_t, c10::Half> ||
      std::is_same_v<scalar_t, c10::BFloat16>;
  if constexpr (
      is_low_precision && std::is_same_v<scalar_t, first_t> &&
      std::is_same_v<scalar_t, second_t>) {
    constexpr auto sg_size = BinaryLayoutTile::sg_size;
    BinaryLayoutDescriptor d;
    // The generic kernel packs small matrices into each work-group.
    if (!make_binary_layout_descriptor(iter, d) || d.rows * d.cols <= sg_size) {
      return false;
    }
    constexpr auto kernel =
        &layout_binary_tiled_kernel<sg_size, scalar_t, func_t>;
    const auto stream = c10::xpu::getCurrentXPUStream();
    const auto device = stream.device_index();
    const auto& subgroups =
        at::xpu::getDeviceProperties(device)->sub_group_sizes;
    if (std::find(subgroups.begin(), subgroups.end(), sg_size) ==
        subgroups.end()) {
      return false;
    }
    const BinaryLayoutTile t = make_binary_layout_tile(iter, d);
    const size_t group_size = (t.chunks + sg_size - 1) / sg_size * sg_size;
    const size_t slm_bytes = t.slm_pitch * t.cols * sizeof(scalar_t);
    // Resource limits leave these tensors on the existing generic path.
    if (group_size > at::xpu::getDeviceMaxWorkGroupSize(device) ||
        slm_bytes > at::xpu::getDeviceLocalMemSize(device) ||
        group_size > binary_layout_kernel_max_work_group_size<kernel>(device)) {
      return false;
    }
    const int direct = d.direct_first ? 1 : 2;
    const BinaryLayoutPointers<scalar_t> data{
        static_cast<scalar_t*>(iter.data_ptr(0)),
        static_cast<const scalar_t*>(iter.data_ptr(direct)),
        static_cast<const scalar_t*>(iter.data_ptr(3 - direct))};
    const auto groups = t.batch_fast
        ? sycl::range<3>(t.row_tiles, t.col_tiles, d.batches * group_size)
        : sycl::range<3>(d.batches, t.row_tiles, t.col_tiles * group_size);
    sycl_kernel_submit<kernel>(
        groups,
        sycl::range<3>(1, 1, group_size),
        stream.queue(),
        slm_bytes,
        d,
        t,
        data,
        f);
    return true;
  }
  return false;
}

} // namespace at::native::xpu
