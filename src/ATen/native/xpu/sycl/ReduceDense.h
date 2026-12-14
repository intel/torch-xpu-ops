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

#include <ATen/core/Tensor.h>
#include <ATen/native/TensorIterator.h>
#include <ATen/native/xpu/sycl/MemoryAccessUtils.h>
#include <ATen/ops/empty.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/macros/Macros.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <type_traits>

#ifndef RESTRICT
#ifdef _MSC_VER
#define RESTRICT __restrict
#else
#define RESTRICT __restrict__
#endif
#endif

namespace at::native::xpu::detail {

template <class T, class = void>
struct get_native_sycl_op {
  using type = void;
};
template <class T>
struct get_native_sycl_op<T, std::void_t<typename T::native_sycl_op>> {
  using type = typename T::native_sycl_op;
};
template <class T>
using native_sycl_op_t = typename get_native_sycl_op<T>::type;

inline constexpr uint32_t kDenseReduceSubGroupSize = 32;

template <typename T>
inline float dense_to_f32(T x) {
  if constexpr (std::is_same_v<T, float>) {
    return x;
  } else if constexpr (std::is_same_v<T, at::Half>) {
    return static_cast<float>(x);
  } else if constexpr (std::is_same_v<T, at::BFloat16>) {
#ifdef __SYCL_DEVICE_ONLY__
    return __spirv_ConvertBF16ToFINTEL(sycl::bit_cast<uint16_t>(x));
#else
    return static_cast<float>(x);
#endif
  }
}

template <typename T>
inline T dense_from_f32(float x) {
  if constexpr (std::is_same_v<T, float>) {
    return x;
  } else if constexpr (std::is_same_v<T, at::Half>) {
    return static_cast<at::Half>(x);
  } else if constexpr (std::is_same_v<T, at::BFloat16>) {
#ifdef __SYCL_DEVICE_ONLY__
    return sycl::bit_cast<at::BFloat16>(__spirv_ConvertFToBF16INTEL(x));
#else
    return static_cast<at::BFloat16>(x);
#endif
  }
}

template <typename scalar_t, int VEC>
inline memory::aligned_vector<float, VEC> dense_load_f32_vec(
    const scalar_t* RESTRICT ptr) {
  if constexpr (VEC == 1) {
    memory::aligned_vector<float, 1> out;
    out[0] = dense_to_f32(*ptr);
    return out;
  } else if constexpr (std::is_same_v<scalar_t, float>) {
    using vec_t = memory::aligned_vector<float, VEC>;
    const vec_t* RESTRICT in_vec = reinterpret_cast<const vec_t*>(ptr);
    return in_vec[0];
  } else if constexpr (std::is_same_v<scalar_t, at::Half>) {
    using raw_vec_t = memory::aligned_vector<uint16_t, VEC>;
    const raw_vec_t* RESTRICT in_vec = reinterpret_cast<const raw_vec_t*>(ptr);
    const raw_vec_t raw = in_vec[0];
    const auto f = sycl::bit_cast<sycl::vec<sycl::half, VEC>>(raw)
                       .template convert<float>();
    return sycl::bit_cast<memory::aligned_vector<float, VEC>>(f);
  } else if constexpr (std::is_same_v<scalar_t, at::BFloat16>) {
    using raw_vec_t = memory::aligned_vector<uint16_t, VEC>;
    const raw_vec_t* RESTRICT in_vec = reinterpret_cast<const raw_vec_t*>(ptr);
    const raw_vec_t raw = in_vec[0];
#ifdef __SYCL_DEVICE_ONLY__
    using u16_vec = ::__ocl_vec_t<uint16_t, VEC>;
    using f32_vec = ::__ocl_vec_t<float, VEC>;
    const f32_vec f = __spirv_ConvertBF16ToFINTEL(sycl::bit_cast<u16_vec>(raw));
    return sycl::bit_cast<memory::aligned_vector<float, VEC>>(f);
#else
    memory::aligned_vector<float, VEC> out;
    for (int i = 0; i < VEC; ++i) {
      out[i] = dense_to_f32(ptr[i]);
    }
    return out;
#endif
  }
}

template <int VEC>
inline float dense_sum_vec(const memory::aligned_vector<float, VEC>& v) {
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < VEC; ++i) {
    sum += v[i];
  }
  return sum;
}

template <typename out_scalar_t, int VEC>
inline void dense_store_f32_vec(
    out_scalar_t* RESTRICT ptr,
    const memory::aligned_vector<float, VEC>& vals,
    bool aligned_out) {
  if (!aligned_out || VEC == 1) {
#pragma unroll
    for (int i = 0; i < VEC; ++i) {
      ptr[i] = dense_from_f32<out_scalar_t>(vals[i]);
    }
    return;
  }
  if constexpr (std::is_same_v<out_scalar_t, float>) {
    if constexpr (VEC <= 4) {
      using vec_t = memory::aligned_vector<float, VEC>;
      vec_t* RESTRICT out_vec = reinterpret_cast<vec_t*>(ptr);
      out_vec[0] = vals;
    } else {
      static_assert(VEC == 8);
      using vec4_t = memory::aligned_vector<float, 4>;
      vec4_t lo;
      vec4_t hi;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        lo[i] = vals[i];
        hi[i] = vals[i + 4];
      }
      vec4_t* RESTRICT out_vec = reinterpret_cast<vec4_t*>(ptr);
      out_vec[0] = lo;
      out_vec[1] = hi;
    }
  } else if constexpr (std::is_same_v<out_scalar_t, at::Half>) {
    using raw_vec_t = memory::aligned_vector<uint16_t, VEC>;
    const auto h =
        sycl::bit_cast<sycl::vec<float, VEC>>(vals)
            .template convert<sycl::half, sycl::rounding_mode::rte>();
    raw_vec_t* RESTRICT out_vec = reinterpret_cast<raw_vec_t*>(ptr);
    out_vec[0] = sycl::bit_cast<raw_vec_t>(h);
  } else if constexpr (std::is_same_v<out_scalar_t, at::BFloat16>) {
#ifdef __SYCL_DEVICE_ONLY__
    using raw_vec_t = memory::aligned_vector<uint16_t, VEC>;
    using u16_vec = ::__ocl_vec_t<uint16_t, VEC>;
    using f32_vec = ::__ocl_vec_t<float, VEC>;
    const u16_vec u =
        __spirv_ConvertFToBF16INTEL(sycl::bit_cast<f32_vec>(vals));
    raw_vec_t* RESTRICT out_vec = reinterpret_cast<raw_vec_t*>(ptr);
    out_vec[0] = sycl::bit_cast<raw_vec_t>(u);
#else
    for (int i = 0; i < VEC; ++i) {
      ptr[i] = dense_from_f32<out_scalar_t>(vals[i]);
    }
#endif
  }
}

struct DenseInnerLayout {
  uint32_t b_size;
  uint32_t r_size;
  uint32_t m_size;
  uint32_t k_size;
  uint64_t in_b_stride;
  uint64_t in_r_stride;
  uint64_t out_b_stride;
  uint64_t out_r_stride;
  float scale;
  bool has_scale;
  bool fast_aligned;
};

// Sub-subgroup multi-row inner reduction using chunked_partition +
// sycl::reduce_over_group (subgroup size 32) so short contiguous rows pack
// multiple rows per subgroup without shift_group_left loops.
template <
    typename scalar_t,
    typename out_scalar_t,
    int VEC,
    uint32_t LanesPerRow>
struct DenseInnerSubSGKernel {
  const scalar_t* RESTRICT src_;
  out_scalar_t* RESTRICT dst_;
  DenseInnerLayout layout_;
  uint32_t rows_unroll_;

  [[sycl::reqd_sub_group_size(kDenseReduceSubGroupSize)]] void operator()(
      sycl::nd_item<1> item) const {
    namespace syclexp = sycl::ext::oneapi::experimental;
    auto sg = item.get_sub_group();
    auto part = syclexp::chunked_partition<LanesPerRow>(sg);
    const uint32_t sub_lane = part.get_local_linear_id();
    const uint32_t row_in_sg = part.get_group_linear_id();
    constexpr uint32_t kRowsPerStep = kDenseReduceSubGroupSize / LanesPerRow;
    const uint32_t global_sg = item.get_group(0) * sg.get_group_linear_range() +
        sg.get_group_linear_id();
    const uint32_t row_base = global_sg * kRowsPerStep * rows_unroll_;
    const uint32_t k_size = layout_.k_size;

    for (uint32_t u = 0; u < rows_unroll_; ++u) {
      const uint32_t row = row_base + u * kRowsPerStep + row_in_sg;
      float sum = 0.0f;
      if (row < layout_.m_size) {
        const scalar_t* row_ptr = nullptr;
        if (layout_.b_size == 1) {
          row_ptr = src_ + static_cast<size_t>(row) * layout_.in_r_stride;
        } else {
          const uint32_t b = row / layout_.r_size;
          const uint32_t r = row % layout_.r_size;
          row_ptr = src_ + static_cast<size_t>(b) * layout_.in_b_stride +
              static_cast<size_t>(r) * layout_.in_r_stride;
        }

        if (layout_.fast_aligned) {
          const uint32_t n_vecs = k_size / VEC;
          for (uint32_t v = sub_lane; v < n_vecs; v += LanesPerRow) {
            sum += dense_sum_vec<VEC>(
                dense_load_f32_vec<scalar_t, VEC>(row_ptr + v * VEC));
          }
        } else {
          constexpr uint32_t kAlignBytes = sizeof(scalar_t) * VEC;
          const uint32_t rem_bytes = static_cast<uint32_t>(
              reinterpret_cast<uintptr_t>(row_ptr) & (kAlignBytes - 1));
          const uint32_t head = (rem_bytes == 0)
              ? 0u
              : std::min<uint32_t>(
                    k_size, (kAlignBytes - rem_bytes) / sizeof(scalar_t));
          if (sub_lane < head) {
            sum += dense_to_f32(row_ptr[sub_lane]);
          }
          const scalar_t* aligned_ptr = row_ptr + head;
          const uint32_t body = k_size - head;
          const uint32_t n_vecs = body / VEC;
          for (uint32_t v = sub_lane; v < n_vecs; v += LanesPerRow) {
            sum += dense_sum_vec<VEC>(
                dense_load_f32_vec<scalar_t, VEC>(aligned_ptr + v * VEC));
          }
          const uint32_t tail_start = head + n_vecs * VEC;
          const uint32_t tail = k_size - tail_start;
          if (sub_lane < tail) {
            sum += dense_to_f32(row_ptr[tail_start + sub_lane]);
          }
        }
      }

      sum = sycl::reduce_over_group(part, sum, sycl::plus<float>{});

      if (sub_lane == 0 && row < layout_.m_size) {
        if (layout_.has_scale) {
          sum *= layout_.scale;
        }
        out_scalar_t* out_ptr = nullptr;
        if (layout_.b_size == 1) {
          out_ptr = dst_ + static_cast<size_t>(row) * layout_.out_r_stride;
        } else {
          const uint32_t b = row / layout_.r_size;
          const uint32_t r = row % layout_.r_size;
          out_ptr = dst_ + static_cast<size_t>(b) * layout_.out_b_stride +
              static_cast<size_t>(r) * layout_.out_r_stride;
        }
        *out_ptr = dense_from_f32<out_scalar_t>(sum);
      }
    }
  }
};

struct EmptySLM {};

// Cooperative subgroup / work-group inner reduction across SLM (Shared Local
// Memory) when UseSLM is enabled.
template <typename scalar_t, typename out_scalar_t, int VEC, bool UseSLM>
struct DenseInnerRowKernel {
  using slm_t =
      std::conditional_t<UseSLM, sycl::local_accessor<float, 1>, EmptySLM>;

  slm_t slm_;
  const scalar_t* RESTRICT src_;
  out_scalar_t* RESTRICT dst_;
  DenseInnerLayout layout_;
  uint32_t sg_per_row_;
  uint32_t gk_count_;

  [[sycl::reqd_sub_group_size(kDenseReduceSubGroupSize)]] void operator()(
      sycl::nd_item<1> item) const {
    auto sg = item.get_sub_group();
    const uint32_t lane = sg.get_local_linear_id();
    const uint32_t sg_id = sg.get_group_linear_id();
    const uint32_t wg_sgs = sg.get_group_linear_range();
    const uint32_t rows_per_wg = wg_sgs / sg_per_row_;
    const uint32_t row_in_wg = sg_id / sg_per_row_;
    const uint32_t sg_in_row = sg_id % sg_per_row_;
    const uint32_t task_id = item.get_group(0) * rows_per_wg + row_in_wg;
    const uint32_t row = task_id / gk_count_;
    const uint32_t gk = task_id % gk_count_;

    const uint32_t linear_lane = sg_in_row * kDenseReduceSubGroupSize + lane;
    const uint32_t total_lanes = sg_per_row_ * kDenseReduceSubGroupSize;

    float sum = 0.0f;
    if (row < layout_.m_size) {
      const scalar_t* full_row_ptr = nullptr;
      if (layout_.b_size == 1) {
        full_row_ptr = src_ + static_cast<size_t>(row) * layout_.in_r_stride;
      } else {
        const uint32_t b = row / layout_.r_size;
        const uint32_t r = row % layout_.r_size;
        full_row_ptr = src_ + static_cast<size_t>(b) * layout_.in_b_stride +
            static_cast<size_t>(r) * layout_.in_r_stride;
      }

      uint32_t k_begin = 0;
      uint32_t k_len = layout_.k_size;
      if (gk_count_ > 1) {
        const uint32_t vec_total = (layout_.k_size + VEC - 1) / VEC;
        const uint32_t vec_per_gk = (vec_total + gk_count_ - 1) / gk_count_;
        k_begin = std::min<uint32_t>(layout_.k_size, gk * vec_per_gk * VEC);
        const uint32_t k_end =
            std::min<uint32_t>(layout_.k_size, (gk + 1) * vec_per_gk * VEC);
        k_len = k_end - k_begin;
      }

      const scalar_t* row_ptr = full_row_ptr + k_begin;
      if (k_len > 0) {
        if (layout_.fast_aligned && (k_len % VEC == 0)) {
          const uint32_t n_vecs = k_len / VEC;
          float s0 = 0.0f;
          float s1 = 0.0f;
          float s2 = 0.0f;
          float s3 = 0.0f;
          uint32_t v = linear_lane;
          const uint32_t step4 = total_lanes * 4;
          for (; v + total_lanes * 3 < n_vecs; v += step4) {
            s0 += dense_sum_vec<VEC>(
                dense_load_f32_vec<scalar_t, VEC>(row_ptr + v * VEC));
            s1 += dense_sum_vec<VEC>(dense_load_f32_vec<scalar_t, VEC>(
                row_ptr + (v + total_lanes) * VEC));
            s2 += dense_sum_vec<VEC>(dense_load_f32_vec<scalar_t, VEC>(
                row_ptr + (v + total_lanes * 2) * VEC));
            s3 += dense_sum_vec<VEC>(dense_load_f32_vec<scalar_t, VEC>(
                row_ptr + (v + total_lanes * 3) * VEC));
          }
          for (; v < n_vecs; v += total_lanes) {
            s0 += dense_sum_vec<VEC>(
                dense_load_f32_vec<scalar_t, VEC>(row_ptr + v * VEC));
          }
          sum = (s0 + s1) + (s2 + s3);
        } else {
          constexpr uint32_t kAlignBytes = sizeof(scalar_t) * VEC;
          const uint32_t rem_bytes = static_cast<uint32_t>(
              reinterpret_cast<uintptr_t>(row_ptr) & (kAlignBytes - 1));
          const uint32_t head = (rem_bytes == 0)
              ? 0u
              : std::min<uint32_t>(
                    k_len, (kAlignBytes - rem_bytes) / sizeof(scalar_t));
          if (linear_lane < head) {
            sum += dense_to_f32(row_ptr[linear_lane]);
          }
          const scalar_t* aligned_ptr = row_ptr + head;
          const uint32_t body = k_len - head;
          const uint32_t n_vecs = body / VEC;
          float s0 = 0.0f;
          float s1 = 0.0f;
          uint32_t v = linear_lane;
          for (; v + total_lanes < n_vecs; v += total_lanes * 2) {
            s0 += dense_sum_vec<VEC>(
                dense_load_f32_vec<scalar_t, VEC>(aligned_ptr + v * VEC));
            s1 += dense_sum_vec<VEC>(dense_load_f32_vec<scalar_t, VEC>(
                aligned_ptr + (v + total_lanes) * VEC));
          }
          for (; v < n_vecs; v += total_lanes) {
            s0 += dense_sum_vec<VEC>(
                dense_load_f32_vec<scalar_t, VEC>(aligned_ptr + v * VEC));
          }
          sum += s0 + s1;
          const uint32_t tail_start = head + n_vecs * VEC;
          const uint32_t tail = k_len - tail_start;
          if (linear_lane < tail) {
            sum += dense_to_f32(row_ptr[tail_start + linear_lane]);
          }
        }
      }
    }

    sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>{});

    if constexpr (UseSLM) {
      if (lane == 0) {
        slm_[row_in_wg * sg_per_row_ + sg_in_row] = sum;
      }
      sycl::group_barrier(item.get_group());
      if (sg_in_row == 0 && lane == 0 && row < layout_.m_size) {
        float total = 0.0f;
        for (uint32_t s = 0; s < sg_per_row_; ++s) {
          total += slm_[row_in_wg * sg_per_row_ + s];
        }
        if (layout_.has_scale) {
          total *= layout_.scale;
        }
        out_scalar_t* out_ptr = nullptr;
        if (gk_count_ > 1) {
          out_ptr = dst_ + static_cast<size_t>(row) * gk_count_ + gk;
        } else if (layout_.b_size == 1) {
          out_ptr = dst_ + static_cast<size_t>(row) * layout_.out_r_stride;
        } else {
          const uint32_t b = row / layout_.r_size;
          const uint32_t r = row % layout_.r_size;
          out_ptr = dst_ + static_cast<size_t>(b) * layout_.out_b_stride +
              static_cast<size_t>(r) * layout_.out_r_stride;
        }
        *out_ptr = dense_from_f32<out_scalar_t>(total);
      }
    } else {
      if (lane == 0 && row < layout_.m_size) {
        if (layout_.has_scale) {
          sum *= layout_.scale;
        }
        out_scalar_t* out_ptr = nullptr;
        if (layout_.b_size == 1) {
          out_ptr = dst_ + static_cast<size_t>(row) * layout_.out_r_stride;
        } else {
          const uint32_t b = row / layout_.r_size;
          const uint32_t r = row % layout_.r_size;
          out_ptr = dst_ + static_cast<size_t>(b) * layout_.out_b_stride +
              static_cast<size_t>(r) * layout_.out_r_stride;
        }
        *out_ptr = dense_from_f32<out_scalar_t>(sum);
      }
    }
  }
};

struct DenseOuterLayout {
  uint32_t b_size;
  uint32_t k_size;
  uint32_t c_size;
  uint64_t in_b_stride;
  uint64_t in_k_stride;
  uint64_t out_b_stride;
  float scale;
  bool has_scale;
  bool aligned_out;
};

template <typename scalar_t, typename out_scalar_t, int VEC, bool UseSLM>
struct DenseOuterKernel {
  using slm_t =
      std::conditional_t<UseSLM, sycl::local_accessor<float, 1>, EmptySLM>;

  slm_t slm_;
  const scalar_t* RESTRICT src_;
  out_scalar_t* RESTRICT dst_;
  DenseOuterLayout layout_;
  uint32_t c_lanes_;
  uint32_t c_lanes_shift_;
  uint32_t c_tiles_per_b_;
  uint32_t sg_k_;
  uint32_t gk_count_;

  [[sycl::reqd_sub_group_size(kDenseReduceSubGroupSize)]] void operator()(
      sycl::nd_item<1> item) const {
    auto sg = item.get_sub_group();
    const uint32_t lane = sg.get_local_linear_id();
    const uint32_t sg_id = sg.get_group_linear_id();
    const uint32_t wg_sgs = sg.get_group_linear_range();
    const uint32_t c_lane = lane & (c_lanes_ - 1);
    const uint32_t k_lane = lane >> c_lanes_shift_;
    const uint32_t k_lanes = kDenseReduceSubGroupSize >> c_lanes_shift_;

    const uint32_t tiles_per_wg = (sg_k_ > 1) ? 1u : wg_sgs;
    const uint32_t tile_in_wg = (sg_k_ > 1) ? 0u : sg_id;
    const uint32_t sg_in_tile = (sg_k_ > 1) ? sg_id : 0u;
    const uint32_t tile_linear = item.get_group(0) * tiles_per_wg + tile_in_wg;

    const uint32_t gk = (gk_count_ > 1) ? (tile_linear % gk_count_) : 0u;
    const uint32_t bc_tile =
        (gk_count_ > 1) ? (tile_linear / gk_count_) : tile_linear;
    const uint32_t b = bc_tile / c_tiles_per_b_;
    const uint32_t c_tile = bc_tile % c_tiles_per_b_;
    const uint32_t c_offset = (c_tile * c_lanes_ + c_lane) * VEC;

    memory::aligned_vector<float, VEC> acc;
#pragma unroll
    for (int i = 0; i < VEC; ++i) {
      acc[i] = 0.0f;
    }

    const bool valid_b = (b < layout_.b_size);
    const bool full_vec = valid_b && (c_offset + VEC <= layout_.c_size);
    const bool tail_vec = valid_b && !full_vec && (c_offset < layout_.c_size);

    const uint32_t total_k_slices = sg_k_ * k_lanes;
    const uint32_t k_slice = sg_in_tile * k_lanes + k_lane;

    if (valid_b) {
      uint32_t k_begin = 0;
      uint32_t k_end = layout_.k_size;
      if (gk_count_ > 1) {
        const uint32_t k_per_gk = (layout_.k_size + gk_count_ - 1) / gk_count_;
        k_begin = std::min<uint32_t>(layout_.k_size, gk * k_per_gk);
        k_end = std::min<uint32_t>(layout_.k_size, (gk + 1) * k_per_gk);
      }

      const uint32_t k_first = k_begin + k_slice;
      const scalar_t* base_b =
          src_ + static_cast<size_t>(b) * layout_.in_b_stride + c_offset;

      if (full_vec) {
        uint32_t k = k_first;
        for (; k + total_k_slices < k_end; k += total_k_slices * 2) {
          const auto v0 = dense_load_f32_vec<scalar_t, VEC>(
              base_b + static_cast<size_t>(k) * layout_.in_k_stride);
          const auto v1 = dense_load_f32_vec<scalar_t, VEC>(
              base_b +
              static_cast<size_t>(k + total_k_slices) * layout_.in_k_stride);
#pragma unroll
          for (int i = 0; i < VEC; ++i) {
            acc[i] += v0[i] + v1[i];
          }
        }
        for (; k < k_end; k += total_k_slices) {
          const auto v0 = dense_load_f32_vec<scalar_t, VEC>(
              base_b + static_cast<size_t>(k) * layout_.in_k_stride);
#pragma unroll
          for (int i = 0; i < VEC; ++i) {
            acc[i] += v0[i];
          }
        }
      } else if (tail_vec) {
        const uint32_t rem_c = layout_.c_size - c_offset;
        for (uint32_t k = k_first; k < k_end; k += total_k_slices) {
          const scalar_t* p =
              base_b + static_cast<size_t>(k) * layout_.in_k_stride;
          for (uint32_t i = 0; i < rem_c; ++i) {
            acc[i] += dense_to_f32(p[i]);
          }
        }
      }
    }

    if constexpr (UseSLM) {
      const uint32_t tile_slm_base =
          tile_in_wg * ((total_k_slices - 1) * VEC * c_lanes_);
      if (k_slice > 0) {
        const uint32_t base = tile_slm_base + (k_slice - 1) * (VEC * c_lanes_);
#pragma unroll
        for (int i = 0; i < VEC; ++i) {
          slm_[base + i * c_lanes_ + c_lane] = acc[i];
        }
      }
      if (sg_k_ > 1) {
        sycl::group_barrier(item.get_group());
      } else {
        sycl::group_barrier(sg);
      }
      if (k_slice != 0) {
        return;
      }
      for (uint32_t s = 1; s < total_k_slices; ++s) {
        const uint32_t base = tile_slm_base + (s - 1) * (VEC * c_lanes_);
#pragma unroll
        for (int i = 0; i < VEC; ++i) {
          acc[i] += slm_[base + i * c_lanes_ + c_lane];
        }
      }
    }

    if (k_slice == 0 && (full_vec || tail_vec)) {
      if (layout_.has_scale) {
#pragma unroll
        for (int i = 0; i < VEC; ++i) {
          acc[i] *= layout_.scale;
        }
      }
      out_scalar_t* out_base = nullptr;
      if (gk_count_ > 1) {
        out_base = dst_ +
            (static_cast<size_t>(b) * gk_count_ + gk) * layout_.c_size +
            c_offset;
      } else {
        out_base =
            dst_ + static_cast<size_t>(b) * layout_.out_b_stride + c_offset;
      }
      if (full_vec) {
        dense_store_f32_vec<out_scalar_t, VEC>(
            out_base, acc, layout_.aligned_out);
      } else {
        const uint32_t rem_c = layout_.c_size - c_offset;
        for (uint32_t i = 0; i < rem_c; ++i) {
          out_base[i] = dense_from_f32<out_scalar_t>(acc[i]);
        }
      }
    }
  }
};

// Cyclic 3-vector contiguous burst kernel for outer reductions [B, K, C] ->
// [B, C] where in_k_stride == C, V = C / VEC <= 24, and V / gcd(V, 32) == 3
// (e.g. C in {24, 48, 96, 192} for FP16/BF16 or {12, 24, 48, 96} for FP32).
// Each cycle reads 3 * 32 = 96 consecutive vectors across a 32-work-item
// subgroup with contiguous block loads instead of scattered gathers, and
// reduces once at kernel exit in SLM.
template <typename scalar_t, typename out_scalar_t, int VEC>
struct DenseOuterU3Kernel {
  sycl::local_accessor<float, 1> slm_;
  const scalar_t* RESTRICT src_;
  out_scalar_t* RESTRICT dst_;
  DenseOuterLayout layout_;
  uint32_t v_vecs_;
  uint32_t g_lanes_;
  uint32_t g_shift_;
  uint32_t k_per_cycle_;
  uint32_t sg_k_;
  uint32_t gk_count_;

  [[sycl::reqd_sub_group_size(kDenseReduceSubGroupSize)]] void operator()(
      sycl::nd_item<1> item) const {
    auto sg = item.get_sub_group();
    const uint32_t lane = sg.get_local_linear_id();
    const uint32_t sg_id = sg.get_group_linear_id();

    const uint32_t tile_linear = item.get_group(0);
    const uint32_t gk = (gk_count_ > 1) ? (tile_linear % gk_count_) : 0u;
    const uint32_t b =
        (gk_count_ > 1) ? (tile_linear / gk_count_) : tile_linear;
    if (b >= layout_.b_size) {
      return;
    }

    const uint32_t total_cycles = layout_.k_size / k_per_cycle_;
    uint32_t cycle_begin = 0;
    uint32_t cycle_end = total_cycles;
    if (gk_count_ > 1) {
      const uint32_t c_per_gk = (total_cycles + gk_count_ - 1) / gk_count_;
      cycle_begin = std::min<uint32_t>(total_cycles, gk * c_per_gk);
      cycle_end = std::min<uint32_t>(total_cycles, (gk + 1) * c_per_gk);
    }

    memory::aligned_vector<float, VEC> acc0;
    memory::aligned_vector<float, VEC> acc1;
    memory::aligned_vector<float, VEC> acc2;
#pragma unroll
    for (int i = 0; i < VEC; ++i) {
      acc0[i] = 0.0f;
      acc1[i] = 0.0f;
      acc2[i] = 0.0f;
    }

    const scalar_t* base_b =
        src_ + static_cast<size_t>(b) * layout_.in_b_stride;
    for (uint32_t c = cycle_begin + sg_id; c < cycle_end; c += sg_k_) {
      const scalar_t* p = base_b +
          static_cast<size_t>(c) * (3u * kDenseReduceSubGroupSize * VEC);
      const auto v0 = dense_load_f32_vec<scalar_t, VEC>(
          p + (0u * kDenseReduceSubGroupSize + lane) * VEC);
#pragma unroll
      for (int i = 0; i < VEC; ++i) {
        acc0[i] += v0[i];
      }
      const auto v1 = dense_load_f32_vec<scalar_t, VEC>(
          p + (1u * kDenseReduceSubGroupSize + lane) * VEC);
#pragma unroll
      for (int i = 0; i < VEC; ++i) {
        acc1[i] += v1[i];
      }
      const auto v2 = dense_load_f32_vec<scalar_t, VEC>(
          p + (2u * kDenseReduceSubGroupSize + lane) * VEC);
#pragma unroll
      for (int i = 0; i < VEC; ++i) {
        acc2[i] += v2[i];
      }
    }

    // Permute (acc0, acc1, acc2) into canonical channel order (s0, s1, s2)
    // corresponding to v = {0, 1, 2} * g_lanes_ + r, then write each unique
    // (sg_id * k_per_cycle_ + q, r) slice into SLM once at kernel exit.
    const uint32_t q = lane >> g_shift_;
    const uint32_t r = lane & (g_lanes_ - 1);
    const uint32_t m0 = q % 3u;
    const uint32_t step_m = k_per_cycle_ % 3u;
    const uint32_t m1 = (m0 + step_m) % 3u;
    const memory::aligned_vector<float, VEC> s0 =
        (m0 == 0u) ? acc0 : ((m1 == 0u) ? acc1 : acc2);
    const memory::aligned_vector<float, VEC> s1 =
        (m0 == 1u) ? acc0 : ((m1 == 1u) ? acc1 : acc2);
    const memory::aligned_vector<float, VEC> s2 =
        (m0 == 2u) ? acc0 : ((m1 == 2u) ? acc1 : acc2);

    const uint32_t slice_base = (sg_id * k_per_cycle_ + q) * layout_.c_size;
#pragma unroll
    for (int i = 0; i < VEC; ++i) {
      slm_[slice_base + (0u * g_lanes_ + r) * VEC + i] = s0[i];
      slm_[slice_base + (1u * g_lanes_ + r) * VEC + i] = s1[i];
      slm_[slice_base + (2u * g_lanes_ + r) * VEC + i] = s2[i];
    }

    sycl::group_barrier(item.get_group());
    if (sg_id != 0 || lane >= v_vecs_) {
      return;
    }

    memory::aligned_vector<float, VEC> sum_v;
#pragma unroll
    for (int i = 0; i < VEC; ++i) {
      sum_v[i] = 0.0f;
    }
    const uint32_t total_slices = sg_k_ * k_per_cycle_;
    for (uint32_t s = 0; s < total_slices; ++s) {
      const uint32_t base = s * layout_.c_size + lane * VEC;
#pragma unroll
      for (int i = 0; i < VEC; ++i) {
        sum_v[i] += slm_[base + i];
      }
    }

    if (gk + 1 == gk_count_) {
      for (uint32_t k = total_cycles * k_per_cycle_; k < layout_.k_size; ++k) {
        const auto rv = dense_load_f32_vec<scalar_t, VEC>(
            base_b + (static_cast<size_t>(k) * v_vecs_ + lane) * VEC);
#pragma unroll
        for (int i = 0; i < VEC; ++i) {
          sum_v[i] += rv[i];
        }
      }
    }

    if (layout_.has_scale) {
#pragma unroll
      for (int i = 0; i < VEC; ++i) {
        sum_v[i] *= layout_.scale;
      }
    }
    out_scalar_t* out_base = (gk_count_ > 1)
        ? (dst_ + (static_cast<size_t>(b) * gk_count_ + gk) * layout_.c_size)
        : (dst_ + static_cast<size_t>(b) * layout_.out_b_stride);
    dense_store_f32_vec<out_scalar_t, VEC>(
        out_base + lane * VEC, sum_v, layout_.aligned_out);
  }
};

template <typename Kernel>
inline void submit_dense_kernel(
    sycl::queue& q,
    size_t global_size,
    size_t local_size,
    const Kernel& ker) {
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(
        sycl::nd_range<1>(
            sycl::range<1>(global_size), sycl::range<1>(local_size)),
        ker);
  });
}

template <typename MakeKernel>
inline void submit_dense_slm_kernel(
    sycl::queue& q,
    size_t global_size,
    size_t local_size,
    size_t slm_elems,
    MakeKernel&& make_ker) {
  q.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 1> slm(sycl::range<1>(slm_elems), cgh);
    auto ker = make_ker(slm);
    cgh.parallel_for(
        sycl::nd_range<1>(
            sycl::range<1>(global_size), sycl::range<1>(local_size)),
        ker);
  });
}

template <typename scalar_t, typename out_scalar_t>
inline void dispatch_dense_inner(
    const scalar_t* src,
    out_scalar_t* dst,
    DenseInnerLayout layout,
    const c10::Device& device);

template <typename scalar_t, typename out_scalar_t, int VEC>
inline void launch_dense_inner_vec(
    const scalar_t* src,
    out_scalar_t* dst,
    const DenseInnerLayout& layout,
    const c10::Device& device) {
  auto& q = at::xpu::getCurrentXPUStream(device.index()).queue();
  const uint32_t max_subgroups = std::max<uint32_t>(
      64u,
      static_cast<uint32_t>(
          at::xpu::getDeviceMaxWorkItems(device.index()) /
          kDenseReduceSubGroupSize));
  const uint32_t m_size = layout.m_size;
  const uint32_t k_size = layout.k_size;
  const uint32_t vecs_per_row = (k_size + VEC - 1) / VEC;

  // Split-K across work-groups when M is tiny and K is large (e.g. full-tensor
  // reduction M == 1) to saturate device XVEs.
  constexpr uint32_t kMinSplitKLen = 4096;
  constexpr uint32_t kSplitKSubGroupsPerRow = 8;
  constexpr uint32_t kMaxInnerSplits = 256;
  if (m_size < max_subgroups / 4 && k_size >= kMinSplitKLen) {
    const uint32_t target_tasks =
        std::max<uint32_t>(1u, (max_subgroups * 2) / kSplitKSubGroupsPerRow);
    const uint32_t max_gk = std::max<uint32_t>(
        1u,
        vecs_per_row / (kSplitKSubGroupsPerRow * kDenseReduceSubGroupSize * 2));
    const uint32_t gk_count = std::clamp<uint32_t>(
        (target_tasks + m_size - 1) / m_size,
        1u,
        std::min<uint32_t>(kMaxInnerSplits, max_gk));
    if (gk_count > 1) {
      auto partial = at::empty(
          {static_cast<int64_t>(m_size) * gk_count},
          at::TensorOptions().dtype(at::kFloat).device(device));
      DenseInnerLayout stage1_layout = layout;
      stage1_layout.scale = 1.0f;
      stage1_layout.has_scale = false;

      const size_t wg_size = kSplitKSubGroupsPerRow * kDenseReduceSubGroupSize;
      const size_t num_wgs = static_cast<size_t>(m_size) * gk_count;
      float* partial_ptr = partial.data_ptr<float>();
      submit_dense_slm_kernel(
          q,
          num_wgs * wg_size,
          wg_size,
          kSplitKSubGroupsPerRow,
          [=](sycl::local_accessor<float, 1> slm) {
            return DenseInnerRowKernel<scalar_t, float, VEC, true>{
                slm,
                src,
                partial_ptr,
                stage1_layout,
                kSplitKSubGroupsPerRow,
                gk_count};
          });

      DenseInnerLayout stage2_layout{
          layout.b_size,
          layout.r_size,
          m_size,
          gk_count,
          static_cast<uint64_t>(layout.r_size) * gk_count,
          gk_count,
          layout.out_b_stride,
          layout.out_r_stride,
          layout.scale,
          layout.has_scale,
          false};
      dispatch_dense_inner<float, out_scalar_t>(
          partial_ptr, dst, stage2_layout, device);
      return;
    }
  }

  // Sub-subgroup multi-row packing for short rows with sufficient M.
  constexpr uint32_t kMaxSubSGVecsPerRow = 64;
  if (vecs_per_row <= kMaxSubSGVecsPerRow && m_size >= max_subgroups) {
    uint32_t lanes_per_row = std::max<uint32_t>(VEC, 4u);
    while (lanes_per_row < 16 && lanes_per_row * 2 <= vecs_per_row) {
      lanes_per_row <<= 1;
    }
    if (lanes_per_row <= 16) {
      const uint32_t rows_per_sg = kDenseReduceSubGroupSize / lanes_per_row;
      constexpr uint32_t kSubGroupsPerWG = 4;
      const uint32_t rows_unroll =
          (m_size >= max_subgroups * rows_per_sg * 8) ? 4u : 1u;
      const uint32_t rows_per_wg = kSubGroupsPerWG * rows_per_sg * rows_unroll;
      const size_t num_wgs = (m_size + rows_per_wg - 1) / rows_per_wg;
      const size_t wg_size = kSubGroupsPerWG * kDenseReduceSubGroupSize;
      if (lanes_per_row == 4) {
        submit_dense_kernel(
            q,
            num_wgs * wg_size,
            wg_size,
            DenseInnerSubSGKernel<scalar_t, out_scalar_t, VEC, 4>{
                src, dst, layout, rows_unroll});
      } else if (lanes_per_row == 8) {
        submit_dense_kernel(
            q,
            num_wgs * wg_size,
            wg_size,
            DenseInnerSubSGKernel<scalar_t, out_scalar_t, VEC, 8>{
                src, dst, layout, rows_unroll});
      } else {
        submit_dense_kernel(
            q,
            num_wgs * wg_size,
            wg_size,
            DenseInnerSubSGKernel<scalar_t, out_scalar_t, VEC, 16>{
                src, dst, layout, rows_unroll});
      }
      return;
    }
  }

  // Row-cooperative subgroup / work-group reduction for medium and long K.
  uint32_t sg_per_row = 1;
  while (sg_per_row < 8 && m_size * sg_per_row < max_subgroups * 2 &&
         vecs_per_row >= (sg_per_row * 2) * kDenseReduceSubGroupSize * 2) {
    sg_per_row <<= 1;
  }

  if (sg_per_row == 1) {
    const uint32_t sgs_per_wg = (m_size < max_subgroups) ? 2u : 4u;
    const size_t num_wgs = (m_size + sgs_per_wg - 1) / sgs_per_wg;
    const size_t wg_size = sgs_per_wg * kDenseReduceSubGroupSize;
    submit_dense_kernel(
        q,
        num_wgs * wg_size,
        wg_size,
        DenseInnerRowKernel<scalar_t, out_scalar_t, VEC, false>{
            EmptySLM{}, src, dst, layout, 1u, 1u});
  } else {
    const uint32_t sgs_per_wg = std::max<uint32_t>(4u, sg_per_row);
    const uint32_t rows_per_wg = sgs_per_wg / sg_per_row;
    const size_t num_wgs = (m_size + rows_per_wg - 1) / rows_per_wg;
    const size_t wg_size = sgs_per_wg * kDenseReduceSubGroupSize;
    submit_dense_slm_kernel(
        q,
        num_wgs * wg_size,
        wg_size,
        sgs_per_wg,
        [=](sycl::local_accessor<float, 1> slm) {
          return DenseInnerRowKernel<scalar_t, out_scalar_t, VEC, true>{
              slm, src, dst, layout, sg_per_row, 1u};
        });
  }
}

template <typename scalar_t, typename out_scalar_t, int VEC>
inline void launch_dense_outer_vec(
    const scalar_t* src,
    out_scalar_t* dst,
    const DenseOuterLayout& layout,
    const c10::Device& device) {
  auto& q = at::xpu::getCurrentXPUStream(device.index()).queue();
  const uint32_t max_subgroups = std::max<uint32_t>(
      64u,
      static_cast<uint32_t>(
          at::xpu::getDeviceMaxWorkItems(device.index()) /
          kDenseReduceSubGroupSize));

  constexpr uint64_t kMaxSplitKTempBytes = 32ull << 20;
  constexpr uint32_t kMaxOuterSplits = 64;

  if constexpr (VEC >= 2) {
    if (layout.in_k_stride == layout.c_size && (layout.c_size % VEC == 0)) {
      const uint32_t v_vecs = layout.c_size / VEC;
      const uint32_t g = std::gcd<uint32_t>(v_vecs, kDenseReduceSubGroupSize);
      const uint32_t k_per_cycle = kDenseReduceSubGroupSize / g;
      if constexpr (sizeof(scalar_t) == 2 && VEC == 8) {
        if (v_vecs <= 12 && (v_vecs / g) == 3 &&
            layout.k_size >= k_per_cycle * 2) {
          // Use VEC=4 (8B/work-item = 256B subgroup burst) so 3 vector
          // accumulators stay in small-register mode for full XVE thread
          // occupancy.
          launch_dense_outer_vec<scalar_t, out_scalar_t, 4>(
              src, dst, layout, device);
          return;
        }
      }
      if (v_vecs <= 24 && (v_vecs / g) == 3 &&
          layout.k_size >= k_per_cycle * 2) {
        uint32_t g_shift = 0;
        while ((1u << g_shift) < g) {
          ++g_shift;
        }
        const uint32_t max_wg_sgs = std::min<uint32_t>(
            8u,
            static_cast<uint32_t>(
                at::xpu::getKernelMaxWorkGroupSize<
                    DenseOuterU3Kernel<scalar_t, out_scalar_t, VEC>>(
                    device.index()) /
                kDenseReduceSubGroupSize));
        uint32_t sg_k = 2;
        while (sg_k < max_wg_sgs &&
               layout.k_size >= (sg_k * 2) * k_per_cycle * 2) {
          sg_k <<= 1;
        }
        uint32_t gk_count = 1;
        const uint32_t total_cycles = layout.k_size / k_per_cycle;
        if (layout.b_size * sg_k < max_subgroups && total_cycles >= sg_k * 8) {
          const uint32_t needed_gk =
              (max_subgroups * 2 + layout.b_size * sg_k - 1) /
              (layout.b_size * sg_k);
          const uint32_t max_gk = total_cycles / (sg_k * 4);
          const uint64_t row_bytes = static_cast<uint64_t>(layout.b_size) *
              layout.c_size * sizeof(float);
          const uint32_t mem_gk = row_bytes > 0
              ? static_cast<uint32_t>(std::min<uint64_t>(
                    kMaxOuterSplits, kMaxSplitKTempBytes / row_bytes))
              : 1u;
          gk_count = std::min<uint32_t>(needed_gk, std::min(max_gk, mem_gk));
          gk_count = std::max<uint32_t>(1u, gk_count);
        }
        const size_t wg_size = sg_k * kDenseReduceSubGroupSize;
        const size_t slm_elems =
            static_cast<size_t>(sg_k) * k_per_cycle * layout.c_size;
        if (gk_count > 1) {
          auto partial = at::empty(
              {static_cast<int64_t>(layout.b_size),
               static_cast<int64_t>(gk_count),
               static_cast<int64_t>(layout.c_size)},
              at::TensorOptions().dtype(at::kFloat).device(device));
          DenseOuterLayout stage1_layout = layout;
          stage1_layout.has_scale = false;
          stage1_layout.scale = 1.0f;
          stage1_layout.aligned_out =
              ((layout.c_size * sizeof(float)) % 16 == 0);
          const size_t num_wgs = static_cast<size_t>(layout.b_size) * gk_count;
          float* partial_ptr = partial.data_ptr<float>();
          submit_dense_slm_kernel(
              q,
              num_wgs * wg_size,
              wg_size,
              slm_elems,
              [=](sycl::local_accessor<float, 1> slm) {
                return DenseOuterU3Kernel<scalar_t, float, VEC>{
                    slm,
                    src,
                    partial_ptr,
                    stage1_layout,
                    v_vecs,
                    g,
                    g_shift,
                    k_per_cycle,
                    sg_k,
                    gk_count};
              });
          DenseOuterLayout stage2_layout{
              layout.b_size,
              gk_count,
              layout.c_size,
              static_cast<uint64_t>(gk_count) * layout.c_size,
              layout.c_size,
              layout.out_b_stride,
              layout.scale,
              layout.has_scale,
              layout.aligned_out};
          constexpr int kStage2Vec =
              (sizeof(scalar_t) == 2 && VEC == 8) ? 4 : VEC;
          launch_dense_outer_vec<float, out_scalar_t, kStage2Vec>(
              partial_ptr, dst, stage2_layout, device);
          return;
        }
        const size_t num_wgs = layout.b_size;
        submit_dense_slm_kernel(
            q,
            num_wgs * wg_size,
            wg_size,
            slm_elems,
            [=](sycl::local_accessor<float, 1> slm) {
              return DenseOuterU3Kernel<scalar_t, out_scalar_t, VEC>{
                  slm,
                  src,
                  dst,
                  layout,
                  v_vecs,
                  g,
                  g_shift,
                  k_per_cycle,
                  sg_k,
                  1u};
            });
        return;
      }
    }
  }

  const uint32_t n_vecs = (layout.c_size + VEC - 1) / VEC;
  uint32_t c_lanes = 1;
  uint32_t c_lanes_shift = 0;
  if (n_vecs < kDenseReduceSubGroupSize && (n_vecs & (n_vecs - 1)) != 0) {
    // Non-power-of-two n_vecs < 32: keep k_lanes == 1 so active work-items
    // 0..n_vecs-1 issue one contiguous vector load instead of a gather.
    c_lanes = kDenseReduceSubGroupSize;
    c_lanes_shift = 5;
  } else {
    while (c_lanes < kDenseReduceSubGroupSize && c_lanes < n_vecs) {
      c_lanes <<= 1;
      ++c_lanes_shift;
    }
  }
  const uint32_t k_lanes = kDenseReduceSubGroupSize >> c_lanes_shift;
  const uint32_t c_tiles_per_b = (n_vecs + c_lanes - 1) / c_lanes;
  const uint32_t total_bc_tiles = layout.b_size * c_tiles_per_b;

  // Split deep K across up to 8 subgroups per work-group to keep the active
  // batch working set compact in L2 cache and TLB.
  uint32_t sg_k = 1;
  while (sg_k < 8 && layout.k_size >= (sg_k * 2) * k_lanes * 8) {
    sg_k <<= 1;
  }

  uint32_t gk_count = 1;
  if (total_bc_tiles * sg_k < max_subgroups &&
      layout.k_size >= sg_k * k_lanes * 32) {
    const uint32_t target_groups = max_subgroups * 2;
    const uint32_t needed_gk =
        (target_groups + total_bc_tiles * sg_k - 1) / (total_bc_tiles * sg_k);
    const uint32_t max_gk = layout.k_size / (sg_k * k_lanes * 16);
    const uint64_t row_bytes =
        static_cast<uint64_t>(layout.b_size) * layout.c_size * sizeof(float);
    const uint32_t mem_gk = row_bytes > 0
        ? static_cast<uint32_t>(std::min<uint64_t>(
              kMaxOuterSplits, kMaxSplitKTempBytes / row_bytes))
        : 1u;
    gk_count =
        std::clamp<uint32_t>(needed_gk, 1u, std::min<uint32_t>(max_gk, mem_gk));
  }

  const auto submit_outer =
      [&](auto* out_ptr, const DenseOuterLayout& out_layout, uint32_t splits) {
        using out_t = std::remove_pointer_t<decltype(out_ptr)>;
        const uint32_t total_tasks = total_bc_tiles * splits;
        const uint32_t total_k_slices = sg_k * k_lanes;
        if (total_k_slices == 1) {
          const uint32_t sgs_per_wg = (total_tasks < max_subgroups) ? 2u : 4u;
          const size_t num_wgs = (total_tasks + sgs_per_wg - 1) / sgs_per_wg;
          const size_t wg_size = sgs_per_wg * kDenseReduceSubGroupSize;
          submit_dense_kernel(
              q,
              num_wgs * wg_size,
              wg_size,
              DenseOuterKernel<scalar_t, out_t, VEC, false>{
                  EmptySLM{},
                  src,
                  out_ptr,
                  out_layout,
                  c_lanes,
                  c_lanes_shift,
                  c_tiles_per_b,
                  1u,
                  splits});
        } else if (sg_k == 1) {
          const uint32_t sgs_per_wg = (total_tasks < max_subgroups) ? 2u : 4u;
          const size_t num_wgs = (total_tasks + sgs_per_wg - 1) / sgs_per_wg;
          const size_t wg_size = sgs_per_wg * kDenseReduceSubGroupSize;
          const size_t slm_elems =
              static_cast<size_t>(sgs_per_wg) * (k_lanes - 1) * VEC * c_lanes;
          submit_dense_slm_kernel(
              q,
              num_wgs * wg_size,
              wg_size,
              slm_elems,
              [=](sycl::local_accessor<float, 1> slm) {
                return DenseOuterKernel<scalar_t, out_t, VEC, true>{
                    slm,
                    src,
                    out_ptr,
                    out_layout,
                    c_lanes,
                    c_lanes_shift,
                    c_tiles_per_b,
                    1u,
                    splits};
              });
        } else {
          const size_t num_wgs = total_tasks;
          const size_t wg_size = sg_k * kDenseReduceSubGroupSize;
          const size_t slm_elems =
              static_cast<size_t>(total_k_slices - 1) * VEC * c_lanes;
          submit_dense_slm_kernel(
              q,
              num_wgs * wg_size,
              wg_size,
              slm_elems,
              [=](sycl::local_accessor<float, 1> slm) {
                return DenseOuterKernel<scalar_t, out_t, VEC, true>{
                    slm,
                    src,
                    out_ptr,
                    out_layout,
                    c_lanes,
                    c_lanes_shift,
                    c_tiles_per_b,
                    sg_k,
                    splits};
              });
        }
      };

  if (gk_count > 1) {
    const int64_t partial_elems = static_cast<int64_t>(layout.b_size) *
        gk_count * static_cast<int64_t>(layout.c_size);
    auto partial = at::empty(
        {partial_elems}, at::TensorOptions().dtype(at::kFloat).device(device));
    float* partial_ptr = partial.data_ptr<float>();

    DenseOuterLayout stage1_layout = layout;
    stage1_layout.scale = 1.0f;
    stage1_layout.has_scale = false;
    stage1_layout.aligned_out =
        ((static_cast<uint64_t>(layout.c_size) * sizeof(float)) %
             std::min<size_t>(16, VEC * sizeof(float)) ==
         0);
    submit_outer(partial_ptr, stage1_layout, gk_count);

    const uint32_t in2_align = std::gcd<uintptr_t>(
        16u, static_cast<uintptr_t>(layout.c_size) * sizeof(float));
    uint32_t out_al =
        std::gcd<uintptr_t>(16u, reinterpret_cast<uintptr_t>(dst));
    if (layout.b_size > 1) {
      out_al = std::gcd<uintptr_t>(
          out_al, layout.out_b_stride * sizeof(out_scalar_t));
    }
    DenseOuterLayout stage2_layout{
        layout.b_size,
        gk_count,
        layout.c_size,
        static_cast<uint64_t>(gk_count) * layout.c_size,
        layout.c_size,
        layout.out_b_stride,
        layout.scale,
        layout.has_scale,
        false};
    if (in2_align >= 16) {
      stage2_layout.aligned_out =
          (out_al >= std::min<uint32_t>(16u, 4u * sizeof(out_scalar_t)));
      launch_dense_outer_vec<float, out_scalar_t, 4>(
          partial_ptr, dst, stage2_layout, device);
    } else if (in2_align >= 8) {
      stage2_layout.aligned_out = (out_al >= 2u * sizeof(out_scalar_t));
      launch_dense_outer_vec<float, out_scalar_t, 2>(
          partial_ptr, dst, stage2_layout, device);
    } else {
      launch_dense_outer_vec<float, out_scalar_t, 1>(
          partial_ptr, dst, stage2_layout, device);
    }
    return;
  }

  submit_outer(dst, layout, 1u);
}

template <typename scalar_t, typename out_scalar_t>
inline void dispatch_dense_inner(
    const scalar_t* src,
    out_scalar_t* dst,
    DenseInnerLayout layout,
    const c10::Device& device) {
  uint32_t align = std::gcd<uintptr_t>(16u, reinterpret_cast<uintptr_t>(src));
  align = std::gcd<uintptr_t>(align, layout.in_r_stride * sizeof(scalar_t));
  if (layout.b_size > 1) {
    align = std::gcd<uintptr_t>(align, layout.in_b_stride * sizeof(scalar_t));
  }

  if constexpr (sizeof(scalar_t) == 2) {
    if (align >= 16 || (align < 8 && layout.k_size >= 16)) {
      layout.fast_aligned = (align >= 16) && (layout.k_size % 8 == 0);
      launch_dense_inner_vec<scalar_t, out_scalar_t, 8>(
          src, dst, layout, device);
    } else if (align >= 8) {
      layout.fast_aligned = (layout.k_size % 4 == 0);
      launch_dense_inner_vec<scalar_t, out_scalar_t, 4>(
          src, dst, layout, device);
    } else if (align >= 4) {
      layout.fast_aligned = (layout.k_size % 2 == 0);
      launch_dense_inner_vec<scalar_t, out_scalar_t, 2>(
          src, dst, layout, device);
    } else {
      layout.fast_aligned = true;
      launch_dense_inner_vec<scalar_t, out_scalar_t, 1>(
          src, dst, layout, device);
    }
  } else {
    static_assert(sizeof(scalar_t) == 4);
    if (align >= 16 || layout.k_size >= 16) {
      layout.fast_aligned = (align >= 16) && (layout.k_size % 4 == 0);
      launch_dense_inner_vec<scalar_t, out_scalar_t, 4>(
          src, dst, layout, device);
    } else if (align >= 8) {
      layout.fast_aligned = (layout.k_size % 2 == 0);
      launch_dense_inner_vec<scalar_t, out_scalar_t, 2>(
          src, dst, layout, device);
    } else {
      layout.fast_aligned = true;
      launch_dense_inner_vec<scalar_t, out_scalar_t, 1>(
          src, dst, layout, device);
    }
  }
}

template <typename scalar_t, typename out_scalar_t>
inline void dispatch_dense_outer(
    const scalar_t* src,
    out_scalar_t* dst,
    DenseOuterLayout layout,
    const c10::Device& device) {
  uint32_t in_align =
      std::gcd<uintptr_t>(16u, reinterpret_cast<uintptr_t>(src));
  if (layout.k_size > 1) {
    in_align =
        std::gcd<uintptr_t>(in_align, layout.in_k_stride * sizeof(scalar_t));
  }
  if (layout.b_size > 1) {
    in_align =
        std::gcd<uintptr_t>(in_align, layout.in_b_stride * sizeof(scalar_t));
  }

  uint32_t out_align =
      std::gcd<uintptr_t>(16u, reinterpret_cast<uintptr_t>(dst));
  if (layout.b_size > 1) {
    out_align = std::gcd<uintptr_t>(
        out_align, layout.out_b_stride * sizeof(out_scalar_t));
  }

  const uint32_t max_vec =
      std::min<uint32_t>(16u / sizeof(scalar_t), in_align / sizeof(scalar_t));

  if constexpr (sizeof(scalar_t) == 2) {
    if (max_vec >= 8 && layout.c_size >= 8) {
      layout.aligned_out =
          (out_align >= std::min<uint32_t>(16u, 8u * sizeof(out_scalar_t)));
      launch_dense_outer_vec<scalar_t, out_scalar_t, 8>(
          src, dst, layout, device);
    } else if (max_vec >= 4 && layout.c_size >= 4) {
      layout.aligned_out =
          (out_align >= std::min<uint32_t>(16u, 4u * sizeof(out_scalar_t)));
      launch_dense_outer_vec<scalar_t, out_scalar_t, 4>(
          src, dst, layout, device);
    } else if (max_vec >= 2 && layout.c_size >= 2) {
      layout.aligned_out = (out_align >= 2u * sizeof(out_scalar_t));
      launch_dense_outer_vec<scalar_t, out_scalar_t, 2>(
          src, dst, layout, device);
    } else {
      layout.aligned_out = false;
      launch_dense_outer_vec<scalar_t, out_scalar_t, 1>(
          src, dst, layout, device);
    }
  } else {
    static_assert(sizeof(scalar_t) == 4);
    if (max_vec >= 4 && layout.c_size >= 4) {
      layout.aligned_out = (out_align >= 16u);
      launch_dense_outer_vec<scalar_t, out_scalar_t, 4>(
          src, dst, layout, device);
    } else if (max_vec >= 2 && layout.c_size >= 2) {
      layout.aligned_out = (out_align >= 8u);
      launch_dense_outer_vec<scalar_t, out_scalar_t, 2>(
          src, dst, layout, device);
    } else {
      layout.aligned_out = false;
      launch_dense_outer_vec<scalar_t, out_scalar_t, 1>(
          src, dst, layout, device);
    }
  }
}

template <typename T>
inline constexpr bool is_dense_reduce_dtype_v = std::is_same_v<T, float> ||
    std::is_same_v<T, at::Half> || std::is_same_v<T, at::BFloat16>;

template <
    typename scalar_t,
    typename out_scalar_t,
    typename arg_t,
    typename ops_t,
    typename ident_t>
inline bool try_dense_reduce(
    at::TensorIterator& iter,
    const ops_t& ops,
    const ident_t& ident) {
  if constexpr (
      std::is_same_v<arg_t, float> && std::is_arithmetic_v<ident_t> &&
      is_dense_reduce_dtype_v<scalar_t> &&
      is_dense_reduce_dtype_v<out_scalar_t> &&
      std::is_same_v<native_sycl_op_t<ops_t>, sycl::plus<float>>) {
    if (iter.ntensors() != 2 || iter.noutputs() != 1 ||
        iter.should_accumulate() || !iter.is_final_output() ||
        iter.numel() <= 0 || iter.num_output_elements() <= 0) {
      return false;
    }
    const double ident_d = static_cast<double>(ident);
    if (ident_d != 0.0 || std::signbit(ident_d)) {
      return false;
    }
    const auto dev = iter.device();
    if (at::xpu::getDeviceMaxSubGroupSize(dev.index()) <
        kDenseReduceSubGroupSize) {
      return false;
    }

    const int ndim = iter.ndim();
    const int num_red = iter.num_reduce_dims();
    const auto shape = iter.shape();
    const auto out_strides = iter.strides(0);
    const auto in_strides = iter.strides(1);

    struct DimDesc {
      int64_t size;
      int64_t in_s;
      int64_t out_s;
    };

    DimDesc red[2];
    int n_red = 0;
    for (int d = 0; d < num_red; ++d) {
      if (shape[d] <= 1) {
        continue;
      }
      if (in_strides[d] < 0 ||
          (in_strides[d] % static_cast<int64_t>(sizeof(scalar_t)) != 0)) {
        return false;
      }
      const int64_t in_elem_s =
          in_strides[d] / static_cast<int64_t>(sizeof(scalar_t));
      if (n_red > 0 && red[n_red - 1].in_s * red[n_red - 1].size == in_elem_s) {
        red[n_red - 1].size *= shape[d];
      } else {
        if (n_red >= 1) {
          return false;
        }
        red[n_red++] = {shape[d], in_elem_s, 0};
      }
    }

    DimDesc kept[3];
    int n_kept = 0;
    for (int d = num_red; d < ndim; ++d) {
      if (shape[d] <= 1) {
        continue;
      }
      if (in_strides[d] < 0 || out_strides[d] <= 0 ||
          (in_strides[d] % static_cast<int64_t>(sizeof(scalar_t)) != 0) ||
          (out_strides[d] % static_cast<int64_t>(sizeof(out_scalar_t)) != 0)) {
        return false;
      }
      const int64_t in_elem_s =
          in_strides[d] / static_cast<int64_t>(sizeof(scalar_t));
      const int64_t out_elem_s =
          out_strides[d] / static_cast<int64_t>(sizeof(out_scalar_t));
      if (n_kept > 0 &&
          kept[n_kept - 1].in_s * kept[n_kept - 1].size == in_elem_s &&
          kept[n_kept - 1].out_s * kept[n_kept - 1].size == out_elem_s) {
        kept[n_kept - 1].size *= shape[d];
      } else {
        if (n_kept >= 2) {
          return false;
        }
        kept[n_kept++] = {shape[d], in_elem_s, out_elem_s};
      }
    }

    constexpr int64_t kMaxU32 = static_cast<int64_t>(UINT32_MAX);
    if (iter.numel() > kMaxU32) {
      return false;
    }

    float scale = 1.0f;
    bool has_scale = false;
    if constexpr (requires { ops.factor; }) {
      scale = static_cast<float>(ops.factor);
      has_scale = true;
    }

    const auto* src = static_cast<const scalar_t*>(iter.data_ptr(1));
    auto* dst = static_cast<out_scalar_t*>(iter.data_ptr(0));

    // Case 1: Trivial K == 1 (all reduced dims had size 1).
    if (n_red == 0) {
      if (n_kept == 0) {
        DenseOuterLayout layout{
            1u, 1u, 1u, 0u, 0u, 0u, scale, has_scale, false};
        dispatch_dense_outer<scalar_t, out_scalar_t>(src, dst, layout, dev);
        return true;
      }
      if (kept[0].in_s == 1 && kept[0].out_s == 1) {
        const uint32_t b_size =
            (n_kept == 2) ? static_cast<uint32_t>(kept[1].size) : 1u;
        const uint64_t in_b =
            (n_kept == 2) ? static_cast<uint64_t>(kept[1].in_s) : 0u;
        const uint64_t out_b =
            (n_kept == 2) ? static_cast<uint64_t>(kept[1].out_s) : 0u;
        DenseOuterLayout layout{
            b_size,
            1u,
            static_cast<uint32_t>(kept[0].size),
            in_b,
            0u,
            out_b,
            scale,
            has_scale,
            false};
        dispatch_dense_outer<scalar_t, out_scalar_t>(src, dst, layout, dev);
        return true;
      }
      return false;
    }

    // Case 2: Dense Outer [B, K, C] where C is contiguous in both input and
    // output.
    if (n_kept >= 1 && kept[0].in_s == 1 && kept[0].out_s == 1) {
      const uint32_t b_size =
          (n_kept == 2) ? static_cast<uint32_t>(kept[1].size) : 1u;
      const uint64_t in_b =
          (n_kept == 2) ? static_cast<uint64_t>(kept[1].in_s) : 0u;
      const uint64_t out_b =
          (n_kept == 2) ? static_cast<uint64_t>(kept[1].out_s) : 0u;
      DenseOuterLayout layout{
          b_size,
          static_cast<uint32_t>(red[0].size),
          static_cast<uint32_t>(kept[0].size),
          in_b,
          static_cast<uint64_t>(red[0].in_s),
          out_b,
          scale,
          has_scale,
          false};
      dispatch_dense_outer<scalar_t, out_scalar_t>(src, dst, layout, dev);
      return true;
    }

    // Case 3: Dense Inner [B, R, K] where K is contiguous in input.
    if (red[0].in_s == 1) {
      const uint32_t r_size =
          (n_kept >= 1) ? static_cast<uint32_t>(kept[0].size) : 1u;
      const uint32_t b_size =
          (n_kept == 2) ? static_cast<uint32_t>(kept[1].size) : 1u;
      const uint64_t m64 = static_cast<uint64_t>(b_size) * r_size;
      if (m64 > kMaxU32) {
        return false;
      }
      DenseInnerLayout layout{
          b_size,
          r_size,
          static_cast<uint32_t>(m64),
          static_cast<uint32_t>(red[0].size),
          (n_kept == 2) ? static_cast<uint64_t>(kept[1].in_s) : 0u,
          (n_kept >= 1) ? static_cast<uint64_t>(kept[0].in_s) : 0u,
          (n_kept == 2) ? static_cast<uint64_t>(kept[1].out_s) : 0u,
          (n_kept >= 1) ? static_cast<uint64_t>(kept[0].out_s) : 0u,
          scale,
          has_scale,
          false};
      dispatch_dense_inner<scalar_t, out_scalar_t>(src, dst, layout, dev);
      return true;
    }
  }
  return false;
}

} // namespace at::native::xpu::detail
