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

#include <ATen/AccumulateType.h>
#include <ATen/Dispatch.h>
#include <ATen/ceil_div.h>
#include <ATen/native/TensorIterator.h>
#include <ATen/xpu/XPUContext.h>
#include <comm/SYCLContext.h>
#include <comm/SYCLHelpers.h>

#include <ATen/native/xpu/sycl/DeviceAddCmulCdiv.h>
#include <ATen/native/xpu/sycl/IntegerDivider.h>
#include <ATen/native/xpu/sycl/Loops.h>
#include <ATen/native/xpu/sycl/MemoryAccessUtils.h>
#include <ATen/native/xpu/sycl/PointwiseOpsKernels.h>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <limits>
#include <utility>

namespace at::native::xpu {

template <typename scalar_t>
struct AddcmulFunctor {
  using accscalar_t = at::acc_type_device<scalar_t, kXPU>;
  scalar_t operator()(scalar_t a, scalar_t b, scalar_t c) const {
    auto input = static_cast<accscalar_t>(a);
    auto t1 = static_cast<accscalar_t>(b);
    auto t2 = static_cast<accscalar_t>(c);
    return static_cast<scalar_t>(pointwise_op_impl(
        input, t1, t2, alpha_, std::multiplies<accscalar_t>{}));
  }

  AddcmulFunctor(accscalar_t alpha) : alpha_(alpha) {}

 private:
  accscalar_t alpha_;
};

template <typename scalar_t>
struct AddcmulCpuScalarFunctor {
  using accscalar_t = at::acc_type_device<scalar_t, kXPU>;
  scalar_t operator()(scalar_t a, scalar_t b) const {
    return static_cast<accscalar_t>(a) +
        alpha_ * static_cast<accscalar_t>(b) * c_val_;
  }

  AddcmulCpuScalarFunctor(accscalar_t alpha, accscalar_t c_val)
      : alpha_(alpha), c_val_(c_val) {}

 private:
  accscalar_t alpha_;
  accscalar_t c_val_;
};

template <typename scalar_t>
struct AddcmulComplexFunctor {
  scalar_t operator()(scalar_t a, scalar_t b, scalar_t c) const {
    return a + alpha_ * b * c;
  }

  AddcmulComplexFunctor(scalar_t alpha) : alpha_(alpha) {}

 private:
  scalar_t alpha_;
};

template <typename scalar_t>
struct AddcmulComplexCpuScalarFunctor {
  scalar_t operator()(scalar_t a, scalar_t b) const {
    return a + alpha_ * b * c_val_;
  }

  AddcmulComplexCpuScalarFunctor(scalar_t alpha, scalar_t c_val)
      : alpha_(alpha), c_val_(c_val) {}

 private:
  scalar_t alpha_;
  scalar_t c_val_;
};

void addcmul_kernel(TensorIteratorBase& iter, const Scalar& value) {
  TORCH_CHECK(
      !iter.is_cpu_scalar(1),
      "CPU Scalar support for self argument is not supported when "
      "calling addcmul on XPU tensors.");

  TORCH_CHECK(
      !iter.is_cpu_scalar(2),
      "CPU Scalar support for tensor1 argument is not supported when "
      "calling addcmul on XPU tensors. "
      "However, CPU Scalar support for tensor2 is supported, "
      "please swap your tensor1 and tensor2 terms.");

  auto dtype = iter.common_dtype();
  if (iter.is_cpu_scalar(3)) {
    if (at::isComplexType(dtype)) {
      AT_DISPATCH_COMPLEX_TYPES(dtype, "addcmul_xpu", [&]() {
        auto alpha = value.to<scalar_t>();
        auto c_val = iter.scalar_value<scalar_t>(3);
        iter.remove_operand(3);
        gpu_kernel(
            iter, AddcmulComplexCpuScalarFunctor<scalar_t>(alpha, c_val));
      });
    } else {
      AT_DISPATCH_ALL_TYPES_AND2(
          at::ScalarType::Half,
          at::ScalarType::BFloat16,
          iter.dtype(),
          "addcmul_xpu",
          [&]() {
            using accscalar_t = at::acc_type_device<scalar_t, kXPU>;
            auto alpha = value.to<accscalar_t>();
            auto c_val = iter.scalar_value<accscalar_t>(3);
            iter.remove_operand(3);
            gpu_kernel(iter, AddcmulCpuScalarFunctor<scalar_t>(alpha, c_val));
          });
    }
  } else if (at::isComplexType(dtype)) {
    AT_DISPATCH_COMPLEX_TYPES(dtype, "addcmul_xpu", [&]() {
      auto alpha = value.to<scalar_t>();
      gpu_kernel(iter, AddcmulComplexFunctor<scalar_t>(alpha));
    });
  } else {
    AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND2(
        at::ScalarType::Half,
        at::ScalarType::BFloat16,
        iter.dtype(),
        "addcmul_xpu",
        [&]() {
          using accscalar_t = at::acc_type_device<scalar_t, kXPU>;
          auto alpha = value.to<accscalar_t>();
          gpu_kernel(iter, AddcmulFunctor<scalar_t>(alpha));
        });
  }
}

template <typename scalar_t>
struct AddcdivFunctor {
  using accscalar_t = at::acc_type_device<scalar_t, kXPU>;
  scalar_t operator()(scalar_t a, scalar_t b, scalar_t c) const {
    return a + alpha_ * (b / static_cast<accscalar_t>(c));
  }

  AddcdivFunctor(accscalar_t alpha) : alpha_(alpha) {}

 private:
  accscalar_t alpha_;
};

template <typename scalar_t>
struct AddcdivComplexFunctor {
  scalar_t operator()(scalar_t a, scalar_t b, scalar_t c) const {
    return a + alpha_ * (b / c);
  }

  AddcdivComplexFunctor(scalar_t alpha) : alpha_(alpha) {}

 private:
  scalar_t alpha_;
};

void addcdiv_kernel(TensorIteratorBase& iter, const Scalar& value) {
  auto dtype = iter.common_dtype();
  if (at::isComplexType(dtype)) {
    AT_DISPATCH_COMPLEX_TYPES(dtype, "addcdiv_xpu", [&]() {
      auto alpha = value.to<scalar_t>();
      AddcdivComplexFunctor<scalar_t> f(alpha);
      gpu_kernel(iter, f);
    });
  } else {
    AT_DISPATCH_ALL_TYPES_AND2(
        at::ScalarType::Half,
        at::ScalarType::BFloat16,
        iter.dtype(),
        "addcdiv_xpu",
        [&]() {
          using accscalar_t = at::acc_type_device<scalar_t, kXPU>;
          auto alpha = value.to<accscalar_t>();
          AddcdivFunctor<scalar_t> f(alpha);
          gpu_kernel(iter, f);
        });
  }
}

namespace mse_bwd_detail {

namespace intelex = sycl::ext::intel::experimental;

constexpr int kSubgroupSize = 32;
constexpr int kVecBytes = 16;
constexpr size_t kCacheLineBytes = 64;
constexpr size_t kMinNhwcChannelBytes = 32;
constexpr int kDenseVecsPerItem = 2;

// Shared Local Memory (SLM) tile geometry for 2-byte NHWC -> NCHW transpose:
// 64 x 128 elements = 16 KB SLM with WG=256 (8 subgroups), fitting 4 WGs/core
// on 64 KB SLM GPUs and 8 WGs/core (full thread-slot occupancy) on 128 KB GPUs.
constexpr int kTile2BWgSize = 256;
constexpr uint32_t kTile2BS = 128;
constexpr uint32_t kTile2BC = 64;
constexpr uint32_t kTile2BVecElems = kVecBytes / 2;
constexpr uint32_t kTile2BPairsPerRow = kTile2BS / 2;
constexpr uint32_t kTile2BCacheLinePairs = kCacheLineBytes / sizeof(uint32_t);
constexpr size_t kTile2BSlmBytes =
    kTile2BC * kTile2BPairsPerRow * sizeof(uint32_t);
constexpr uint32_t kTile2BNumSubgroups = kTile2BWgSize / kSubgroupSize;
constexpr uint32_t kTile2BColsPerWg = kTile2BC / kTile2BVecElems;
constexpr uint32_t kTile2BRowsPerStep = kTile2BWgSize / kTile2BColsPerWg;
constexpr uint32_t kTile2BReadSteps = kTile2BPairsPerRow / kTile2BRowsPerStep;
constexpr uint32_t kTile2BWriteSteps = kTile2BC / kTile2BNumSubgroups;
constexpr uint32_t kTile2BWriteHalves = kTile2BPairsPerRow / kSubgroupSize;
// 32 banks / 8 column groups = 4 -> shift by 2 for bank-conflict-free swizzle.
constexpr uint32_t kTile2BSwzShift = 2;

// SLM tile geometry for 4-byte (float32) NHWC -> NCHW transpose:
// 64 x 64 floats = 16 KB SLM with WG=256 (8 subgroups).
constexpr int kTile4BWgSize = 256;
constexpr uint32_t kTile4BS = 64;
constexpr uint32_t kTile4BC = 64;
constexpr uint32_t kTile4BVecElems = kVecBytes / sizeof(float);
constexpr size_t kTile4BSlmBytes = kTile4BC * kTile4BS * sizeof(float);
constexpr uint32_t kTile4BNumSubgroups = kTile4BWgSize / kSubgroupSize;
constexpr uint32_t kTile4BColsPerWg = kTile4BC / kTile4BVecElems;
constexpr uint32_t kTile4BRowsPerStep = kTile4BWgSize / kTile4BColsPerWg;
constexpr uint32_t kTile4BReadSteps = kTile4BS / kTile4BRowsPerStep;
constexpr uint32_t kTile4BWriteSteps = kTile4BC / kTile4BNumSubgroups;
constexpr uint32_t kTile4BWriteHalves = kTile4BS / kSubgroupSize;
// 32 banks / 16 column groups = 2 -> shift by 1 for bank-conflict-free swizzle.
constexpr uint32_t kTile4BSwzShift = 1;

enum class GradOutMode : int { Scalar = 0, Nhwc = 1, Nchw = 2 };

template <typename scalar_t, int GoMode>
C10_ALWAYS_INLINE scalar_t eval_mse_phase1(
    scalar_t input_val,
    scalar_t target_val,
    scalar_t go_val,
    scalar_t alpha,
    scalar_t go_scalar) {
  const scalar_t d = alpha * (input_val - target_val);
  if constexpr (GoMode == static_cast<int>(GradOutMode::Scalar)) {
    return d * go_scalar;
  } else if constexpr (GoMode == static_cast<int>(GradOutMode::Nhwc)) {
    return d * go_val;
  }
  return d;
}

template <typename scalar_t, int GoMode, bool FullTile>
C10_ALWAYS_INLINE void load_and_store_vec8_to_slm(
    const memory::aligned_vector<scalar_t, kTile2BVecElems>* RESTRICT in_vecs,
    const memory::aligned_vector<scalar_t, kTile2BVecElems>* RESTRICT tgt_vecs,
    const memory::aligned_vector<scalar_t, kTile2BVecElems>* RESTRICT go_vecs,
    uint32_t v_off0,
    uint32_t c_vec_stride,
    bool has_s1,
    scalar_t alpha,
    scalar_t go_scalar,
    memory::aligned_vector<scalar_t, 2>* RESTRICT slm_ptr,
    uint32_t c_off,
    uint32_t swz) {
  using Vec8 = memory::aligned_vector<scalar_t, kTile2BVecElems>;
  using Pair = memory::aligned_vector<scalar_t, 2>;
  const Vec8 in0 = in_vecs[v_off0];
  const Vec8 tgt0 = tgt_vecs[v_off0];
  Vec8 g0;
  if constexpr (GoMode == static_cast<int>(GradOutMode::Nhwc)) {
    g0 = go_vecs[v_off0];
  }
  if (FullTile || has_s1) {
    const Vec8 in1 = in_vecs[v_off0 + c_vec_stride];
    const Vec8 tgt1 = tgt_vecs[v_off0 + c_vec_stride];
    Vec8 g1;
    if constexpr (GoMode == static_cast<int>(GradOutMode::Nhwc)) {
      g1 = go_vecs[v_off0 + c_vec_stride];
    }
#pragma unroll
    for (uint32_t k = 0; k < kTile2BVecElems; ++k) {
      Pair pair;
      const scalar_t gv0 =
          (GoMode == static_cast<int>(GradOutMode::Nhwc)) ? g0[k] : scalar_t{};
      const scalar_t gv1 =
          (GoMode == static_cast<int>(GradOutMode::Nhwc)) ? g1[k] : scalar_t{};
      pair[0] = eval_mse_phase1<scalar_t, GoMode>(
          in0[k], tgt0[k], gv0, alpha, go_scalar);
      pair[1] = eval_mse_phase1<scalar_t, GoMode>(
          in1[k], tgt1[k], gv1, alpha, go_scalar);
      slm_ptr[(c_off + k) * kTile2BPairsPerRow + swz] = pair;
    }
  } else {
#pragma unroll
    for (uint32_t k = 0; k < kTile2BVecElems; ++k) {
      Pair pair;
      const scalar_t gv0 =
          (GoMode == static_cast<int>(GradOutMode::Nhwc)) ? g0[k] : scalar_t{};
      pair[0] = eval_mse_phase1<scalar_t, GoMode>(
          in0[k], tgt0[k], gv0, alpha, go_scalar);
      pair[1] = scalar_t{};
      slm_ptr[(c_off + k) * kTile2BPairsPerRow + swz] = pair;
    }
  }
}

} // namespace mse_bwd_detail

// 2-byte (BFloat16 / Half) 4D NHWC [N, S, C] -> NCHW [N, C, S] SLM
// tile-transpose (64 x 128 = 16 KB XOR-swizzled SLM, WG = 256).
template <typename scalar_t, int GoMode>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY(
    (syclexp::sub_group_size<mse_bwd_detail::kSubgroupSize>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((mse_bwd_detail::intelex::grf_size<128>))
void mse_bwd_cl_to_nchw_2b_kernel(
    const scalar_t* RESTRICT in_ptr,
    const scalar_t* RESTRICT tgt_ptr,
    const scalar_t* RESTRICT go_ptr,
    scalar_t* RESTRICT out_ptr,
    uint32_t channels,
    uint32_t spatial_size,
    at::detail::IntDivider<uint32_t> cs_div,
    at::detail::IntDivider<uint32_t> s_div,
    scalar_t alpha,
    bool vec_read,
    bool aligned_write) {
  using namespace mse_bwd_detail;
  using Vec8 = memory::aligned_vector<scalar_t, kTile2BVecElems>;
  using Pair = memory::aligned_vector<scalar_t, 2>;
  static_assert(sizeof(Vec8) == kVecBytes && alignof(Vec8) == kVecBytes);
  static_assert(sizeof(Pair) == 4 && alignof(Pair) == 4);

  auto item = syclext::this_work_item::get_nd_item<1>();
  const uint32_t wg_id = static_cast<uint32_t>(item.get_group(0));
  const uint32_t local_id = static_cast<uint32_t>(item.get_local_id(0));
  const auto dm_cs = cs_div.divmod(wg_id);
  const auto dm_s = s_div.divmod(dm_cs.mod);
  const uint32_t batch_idx = dm_cs.div;
  const uint32_t c_base = dm_s.div * kTile2BC;
  const uint32_t s_base = dm_s.mod * kTile2BS;
  const uint32_t col_grp = local_id & (kTile2BColsPerWg - 1u);
  const uint32_t sr_grp = local_id / kTile2BColsPerWg;
  const uint32_t c_off = col_grp * kTile2BVecElems;
  const uint32_t c_idx = c_base + c_off;

  scalar_t go_scalar{};
  if constexpr (GoMode == static_cast<int>(GradOutMode::Scalar)) {
    go_scalar = *go_ptr;
  }

  Pair* RESTRICT slm_ptr =
      sycl::address_space_cast<
          sycl::access::address_space::local_space,
          sycl::access::decorated::no>(
          static_cast<Pair*>(syclexp::get_work_group_scratch_memory()))
          .get();
  const bool full_tile =
      (c_base + kTile2BC <= channels) && (s_base + kTile2BS <= spatial_size);

  if (vec_read) {
    const Vec8* RESTRICT in_vecs = reinterpret_cast<const Vec8*>(in_ptr);
    const Vec8* RESTRICT tgt_vecs = reinterpret_cast<const Vec8*>(tgt_ptr);
    const Vec8* RESTRICT go_vecs = reinterpret_cast<const Vec8*>(go_ptr);
    const uint32_t c_vec_stride = channels / kTile2BVecElems;
    if (full_tile) {
#pragma unroll
      for (uint32_t step = 0; step < kTile2BReadSteps; ++step) {
        const uint32_t sr = sr_grp + step * kTile2BRowsPerStep;
        const uint32_t swz = sr ^ (col_grp << kTile2BSwzShift);
        const uint32_t v_off0 =
            (batch_idx * spatial_size + (s_base + 2u * sr)) * c_vec_stride +
            (c_idx / kTile2BVecElems);
        load_and_store_vec8_to_slm<scalar_t, GoMode, true>(
            in_vecs,
            tgt_vecs,
            go_vecs,
            v_off0,
            c_vec_stride,
            true,
            alpha,
            go_scalar,
            slm_ptr,
            c_off,
            swz);
      }
    } else {
      for (uint32_t step = 0; step < kTile2BReadSteps; ++step) {
        const uint32_t sr = sr_grp + step * kTile2BRowsPerStep;
        const uint32_t s0 = s_base + 2u * sr;
        if (s0 < spatial_size && c_idx < channels) {
          const uint32_t swz = sr ^ (col_grp << kTile2BSwzShift);
          const uint32_t v_off0 =
              (batch_idx * spatial_size + s0) * c_vec_stride +
              (c_idx / kTile2BVecElems);
          load_and_store_vec8_to_slm<scalar_t, GoMode, false>(
              in_vecs,
              tgt_vecs,
              go_vecs,
              v_off0,
              c_vec_stride,
              s0 + 1u < spatial_size,
              alpha,
              go_scalar,
              slm_ptr,
              c_off,
              swz);
        }
      }
    }
  } else {
    for (uint32_t step = 0; step < kTile2BReadSteps; ++step) {
      const uint32_t sr = sr_grp + step * kTile2BRowsPerStep;
      const uint32_t s0 = s_base + 2u * sr;
      if (s0 < spatial_size && c_idx < channels) {
        const bool has_s1 = (s0 + 1u < spatial_size);
        const uint32_t swz = sr ^ (col_grp << kTile2BSwzShift);
        const size_t off0 =
            (static_cast<size_t>(batch_idx) * spatial_size + s0) * channels +
            c_idx;
        for (uint32_t k = 0; k < kTile2BVecElems; ++k) {
          if (c_idx + k < channels) {
            Pair pair;
            scalar_t g0{}, g1{};
            if constexpr (GoMode == static_cast<int>(GradOutMode::Nhwc)) {
              g0 = go_ptr[off0 + k];
              if (has_s1) {
                g1 = go_ptr[off0 + channels + k];
              }
            }
            pair[0] = eval_mse_phase1<scalar_t, GoMode>(
                in_ptr[off0 + k], tgt_ptr[off0 + k], g0, alpha, go_scalar);
            pair[1] = has_s1 ? eval_mse_phase1<scalar_t, GoMode>(
                                   in_ptr[off0 + channels + k],
                                   tgt_ptr[off0 + channels + k],
                                   g1,
                                   alpha,
                                   go_scalar)
                             : scalar_t{};
            slm_ptr[(c_off + k) * kTile2BPairsPerRow + swz] = pair;
          }
        }
      }
    }
  }

  sycl::group_barrier(item.get_group());

  const uint32_t sg_id = local_id / kSubgroupSize;
  const uint32_t sg_local_id = local_id & (kSubgroupSize - 1u);
  if (aligned_write && full_tile) {
    // Decompose each 256 B (64-pair) row write around 64 B cache-line
    // boundaries so middle transactions are 64 B aligned even when spatial_size
    // is not a multiple of 32 elements (e.g. 44x44 = 1936 = 60.5 cache lines).
#pragma unroll
    for (uint32_t step = 0; step < kTile2BWriteSteps; ++step) {
      const uint32_t c_local = step * kTile2BNumSubgroups + sg_id;
      const uint32_t c = c_base + c_local;
      const uint32_t swz_mask = (c_local / kTile2BVecElems) << kTile2BSwzShift;
      const size_t row_off =
          (static_cast<size_t>(batch_idx) * channels + c) * spatial_size +
          s_base;
      Pair* RESTRICT out_pairs = reinterpret_cast<Pair*>(out_ptr + row_off);
      const Pair* RESTRICT go_pairs =
          reinterpret_cast<const Pair*>(go_ptr + row_off);
      auto write_pair = [&](uint32_t sr) {
        Pair pair = slm_ptr[c_local * kTile2BPairsPerRow + (sr ^ swz_mask)];
        if constexpr (GoMode == static_cast<int>(GradOutMode::Nchw)) {
          const Pair go_pair = go_pairs[sr];
          pair[0] = pair[0] * go_pair[0];
          pair[1] = pair[1] * go_pair[1];
        }
        out_pairs[sr] = pair;
      };
      const uint32_t misalign_pairs = static_cast<uint32_t>(
          (reinterpret_cast<uintptr_t>(out_pairs) & (kCacheLineBytes - 1u)) /
          sizeof(Pair));
      if (misalign_pairs == 0u) {
        write_pair(sg_local_id);
        write_pair(kSubgroupSize + sg_local_id);
      } else {
        const uint32_t lead = kTile2BCacheLinePairs - misalign_pairs;
        if (sg_local_id < lead) {
          write_pair(sg_local_id);
        }
        write_pair(lead + sg_local_id);
        if (sg_local_id < kTile2BCacheLinePairs) {
          write_pair(lead + kSubgroupSize + sg_local_id);
        }
        const uint32_t tail_sr =
            lead + kSubgroupSize + kTile2BCacheLinePairs + sg_local_id;
        if (tail_sr < kTile2BPairsPerRow) {
          write_pair(tail_sr);
        }
      }
    }
  } else {
    for (uint32_t step = 0; step < kTile2BWriteSteps; ++step) {
      const uint32_t c_local = step * kTile2BNumSubgroups + sg_id;
      const uint32_t c = c_base + c_local;
      if (c < channels) {
        const uint32_t swz_mask = (c_local / kTile2BVecElems)
            << kTile2BSwzShift;
        const size_t row_base =
            (static_cast<size_t>(batch_idx) * channels + c) * spatial_size;
#pragma unroll
        for (uint32_t half = 0; half < kTile2BWriteHalves; ++half) {
          const uint32_t sr = half * kSubgroupSize + sg_local_id;
          const uint32_t s = s_base + 2u * sr;
          if (s < spatial_size) {
            Pair pair = slm_ptr[c_local * kTile2BPairsPerRow + (sr ^ swz_mask)];
            const size_t elem_off = row_base + s;
            if (aligned_write) {
              if constexpr (GoMode == static_cast<int>(GradOutMode::Nchw)) {
                const Pair go_pair =
                    *reinterpret_cast<const Pair*>(go_ptr + elem_off);
                pair[0] = pair[0] * go_pair[0];
                pair[1] = pair[1] * go_pair[1];
              }
              *reinterpret_cast<Pair*>(out_ptr + elem_off) = pair;
            } else {
              if constexpr (GoMode == static_cast<int>(GradOutMode::Nchw)) {
                pair[0] = pair[0] * go_ptr[elem_off];
              }
              out_ptr[elem_off] = pair[0];
              if (s + 1u < spatial_size) {
                if constexpr (GoMode == static_cast<int>(GradOutMode::Nchw)) {
                  pair[1] = pair[1] * go_ptr[elem_off + 1u];
                }
                out_ptr[elem_off + 1u] = pair[1];
              }
            }
          }
        }
      }
    }
  }
}

// 4-byte (Float) 4D NHWC [N, S, C] -> NCHW [N, C, S] SLM tile-transpose
// (64 x 64 = 16 KB XOR-swizzled SLM, WG = 256).
template <int GoMode>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY(
    (syclexp::sub_group_size<mse_bwd_detail::kSubgroupSize>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((mse_bwd_detail::intelex::grf_size<128>))
void mse_bwd_cl_to_nchw_fp32_kernel(
    const float* RESTRICT in_ptr,
    const float* RESTRICT tgt_ptr,
    const float* RESTRICT go_ptr,
    float* RESTRICT out_ptr,
    uint32_t channels,
    uint32_t spatial_size,
    at::detail::IntDivider<uint32_t> cs_div,
    at::detail::IntDivider<uint32_t> s_div,
    float alpha,
    bool vec_read) {
  using namespace mse_bwd_detail;
  using Vec4 = memory::aligned_vector<float, kTile4BVecElems>;
  static_assert(sizeof(Vec4) == kVecBytes && alignof(Vec4) == kVecBytes);

  auto item = syclext::this_work_item::get_nd_item<1>();
  const uint32_t wg_id = static_cast<uint32_t>(item.get_group(0));
  const uint32_t local_id = static_cast<uint32_t>(item.get_local_id(0));
  const auto dm_cs = cs_div.divmod(wg_id);
  const auto dm_s = s_div.divmod(dm_cs.mod);
  const uint32_t batch_idx = dm_cs.div;
  const uint32_t c_base = dm_s.div * kTile4BC;
  const uint32_t s_base = dm_s.mod * kTile4BS;
  const uint32_t col_grp = local_id & (kTile4BColsPerWg - 1u);
  const uint32_t sr_grp = local_id / kTile4BColsPerWg;
  const uint32_t c_off = col_grp * kTile4BVecElems;
  const uint32_t c_idx = c_base + c_off;

  float go_scalar = 0.0f;
  if constexpr (GoMode == static_cast<int>(GradOutMode::Scalar)) {
    go_scalar = *go_ptr;
  }

  float* RESTRICT slm_ptr =
      sycl::address_space_cast<
          sycl::access::address_space::local_space,
          sycl::access::decorated::no>(
          static_cast<float*>(syclexp::get_work_group_scratch_memory()))
          .get();
  const bool full_tile =
      (c_base + kTile4BC <= channels) && (s_base + kTile4BS <= spatial_size);

  if (vec_read) {
    const Vec4* RESTRICT in_vecs = reinterpret_cast<const Vec4*>(in_ptr);
    const Vec4* RESTRICT tgt_vecs = reinterpret_cast<const Vec4*>(tgt_ptr);
    const Vec4* RESTRICT go_vecs = reinterpret_cast<const Vec4*>(go_ptr);
    const uint32_t c_vec_stride = channels / kTile4BVecElems;
    auto load_vec4 = [&](uint32_t sr, uint32_t s) {
      const uint32_t swz = sr ^ (col_grp << kTile4BSwzShift);
      const uint32_t v_off = (batch_idx * spatial_size + s) * c_vec_stride +
          (c_idx / kTile4BVecElems);
      const Vec4 iv = in_vecs[v_off];
      const Vec4 tv = tgt_vecs[v_off];
      Vec4 gv;
      if constexpr (GoMode == static_cast<int>(GradOutMode::Nhwc)) {
        gv = go_vecs[v_off];
      }
#pragma unroll
      for (uint32_t k = 0; k < kTile4BVecElems; ++k) {
        const float g =
            (GoMode == static_cast<int>(GradOutMode::Nhwc)) ? gv[k] : 0.0f;
        slm_ptr[(c_off + k) * kTile4BS + swz] =
            eval_mse_phase1<float, GoMode>(iv[k], tv[k], g, alpha, go_scalar);
      }
    };
    if (full_tile) {
#pragma unroll
      for (uint32_t step = 0; step < kTile4BReadSteps; ++step) {
        const uint32_t sr = sr_grp + step * kTile4BRowsPerStep;
        load_vec4(sr, s_base + sr);
      }
    } else {
      for (uint32_t step = 0; step < kTile4BReadSteps; ++step) {
        const uint32_t sr = sr_grp + step * kTile4BRowsPerStep;
        const uint32_t s = s_base + sr;
        if (s < spatial_size && c_idx < channels) {
          load_vec4(sr, s);
        }
      }
    }
  } else {
    for (uint32_t step = 0; step < kTile4BReadSteps; ++step) {
      const uint32_t sr = sr_grp + step * kTile4BRowsPerStep;
      const uint32_t s = s_base + sr;
      if (s < spatial_size && c_idx < channels) {
        const uint32_t swz = sr ^ (col_grp << kTile4BSwzShift);
        const size_t off =
            (static_cast<size_t>(batch_idx) * spatial_size + s) * channels +
            c_idx;
        for (uint32_t k = 0; k < kTile4BVecElems; ++k) {
          if (c_idx + k < channels) {
            float g = 0.0f;
            if constexpr (GoMode == static_cast<int>(GradOutMode::Nhwc)) {
              g = go_ptr[off + k];
            }
            slm_ptr[(c_off + k) * kTile4BS + swz] =
                eval_mse_phase1<float, GoMode>(
                    in_ptr[off + k], tgt_ptr[off + k], g, alpha, go_scalar);
          }
        }
      }
    }
  }

  sycl::group_barrier(item.get_group());

  const uint32_t sg_id = local_id / kSubgroupSize;
  const uint32_t sg_local_id = local_id & (kSubgroupSize - 1u);
  for (uint32_t step = 0; step < kTile4BWriteSteps; ++step) {
    const uint32_t c_local = step * kTile4BNumSubgroups + sg_id;
    const uint32_t c = c_base + c_local;
    if (full_tile || c < channels) {
      const uint32_t swz_mask = (c_local / kTile4BVecElems) << kTile4BSwzShift;
      const size_t row_base =
          (static_cast<size_t>(batch_idx) * channels + c) * spatial_size;
#pragma unroll
      for (uint32_t half = 0; half < kTile4BWriteHalves; ++half) {
        const uint32_t sr = half * kSubgroupSize + sg_local_id;
        const uint32_t s = s_base + sr;
        if (full_tile || s < spatial_size) {
          float val = slm_ptr[c_local * kTile4BS + (sr ^ swz_mask)];
          const size_t elem_off = row_base + s;
          if constexpr (GoMode == static_cast<int>(GradOutMode::Nchw)) {
            val = val * go_ptr[elem_off];
          }
          out_ptr[elem_off] = val;
        }
      }
    }
  }
}

// Matching dense 1D vectorized streaming kernel (16 B per work-item,
// 2 vectors per work-item with unit-stride subgroup spans).
template <typename scalar_t, bool GoScalar>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY(
    (syclexp::sub_group_size<mse_bwd_detail::kSubgroupSize>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((mse_bwd_detail::intelex::grf_size<128>))
void mse_bwd_dense_1d_kernel(
    const scalar_t* RESTRICT in_ptr,
    const scalar_t* RESTRICT tgt_ptr,
    const scalar_t* RESTRICT go_ptr,
    scalar_t* RESTRICT out_ptr,
    int64_t numel,
    scalar_t alpha,
    bool vec_aligned) {
  using namespace mse_bwd_detail;
  constexpr int kVecElems = kVecBytes / sizeof(scalar_t);
  using VecT = memory::aligned_vector<scalar_t, kVecElems>;

  auto item = syclext::this_work_item::get_nd_item<1>();
  const int64_t wg_id = static_cast<int64_t>(item.get_group(0));
  const int64_t num_wgs = static_cast<int64_t>(item.get_group_range(0));
  const int64_t local_id = static_cast<int64_t>(item.get_local_id(0));
  const int64_t wg_size = static_cast<int64_t>(item.get_local_range(0));

  scalar_t c_scalar{};
  if constexpr (GoScalar) {
    c_scalar = *go_ptr;
  }

  if (vec_aligned) {
    const int64_t total_vecs = numel / kVecElems;
    const VecT* RESTRICT in_vecs = reinterpret_cast<const VecT*>(in_ptr);
    const VecT* RESTRICT tgt_vecs = reinterpret_cast<const VecT*>(tgt_ptr);
    const VecT* RESTRICT go_vecs = reinterpret_cast<const VecT*>(go_ptr);
    VecT* RESTRICT out_vecs = reinterpret_cast<VecT*>(out_ptr);

    auto eval_vec_at = [&](VecT a_vec, VecT b_vec, int64_t idx) -> VecT {
      VecT out_vec;
      if constexpr (GoScalar) {
#pragma unroll
        for (int i = 0; i < kVecElems; ++i) {
          out_vec[i] = (alpha * (a_vec[i] - b_vec[i])) * c_scalar;
        }
      } else {
        const VecT g_vec = go_vecs[idx];
#pragma unroll
        for (int i = 0; i < kVecElems; ++i) {
          out_vec[i] = (alpha * (a_vec[i] - b_vec[i])) * g_vec[i];
        }
      }
      return out_vec;
    };

    const int64_t vecs_per_wg = wg_size * kDenseVecsPerItem;
    const int64_t stride_vecs = num_wgs * vecs_per_wg;
    for (int64_t base_v = wg_id * vecs_per_wg; base_v < total_vecs;
         base_v += stride_vecs) {
      const int64_t v0 = base_v + local_id;
      const int64_t v1 = v0 + wg_size;
      if (v1 < total_vecs) {
        out_vecs[v0] = eval_vec_at(in_vecs[v0], tgt_vecs[v0], v0);
        out_vecs[v1] = eval_vec_at(in_vecs[v1], tgt_vecs[v1], v1);
      } else if (v0 < total_vecs) {
        out_vecs[v0] = eval_vec_at(in_vecs[v0], tgt_vecs[v0], v0);
      }
    }

    const int64_t tail_start = total_vecs * kVecElems;
    if (wg_id == 0) {
      for (int64_t idx = tail_start + local_id; idx < numel; idx += wg_size) {
        const scalar_t g_val = GoScalar ? c_scalar : go_ptr[idx];
        out_ptr[idx] = (alpha * (in_ptr[idx] - tgt_ptr[idx])) * g_val;
      }
    }
  } else {
    const int64_t stride = num_wgs * wg_size;
    for (int64_t idx = wg_id * wg_size + local_id; idx < numel; idx += stride) {
      const scalar_t g_val = GoScalar ? c_scalar : go_ptr[idx];
      out_ptr[idx] = (alpha * (in_ptr[idx] - tgt_ptr[idx])) * g_val;
    }
  }
}

namespace mse_bwd_detail {

inline bool same_effective_strides(const Tensor& a, const Tensor& b) {
  if (a.dim() != b.dim()) {
    return false;
  }
  const auto sizes = a.sizes();
  const auto sa = a.strides();
  const auto sb = b.strides();
  for (int64_t d = 0; d < a.dim(); ++d) {
    if (sizes[d] != b.size(d)) {
      return false;
    }
    if (sizes[d] > 1 && sa[d] != sb[d]) {
      return false;
    }
  }
  return true;
}

template <auto* KernelFn>
inline int64_t cached_kernel_max_wg_size(at::DeviceIndex dev_id) {
  static thread_local std::pair<at::DeviceIndex, int64_t> cached{-1, 0};
  if (C10_LIKELY(cached.first == dev_id && cached.second > 0)) {
    return cached.second;
  }
  const int64_t max_wg = static_cast<int64_t>(
      at::xpu::getKernelMaxWorkGroupSize<KernelFn>(dev_id));
  cached = {dev_id, max_wg};
  return max_wg;
}

inline bool device_supports_subgroup_size(
    const at::xpu::DeviceProp* dev_prop,
    int target_sg_size) {
  const auto& sg_sizes = dev_prop->sub_group_sizes;
  return std::find(sg_sizes.begin(), sg_sizes.end(), target_sg_size) !=
      sg_sizes.end();
}

template <typename scalar_t, int kVecElems>
inline bool is_vec_aligned(const void* ptr) {
  return memory::can_vectorize_up_to<scalar_t>(const_cast<char*>(
             reinterpret_cast<const char*>(ptr))) >= kVecElems;
}

inline bool is_physical_nhwc_4d(const Tensor& t) {
  return t.dim() == 4 && (t.size(1) == 1 || t.stride(1) == 1) &&
      (t.size(3) == 1 || t.stride(3) == t.size(1)) &&
      (t.size(2) == 1 || t.stride(2) == t.size(3) * t.size(1)) &&
      (t.size(0) == 1 || t.stride(0) == t.size(2) * t.size(3) * t.size(1));
}

inline bool is_physical_nchw_4d(const Tensor& t) {
  return t.dim() == 4 && (t.size(3) == 1 || t.stride(3) == 1) &&
      (t.size(2) == 1 || t.stride(2) == t.size(3)) &&
      (t.size(1) == 1 || t.stride(1) == t.size(2) * t.size(3)) &&
      (t.size(0) == 1 || t.stride(0) == t.size(1) * t.size(2) * t.size(3));
}

template <auto* KernelFn>
inline bool check_slm_transpose_occupancy(
    at::DeviceIndex dev_id,
    const at::xpu::DeviceProp* dev_prop,
    int64_t wg_size,
    size_t slm_bytes) {
  if (cached_kernel_max_wg_size<KernelFn>(dev_id) < wg_size) {
    return false;
  }
  const int64_t xve_per_core = std::max<int64_t>(
      1, static_cast<int64_t>(at::xpu::getDeviceEUCountPerXeCore(dev_id)));
  const int64_t hw_threads = std::max<int64_t>(
      1, static_cast<int64_t>(dev_prop->gpu_hw_threads_per_eu));
  const int64_t concurrent_wgs = std::max<int64_t>(
      1, (xve_per_core * hw_threads) / (wg_size / kSubgroupSize));
  const int64_t target_wgs = std::min<int64_t>(concurrent_wgs, 4);
  const size_t slm_budget =
      at::xpu::getDeviceLocalMemSize(dev_id) / static_cast<size_t>(target_wgs);
  return slm_bytes <= slm_budget;
}

template <typename scalar_t, int GoMode>
inline bool dispatch_cl_to_nchw_2b(
    const Tensor& input,
    const Tensor& target,
    const Tensor& grad_output,
    const Tensor& grad_input,
    uint32_t batch_size,
    uint32_t channels,
    uint32_t spatial_size,
    scalar_t alpha,
    at::xpu::XPUStream stream,
    const at::xpu::DeviceProp* dev_prop) {
  constexpr auto kfn = mse_bwd_cl_to_nchw_2b_kernel<scalar_t, GoMode>;
  if (!check_slm_transpose_occupancy<kfn>(
          stream.device_index(), dev_prop, kTile2BWgSize, kTile2BSlmBytes)) {
    return false;
  }
  const auto* in_ptr = input.const_data_ptr<scalar_t>();
  const auto* tgt_ptr = target.const_data_ptr<scalar_t>();
  const auto* go_ptr = grad_output.const_data_ptr<scalar_t>();
  auto* out_ptr = grad_input.mutable_data_ptr<scalar_t>();
  const uint32_t s_tiles = at::ceil_div(spatial_size, kTile2BS);
  const uint32_t cs_tiles = at::ceil_div(channels, kTile2BC) * s_tiles;
  const bool vec_read = (channels % kTile2BVecElems == 0u) &&
      is_vec_aligned<scalar_t, kTile2BVecElems>(in_ptr) &&
      is_vec_aligned<scalar_t, kTile2BVecElems>(tgt_ptr) &&
      (GoMode != static_cast<int>(GradOutMode::Nhwc) ||
       is_vec_aligned<scalar_t, kTile2BVecElems>(go_ptr));
  const bool aligned_write = is_vec_aligned<scalar_t, 2>(out_ptr) &&
      (spatial_size % 2u == 0u) &&
      (GoMode != static_cast<int>(GradOutMode::Nchw) ||
       is_vec_aligned<scalar_t, 2>(go_ptr));
  sycl_kernel_submit<kfn>(
      static_cast<int64_t>(batch_size) * cs_tiles * kTile2BWgSize,
      kTile2BWgSize,
      stream,
      kTile2BSlmBytes,
      in_ptr,
      tgt_ptr,
      go_ptr,
      out_ptr,
      channels,
      spatial_size,
      at::detail::IntDivider<uint32_t>(cs_tiles),
      at::detail::IntDivider<uint32_t>(s_tiles),
      alpha,
      vec_read,
      aligned_write);
  return true;
}

template <int GoMode>
inline bool dispatch_cl_to_nchw_fp32(
    const Tensor& input,
    const Tensor& target,
    const Tensor& grad_output,
    const Tensor& grad_input,
    uint32_t batch_size,
    uint32_t channels,
    uint32_t spatial_size,
    float alpha,
    at::xpu::XPUStream stream,
    const at::xpu::DeviceProp* dev_prop) {
  constexpr auto kfn = mse_bwd_cl_to_nchw_fp32_kernel<GoMode>;
  if (!check_slm_transpose_occupancy<kfn>(
          stream.device_index(), dev_prop, kTile4BWgSize, kTile4BSlmBytes)) {
    return false;
  }
  const auto* in_ptr = input.const_data_ptr<float>();
  const auto* tgt_ptr = target.const_data_ptr<float>();
  const auto* go_ptr = grad_output.const_data_ptr<float>();
  auto* out_ptr = grad_input.mutable_data_ptr<float>();
  const uint32_t s_tiles = at::ceil_div(spatial_size, kTile4BS);
  const uint32_t cs_tiles = at::ceil_div(channels, kTile4BC) * s_tiles;
  const bool vec_read = (channels % kTile4BVecElems == 0u) &&
      is_vec_aligned<float, kTile4BVecElems>(in_ptr) &&
      is_vec_aligned<float, kTile4BVecElems>(tgt_ptr) &&
      (GoMode != static_cast<int>(GradOutMode::Nhwc) ||
       is_vec_aligned<float, kTile4BVecElems>(go_ptr));
  sycl_kernel_submit<kfn>(
      static_cast<int64_t>(batch_size) * cs_tiles * kTile4BWgSize,
      kTile4BWgSize,
      stream,
      kTile4BSlmBytes,
      in_ptr,
      tgt_ptr,
      go_ptr,
      out_ptr,
      channels,
      spatial_size,
      at::detail::IntDivider<uint32_t>(cs_tiles),
      at::detail::IntDivider<uint32_t>(s_tiles),
      alpha,
      vec_read);
  return true;
}

template <typename scalar_t, bool GoScalar>
inline bool dispatch_dense_1d(
    const scalar_t* in_ptr,
    const scalar_t* tgt_ptr,
    const scalar_t* go_ptr,
    scalar_t* out_ptr,
    int64_t numel,
    scalar_t alpha,
    at::xpu::XPUStream stream,
    const at::xpu::DeviceProp* dev_prop) {
  constexpr int kVecElems = kVecBytes / sizeof(scalar_t);
  constexpr auto kfn = mse_bwd_dense_1d_kernel<scalar_t, GoScalar>;
  const auto dev_id = stream.device_index();
  const int64_t kernel_max_wg = cached_kernel_max_wg_size<kfn>(dev_id);
  const int64_t xve_per_core = std::max<int64_t>(
      1, static_cast<int64_t>(at::xpu::getDeviceEUCountPerXeCore(dev_id)));
  const int64_t preferred_wg =
      static_cast<int64_t>(kSubgroupSize) * xve_per_core;
  const int64_t wg_size =
      (std::min(kernel_max_wg, preferred_wg) / kSubgroupSize) * kSubgroupSize;
  if (wg_size < kSubgroupSize) {
    return false;
  }

  const int64_t xe_cores = std::max<int64_t>(
      1, static_cast<int64_t>(at::xpu::getDeviceXeCoreCount(dev_id)));
  const int64_t hw_threads_per_xve = std::max<int64_t>(
      1, static_cast<int64_t>(dev_prop->gpu_hw_threads_per_eu));
  // Cap grid at total device XVE hardware thread count so streaming kernels
  // keep full latency-hiding residency without excessive grid-stride startup.
  const int64_t max_wgs =
      std::max<int64_t>(1, xe_cores * xve_per_core * hw_threads_per_xve);
  const bool vec_aligned = is_vec_aligned<scalar_t, kVecElems>(in_ptr) &&
      is_vec_aligned<scalar_t, kVecElems>(tgt_ptr) &&
      is_vec_aligned<scalar_t, kVecElems>(out_ptr) &&
      (GoScalar || is_vec_aligned<scalar_t, kVecElems>(go_ptr));
  const int64_t elems_per_wg =
      vec_aligned ? (wg_size * kDenseVecsPerItem * kVecElems) : wg_size;
  const int64_t num_wgs =
      std::clamp<int64_t>(at::ceil_div(numel, elems_per_wg), 1, max_wgs);

  sycl_kernel_submit<kfn>(
      num_wgs * wg_size,
      wg_size,
      stream,
      0,
      in_ptr,
      tgt_ptr,
      go_ptr,
      out_ptr,
      numel,
      alpha,
      vec_aligned);
  return true;
}

inline bool try_mse_backward_fast_path(
    TensorIterator& iter,
    const Scalar& value) {
  if (iter.ntensors() != 4 || iter.noutputs() != 1) {
    return false;
  }
  const Tensor& grad_input = iter.tensor(0);
  const Tensor& input = iter.tensor(1);
  const Tensor& target = iter.tensor(2);
  const Tensor& grad_output = iter.tensor(3);

  const auto st = grad_input.scalar_type();
  const int64_t numel = grad_input.numel();
  if ((st != at::ScalarType::BFloat16 && st != at::ScalarType::Half &&
       st != at::ScalarType::Float) ||
      numel <= 0 ||
      numel > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
      !grad_input.is_xpu() || !input.is_xpu() || !target.is_xpu() ||
      !grad_output.is_xpu() || input.scalar_type() != st ||
      target.scalar_type() != st || grad_output.scalar_type() != st ||
      input.device() != grad_input.device() ||
      target.device() != grad_input.device() ||
      grad_output.device() != grad_input.device() ||
      input.sizes() != grad_input.sizes() ||
      target.sizes() != grad_input.sizes()) {
    return false;
  }

  if (grad_input.is_alias_of(input) || grad_input.is_alias_of(target) ||
      grad_input.is_alias_of(grad_output)) {
    return false;
  }

  const auto stream = at::xpu::getCurrentXPUStream();
  const auto* dev_prop = at::xpu::getDeviceProperties(stream.device_index());
  if (!device_supports_subgroup_size(dev_prop, kSubgroupSize)) {
    return false;
  }

  const bool go_scalar = (grad_output.numel() == 1);

  // Matching non-overlapping dense 1D layout.
  const bool all_contig = grad_input.is_contiguous() && input.is_contiguous() &&
      target.is_contiguous();
  const bool matching_dense = all_contig ||
      (grad_input.is_non_overlapping_and_dense() &&
       same_effective_strides(input, grad_input) &&
       same_effective_strides(target, grad_input));

  if (matching_dense &&
      (go_scalar ||
       (!all_contig && same_effective_strides(grad_output, grad_input)))) {
    bool launched = false;
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half,
        at::ScalarType::BFloat16,
        st,
        "mse_backward_dense_xpu",
        [&]() {
          if constexpr (sizeof(scalar_t) <= 4) {
            const auto* in_p = input.const_data_ptr<scalar_t>();
            const auto* tgt_p = target.const_data_ptr<scalar_t>();
            const auto* go_p = grad_output.const_data_ptr<scalar_t>();
            auto* out_p = grad_input.mutable_data_ptr<scalar_t>();
            const scalar_t alpha = value.to<scalar_t>();
            if (go_scalar) {
              launched = dispatch_dense_1d<scalar_t, true>(
                  in_p, tgt_p, go_p, out_p, numel, alpha, stream, dev_prop);
            } else {
              launched = dispatch_dense_1d<scalar_t, false>(
                  in_p, tgt_p, go_p, out_p, numel, alpha, stream, dev_prop);
            }
          }
        });
    if (launched) {
      return true;
    }
  }

  // 4D physical NHWC [N, S, C] input/target -> physical NCHW [N, C, S]
  // grad_input (Half / BFloat16 / Float). Require >= 32 B per pixel across
  // channels so SLM transpose tiles maintain sufficient column occupancy.
  if (grad_input.dim() == 4 && is_physical_nchw_4d(grad_input) &&
      is_physical_nhwc_4d(input) && is_physical_nhwc_4d(target)) {
    const uint32_t batch_size = static_cast<uint32_t>(grad_input.size(0));
    const uint32_t channels = static_cast<uint32_t>(grad_input.size(1));
    const uint32_t spatial_size =
        static_cast<uint32_t>(grad_input.size(2) * grad_input.size(3));
    std::optional<GradOutMode> go_mode;
    if (go_scalar) {
      go_mode = GradOutMode::Scalar;
    } else if (grad_output.sizes() == grad_input.sizes()) {
      if (is_physical_nhwc_4d(grad_output)) {
        go_mode = GradOutMode::Nhwc;
      } else if (is_physical_nchw_4d(grad_output)) {
        go_mode = GradOutMode::Nchw;
      }
    }
    if (go_mode.has_value() &&
        static_cast<size_t>(channels) * grad_input.element_size() >=
            kMinNhwcChannelBytes) {
      bool launched = false;
      if (st == at::ScalarType::Float) {
        auto run = [&](auto mode_tag) {
          return dispatch_cl_to_nchw_fp32<decltype(mode_tag)::value>(
              input,
              target,
              grad_output,
              grad_input,
              batch_size,
              channels,
              spatial_size,
              value.to<float>(),
              stream,
              dev_prop);
        };
        if (*go_mode == GradOutMode::Scalar) {
          launched = run(std::integral_constant<int, 0>{});
        } else if (*go_mode == GradOutMode::Nhwc) {
          launched = run(std::integral_constant<int, 1>{});
        } else {
          launched = run(std::integral_constant<int, 2>{});
        }
      } else {
        AT_DISPATCH_REDUCED_FLOATING_TYPES(
            st, "mse_backward_cl_to_nchw_2b_xpu", [&]() {
              auto run = [&](auto mode_tag) {
                return dispatch_cl_to_nchw_2b<
                    scalar_t,
                    decltype(mode_tag)::value>(
                    input,
                    target,
                    grad_output,
                    grad_input,
                    batch_size,
                    channels,
                    spatial_size,
                    value.to<scalar_t>(),
                    stream,
                    dev_prop);
              };
              if (*go_mode == GradOutMode::Scalar) {
                launched = run(std::integral_constant<int, 0>{});
              } else if (*go_mode == GradOutMode::Nhwc) {
                launched = run(std::integral_constant<int, 1>{});
              } else {
                launched = run(std::integral_constant<int, 2>{});
              }
            });
      }
      if (launched) {
        return true;
      }
    }
  }

  return false;
}

} // namespace mse_bwd_detail

template <typename scalar_t>
struct MSEBackwardFunctor {
  scalar_t operator()(scalar_t a, scalar_t b, scalar_t c) const {
    return alpha_ * (a - b) * c;
  }
  MSEBackwardFunctor(scalar_t alpha) : alpha_(alpha) {}

 private:
  scalar_t alpha_;
};

void mse_backward_kernel(TensorIterator& iter, const Scalar& value) {
  if (mse_bwd_detail::try_mse_backward_fast_path(iter, value)) {
    return;
  }
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      iter.dtype(),
      "mse_backward_xpu",
      [&]() {
        auto alpha = value.to<scalar_t>();
        gpu_kernel(iter, MSEBackwardFunctor<scalar_t>(alpha));
      });
}

template <typename scalar_t>
struct SmoothL1BackwardFunctor {
  scalar_t operator()(scalar_t input, scalar_t target, scalar_t grad_output)
      const {
    const auto x = input - target;
    if (x < -beta_val)
      return -norm_val * grad_output;
    else if (x > beta_val)
      return norm_val * grad_output;
    else
      return norm_val * x * grad_output / beta_val;
  }
  SmoothL1BackwardFunctor(scalar_t norm_val, scalar_t beta_val)
      : norm_val(norm_val), beta_val(beta_val) {}

 private:
  scalar_t norm_val;
  scalar_t beta_val;
};

void smooth_l1_backward_kernel(
    TensorIterator& iter,
    const Scalar& norm,
    double beta) {
  AT_DISPATCH_ALL_TYPES_AND2(
      kHalf,
      kBFloat16,
      iter.dtype(),
      "smooth_l1_backward_xpu",
      [&iter, &norm, beta] {
        auto norm_val = norm.to<scalar_t>();
        scalar_t beta_val(beta);
        SmoothL1BackwardFunctor<scalar_t> f(norm_val, beta_val);
        gpu_kernel(iter, f);
      });
}

template <typename scalar_t>
struct HuberBackwardFunctor {
  scalar_t operator()(scalar_t input, scalar_t target, scalar_t grad_output)
      const {
    const auto x = input - target;
    if (x < -delta_val_) {
      return -norm_val_ * grad_output * delta_val_;
    } else if (x > delta_val_) {
      return norm_val_ * grad_output * delta_val_;
    } else {
      return norm_val_ * x * grad_output;
    }
  }
  HuberBackwardFunctor(scalar_t norm_val, scalar_t delta_val)
      : norm_val_(norm_val), delta_val_(delta_val) {}

 private:
  scalar_t norm_val_;
  scalar_t delta_val_;
};

void huber_backward_kernel(
    TensorIterator& iter,
    const Scalar& norm,
    double delta) {
  AT_DISPATCH_FLOATING_TYPES_AND2(
      kBFloat16,
      kHalf,
      iter.dtype(),
      "huber_backward_xpu",
      [&iter, &norm, delta] {
        auto norm_val = norm.to<scalar_t>();
        scalar_t delta_val(delta);
        gpu_kernel(iter, HuberBackwardFunctor<scalar_t>(norm_val, delta_val));
      });
}

} // namespace at::native::xpu
