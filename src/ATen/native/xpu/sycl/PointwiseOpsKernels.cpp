/*
 * Copyright 2020-2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 */

#include <ATen/AccumulateType.h>
#include <ATen/Dispatch.h>
#include <ATen/native/TensorIterator.h>
#include <comm/SYCLContext.h>
#include <comm/xpu_aten.h>

#include <ATen/native/xpu/sycl/DeviceAddCmulCdiv.h>
#include <ATen/native/xpu/sycl/IntegerDivider.h>
#include <ATen/native/xpu/sycl/Loops.h>
#include <ATen/native/xpu/sycl/PointwiseOpsKernels.h>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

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

template <typename scalar_t>
C10_ALWAYS_INLINE void unpack_u32_2b(
    uint32_t word,
    scalar_t& lo,
    scalar_t& hi) {
  lo = sycl::bit_cast<scalar_t>(static_cast<uint16_t>(word & 0xFFFFu));
  hi = sycl::bit_cast<scalar_t>(static_cast<uint16_t>(word >> 16));
}

template <typename scalar_t>
C10_ALWAYS_INLINE uint32_t pack_u32_2b(scalar_t lo, scalar_t hi) {
  uint32_t b0 = static_cast<uint32_t>(sycl::bit_cast<uint16_t>(lo));
  uint32_t b1 = static_cast<uint32_t>(sycl::bit_cast<uint16_t>(hi));
  return b0 | (b1 << 16);
}

// Evaluates 2 channels x 2 spatial positions preserving exact scalar_t
// intermediate rounding and packs transposed spatial pairs per channel into
// XOR-swizzled Shared Local Memory (SLM) for bank-conflict-free access.
template <typename scalar_t, int GoMode>
C10_ALWAYS_INLINE void eval_transpose_2x2_to_slm(
    uint32_t u_in0,
    uint32_t u_tgt0,
    uint32_t u_in1,
    uint32_t u_tgt1,
    uint32_t u_go0,
    uint32_t u_go1,
    scalar_t alpha,
    scalar_t c_scalar,
    uint32_t* slm_ptr,
    uint32_t slm_c0_idx,
    uint32_t swz) {
  scalar_t a00, a01, b00, b01, a10, a11, b10, b11;
  unpack_u32_2b(u_in0, a00, a01);
  unpack_u32_2b(u_tgt0, b00, b01);
  unpack_u32_2b(u_in1, a10, a11);
  unpack_u32_2b(u_tgt1, b10, b11);

  scalar_t out00, out01, out10, out11;
  if constexpr (GoMode == 0) {
    out00 = (alpha * (a00 - b00)) * c_scalar;
    out01 = (alpha * (a01 - b01)) * c_scalar;
    out10 = (alpha * (a10 - b10)) * c_scalar;
    out11 = (alpha * (a11 - b11)) * c_scalar;
  } else if constexpr (GoMode == 1) {
    scalar_t g00, g01, g10, g11;
    unpack_u32_2b(u_go0, g00, g01);
    unpack_u32_2b(u_go1, g10, g11);
    out00 = (alpha * (a00 - b00)) * g00;
    out01 = (alpha * (a01 - b01)) * g01;
    out10 = (alpha * (a10 - b10)) * g10;
    out11 = (alpha * (a11 - b11)) * g11;
  } else {
    // GoMode == 2: NCHW grad_output is multiplied in Phase 2.
    out00 = alpha * (a00 - b00);
    out01 = alpha * (a01 - b01);
    out10 = alpha * (a10 - b10);
    out11 = alpha * (a11 - b11);
  }

  slm_ptr[slm_c0_idx * 64u + swz] = pack_u32_2b(out00, out10);
  slm_ptr[(slm_c0_idx + 1u) * 64u + swz] = pack_u32_2b(out01, out11);
}

// Fast Path 1A: 2-byte (BFloat16 / Half) 4D NHWC [N, S, C] -> NCHW [N, C, S]
// SLM tile-transpose. Tile_S = 128, Tile_C = 128 -> 32 KB XOR-swizzled SLM,
// work-group size 512 (16 subgroups of size 32), 128-register mode for high
// device occupancy. Phase 2 decomposes misaligned rows at 64 B cache-line
// boundaries to eliminate partial-line RFO write amplification.
// GoMode: 0 = scalar grad_output, 1 = NHWC grad_output, 2 = NCHW grad_output.
template <typename scalar_t, int GoMode, bool VecRead, bool AlignedWrite>
struct MseBwdClToNchw2BKernel : public __SYCL_KER_CONFIG_CONVENTION__ {
  static constexpr int kWorkGroupSize = 512;
  static constexpr uint32_t kTileS = 128;
  static constexpr uint32_t kTileC = 128;

  const scalar_t* RESTRICT in_ptr_;
  const scalar_t* RESTRICT tgt_ptr_;
  const scalar_t* RESTRICT go_ptr_;
  scalar_t* RESTRICT out_ptr_;
  uint32_t C_;
  uint32_t S_;
  at::detail::IntDivider<uint32_t> cs_div_;
  at::detail::IntDivider<uint32_t> s_div_;
  scalar_t alpha_;
  sycl_local_acc_t<uint32_t, 1> slm_;

  MseBwdClToNchw2BKernel(
      const scalar_t* in_ptr,
      const scalar_t* tgt_ptr,
      const scalar_t* go_ptr,
      scalar_t* out_ptr,
      uint32_t C,
      uint32_t S,
      at::detail::IntDivider<uint32_t> cs_div,
      at::detail::IntDivider<uint32_t> s_div,
      scalar_t alpha)
      : in_ptr_(in_ptr),
        tgt_ptr_(tgt_ptr),
        go_ptr_(go_ptr),
        out_ptr_(out_ptr),
        C_(C),
        S_(S),
        cs_div_(cs_div),
        s_div_(s_div),
        alpha_(alpha) {}

  void sycl_ker_config_convention(sycl::handler& cgh) {
    slm_ = sycl_local_acc_t<uint32_t, 1>(8192, cgh);
  }

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<32>,
        sycl::ext::intel::experimental::grf_size<128>};
  }

  void operator()(sycl::nd_item<1> item) const {
    const uint32_t wg_id = static_cast<uint32_t>(item.get_group(0));
    const uint32_t local_id = static_cast<uint32_t>(item.get_local_id(0));

    auto dm_cs = cs_div_.divmod(wg_id);
    auto dm_s = s_div_.divmod(dm_cs.mod);
    const uint32_t n = dm_cs.div;
    const uint32_t c_tile = dm_s.div;
    const uint32_t s_tile = dm_s.mod;

    const uint32_t c_base = c_tile * kTileC;
    const uint32_t s_base = s_tile * kTileS;

    const uint32_t col_grp = local_id & 15u;
    const uint32_t sr_grp = local_id >> 4;
    const uint32_t c_off = col_grp * 8u;
    const uint32_t c_idx = c_base + c_off;

    scalar_t c_scalar{};
    if constexpr (GoMode == 0) {
      c_scalar = *go_ptr_;
    }

    uint32_t* slm_ptr =
        slm_.template get_multi_ptr<sycl::access::decorated::no>().get();
    const bool full_tile = (c_base + kTileC <= C_) && (s_base + kTileS <= S_);

    if constexpr (VecRead) {
      if (full_tile) {
#pragma unroll 2
        for (uint32_t step = 0; step < 2u; ++step) {
          const uint32_t sr = sr_grp + step * 32u;
          const uint32_t swz = sr ^ (col_grp << 1);
          const uint32_t off0 = (n * S_ + (s_base + 2u * sr)) * C_ + c_idx;
          const uint32_t off1 = off0 + C_;

          const sycl::uint4 in0 =
              *reinterpret_cast<const sycl::uint4*>(in_ptr_ + off0);
          const sycl::uint4 tgt0 =
              *reinterpret_cast<const sycl::uint4*>(tgt_ptr_ + off0);
          const sycl::uint4 in1 =
              *reinterpret_cast<const sycl::uint4*>(in_ptr_ + off1);
          const sycl::uint4 tgt1 =
              *reinterpret_cast<const sycl::uint4*>(tgt_ptr_ + off1);

          sycl::uint4 go0{0, 0, 0, 0};
          sycl::uint4 go1{0, 0, 0, 0};
          if constexpr (GoMode == 1) {
            go0 = *reinterpret_cast<const sycl::uint4*>(go_ptr_ + off0);
            go1 = *reinterpret_cast<const sycl::uint4*>(go_ptr_ + off1);
          }

          eval_transpose_2x2_to_slm<scalar_t, GoMode>(
              in0.x(),
              tgt0.x(),
              in1.x(),
              tgt1.x(),
              go0.x(),
              go1.x(),
              alpha_,
              c_scalar,
              slm_ptr,
              c_off + 0u,
              swz);
          eval_transpose_2x2_to_slm<scalar_t, GoMode>(
              in0.y(),
              tgt0.y(),
              in1.y(),
              tgt1.y(),
              go0.y(),
              go1.y(),
              alpha_,
              c_scalar,
              slm_ptr,
              c_off + 2u,
              swz);
          eval_transpose_2x2_to_slm<scalar_t, GoMode>(
              in0.z(),
              tgt0.z(),
              in1.z(),
              tgt1.z(),
              go0.z(),
              go1.z(),
              alpha_,
              c_scalar,
              slm_ptr,
              c_off + 4u,
              swz);
          eval_transpose_2x2_to_slm<scalar_t, GoMode>(
              in0.w(),
              tgt0.w(),
              in1.w(),
              tgt1.w(),
              go0.w(),
              go1.w(),
              alpha_,
              c_scalar,
              slm_ptr,
              c_off + 6u,
              swz);
        }
      } else {
        for (uint32_t step = 0; step < 2u; ++step) {
          const uint32_t sr = sr_grp + step * 32u;
          const uint32_t s0 = s_base + 2u * sr;
          if (s0 < S_ && c_idx < C_) {
            const uint32_t s1 = s0 + 1u;
            const uint32_t swz = sr ^ (col_grp << 1);
            const uint32_t off0 = (n * S_ + s0) * C_ + c_idx;
            const sycl::uint4 in0 =
                *reinterpret_cast<const sycl::uint4*>(in_ptr_ + off0);
            const sycl::uint4 tgt0 =
                *reinterpret_cast<const sycl::uint4*>(tgt_ptr_ + off0);
            sycl::uint4 in1{0, 0, 0, 0};
            sycl::uint4 tgt1{0, 0, 0, 0};
            if (s1 < S_) {
              const uint32_t off1 = off0 + C_;
              in1 = *reinterpret_cast<const sycl::uint4*>(in_ptr_ + off1);
              tgt1 = *reinterpret_cast<const sycl::uint4*>(tgt_ptr_ + off1);
            }
            sycl::uint4 go0{0, 0, 0, 0};
            sycl::uint4 go1{0, 0, 0, 0};
            if constexpr (GoMode == 1) {
              go0 = *reinterpret_cast<const sycl::uint4*>(go_ptr_ + off0);
              if (s1 < S_) {
                go1 =
                    *reinterpret_cast<const sycl::uint4*>(go_ptr_ + off0 + C_);
              }
            }
            eval_transpose_2x2_to_slm<scalar_t, GoMode>(
                in0.x(),
                tgt0.x(),
                in1.x(),
                tgt1.x(),
                go0.x(),
                go1.x(),
                alpha_,
                c_scalar,
                slm_ptr,
                c_off + 0u,
                swz);
            eval_transpose_2x2_to_slm<scalar_t, GoMode>(
                in0.y(),
                tgt0.y(),
                in1.y(),
                tgt1.y(),
                go0.y(),
                go1.y(),
                alpha_,
                c_scalar,
                slm_ptr,
                c_off + 2u,
                swz);
            eval_transpose_2x2_to_slm<scalar_t, GoMode>(
                in0.z(),
                tgt0.z(),
                in1.z(),
                tgt1.z(),
                go0.z(),
                go1.z(),
                alpha_,
                c_scalar,
                slm_ptr,
                c_off + 4u,
                swz);
            eval_transpose_2x2_to_slm<scalar_t, GoMode>(
                in0.w(),
                tgt0.w(),
                in1.w(),
                tgt1.w(),
                go0.w(),
                go1.w(),
                alpha_,
                c_scalar,
                slm_ptr,
                c_off + 6u,
                swz);
          }
        }
      }
    } else {
      for (uint32_t step = 0; step < 2u; ++step) {
        const uint32_t sr = sr_grp + step * 32u;
        const uint32_t s0 = s_base + 2u * sr;
        if (s0 < S_ && c_idx < C_) {
          const uint32_t s1 = s0 + 1u;
          const uint32_t swz = sr ^ (col_grp << 1);
          const uint32_t off0 = (n * S_ + s0) * C_ + c_idx;
          for (uint32_t k = 0; k < 8u; ++k) {
            if (c_idx + k < C_) {
              scalar_t a0 = in_ptr_[off0 + k];
              scalar_t b0 = tgt_ptr_[off0 + k];
              scalar_t out0;
              if constexpr (GoMode == 0) {
                out0 = (alpha_ * (a0 - b0)) * c_scalar;
              } else if constexpr (GoMode == 1) {
                out0 = (alpha_ * (a0 - b0)) * go_ptr_[off0 + k];
              } else {
                out0 = alpha_ * (a0 - b0);
              }
              scalar_t out1{};
              if (s1 < S_) {
                const uint32_t off1 = off0 + C_;
                scalar_t a1 = in_ptr_[off1 + k];
                scalar_t b1 = tgt_ptr_[off1 + k];
                if constexpr (GoMode == 0) {
                  out1 = (alpha_ * (a1 - b1)) * c_scalar;
                } else if constexpr (GoMode == 1) {
                  out1 = (alpha_ * (a1 - b1)) * go_ptr_[off1 + k];
                } else {
                  out1 = alpha_ * (a1 - b1);
                }
              }
              slm_ptr[(c_off + k) * 64u + swz] = pack_u32_2b(out0, out1);
            }
          }
        }
      }
    }

    sycl::group_barrier(item.get_group());

    const uint32_t sg_id = local_id >> 5;
    const uint32_t sg_local_id = local_id & 31u;

    if constexpr (AlignedWrite) {
      if (full_tile) {
        uint32_t out_row_off = (n * C_ + (c_base + sg_id)) * S_ + s_base;
        const uint32_t stride_16c = 16u * S_;
#pragma unroll 8
        for (uint32_t step = 0; step < 8u; ++step) {
          const uint32_t c_local = step * 16u + sg_id;
          const uint32_t mask = (c_local >> 3) << 1u;
          uint32_t* row_ptr =
              reinterpret_cast<uint32_t*>(out_ptr_ + out_row_off);

          auto load_pair = [&](uint32_t sr) -> uint32_t {
            uint32_t pair = slm_ptr[c_local * 64u + (sr ^ mask)];
            if constexpr (GoMode == 2) {
              uint32_t go_pair =
                  reinterpret_cast<const uint32_t*>(go_ptr_ + out_row_off)[sr];
              scalar_t v0, v1, g0, g1;
              unpack_u32_2b(pair, v0, v1);
              unpack_u32_2b(go_pair, g0, g1);
              pair = pack_u32_2b(v0 * g0, v1 * g1);
            }
            return pair;
          };

          const uint32_t misalign_u32 =
              (static_cast<uint32_t>(reinterpret_cast<uintptr_t>(row_ptr)) >>
               2) &
              15u;
          if (misalign_u32 == 0u) {
            row_ptr[sg_local_id] = load_pair(sg_local_id);
            row_ptr[32u + sg_local_id] = load_pair(32u + sg_local_id);
          } else {
            const uint32_t lead = 16u - misalign_u32;
            if (sg_local_id < lead) {
              row_ptr[sg_local_id] = load_pair(sg_local_id);
            }
            (row_ptr + lead)[sg_local_id] = load_pair(lead + sg_local_id);
            const uint32_t sr2 = lead + 32u + sg_local_id;
            if (sr2 < 64u) {
              (row_ptr + lead + 32u)[sg_local_id] = load_pair(sr2);
            }
          }
          out_row_off += stride_16c;
        }
      } else {
        for (uint32_t step = 0; step < 8u; ++step) {
          const uint32_t c_local = step * 16u + sg_id;
          const uint32_t c = c_base + c_local;
          if (c < C_) {
            const uint32_t mask = (c_local >> 3) << 1u;
            const uint32_t row_base = (n * C_ + c) * S_;
#pragma unroll 2
            for (uint32_t half = 0; half < 2u; ++half) {
              const uint32_t sr = half * 32u + sg_local_id;
              const uint32_t s = s_base + 2u * sr;
              if (s < S_) {
                uint32_t pair = slm_ptr[c_local * 64u + (sr ^ mask)];
                const uint32_t elem_off = row_base + s;
                if constexpr (GoMode == 2) {
                  uint32_t go_pair =
                      *reinterpret_cast<const uint32_t*>(go_ptr_ + elem_off);
                  scalar_t v0, v1, g0, g1;
                  unpack_u32_2b(pair, v0, v1);
                  unpack_u32_2b(go_pair, g0, g1);
                  pair = pack_u32_2b(v0 * g0, v1 * g1);
                }
                *reinterpret_cast<uint32_t*>(out_ptr_ + elem_off) = pair;
              }
            }
          }
        }
      }
    } else {
      for (uint32_t step = 0; step < 8u; ++step) {
        const uint32_t c_local = step * 16u + sg_id;
        const uint32_t c = c_base + c_local;
        if (c < C_) {
          const uint32_t mask = (c_local >> 3) << 1u;
          const uint32_t row_base = (n * C_ + c) * S_;
#pragma unroll 2
          for (uint32_t half = 0; half < 2u; ++half) {
            const uint32_t sr = half * 32u + sg_local_id;
            const uint32_t s = s_base + 2u * sr;
            if (s < S_) {
              const uint32_t pair = slm_ptr[c_local * 64u + (sr ^ mask)];
              scalar_t v0, v1;
              unpack_u32_2b(pair, v0, v1);
              const uint32_t elem_off = row_base + s;
              if constexpr (GoMode == 2) {
                v0 = v0 * go_ptr_[elem_off];
              }
              out_ptr_[elem_off] = v0;
              if (s + 1u < S_) {
                if constexpr (GoMode == 2) {
                  v1 = v1 * go_ptr_[elem_off + 1u];
                }
                out_ptr_[elem_off + 1u] = v1;
              }
            }
          }
        }
      }
    }
  }
};

// Fast Path 1B: 4-byte float32 4D NHWC [N, S, C] -> NCHW [N, C, S] SLM
// tile-transpose (Tile_S = 64, Tile_C = 64, 16 KB XOR-swizzled SLM).
template <int GoMode, bool VecRead>
struct MseBwdClToNchwFp32Kernel : public __SYCL_KER_CONFIG_CONVENTION__ {
  static constexpr int kWorkGroupSize = 256;
  static constexpr uint32_t kTileS = 64;
  static constexpr uint32_t kTileC = 64;

  const float* RESTRICT in_ptr_;
  const float* RESTRICT tgt_ptr_;
  const float* RESTRICT go_ptr_;
  float* RESTRICT out_ptr_;
  uint32_t C_;
  uint32_t S_;
  at::detail::IntDivider<uint32_t> cs_div_;
  at::detail::IntDivider<uint32_t> s_div_;
  float alpha_;
  sycl_local_acc_t<float, 1> slm_;

  MseBwdClToNchwFp32Kernel(
      const float* in_ptr,
      const float* tgt_ptr,
      const float* go_ptr,
      float* out_ptr,
      uint32_t C,
      uint32_t S,
      at::detail::IntDivider<uint32_t> cs_div,
      at::detail::IntDivider<uint32_t> s_div,
      float alpha)
      : in_ptr_(in_ptr),
        tgt_ptr_(tgt_ptr),
        go_ptr_(go_ptr),
        out_ptr_(out_ptr),
        C_(C),
        S_(S),
        cs_div_(cs_div),
        s_div_(s_div),
        alpha_(alpha) {}

  void sycl_ker_config_convention(sycl::handler& cgh) {
    slm_ = sycl_local_acc_t<float, 1>(4096, cgh);
  }

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<32>,
        sycl::ext::intel::experimental::grf_size<128>};
  }

  void operator()(sycl::nd_item<1> item) const {
    const uint32_t wg_id = static_cast<uint32_t>(item.get_group(0));
    const uint32_t local_id = static_cast<uint32_t>(item.get_local_id(0));

    auto dm_cs = cs_div_.divmod(wg_id);
    auto dm_s = s_div_.divmod(dm_cs.mod);
    const uint32_t n = dm_cs.div;
    const uint32_t c_tile = dm_s.div;
    const uint32_t s_tile = dm_s.mod;

    const uint32_t c_base = c_tile * kTileC;
    const uint32_t s_base = s_tile * kTileS;

    const uint32_t col_grp = local_id & 15u;
    const uint32_t s_grp = local_id >> 4;
    const uint32_t c_off = col_grp * 4u;
    const uint32_t c_idx = c_base + c_off;

    float c_scalar = 0.0f;
    if constexpr (GoMode == 0) {
      c_scalar = *go_ptr_;
    }

    float* slm_ptr =
        slm_.template get_multi_ptr<sycl::access::decorated::no>().get();

    for (uint32_t step = 0; step < 4u; ++step) {
      const uint32_t s_local = s_grp + step * 16u;
      const uint32_t s = s_base + s_local;
      if (s < S_ && c_idx < C_) {
        const uint32_t swz = s_local ^ (col_grp << 1);
        const size_t off = (static_cast<size_t>(n) * S_ + s) * C_ + c_idx;
        if constexpr (VecRead) {
          if (c_idx + 4u <= C_) {
            const sycl::float4 a =
                *reinterpret_cast<const sycl::float4*>(in_ptr_ + off);
            const sycl::float4 b =
                *reinterpret_cast<const sycl::float4*>(tgt_ptr_ + off);
            if constexpr (GoMode == 0) {
              slm_ptr[(c_off + 0u) * 64u + swz] =
                  (alpha_ * (a.x() - b.x())) * c_scalar;
              slm_ptr[(c_off + 1u) * 64u + swz] =
                  (alpha_ * (a.y() - b.y())) * c_scalar;
              slm_ptr[(c_off + 2u) * 64u + swz] =
                  (alpha_ * (a.z() - b.z())) * c_scalar;
              slm_ptr[(c_off + 3u) * 64u + swz] =
                  (alpha_ * (a.w() - b.w())) * c_scalar;
            } else if constexpr (GoMode == 1) {
              const sycl::float4 g =
                  *reinterpret_cast<const sycl::float4*>(go_ptr_ + off);
              slm_ptr[(c_off + 0u) * 64u + swz] =
                  (alpha_ * (a.x() - b.x())) * g.x();
              slm_ptr[(c_off + 1u) * 64u + swz] =
                  (alpha_ * (a.y() - b.y())) * g.y();
              slm_ptr[(c_off + 2u) * 64u + swz] =
                  (alpha_ * (a.z() - b.z())) * g.z();
              slm_ptr[(c_off + 3u) * 64u + swz] =
                  (alpha_ * (a.w() - b.w())) * g.w();
            } else {
              slm_ptr[(c_off + 0u) * 64u + swz] = alpha_ * (a.x() - b.x());
              slm_ptr[(c_off + 1u) * 64u + swz] = alpha_ * (a.y() - b.y());
              slm_ptr[(c_off + 2u) * 64u + swz] = alpha_ * (a.z() - b.z());
              slm_ptr[(c_off + 3u) * 64u + swz] = alpha_ * (a.w() - b.w());
            }
            continue;
          }
        }
        for (uint32_t k = 0; k < 4u; ++k) {
          if (c_idx + k < C_) {
            float a = in_ptr_[off + k];
            float b = tgt_ptr_[off + k];
            float val;
            if constexpr (GoMode == 0) {
              val = (alpha_ * (a - b)) * c_scalar;
            } else if constexpr (GoMode == 1) {
              val = (alpha_ * (a - b)) * go_ptr_[off + k];
            } else {
              val = alpha_ * (a - b);
            }
            slm_ptr[(c_off + k) * 64u + swz] = val;
          }
        }
      }
    }

    sycl::group_barrier(item.get_group());

    const uint32_t sg_id = local_id >> 5;
    const uint32_t sg_local_id = local_id & 31u;

#pragma unroll 8
    for (uint32_t step = 0; step < 8u; ++step) {
      const uint32_t c_local = step * 8u + sg_id;
      const uint32_t c = c_base + c_local;
      if (c < C_) {
        const uint32_t mask = ((c_local >> 2) & 15u) << 1;
        const size_t row_off = (static_cast<size_t>(n) * C_ + c) * S_;
        const uint32_t s0 = s_base + sg_local_id;
        if (s0 < S_) {
          float v0 = slm_ptr[c_local * 64u + (sg_local_id ^ mask)];
          if constexpr (GoMode == 2) {
            v0 = v0 * go_ptr_[row_off + s0];
          }
          out_ptr_[row_off + s0] = v0;
        }
        const uint32_t s1 = s0 + 32u;
        if (s1 < S_) {
          float v1 = slm_ptr[c_local * 64u + ((sg_local_id + 32u) ^ mask)];
          if constexpr (GoMode == 2) {
            v1 = v1 * go_ptr_[row_off + s1];
          }
          out_ptr_[row_off + s1] = v1;
        }
      }
    }
  }
};

template <typename scalar_t, bool GoScalar>
C10_ALWAYS_INLINE sycl::uint4 eval_vec16b(
    sycl::uint4 a_vec,
    sycl::uint4 b_vec,
    sycl::uint4 g_vec,
    scalar_t alpha,
    scalar_t c_scalar) {
  sycl::uint4 result;
  if constexpr (sizeof(scalar_t) == 2) {
    auto eval_pair = [&](uint32_t ua, uint32_t ub, uint32_t ug) -> uint32_t {
      scalar_t a0, a1, b0, b1;
      unpack_u32_2b(ua, a0, a1);
      unpack_u32_2b(ub, b0, b1);
      if constexpr (GoScalar) {
        return pack_u32_2b(
            (alpha * (a0 - b0)) * c_scalar, (alpha * (a1 - b1)) * c_scalar);
      } else {
        scalar_t g0, g1;
        unpack_u32_2b(ug, g0, g1);
        return pack_u32_2b((alpha * (a0 - b0)) * g0, (alpha * (a1 - b1)) * g1);
      }
    };
    result.x() = eval_pair(a_vec.x(), b_vec.x(), g_vec.x());
    result.y() = eval_pair(a_vec.y(), b_vec.y(), g_vec.y());
    result.z() = eval_pair(a_vec.z(), b_vec.z(), g_vec.z());
    result.w() = eval_pair(a_vec.w(), b_vec.w(), g_vec.w());
  } else {
    float a0 = sycl::bit_cast<float>(a_vec.x());
    float a1 = sycl::bit_cast<float>(a_vec.y());
    float a2 = sycl::bit_cast<float>(a_vec.z());
    float a3 = sycl::bit_cast<float>(a_vec.w());
    float b0 = sycl::bit_cast<float>(b_vec.x());
    float b1 = sycl::bit_cast<float>(b_vec.y());
    float b2 = sycl::bit_cast<float>(b_vec.z());
    float b3 = sycl::bit_cast<float>(b_vec.w());
    if constexpr (GoScalar) {
      result.x() = sycl::bit_cast<uint32_t>((alpha * (a0 - b0)) * c_scalar);
      result.y() = sycl::bit_cast<uint32_t>((alpha * (a1 - b1)) * c_scalar);
      result.z() = sycl::bit_cast<uint32_t>((alpha * (a2 - b2)) * c_scalar);
      result.w() = sycl::bit_cast<uint32_t>((alpha * (a3 - b3)) * c_scalar);
    } else {
      float g0 = sycl::bit_cast<float>(g_vec.x());
      float g1 = sycl::bit_cast<float>(g_vec.y());
      float g2 = sycl::bit_cast<float>(g_vec.z());
      float g3 = sycl::bit_cast<float>(g_vec.w());
      result.x() = sycl::bit_cast<uint32_t>((alpha * (a0 - b0)) * g0);
      result.y() = sycl::bit_cast<uint32_t>((alpha * (a1 - b1)) * g1);
      result.z() = sycl::bit_cast<uint32_t>((alpha * (a2 - b2)) * g2);
      result.w() = sycl::bit_cast<uint32_t>((alpha * (a3 - b3)) * g3);
    }
  }
  return result;
}

// Fast Path 2: Matching dense 1D vectorized streaming kernel (16 B per
// work-item, 2 vectors/work-item with unit-stride 512 B subgroup spans).
template <typename scalar_t, bool GoScalar, bool VecAligned>
struct MseBwdDense1DKernel {
  static constexpr int kWorkGroupSize = 256;
  static constexpr uint32_t kVecElems = 16u / sizeof(scalar_t);

  const scalar_t* RESTRICT in_ptr_;
  const scalar_t* RESTRICT tgt_ptr_;
  const scalar_t* RESTRICT go_ptr_;
  scalar_t* RESTRICT out_ptr_;
  uint32_t numel_;
  scalar_t alpha_;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<32>,
        sycl::ext::intel::experimental::grf_size<128>};
  }

  void operator()(sycl::nd_item<1> item) const {
    const uint32_t wg_id = static_cast<uint32_t>(item.get_group(0));
    const uint32_t num_wgs = static_cast<uint32_t>(item.get_group_range(0));
    const uint32_t local_id = static_cast<uint32_t>(item.get_local_id(0));

    scalar_t c_scalar{};
    if constexpr (GoScalar) {
      c_scalar = *go_ptr_;
    }

    if constexpr (VecAligned) {
      const uint32_t total_vecs = numel_ / kVecElems;
      const auto* in_v = reinterpret_cast<const sycl::uint4*>(in_ptr_);
      const auto* tgt_v = reinterpret_cast<const sycl::uint4*>(tgt_ptr_);
      const auto* go_v = reinterpret_cast<const sycl::uint4*>(go_ptr_);
      auto* out_v = reinterpret_cast<sycl::uint4*>(out_ptr_);

      const uint32_t stride_vecs = num_wgs * 512u;
      for (uint32_t base_v = wg_id * 512u; base_v < total_vecs;
           base_v += stride_vecs) {
        const uint32_t v0 = base_v + local_id;
        const uint32_t v1 = v0 + 256u;
        if (v1 < total_vecs) {
          const sycl::uint4 a0 = in_v[v0];
          const sycl::uint4 b0 = tgt_v[v0];
          const sycl::uint4 a1 = in_v[v1];
          const sycl::uint4 b1 = tgt_v[v1];
          sycl::uint4 g0{0, 0, 0, 0};
          sycl::uint4 g1{0, 0, 0, 0};
          if constexpr (!GoScalar) {
            g0 = go_v[v0];
            g1 = go_v[v1];
          }
          out_v[v0] =
              eval_vec16b<scalar_t, GoScalar>(a0, b0, g0, alpha_, c_scalar);
          out_v[v1] =
              eval_vec16b<scalar_t, GoScalar>(a1, b1, g1, alpha_, c_scalar);
        } else if (v0 < total_vecs) {
          const sycl::uint4 a0 = in_v[v0];
          const sycl::uint4 b0 = tgt_v[v0];
          sycl::uint4 g0{0, 0, 0, 0};
          if constexpr (!GoScalar) {
            g0 = go_v[v0];
          }
          out_v[v0] =
              eval_vec16b<scalar_t, GoScalar>(a0, b0, g0, alpha_, c_scalar);
        }
      }

      const uint32_t tail_start = total_vecs * kVecElems;
      if (wg_id == 0u) {
        for (uint32_t idx = tail_start + local_id; idx < numel_; idx += 256u) {
          scalar_t g = GoScalar ? c_scalar : go_ptr_[idx];
          out_ptr_[idx] = (alpha_ * (in_ptr_[idx] - tgt_ptr_[idx])) * g;
        }
      }
    } else {
      const uint32_t stride = num_wgs * 256u;
      for (uint32_t idx = wg_id * 256u + local_id; idx < numel_;
           idx += stride) {
        scalar_t g = GoScalar ? c_scalar : go_ptr_[idx];
        out_ptr_[idx] = (alpha_ * (in_ptr_[idx] - tgt_ptr_[idx])) * g;
      }
    }
  }
};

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

inline bool is_physical_nhwc_4d(const Tensor& t) {
  if (t.dim() != 4) {
    return false;
  }
  const int64_t N = t.size(0);
  const int64_t C = t.size(1);
  const int64_t H = t.size(2);
  const int64_t W = t.size(3);
  return (C == 1 || t.stride(1) == 1) && (W == 1 || t.stride(3) == C) &&
      (H == 1 || t.stride(2) == W * C) && (N == 1 || t.stride(0) == H * W * C);
}

inline bool is_physical_nchw_4d(const Tensor& t) {
  if (t.dim() != 4) {
    return false;
  }
  const int64_t N = t.size(0);
  const int64_t C = t.size(1);
  const int64_t H = t.size(2);
  const int64_t W = t.size(3);
  return (W == 1 || t.stride(3) == 1) && (H == 1 || t.stride(2) == W) &&
      (C == 1 || t.stride(1) == H * W) && (N == 1 || t.stride(0) == C * H * W);
}

inline bool is_aligned_16b(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

inline bool is_aligned_4b(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u;
}

template <typename scalar_t, int GoMode>
inline bool dispatch_cl_to_nchw(
    const scalar_t* in_ptr,
    const scalar_t* tgt_ptr,
    const scalar_t* go_ptr,
    scalar_t* out_ptr,
    uint32_t N,
    uint32_t C,
    uint32_t S,
    scalar_t alpha) {
  if constexpr (sizeof(scalar_t) == 2) {
    constexpr int64_t kSlmBytes = 8192 * static_cast<int64_t>(sizeof(uint32_t));
    if (syclLocalMemSize() < kSlmBytes) {
      return false;
    }
    const uint32_t c_tiles = (C + 127u) / 128u;
    const uint32_t s_tiles = (S + 127u) / 128u;
    const uint32_t cs_tiles = c_tiles * s_tiles;
    const int64_t num_wgs = static_cast<int64_t>(N) * cs_tiles;
    at::detail::IntDivider<uint32_t> cs_div(cs_tiles);
    at::detail::IntDivider<uint32_t> s_div(s_tiles);

    const bool vec_read = is_aligned_16b(in_ptr) && is_aligned_16b(tgt_ptr) &&
        ((C & 7u) == 0u) && (GoMode != 1 || is_aligned_16b(go_ptr));
    const bool aligned_write = is_aligned_4b(out_ptr) && ((S & 1u) == 0u) &&
        (GoMode != 2 || is_aligned_4b(go_ptr));

    auto try_launch = [&](auto ker) -> bool {
      using Ker = decltype(ker);
      if (syclMaxWorkGroupSize<Ker>() < Ker::kWorkGroupSize) {
        return false;
      }
      sycl_kernel_submit(
          num_wgs * Ker::kWorkGroupSize,
          Ker::kWorkGroupSize,
          getCurrentSYCLQueue(),
          ker);
      return true;
    };

    if (vec_read && aligned_write) {
      return try_launch(MseBwdClToNchw2BKernel<scalar_t, GoMode, true, true>(
          in_ptr, tgt_ptr, go_ptr, out_ptr, C, S, cs_div, s_div, alpha));
    } else if (vec_read && !aligned_write) {
      return try_launch(MseBwdClToNchw2BKernel<scalar_t, GoMode, true, false>(
          in_ptr, tgt_ptr, go_ptr, out_ptr, C, S, cs_div, s_div, alpha));
    } else if (!vec_read && aligned_write) {
      return try_launch(MseBwdClToNchw2BKernel<scalar_t, GoMode, false, true>(
          in_ptr, tgt_ptr, go_ptr, out_ptr, C, S, cs_div, s_div, alpha));
    } else {
      return try_launch(MseBwdClToNchw2BKernel<scalar_t, GoMode, false, false>(
          in_ptr, tgt_ptr, go_ptr, out_ptr, C, S, cs_div, s_div, alpha));
    }
  } else {
    constexpr int64_t kSlmBytes = 4096 * static_cast<int64_t>(sizeof(float));
    if (syclLocalMemSize() < kSlmBytes) {
      return false;
    }
    const uint32_t c_tiles = (C + 63u) / 64u;
    const uint32_t s_tiles = (S + 63u) / 64u;
    const uint32_t cs_tiles = c_tiles * s_tiles;
    const int64_t num_wgs = static_cast<int64_t>(N) * cs_tiles;
    at::detail::IntDivider<uint32_t> cs_div(cs_tiles);
    at::detail::IntDivider<uint32_t> s_div(s_tiles);

    const bool vec_read = is_aligned_16b(in_ptr) && is_aligned_16b(tgt_ptr) &&
        ((C & 3u) == 0u) && (GoMode != 1 || is_aligned_16b(go_ptr));

    auto try_launch = [&](auto ker) -> bool {
      using Ker = decltype(ker);
      if (syclMaxWorkGroupSize<Ker>() < Ker::kWorkGroupSize) {
        return false;
      }
      sycl_kernel_submit(
          num_wgs * Ker::kWorkGroupSize,
          Ker::kWorkGroupSize,
          getCurrentSYCLQueue(),
          ker);
      return true;
    };

    if (vec_read) {
      return try_launch(MseBwdClToNchwFp32Kernel<GoMode, true>(
          in_ptr, tgt_ptr, go_ptr, out_ptr, C, S, cs_div, s_div, alpha));
    } else {
      return try_launch(MseBwdClToNchwFp32Kernel<GoMode, false>(
          in_ptr, tgt_ptr, go_ptr, out_ptr, C, S, cs_div, s_div, alpha));
    }
  }
}

template <typename scalar_t, bool GoScalar>
inline bool dispatch_dense_1d(
    const scalar_t* in_ptr,
    const scalar_t* tgt_ptr,
    const scalar_t* go_ptr,
    scalar_t* out_ptr,
    uint32_t numel,
    scalar_t alpha) {
  constexpr uint32_t kVecElems = 16u / sizeof(scalar_t);
  const int64_t max_wgs = std::max<int64_t>(1, syclMaxComputeUnitSize() * 8);
  const bool vec_aligned = is_aligned_16b(in_ptr) && is_aligned_16b(tgt_ptr) &&
      is_aligned_16b(out_ptr) && (GoScalar || is_aligned_16b(go_ptr));
  if (vec_aligned) {
    using Ker = MseBwdDense1DKernel<scalar_t, GoScalar, true>;
    if (syclMaxWorkGroupSize<Ker>() < Ker::kWorkGroupSize) {
      return false;
    }
    const uint32_t elems_per_wg = 512u * kVecElems;
    int64_t num_wgs =
        (static_cast<int64_t>(numel) + elems_per_wg - 1) / elems_per_wg;
    num_wgs = std::clamp<int64_t>(num_wgs, 1, max_wgs);
    sycl_kernel_submit(
        num_wgs * Ker::kWorkGroupSize,
        Ker::kWorkGroupSize,
        getCurrentSYCLQueue(),
        Ker{in_ptr, tgt_ptr, go_ptr, out_ptr, numel, alpha});
    return true;
  } else {
    using Ker = MseBwdDense1DKernel<scalar_t, GoScalar, false>;
    if (syclMaxWorkGroupSize<Ker>() < Ker::kWorkGroupSize) {
      return false;
    }
    int64_t num_wgs = std::clamp<int64_t>(
        (static_cast<int64_t>(numel) + Ker::kWorkGroupSize - 1) /
            Ker::kWorkGroupSize,
        1,
        max_wgs);
    sycl_kernel_submit(
        num_wgs * Ker::kWorkGroupSize,
        Ker::kWorkGroupSize,
        getCurrentSYCLQueue(),
        Ker{in_ptr, tgt_ptr, go_ptr, out_ptr, numel, alpha});
    return true;
  }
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

  const bool go_scalar = (grad_output.numel() == 1);

  // Fast Path 2: matching non-overlapping dense 1D layout.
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
            const scalar_t alpha = value.to<scalar_t>();
            const auto* in_p = input.const_data_ptr<scalar_t>();
            const auto* tgt_p = target.const_data_ptr<scalar_t>();
            const auto* go_p = grad_output.const_data_ptr<scalar_t>();
            auto* out_p = grad_input.mutable_data_ptr<scalar_t>();
            if (go_scalar) {
              launched = dispatch_dense_1d<scalar_t, true>(
                  in_p,
                  tgt_p,
                  go_p,
                  out_p,
                  static_cast<uint32_t>(numel),
                  alpha);
            } else {
              launched = dispatch_dense_1d<scalar_t, false>(
                  in_p,
                  tgt_p,
                  go_p,
                  out_p,
                  static_cast<uint32_t>(numel),
                  alpha);
            }
          }
        });
    if (launched) {
      return true;
    }
  }

  // Fast Path 1: 4D physical NHWC [N, S, C] input/target -> physical NCHW
  // [N, C, S] grad_input. Require >= 32 B per pixel across channels so SLM
  // transpose tiles maintain sufficient column occupancy.
  if (grad_input.dim() == 4 && is_physical_nchw_4d(grad_input) &&
      is_physical_nhwc_4d(input) && is_physical_nhwc_4d(target)) {
    const uint32_t N = static_cast<uint32_t>(grad_input.size(0));
    const uint32_t C = static_cast<uint32_t>(grad_input.size(1));
    const uint32_t S =
        static_cast<uint32_t>(grad_input.size(2) * grad_input.size(3));
    int go_mode = -1;
    if (go_scalar) {
      go_mode = 0;
    } else if (grad_output.sizes() == grad_input.sizes()) {
      if (is_physical_nhwc_4d(grad_output)) {
        go_mode = 1;
      } else if (is_physical_nchw_4d(grad_output)) {
        go_mode = 2;
      }
    }

    if (go_mode >= 0 &&
        static_cast<size_t>(C) * grad_input.element_size() >= 32u) {
      bool launched = false;
      AT_DISPATCH_FLOATING_TYPES_AND2(
          at::ScalarType::Half,
          at::ScalarType::BFloat16,
          st,
          "mse_backward_cl_to_nchw_xpu",
          [&]() {
            if constexpr (sizeof(scalar_t) <= 4) {
              const scalar_t alpha = value.to<scalar_t>();
              const auto* in_p = input.const_data_ptr<scalar_t>();
              const auto* tgt_p = target.const_data_ptr<scalar_t>();
              const auto* go_p = grad_output.const_data_ptr<scalar_t>();
              auto* out_p = grad_input.mutable_data_ptr<scalar_t>();
              if (go_mode == 0) {
                launched = dispatch_cl_to_nchw<scalar_t, 0>(
                    in_p, tgt_p, go_p, out_p, N, C, S, alpha);
              } else if (go_mode == 1) {
                launched = dispatch_cl_to_nchw<scalar_t, 1>(
                    in_p, tgt_p, go_p, out_p, N, C, S, alpha);
              } else {
                launched = dispatch_cl_to_nchw<scalar_t, 2>(
                    in_p, tgt_p, go_p, out_p, N, C, S, alpha);
              }
            }
          });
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
