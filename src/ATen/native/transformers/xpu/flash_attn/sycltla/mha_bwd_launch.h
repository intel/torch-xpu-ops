/*
 * Copyright 2020-2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 */

// Splitting the different head dimensions to different files to speed up
// compilation. This file contains the template definitions shared by all
// per-headdim backward compilation units.

#pragma once

#include <c10/xpu/XPUException.h>
#include <sycltla/mha_bwd.h>
#include <sycltla/mha_common.h>
#include <array>
#include <atomic>
#include <numbers>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#else
#include <ATen/ops/empty.h>
#endif

namespace sycltla::detail {

// Primary template declaration -- explicit specializations are provided by
// the per-headdim compilation units (mha_bwd_hdim*.cpp).
template <typename T, int Headdim, bool is_causal>
void run_mha_bwd_(sycl::queue& queue, FLASH_BWD_params& params);

template <bool Is_even_M, class T>
void compute_o_dot_do(
    Param<typename T::DType>& param,
    const int m_block,
    const int bidb,
    const int bidh) {
  using namespace cute;
  constexpr int kBlockM = T::kBlockM;
  constexpr int kHeadDim = T::kHeadDim;
  using DType = typename T::DType;
  using VType = typename T::VType;

  auto sg = compat::get_nd_item<1>().get_sub_group();
  auto bofst = Boffset(param);

  const index_t o_offset = bofst.o_offset(bidb, bidh, m_block * kBlockM);
  const index_t do_offset = bofst.do_offset(bidb, bidh, m_block * kBlockM);
  const index_t dqaccum_offset =
      bofst.dqaccum_offset(bidb, bidh, m_block * kBlockM);
  const index_t dpsum_offset = bofst.lse_offset(bidb, bidh, m_block * kBlockM);

  using ShapeO =
      Shape<std::conditional_t<Is_even_M, Int<kBlockM>, int>, Int<kHeadDim>>;
  using ShapeP = Shape<std::conditional_t<Is_even_M, Int<kBlockM>, int>>;
  ShapeO O_shape;
  ShapeP dP_shape;
  if constexpr (Is_even_M) {
    O_shape = make_shape(Int<kBlockM>{}, Int<kHeadDim>{});
    dP_shape = make_shape(Int<kBlockM>{});
  } else {
    O_shape = make_shape(param.tail_m, Int<kHeadDim>{});
    dP_shape = make_shape(param.tail_m);
  }
  auto dQ_shape = make_shape(Int<kBlockM>{}, Int<kHeadDim>{});

  Tensor mdO = make_tensor(
      make_gmem_ptr(param.do_ptr + do_offset),
      make_layout(O_shape, make_stride(param.do_r_stride, _1{})));
  Tensor mO = make_tensor(
      make_gmem_ptr(param.o_ptr + o_offset),
      make_layout(O_shape, make_stride(param.o_r_stride, _1{})));
  Tensor mdQaccum = make_tensor(
      make_gmem_ptr(param.dqaccum_ptr + dqaccum_offset),
      make_layout(
          make_shape(Int<kBlockM>{}, Int<kHeadDim>{}),
          make_stride(param.head_dim, _1{})));
  Tensor mdPsum = make_tensor(
      make_gmem_ptr(param.odo_ptr + dpsum_offset),
      make_layout(dP_shape, Stride<_1>{}));
  using ThreadLayout = typename T::RowThreadLayout;
  using ValueLayout = typename T::RowValueLayout;
  using OdOType = cutlass::AlignedArray<DType, size(ValueLayout{})>;
  using OdOAtom = Copy_Atom<UniversalCopy<OdOType>, DType>;
  using dQType = cutlass::AlignedArray<VType, size(ValueLayout{})>;
  using dQAtom = Copy_Atom<UniversalCopy<dQType>, VType>;

  auto tileload_odo = make_tiled_copy(OdOAtom{}, ThreadLayout{}, ValueLayout{});
  auto tileload_dq = make_tiled_copy(dQAtom{}, ThreadLayout{}, ValueLayout{});

  auto thr_load_odo = tileload_odo.get_thread_slice(ThreadIdxX());
  auto thr_load_dq = tileload_dq.get_thread_slice(ThreadIdxX());

  Tensor thr_tile_do_S = thr_load_odo.partition_S(mdO);
  Tensor thr_tile_o_S = thr_load_odo.partition_S(mO);
  Tensor thr_tile_dq_D = thr_load_dq.partition_D(mdQaccum);
  Tensor rdQ = make_fragment_like(thr_tile_dq_D);

  Tensor cO = make_identity_tensor(dQ_shape);
  Tensor tcO = thr_load_odo.partition_S(cO);
  Tensor tcO_row = logical_divide(tcO, Shape<_1>{})(make_coord(0, 0), _, 0);

  clear(rdQ);
  if constexpr (Is_even_M) {
    for (int m = 0; m < size<1>(thr_tile_dq_D); ++m) {
      copy(tileload_dq, rdQ(_, m, _), thr_tile_dq_D(_, m, _));
    }
  } else {
    for (int m = 0; m < size<1>(thr_tile_dq_D); ++m) {
      if (get<0>(tcO_row(m)) < param.tail_m) {
        copy(tileload_dq, rdQ(_, m, _), thr_tile_dq_D(_, m, _));
      }
    }
  }

  Tensor rdO = make_fragment_like<DType>(rdQ);
  Tensor rO = make_fragment_like<DType>(rdQ);
  Layout rdO_layout = rdO.layout();
  Tensor rdO_2d = make_tensor(
      rdO.data(),
      make_layout(
          get<1>(rdO_layout),
          make_layout(get<0>(rdO_layout), get<2>(rdO_layout))));
  Tensor rO_2d = make_tensor(rO.data(), rdO_2d.layout());

  clear(rdO_2d);
  clear(rO_2d);
  if constexpr (Is_even_M) {
    for (int mi = 0; mi < size<0>(rdO_2d); ++mi) {
      copy(tileload_odo, thr_tile_do_S(_, mi, _), rdO(_, mi, _));
      copy(tileload_odo, thr_tile_o_S(_, mi, _), rO(_, mi, _));
    }
  } else {
    for (int mi = 0; mi < size<0>(rdO_2d); ++mi) {
      if (get<0>(tcO_row(mi)) < param.tail_m) {
        copy(tileload_odo, thr_tile_do_S(_, mi, _), rdO(_, mi, _));
        copy(tileload_odo, thr_tile_o_S(_, mi, _), rO(_, mi, _));
      }
    }
  }
  const int sg_local_id = sg.get_local_id();
  CUTLASS_PRAGMA_UNROLL
  for (int mi = 0; mi < size<0>(rdO_2d); ++mi) {
    float accum = 0.0f;
    CUTLASS_PRAGMA_UNROLL
    for (int ni = 0; ni < size<1>(rdO_2d); ++ni) {
      accum += static_cast<float>(rdO_2d(mi, ni)) *
          static_cast<float>(rO_2d(mi, ni));
    }
    accum = sycl::reduce_over_group(sg, accum, sycl::plus<float>{});
    if (sg_local_id == 0) {
      if constexpr (Is_even_M) {
        mdPsum(get<0>(tcO_row(mi))) = accum;
      } else {
        if (get<0>(tcO_row(mi)) < param.tail_m) {
          mdPsum(get<0>(tcO_row(mi))) = accum;
        }
      }
    }
  }
}

// Varlen grids are sized from max_seqlen; replace the lengths in this
// work-group's copy of param with those of document bidb.
template <class T>
void set_varlen_seqlen(Param<typename T::DType>& param, const int bidb) {
  using namespace cute;
  param.seq_len_q = param.cu_seqlens_q[bidb + 1] - param.cu_seqlens_q[bidb];
  param.seq_len_kv = param.cu_seqlens_k[bidb + 1] - param.cu_seqlens_k[bidb];
  param.m_block = ceil_div(param.seq_len_q, T::kBlockM);
  param.tail_m = param.seq_len_q % T::kBlockM;
  param.n_block = ceil_div(param.seq_len_kv, T::kBlockN);
  param.tail_n = param.seq_len_kv % T::kBlockN;
}

template <class T>
void mha_dot_do_o(Param<typename T::DType> param) {
  using namespace cute;
  const int m_block = BlockIdxX();
  const int bidb = BlockIdxZ();
  const int bidh = BlockIdxY();
  // Reset the backward dynamic tile counter before any varlen early return.
  if (m_block == 0 && bidb == 0 && bidh == 0 && ThreadIdxX() == 0) {
    *param.tile_counter = 0;
  }
  if (param.is_varlen) {
    set_varlen_seqlen<T>(param, bidb);
    if (m_block >= param.m_block) {
      return;
    }
  }
  if (m_block == param.m_block - 1 and param.tail_m > 0) {
    compute_o_dot_do<false, T>(param, m_block, bidb, bidh);
  } else {
    compute_o_dot_do<true, T>(param, m_block, bidb, bidh);
  }
}

template <typename Layout>
auto convert_layout_2d_layout(Layout layout) {
  using namespace cute;
  auto l =
      make_layout(make_layout(get<0>(layout), get<1>(layout)), get<2>(layout));
  return l;
}

template <typename Layout>
auto convert_layout_acc_layout(Layout acc_layout) {
  using namespace cute;
  static_assert(decltype(size<0>(acc_layout))::value == 8);
  static_assert(decltype(rank(acc_layout))::value == 3);
  auto l = logical_divide(acc_layout, Shape<_1>{});
  auto l2 =
      make_layout(make_layout(get<0, 1>(l), get<1>(l)), make_layout(get<2>(l)));
  return l2;
}

template <typename T, class MTensor, class TiledMMA>
auto create_reg(MTensor const& C, TiledMMA const& tiled_mma) {
  using namespace cute;
  auto local_id = int(compat::get_nd_item<1>().get_local_id(0));
  auto thr_mma = tiled_mma.get_slice(local_id);

  Tensor cC = make_identity_tensor(C.shape());
  auto tile_mnk = tiled_mma.tile_mnk();
  Tensor gC = local_tile(cC, select<0, 1>(tile_mnk), make_coord(0, 0));
  auto copy_c = make_block_2d_copy_D(tiled_mma, C);
  auto thr_copy_c = copy_c.get_slice(local_id);
  if constexpr (is_same_v<T, float>) {
    auto r32 = thr_mma.partition_sg_fragment_C(
        make_identity_tensor(select<0, 1>(tile_mnk)));
    return r32;
  } else {
    auto r16 = thr_copy_c.partition_sg_fragment_S(gC);
    return r16;
  }
}

template <
    bool clear_acc,
    class Engine0,
    class Layout0,
    class Engine1,
    class Layout1,
    class Engine2,
    class Layout2,
    class TVLayout2,
    class TiledMMA>
void gemm_kernel(
    cute::Tensor<Engine0, Layout0> const& A,
    cute::Tensor<Engine1, Layout1> const& B,
    cute::SubgroupTensor<Engine2, Layout2, TVLayout2>& acc,
    TiledMMA const& mma) {
  using namespace cute;
  auto local_id = int(compat::get_nd_item<1>().get_local_id(0));

  Tensor cA = make_identity_tensor(A.shape());
  Tensor cB = make_identity_tensor(B.shape());

  auto tile_mnk = mma.tile_mnk();

  Tensor gA = local_tile(cA, select<0, 2>(tile_mnk), make_coord(0, _));
  Tensor gB = local_tile(cB, select<1, 2>(tile_mnk), make_coord(0, _));

  auto copy_a = make_block_2d_copy_A(mma, A);
  auto copy_b = make_block_2d_copy_B(mma, B);

  auto thr_mma = mma.get_slice(local_id);
  auto thr_copy_a = copy_a.get_slice(local_id);
  auto thr_copy_b = copy_b.get_slice(local_id);

  auto tCrA = thr_mma.partition_sg_fragment_A(gA(_, _, 0));
  auto tCrB = thr_mma.partition_sg_fragment_B(gB(_, _, 0));

  auto tArA = thr_copy_a.partition_sg_fragment_D(gA(_, _, 0));
  auto tBrB = thr_copy_b.partition_sg_fragment_D(gB(_, _, 0));

  Tensor tAgA = thr_copy_a.partition_S(gA);
  Tensor tBgB = thr_copy_b.partition_S(gB);

  auto prefetch_a = make_block_2d_prefetch(copy_a);
  auto prefetch_b = make_block_2d_prefetch(copy_b);

  auto thr_prefetch_A = prefetch_a.get_slice(local_id);
  auto thr_prefetch_B = prefetch_b.get_slice(local_id);

  auto pAgA = thr_prefetch_A.partition_S(gA);
  auto pBgB = thr_prefetch_B.partition_S(gB);

  const int prefetch_dist = 3;

  constexpr SPIRVScope barrier_scope = ScopeWorkgroup;

  int k_tile_count = ceil_div(shape<1>(A), get<2>(tile_mnk));
  int k_tile_prefetch = 0;
  if constexpr (clear_acc)
    clear(acc);
  int prefetch_warmup =
      prefetch_dist < k_tile_count ? prefetch_dist : k_tile_count;
  CUTE_UNROLL
  for (; k_tile_prefetch < prefetch_warmup; k_tile_prefetch++) {
    prefetch(prefetch_a, pAgA(_, _, _, k_tile_prefetch));
    prefetch(prefetch_b, pBgB(_, _, _, k_tile_prefetch));
  }
  for (int k_tile = 0; k_tile < k_tile_count; k_tile++, k_tile_prefetch++) {
    barrier_arrive(barrier_scope);

    copy(copy_a, tAgA(_, _, _, k_tile), tArA);
    copy(copy_b, tBgB(_, _, _, k_tile), tBrB);

    if (k_tile_prefetch < k_tile_count) {
      prefetch(prefetch_a, pAgA(_, _, _, k_tile_prefetch));
      prefetch(prefetch_b, pBgB(_, _, _, k_tile_prefetch));
    }

    reorder(tArA, tCrA);
    reorder(tBrB, tCrB);

    gemm(mma, tCrA, tCrB, acc);

    barrier_wait(barrier_scope);
  }
}

template <
    class Engine0,
    class Layout0,
    class Engine1,
    class Layout1,
    class Engine2,
    class Layout2,
    class TVLayout2,
    class TiledMMA>
void gemm_SdP(
    cute::Tensor<Engine0, Layout0> const& A,
    cute::Tensor<Engine1, Layout1> const& B,
    cute::SubgroupTensor<Engine2, Layout2, TVLayout2>& rSdP,
    TiledMMA const& mma) {
  gemm_kernel<true>(A, B, rSdP, mma);
}

template <
    class Engine0,
    class Layout0,
    class Engine1,
    class Layout1,
    class Engine2,
    class Layout2,
    class TVLayout2,
    class TiledMMA>
void gemm_dKV(
    cute::Tensor<Engine0, Layout0> const& A,
    cute::Tensor<Engine1, Layout1> const& B,
    cute::SubgroupTensor<Engine2, Layout2, TVLayout2>& rdKV,
    TiledMMA const& mma) {
  gemm_kernel<false>(A, B, rdKV, mma);
}

template <
    bool Is_even_M,
    class Engine0,
    class Layout0,
    class Engine1,
    class Layout1,
    class Engine2,
    class Layout2,
    class TiledMMA>
void gemm_dQ(
    cute::Tensor<Engine0, Layout0> const& A,
    cute::Tensor<Engine1, Layout1> const& B,
    cute::Tensor<Engine2, Layout2>& C,
    TiledMMA const& mma,
    const int tail_m = 0) {
  using namespace cute;
  auto local_id = int(compat::get_nd_item<1>().get_local_id(0));
  auto tile_mnk = mma.tile_mnk();
  Tensor cC = make_identity_tensor(C.shape());
  Tensor gC = local_tile(cC, select<0, 1>(tile_mnk), make_coord(0, 0));
  auto thr_mma = mma.get_slice(local_id);
  auto tCrC = thr_mma.partition_sg_fragment_C(
      make_identity_tensor(select<0, 1>(tile_mnk)));
  Tensor tCgC = thr_mma.partition_C(gC);
  gemm_kernel<true>(A, B, tCrC, mma);

  CUTLASS_PRAGMA_UNROLL
  for (int i = 0; i < size(tCgC); ++i) {
    auto [m, n] = tCgC(i);
    if constexpr (!Is_even_M) {
      if (m >= tail_m) {
        continue;
      }
    }
    cutlass::atomicAdd(&C(m, n), tCrC(i));
  }
}

template <
    bool is_causal,
    bool Is_even_N = false,
    bool Is_even_M = false,
    typename Engine0,
    typename Layout0,
    typename Engine1,
    typename Layout1>
CUTLASS_DEVICE void apply_mask(
    cute::Tensor<Engine0, Layout0>& tensor,
    cute::Tensor<Engine1, Layout1>& rC,
    int m_offset,
    int n_offset,
    int m_size,
    int n_size,
    int diagonal_offset = 0) {
  using namespace cute;
  // When both M and N dimensions are even (no tail), all positions are
  // in bounds -- skip the OOB position mask entirely.
  constexpr bool skip_pos_mask = Is_even_N && Is_even_M;
  if constexpr (!is_causal && skip_pos_mask) {
    return;
  }
  Tensor rC_2d = make_tensor(rC.data(), convert_layout_2d_layout(rC.layout()));
  CUTLASS_PRAGMA_UNROLL
  for (int n = 0; n < size<1>(tensor); ++n) {
    CUTLASS_PRAGMA_UNROLL
    for (int m = 0; m < size<0>(tensor); ++m) {
      int y = m_offset + get<0>(rC_2d(m, n));
      int x = n_offset + get<1>(rC_2d(m, n));
      // mask out of bound positions with -inf, so that after softmax they
      // become 0 and do not contribute to the output
      if constexpr (!skip_pos_mask) {
        if (y >= m_size || x >= n_size) {
          tensor(m, n) = -INFINITY;
        }
      }

      // apply bottom-right causal mask
      if constexpr (is_causal) {
        if (x > y + diagonal_offset) {
          tensor(m, n) = -INFINITY;
        }
      }
    }
  }
  return;
}

template <
    bool Is_even_M,
    class Engine0,
    class Layout0,
    class Engine1,
    class Layout1,
    class Engine2,
    class Layout2>
CUTLASS_DEVICE void scale_apply_exp2(
    cute::Tensor<Engine0, Layout0>& tensor,
    cute::Tensor<Engine1, Layout1>& max,
    cute::Tensor<Engine2, Layout2>& rC,
    const float scale_softmax_log2,
    const int tail_m = 0) {
  using namespace cute;
  static_assert(Layout0::rank == 2, "Only support 2D Tensor");
  static_assert(Layout1::rank == 1, "Only support 1D Tensor");
  Tensor rC_2d = make_tensor(rC.data(), convert_layout_2d_layout(rC.layout()));
  CUTLASS_PRAGMA_UNROLL
  for (int mi = 0; mi < size<0>(tensor); ++mi) {
    int m = get<0>(rC_2d(mi, 0));
    if constexpr (!Is_even_M) {
      if (m >= tail_m) {
        CUTLASS_PRAGMA_UNROLL
        for (int ni = 0; ni < size<1>(tensor); ++ni) {
          tensor(mi, ni) = 0.0f;
        }
        continue;
      }
    }
    const float row_max = max(m);
    // A fully masked row carries LSE = +inf (the forward's sentinel). Every
    // entry of such a row was set to -inf by apply_mask, so exp2f(-inf - inf)
    // = 0 falls out naturally.
    const float max_scaled = row_max * std::numbers::log2e_v<float>;
    CUTLASS_PRAGMA_UNROLL
    for (int ni = 0; ni < size<1>(tensor); ++ni) {
      tensor(mi, ni) = exp2f(tensor(mi, ni) * scale_softmax_log2 - max_scaled);
    }
  }
}

template <
    bool Is_even_M,
    bool is_dropout,
    class Engine0,
    class Layout0,
    class Engine1,
    class Layout1,
    class Engine2,
    class Layout2,
    class Engine3,
    class Layout3>
CUTLASS_DEVICE void softmax_backward(
    cute::Tensor<Engine0, Layout0>& P,
    cute::Tensor<Engine1, Layout1>& dP_sum,
    cute::Tensor<Engine2, Layout2>& dP,
    cute::Tensor<Engine3, Layout3>& rC,
    const int tail_m,
    const float scale,
    const float rp_dropout = 1.0f) {
  using namespace cute;
  Tensor rC_2d = make_tensor(rC.data(), convert_layout_2d_layout(rC.layout()));
  CUTLASS_PRAGMA_UNROLL
  for (int mi = 0; mi < size<0>(dP); ++mi) {
    int m = get<0>(rC_2d(mi, 0));
    if constexpr (!Is_even_M) {
      if (m >= tail_m)
        continue;
    }
    const float dpsum = dP_sum(m);
    CUTLASS_PRAGMA_UNROLL
    for (int ni = 0; ni < size<1>(dP); ++ni) {
      if constexpr (is_dropout) {
        float p = P(mi, ni);
        dP(mi, ni) =
            scale * p * (p >= 0 ? dP(mi, ni) * rp_dropout - dpsum : dpsum);
      } else {
        dP(mi, ni) = scale * P(mi, ni) * (dP(mi, ni) - dpsum);
      }
    }
  }
}

template <typename Engine, typename Layout>
CUTLASS_DEVICE void apply_dropout_on_signed_P(
    cute::Tensor<Engine, Layout>& P,
    const float& rp_dropout) {
  using namespace cute;
  CUTLASS_PRAGMA_UNROLL
  for (int i = 0; i < size(P); ++i) {
    P(i) = P(i) >= 0 ? P(i) * rp_dropout : 0;
  }
}

template <
    class TiledMma,
    class Engine0,
    class Layout0,
    class TVLayout0,
    class Engine1,
    class Layout1>
CUTLASS_DEVICE void mha_copy(
    TiledMma& tiled_mma,
    cute::SubgroupTensor<Engine0, Layout0, TVLayout0>& r,
    cute::Tensor<Engine1, Layout1>& m,
    int m_block = 0,
    int n_block = 0) {
  using namespace cute;
  auto local_id = int(compat::get_nd_item<1>().get_local_id(0));
  auto copy_c = make_block_2d_copy_D(tiled_mma, m);
  auto thr_copy_c = copy_c.get_slice(local_id);
  auto tile_mnk = tiled_mma.tile_mnk();
  Tensor cC = make_identity_tensor(m.shape());
  Tensor gC =
      local_tile(cC, select<0, 1>(tile_mnk), make_coord(m_block, n_block));
  Tensor tCgC = thr_copy_c.partition_D(gC);
  copy(copy_c, r, tCgC);
}

template <
    class TiledMma,
    class Engine0,
    class Layout0,
    class TVLayout0,
    class Engine1,
    class Layout1>
CUTLASS_DEVICE void mha_reorder_copy(
    TiledMma& tiled_mma,
    cute::SubgroupTensor<Engine0, Layout0, TVLayout0>& r,
    cute::Tensor<Engine1, Layout1>& m) {
  using namespace cute;
  auto r16 = create_reg<typename Engine1::value_type>(m, tiled_mma);
  reorder(r, r16);
  mha_copy(tiled_mma, r16, m);
}

template <bool Is_even_N, bool is_dropout, class Trait>
void dq_dk_dv_1colblock(
    Param<typename Trait::DType>& param,
    const int bidb,
    const int bidh,
    const int bidhkv,
    const int n_block,
    const int wg_id,
    const int tail_n = 0) {
  using namespace cute;
  using V = typename Trait::VType;
  constexpr int kHeadDim = Trait::kHeadDim;
  constexpr int kBlockM = Trait::kBlockM;
  constexpr int kBlockN = Trait::kBlockN;
  constexpr bool is_causal = Trait::is_causal;
  auto local_id = int(compat::get_nd_item<1>().get_local_id(0));
  auto group = compat::get_nd_item<1>().get_group();
  auto bofst = Boffset(param);

  const int max_m_block = ceil_div(param.seq_len_q, kBlockM);
  int first_m_block = 0;
  if constexpr (is_causal) {
    // Retain the boundary tile; only wholly masked query tiles are skipped.
    const int first_q =
        n_block * kBlockN - (param.seq_len_kv - param.seq_len_q);
    first_m_block = first_q > 0 ? first_q / kBlockM : 0;
  }
  const int first_m_row = first_m_block * kBlockM;
  const index_t q_offset = bofst.q_offset(bidb, bidh, first_m_row);
  const index_t k_offset = bofst.k_offset(bidb, bidhkv, n_block * kBlockN);
  const index_t v_offset = bofst.v_offset(bidb, bidhkv, n_block * kBlockN);
  const index_t dk_offset = bofst.dk_offset(bidb, bidh, n_block * kBlockN);
  const index_t dv_offset = bofst.dv_offset(bidb, bidh, n_block * kBlockN);
  const index_t do_offset = bofst.do_offset(bidb, bidh, first_m_row);
  const index_t dqaccum_offset = bofst.dqaccum_offset(bidb, bidh, first_m_row);
  const index_t lse_offset = bofst.lse_offset(bidb, bidh, first_m_row);
  // Each work-group owns a dedicated [2, kBlockM, kBlockN] scratch slot in
  // pb_ptr, reused across all (bidb, bidhq, n_block) tiles it processes.
  const index_t pb_offset = static_cast<index_t>(wg_id) * 2 * kBlockN * kBlockM;
  const index_t dsb_offset = pb_offset + kBlockN * kBlockM;

  // P = S = Q * K^t
  auto shapeSP = make_shape(Int<kBlockM>{}, Int<kBlockN>{});
  Tensor mP = make_tensor(
      make_gmem_ptr(param.pb_ptr + pb_offset),
      make_layout(shapeSP, make_stride(Int<kBlockN>{}, _1{})));

  auto shapeQ = make_shape(kBlockM, Int<kHeadDim>{});
  Tensor mQ = make_tensor(
      make_gmem_ptr(param.q_ptr + q_offset),
      make_layout(shapeQ, make_stride(param.q_r_stride, _1{})));
  using ShapeKtVt_t =
      Shape<std::conditional_t<Is_even_N, Int<kBlockN>, int>, Int<kHeadDim>>;
  ShapeKtVt_t shapeKtVt;
  if constexpr (Is_even_N) {
    shapeKtVt = make_shape(Int<kBlockN>{}, Int<kHeadDim>{});
  } else {
    shapeKtVt = make_shape(tail_n, Int<kHeadDim>{});
  }
  Tensor mKt = make_tensor(
      make_gmem_ptr(param.k_ptr + k_offset),
      make_layout(shapeKtVt, make_stride(param.k_r_stride, _1{})));

  // dP = dO * V^t
  Tensor mdP = make_tensor(
      make_gmem_ptr(param.pb_ptr + dsb_offset),
      make_layout(shapeSP, make_stride(Int<kBlockN>{}, _1{})));
  auto shapedO = make_shape(kBlockM, Int<kHeadDim>{});
  Tensor mdO = make_tensor(
      make_gmem_ptr(param.do_ptr + do_offset),
      make_layout(shapedO, make_stride(param.do_r_stride, _1{})));
  Tensor mVt = make_tensor(
      make_gmem_ptr(param.v_ptr + v_offset),
      make_layout(shapeKtVt, make_stride(param.v_r_stride, _1{})));

  // dV = P^t * dO
  Tensor mdV = make_tensor(
      make_gmem_ptr(param.dv_ptr + dv_offset),
      make_layout(shapeKtVt, make_stride(param.dv_r_stride, _1{})));
  auto shapeSPt = make_shape(Int<kBlockN>{}, Int<kBlockM>{});
  Tensor mPt = make_tensor(
      make_gmem_ptr(param.pb_ptr + pb_offset),
      make_layout(shapeSPt, make_stride(_1{}, Int<kBlockN>{})));
  auto shapeQtOt = make_shape(Int<kHeadDim>{}, kBlockM);
  Tensor mdOt = make_tensor(
      make_gmem_ptr(param.do_ptr + do_offset),
      make_layout(shapeQtOt, make_stride(_1{}, param.do_r_stride)));

  // dK = (dP)^t * Q
  Tensor mdK = make_tensor(
      make_gmem_ptr(param.dk_ptr + dk_offset),
      make_layout(shapeKtVt, make_stride(param.dk_r_stride, _1{})));
  Tensor mdPt = make_tensor(
      make_gmem_ptr(param.pb_ptr + dsb_offset),
      make_layout(shapeSPt, make_stride(_1{}, Int<kBlockN>{})));
  Tensor mQt = make_tensor(
      make_gmem_ptr(param.q_ptr + q_offset),
      make_layout(shapeQtOt, make_stride(_1{}, param.q_r_stride)));

  // dQ = dP * K
  auto shapedQ = Shape<Int<kBlockM>, Int<kHeadDim>>{};
  Tensor mdQaccum = make_tensor(
      make_gmem_ptr(param.dqaccum_ptr + dqaccum_offset),
      make_layout(shapedQ, make_stride(param.head_dim, _1{})));
  using ShapeK_t =
      Shape<Int<kHeadDim>, std::conditional_t<Is_even_N, Int<kBlockN>, int>>;
  ShapeK_t shapeK;
  if constexpr (Is_even_N) {
    shapeK = make_shape(Int<kHeadDim>{}, Int<kBlockN>{});
  } else {
    shapeK = make_shape(Int<kHeadDim>{}, tail_n);
  }
  Tensor mK = make_tensor(
      make_gmem_ptr(param.k_ptr + k_offset),
      make_layout(shapeK, make_stride(_1{}, param.k_r_stride)));

  Tensor mLSE = make_tensor(
      make_gmem_ptr(param.lse_ptr + lse_offset),
      make_layout(Shape<Int<kBlockM>>{}, Stride<_1>{}));
  Tensor mdPsum = make_tensor(
      make_gmem_ptr(param.odo_ptr + lse_offset),
      make_layout(Shape<Int<kBlockM>>{}, Stride<_1>{}));

  typename Trait::TiledMmaSdP tiled_mma_sdp;
  typename Trait::TiledMmadKV tiled_mma_dkv;
  typename Trait::TiledMmadQ tiled_mma_dq;

  auto thr_mma_sdp = tiled_mma_sdp.get_slice(local_id);

  Tensor caccS = make_identity_tensor(Shape<Int<kBlockM>, Int<kBlockN>>{});
  Tensor taccScS = thr_mma_sdp.partition_C(caccS);
  Tensor taccScS_rt = logical_divide(taccScS, Shape<_1>{});

  const int tail_m = param.seq_len_q % kBlockM;

  auto rdV = create_reg<V>(mdV, tiled_mma_dkv);
  auto rdK = create_reg<V>(mdK, tiled_mma_dkv);
  clear(rdV);
  clear(rdK);
  for (int m_block = first_m_block; m_block < max_m_block; ++m_block) {
    const bool Is_even_M = not((m_block == max_m_block - 1) and (tail_m != 0));
    if (not Is_even_M) {
      mQ = make_tensor(
          make_gmem_ptr(mQ.data()),
          make_layout(
              make_shape(tail_m, Int<kHeadDim>{}),
              make_stride(param.q_r_stride, _1{})));
      mdO = make_tensor(
          make_gmem_ptr(mdO.data()),
          make_layout(
              make_shape(tail_m, Int<kHeadDim>{}),
              make_stride(param.do_r_stride, _1{})));
      mdOt = make_tensor(
          make_gmem_ptr(mdOt.data()),
          make_layout(
              make_shape(Int<kHeadDim>{}, tail_m),
              make_stride(_1{}, param.do_r_stride)));
      mQt = make_tensor(
          make_gmem_ptr(mQt.data()),
          make_layout(
              make_shape(Int<kHeadDim>{}, tail_m),
              make_stride(_1{}, param.q_r_stride)));
    }
    {
      auto rS = create_reg<V>(mP, tiled_mma_sdp);
      gemm_SdP(mQ, mKt, rS, tiled_mma_sdp);
      Tensor scores =
          make_tensor(rS.data(), convert_layout_acc_layout(rS.layout()));

      if (Is_even_M) {
        apply_mask<is_causal, Is_even_N, true>(
            scores,
            taccScS_rt,
            m_block * kBlockM,
            n_block * kBlockN,
            param.seq_len_q,
            param.seq_len_kv,
            param.seq_len_kv - param.seq_len_q);
      } else {
        apply_mask<is_causal, Is_even_N, false>(
            scores,
            taccScS_rt,
            m_block * kBlockM,
            n_block * kBlockN,
            param.seq_len_q,
            param.seq_len_kv,
            param.seq_len_kv - param.seq_len_q);
      }

      if (Is_even_M) {
        scale_apply_exp2<true>(
            scores, mLSE, taccScS_rt, param.scale_softmax_log2);
      } else {
        scale_apply_exp2<false>(
            scores, mLSE, taccScS_rt, param.scale_softmax_log2, tail_m);
      }

      if constexpr (is_dropout) {
        static_assert(
            decltype(size<0>(
                typename Trait::TiledMmaSdP::AtomShape_MNK{}))::value == 8);
        int block_row_id = (m_block * kBlockM + get<0>(taccScS(0))) / 8;
        int block_col_id =
            (n_block * kBlockN + get<1>(taccScS(0))) / intel::sg_size;
        sycltla::detail::Dropout dropout(
            param.rng_seed[0],
            param.rng_offset[0],
            param.p_dropout_in_uint16_t,
            bidb,
            bidh,
            local_id,
            param.num_head_q);
        dropout.apply_dropout</*encode_dropout_in_sign_bit=*/true>(
            rS, block_row_id, block_col_id);
      }

      auto rdP = create_reg<V>(mdP, tiled_mma_sdp);
      gemm_SdP(mdO, mVt, rdP, tiled_mma_sdp);
      Tensor dS = make_tensor(rdP.data(), scores.layout());
      if (Is_even_M) {
        softmax_backward<true, is_dropout>(
            scores,
            mdPsum,
            dS,
            taccScS_rt,
            0,
            param.scale_softmax,
            param.rp_dropout);
      } else {
        softmax_backward<false, is_dropout>(
            scores,
            mdPsum,
            dS,
            taccScS_rt,
            tail_m,
            param.scale_softmax,
            param.rp_dropout);
      }

      if constexpr (is_dropout) {
        apply_dropout_on_signed_P(rS, param.rp_dropout);
      }
      mha_reorder_copy(tiled_mma_sdp, rS, mP);
      mha_reorder_copy(tiled_mma_sdp, rdP, mdP);
    }
    sycl::group_barrier(group);
    gemm_dKV(mPt, mdOt, rdV, tiled_mma_dkv);
    gemm_dKV(mdPt, mQt, rdK, tiled_mma_dkv);
    if (Is_even_M) {
      gemm_dQ<true>(mdP, mK, mdQaccum, tiled_mma_dq);
    } else {
      gemm_dQ<false>(mdP, mK, mdQaccum, tiled_mma_dq, tail_m);
    }
    mQ.data() = mQ.data() + static_cast<index_t>(kBlockM) * param.q_r_stride;
    mdO.data() = mdO.data() + static_cast<index_t>(kBlockM) * param.do_r_stride;
    mdOt.data() =
        mdOt.data() + static_cast<index_t>(kBlockM) * param.do_r_stride;
    mQt.data() = mQt.data() + static_cast<index_t>(kBlockM) * param.q_r_stride;
    mdQaccum.data() =
        mdQaccum.data() + static_cast<index_t>(kBlockM) * param.head_dim;
    mLSE.data() = mLSE.data() + kBlockM;
    mdPsum.data() = mdPsum.data() + kBlockM;
  }
  mha_reorder_copy(tiled_mma_dkv, rdV, mdV);
  mha_reorder_copy(tiled_mma_dkv, rdK, mdK);
}

template <class T>
void mha_backward_seq(Param<typename T::DType> param) {
  using namespace cute;
  auto group = compat::get_nd_item<1>().get_group();
  const int local_id = int(compat::get_nd_item<1>().get_local_id(0));
  const int wg_id = BlockIdxX();
  const int num_wgs = GridDimX();
  const bool is_dropout = param.p_dropout < 1.0f;
  const int max_n_block = param.n_block;
  const int64_t bh_total = static_cast<int64_t>(param.batch) * param.num_head_q;
  const int64_t total_tiles = static_cast<int64_t>(max_n_block) * bh_total;
  auto* shared_tile = compat::local_mem<int64_t[1]>();

  // Walk tiles with n_block inner and (bidhq, bidb) outer so concurrent WGs
  // share Q / dO / LSE / dQaccum of the same head in L2. Wave 0 uses wg_id
  // directly (zero atomic overhead for small grids); subsequent tiles are
  // claimed dynamically for causal and varlen load balancing.
  int64_t tile = wg_id;
  while (tile < total_tiles) {
    const int64_t bh = tile / max_n_block;
    const int n_block = static_cast<int>(tile % max_n_block);
    const int bidhq = static_cast<int>(bh % param.num_head_q);
    const int bidb = static_cast<int>(bh / param.num_head_q);
    const int bidhkv = bidhq / param.num_qh_per_kvh;

    bool skip = false;
    if (param.is_varlen) {
      set_varlen_seqlen<T>(param, bidb);
      skip = n_block >= param.n_block;
    }
    if (!skip) {
      if (param.tail_n > 0 and n_block == param.n_block - 1) {
        if (is_dropout)
          dq_dk_dv_1colblock<false, true, T>(
              param, bidb, bidhq, bidhkv, n_block, wg_id, param.tail_n);
        else
          dq_dk_dv_1colblock<false, false, T>(
              param, bidb, bidhq, bidhkv, n_block, wg_id, param.tail_n);
      } else {
        if (is_dropout)
          dq_dk_dv_1colblock<true, true, T>(
              param, bidb, bidhq, bidhkv, n_block, wg_id);
        else
          dq_dk_dv_1colblock<true, false, T>(
              param, bidb, bidhq, bidhkv, n_block, wg_id);
      }
    }

    if (total_tiles <= num_wgs) {
      break;
    }
    // Synchronize before claiming the next tile so all subgroups finish reading
    // shared_tile and this WG's pb_ptr scratch slot.
    sycl::group_barrier(group);
    if (local_id == 0) {
      sycl::atomic_ref<
          int64_t,
          sycl::memory_order::relaxed,
          sycl::memory_scope::device,
          sycl::access::address_space::global_space>
          counter(*param.tile_counter);
      shared_tile[0] = num_wgs + counter.fetch_add(1);
    }
    sycl::group_barrier(group);
    tile = shared_tile[0];
  }
}

template <class Engine0, class Layout0, class Engine1, class Layout1>
CUTLASS_DEVICE void convert_type(
    cute::Tensor<Engine0, Layout0> const& src,
    cute::Tensor<Engine1, Layout1>& dst) {
  using namespace cute;
  using From_type = typename Engine0::value_type;
  using To_type = typename Engine1::value_type;
  constexpr int numel = decltype(size(src))::value;
  cutlass::NumericConverter<To_type, From_type> convert_op;
  CUTLASS_PRAGMA_UNROLL
  for (int i = 0; i < numel; ++i) {
    dst(i) = convert_op(src(i));
  }
}

template <bool Is_even_M, class T>
void convert_dq(
    Param<typename T::DType>& param,
    int m_block,
    int bidb,
    int bidh) {
  using namespace cute;
  constexpr int kBlockM = T::kBlockM;
  constexpr int kHeadDim = T::kHeadDim;
  using DType = typename T::DType;
  using VType = typename T::VType;

  auto bofst = Boffset(param);
  const index_t dq_offset = bofst.dq_offset(bidb, bidh, m_block * kBlockM);
  const index_t dqaccum_offset =
      bofst.dqaccum_offset(bidb, bidh, m_block * kBlockM);
  using ShapeQ =
      Shape<std::conditional_t<Is_even_M, Int<kBlockM>, int>, Int<kHeadDim>>;
  ShapeQ shapeQ;
  if constexpr (Is_even_M) {
    shapeQ = make_shape(Int<kBlockM>{}, Int<kHeadDim>{});
  } else {
    shapeQ = make_shape(param.tail_m, Int<kHeadDim>{});
  }

  Tensor mdQaccum = make_tensor(
      make_gmem_ptr(param.dqaccum_ptr + dqaccum_offset),
      make_layout(
          Shape<Int<kBlockM>, Int<kHeadDim>>{},
          make_stride(param.head_dim, _1{})));
  Tensor mdQ = make_tensor(
      make_gmem_ptr(param.dq_ptr + dq_offset),
      make_layout(shapeQ, make_stride(param.dq_r_stride, _1{})));

  using ThreadLayout = typename T::RowThreadLayout;
  using ValueLayout = typename T::RowValueLayout;

  using dQaccumType = cutlass::AlignedArray<VType, size(ValueLayout{})>;
  using dQaccumAtom = Copy_Atom<UniversalCopy<dQaccumType>, VType>;
  using dQType = cutlass::AlignedArray<DType, size(ValueLayout{})>;
  using dQAtom = Copy_Atom<UniversalCopy<dQType>, DType>;

  auto tileload_dQaccum =
      make_tiled_copy(dQaccumAtom{}, ThreadLayout{}, ValueLayout{});
  auto tilesave_dQ = make_tiled_copy(dQAtom{}, ThreadLayout{}, ValueLayout{});

  auto thr_load_dQaccum = tileload_dQaccum.get_thread_slice(ThreadIdxX());
  auto thr_save_dQ = tilesave_dQ.get_thread_slice(ThreadIdxX());

  Tensor thr_tile_dQaccum_S = thr_load_dQaccum.partition_S(mdQaccum);
  Tensor thr_tile_dQ_D = thr_save_dQ.partition_D(mdQ);

  Tensor rdQaccum = make_fragment_like(thr_tile_dQaccum_S);

  if constexpr (Is_even_M) {
    copy(tileload_dQaccum, thr_tile_dQaccum_S, rdQaccum);
    Tensor rdQ = make_tensor_like<DType>(rdQaccum);
    convert_type(rdQaccum, rdQ);
    for (int m = 0; m < size<1>(thr_tile_dQ_D); ++m) {
      copy(tilesave_dQ, rdQ(_, m, _), thr_tile_dQ_D(_, m, _));
    }
  } else {
    Tensor accQ = make_identity_tensor(shapeQ);
    Tensor taccQ = thr_save_dQ.partition_D(accQ);
    Tensor taccQ_rc = logical_divide(taccQ, Shape<_1>{})(0, _, 0);
    auto rdQ_m = make_tensor_like<DType>(rdQaccum(_, 0, _));
    for (int m = 0; m < size<1>(thr_tile_dQ_D); ++m) {
      int row_m = get<0>(taccQ_rc(m));
      if (row_m < param.tail_m) {
        auto r_accum = rdQaccum(_, m, _);
        copy(tileload_dQaccum, thr_tile_dQaccum_S(_, m, _), r_accum);
        convert_type(r_accum, rdQ_m);
        copy(tilesave_dQ, rdQ_m, thr_tile_dQ_D(_, m, _));
      }
    }
  }
}

template <class T>
void mha_convert_dq(Param<typename T::DType> param) {
  using namespace cute;
  const int m_block = BlockIdxX();
  const int bidb = BlockIdxZ();
  const int bidh = BlockIdxY();
  if (param.is_varlen) {
    set_varlen_seqlen<T>(param, bidb);
    if (m_block >= param.m_block) {
      return;
    }
  }
  if (param.tail_m > 0 and m_block == param.m_block - 1) {
    convert_dq<false, T>(param, m_block, bidb, bidh);
  } else {
    convert_dq<true, T>(param, m_block, bidb, bidh);
  }
}

template <class...>
class MhaDotDoOName;

template <class...>
class MhaBackwardName;

template <class...>
class MhaConvertDqName;

template <class Trait>
inline int get_bwd_max_active_wgs() {
  constexpr size_t kMaxCachedDevices = 64;
  static std::array<std::atomic<int>, kMaxCachedDevices> cache{};

  const auto dev_idx = c10::xpu::current_device();
  if (dev_idx >= 0 && static_cast<size_t>(dev_idx) < kMaxCachedDevices) {
    const int cached = cache[dev_idx].load(std::memory_order_relaxed);
    if (cached > 0) {
      return cached;
    }
  }

  // Query the compiled kernel's max work-group size on this device so the
  // estimate accounts for the actual GRF mode chosen by IGC across Xe
  // architectures (e.g., 128-GRF vs 256-GRF / variable GRF), and bound by SLM
  // capacity when used.
  const size_t max_wg_size =
      at::xpu::getKernelMaxWorkGroupSize<MhaBackwardName<Trait>>(dev_idx);
  const size_t wg_size =
      static_cast<size_t>(Trait::kNSGs) * Trait::SubgroupSize;
  size_t wgs_per_xecore = std::max<size_t>(1, max_wg_size / wg_size);
  if constexpr (Trait::smem_size > 0) {
    wgs_per_xecore = std::min<size_t>(
        wgs_per_xecore,
        std::max<size_t>(
            1, at::xpu::getDeviceLocalMemSize(dev_idx) / Trait::smem_size));
  }
  const int max_wgs = std::max<int>(
      1,
      static_cast<int>(
          at::xpu::getDeviceXeCoreCount(dev_idx) * wgs_per_xecore));

  if (dev_idx >= 0 && static_cast<size_t>(dev_idx) < kMaxCachedDevices) {
    cache[dev_idx].store(max_wgs, std::memory_order_relaxed);
  }
  return max_wgs;
}

template <
    typename T,
    int kBlockM,
    int kBlockN,
    int kHeadDim,
    int kNSGs,
    int AtomLayoutMSdP,
    int AtomLayoutNdKV,
    int AtomLayoutMdQ,
    bool is_causal>
void run_mha_bwd_specialized(
    sycl::queue& queue,
    FLASH_BWD_params& flash_bwd_params) {
  using namespace cute;
  using Trait = FAKernel<
      T,
      kHeadDim,
      kBlockM,
      kBlockN,
      kNSGs,
      AtomLayoutMSdP,
      AtomLayoutNdKV,
      AtomLayoutMdQ,
      is_causal>;

  const int BATCH = flash_bwd_params.batch_size;
  const int NUM_HEAD_Q = flash_bwd_params.num_heads_qo;
  const int NUM_HEAD_KV = flash_bwd_params.num_heads_kv;
  const int SEQ_LEN_Q = flash_bwd_params.seqlen_qo;
  const int SEQ_LEN_KV = flash_bwd_params.seqlen_kv;
  const int N_BLOCK = ceil_div(SEQ_LEN_KV, kBlockN);
  const int tail_n = SEQ_LEN_KV % kBlockN;
  const int M_BLOCK = ceil_div(SEQ_LEN_Q, kBlockM);
  const int tail_m = SEQ_LEN_Q % kBlockM;
  // Cap concurrent work-groups to one resident wave based on the compiled
  // kernel's actual occupancy so the per-WG P/dP scratch buffer stays bounded
  // independently of batch size and sequence length.
  const int max_wgs = get_bwd_max_active_wgs<Trait>();
  const int64_t total_n_tiles =
      static_cast<int64_t>(N_BLOCK) * NUM_HEAD_Q * BATCH;
  const int num_wgs =
      static_cast<int>(std::min<int64_t>(total_n_tiles, max_wgs));
  const int64_t pbuff_bytes =
      static_cast<int64_t>(num_wgs) * 2 * kBlockM * kBlockN * sizeof(T);
  // Reserve a 64-byte aligned tail slot for the dynamic tile counter so pb_ptr
  // retains 64-byte block-2D alignment and zero false sharing.
  at::Tensor tensor_pbuff =
      at::empty({pbuff_bytes + 64}, at::device(at::kXPU).dtype(at::kByte));

  auto param = Param<T>(
      static_cast<const T*>(flash_bwd_params.do_ptr),
      static_cast<const T*>(flash_bwd_params.o_ptr),
      static_cast<const T*>(flash_bwd_params.q_ptr),
      static_cast<const T*>(flash_bwd_params.k_ptr),
      static_cast<const T*>(flash_bwd_params.v_ptr),
      static_cast<const float*>(flash_bwd_params.lse_ptr),
      static_cast<const uint64_t*>(flash_bwd_params.rng_seed),
      static_cast<const uint64_t*>(flash_bwd_params.rng_offset),
      static_cast<float*>(flash_bwd_params.odo_ptr),
      static_cast<float*>(flash_bwd_params.dqaccum_ptr),
      static_cast<T*>(flash_bwd_params.dq_ptr),
      static_cast<T*>(flash_bwd_params.dk_ptr),
      static_cast<T*>(flash_bwd_params.dv_ptr),
      static_cast<T*>(tensor_pbuff.data_ptr()),
      flash_bwd_params.scale,
      flash_bwd_params.p_dropout,
      flash_bwd_params.p_dropout_in_uint16_t,
      flash_bwd_params.rp_dropout);
  param.tile_counter = reinterpret_cast<int64_t*>(
      static_cast<char*>(tensor_pbuff.data_ptr()) + pbuff_bytes);
  param.batch = BATCH;
  param.num_head_q = NUM_HEAD_Q;
  param.num_head_kv = NUM_HEAD_KV;
  param.num_qh_per_kvh = NUM_HEAD_Q / NUM_HEAD_KV;
  param.seq_len_q = SEQ_LEN_Q;
  param.seq_len_kv = SEQ_LEN_KV;
  param.head_dim = kHeadDim;
  param.n_block = N_BLOCK;
  param.tail_n = tail_n;
  param.m_block = M_BLOCK;
  param.tail_m = tail_m;

  param.is_varlen = flash_bwd_params.is_varlen;
  if (param.is_varlen) {
    param.cu_seqlens_q = flash_bwd_params.cu_seqlens_q;
    param.cu_seqlens_k = flash_bwd_params.cu_seqlens_k;
    param.total_q = flash_bwd_params.total_q;
  }

  setup_stride(param, flash_bwd_params);

  auto dimGrid0 =
      compat::dim3(size(M_BLOCK), size(param.num_head_q), size(param.batch));
  auto dimBlock0 =
      compat::dim3(size(kNSGs * Trait::SubgroupSize), size(1), size(1));
  compat::experimental::launch_properties launch_props0{};
  compat::experimental::kernel_properties kernel_props0{
      sycl::ext::oneapi::experimental::sub_group_size<Trait::SubgroupSize>};
  compat::experimental::launch_policy policy0{
      dimGrid0, dimBlock0, launch_props0, kernel_props0};
  C10_XPU_CHECK(
      compat::experimental::launch<mha_dot_do_o<Trait>, MhaDotDoOName<Trait>>(
          policy0, queue, param));

  auto dimGrid1 = compat::dim3(size(num_wgs), size(1), size(1));
  auto dimBlock1 =
      compat::dim3(size(kNSGs * Trait::SubgroupSize), size(1), size(1));
  compat::experimental::launch_properties launch_props1{
      sycl::ext::oneapi::experimental::work_group_scratch_size(
          Trait::smem_size)};
  compat::experimental::kernel_properties kernel_props1{
      sycl::ext::oneapi::experimental::sub_group_size<Trait::SubgroupSize>,
      sycl::ext::intel::experimental::grf_size_automatic};
  compat::experimental::launch_policy policy1{
      dimGrid1, dimBlock1, launch_props1, kernel_props1};
  C10_XPU_CHECK(compat::experimental::
                    launch<mha_backward_seq<Trait>, MhaBackwardName<Trait>>(
                        policy1, queue, param));

  auto dimGrid2 =
      compat::dim3(size(M_BLOCK), size(param.num_head_q), size(param.batch));
  auto dimBlock2 =
      compat::dim3(size(kNSGs * Trait::SubgroupSize), size(1), size(1));
  compat::experimental::launch_properties launch_props2{};
  compat::experimental::kernel_properties kernel_props2{
      sycl::ext::oneapi::experimental::sub_group_size<Trait::SubgroupSize>};
  compat::experimental::launch_policy policy2{
      dimGrid2, dimBlock2, launch_props2, kernel_props2};
  C10_XPU_CHECK(compat::experimental::
                    launch<mha_convert_dq<Trait>, MhaConvertDqName<Trait>>(
                        policy2, queue, param));
}

// Per-headdim backward dispatch functions.

#define RUN_MHA_BWD_SPECIALIZED() \
  run_mha_bwd_specialized<        \
      T,                          \
      kBlockM,                    \
      kBlockN,                    \
      kHeadDim,                   \
      kNSGs,                      \
      AtomLayoutMSdP,             \
      AtomLayoutNdKV,             \
      AtomLayoutMdQ,              \
      is_causal>(queue, params)

template <typename T, bool is_causal>
void run_mha_bwd_hdim32(sycl::queue& queue, FLASH_BWD_params& params) {
  constexpr int kBlockM = 64;
  constexpr int kBlockN = 32;
  constexpr int kHeadDim = 32;
  constexpr int kNSGs = 4;
  constexpr int AtomLayoutMSdP = 2;
  constexpr int AtomLayoutNdKV = 2;
  constexpr int AtomLayoutMdQ = 2;
  RUN_MHA_BWD_SPECIALIZED();
}

template <typename T, bool is_causal>
void run_mha_bwd_hdim64(sycl::queue& queue, FLASH_BWD_params& params) {
  constexpr int kBlockM = 64;
  constexpr int kBlockN = 32;
  constexpr int kHeadDim = 64;
  constexpr int kNSGs = 8;
  constexpr int AtomLayoutMSdP = 4;
  constexpr int AtomLayoutNdKV = 2;
  constexpr int AtomLayoutMdQ = 2;
  RUN_MHA_BWD_SPECIALIZED();
}

template <typename T, bool is_causal>
void run_mha_bwd_hdim96(sycl::queue& queue, FLASH_BWD_params& params) {
  constexpr int kBlockM = 64;
  constexpr int kBlockN = 64;
  constexpr int kHeadDim = 96;
  constexpr int kNSGs = 8;
  constexpr int AtomLayoutMSdP = 2;
  constexpr int AtomLayoutNdKV = 4;
  constexpr int AtomLayoutMdQ = 4;
  RUN_MHA_BWD_SPECIALIZED();
}

template <typename T, bool is_causal>
void run_mha_bwd_hdim128(sycl::queue& queue, FLASH_BWD_params& params) {
  constexpr int kBlockM = 128;
  constexpr int kBlockN = 128;
  constexpr int kHeadDim = 128;
  constexpr int kNSGs = 32;
  constexpr int AtomLayoutMSdP = 4;
  constexpr int AtomLayoutNdKV = 4;
  constexpr int AtomLayoutMdQ = 4;
  RUN_MHA_BWD_SPECIALIZED();
}

template <typename T, bool is_causal>
void run_mha_bwd_hdim192(sycl::queue& queue, FLASH_BWD_params& params) {
  constexpr int kBlockM = 64;
  constexpr int kBlockN = 32;
  constexpr int kHeadDim = 192;
  constexpr int kNSGs = 8;
  constexpr int AtomLayoutMSdP = 4;
  constexpr int AtomLayoutNdKV = 2;
  constexpr int AtomLayoutMdQ = 2;
  RUN_MHA_BWD_SPECIALIZED();
}

template <typename T, bool is_causal>
void run_mha_bwd_hdim256(sycl::queue& queue, FLASH_BWD_params& params) {
  constexpr int kBlockM = 64;
  constexpr int kBlockN = 32;
  constexpr int kHeadDim = 256;
  constexpr int kNSGs = 8;
  constexpr int AtomLayoutMSdP = 4;
  constexpr int AtomLayoutNdKV = 2;
  constexpr int AtomLayoutMdQ = 2;
  RUN_MHA_BWD_SPECIALIZED();
}

#undef RUN_MHA_BWD_SPECIALIZED

} // namespace sycltla::detail
