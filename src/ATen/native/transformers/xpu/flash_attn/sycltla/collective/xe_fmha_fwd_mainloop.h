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

#include <cutlass/cutlass.h>
#include <cutlass/gemm/dispatch_policy.hpp>

#include <cute/algorithm/functional.hpp>
#include <cute/algorithm/gemm.hpp>
#include <cute/algorithm/subgroup_algorithms.hpp>
#include <cute/atom/mma_atom.hpp>

#include <numbers>

#include <sycltla/dropout.h>

namespace sycltla::fmha {

template <int Stages>
class XeDefault {}; // Default FMHA mainloop, P in registers.

} // namespace sycltla::fmha

namespace sycltla::fmha::collective {

/////////////////////////////////////////////////////////////////////////////////////////////////

template <
    class DispatchPolicy_,
    bool CausalMask_,
    bool IsDropout_,
    class TiledMMAQK_, // Tiling for Q*K GEMM
    class TiledMMAPV_, // Tiling for P*V GEMM
    int VTiles_, // # of tiles in V dimension
    class TensorQ_, // Global Q/K/V tensors
    class TensorK_,
    class TensorV_,
    class TiledCopyQ_ = void, // Optional TiledCopy for loading Q
    class TiledCopyK_ = void, // Optional TiledCopy for loading K
    class TiledCopyV_ = void> // Optional TiledCopy for loading V
struct FMHAFwdMainloop {
  static_assert(
      cutlass::detail::dependent_false<DispatchPolicy_>,
      "Could not find a mainloop specialization.");
};

/////////////////////////////////////////////////////////////////////////////////////////////////

template <
    int Stages,
    bool CausalMask_,
    bool IsDropout_,
    class TiledMMAQK_,
    class TiledMMAPV_,
    int VTiles_,
    class TensorQ_,
    class TensorK_,
    class TensorV_,
    class TiledCopyQ_,
    class TiledCopyK_,
    class TiledCopyV_>
struct FMHAFwdMainloop<
    XeDefault<Stages>,
    CausalMask_,
    IsDropout_,
    TiledMMAQK_,
    TiledMMAPV_,
    VTiles_,
    TensorQ_,
    TensorK_,
    TensorV_,
    TiledCopyQ_,
    TiledCopyK_,
    TiledCopyV_> {
  //
  // Type Aliases
  //
  using TiledMMAQK = TiledMMAQK_;
  using TiledMMAPV = TiledMMAPV_;
  using TileShapeQK = decltype(TiledMMAQK{}.tile_mnk());
  using TileShapePV = decltype(TiledMMAPV{}.tile_mnk());
  static constexpr int VTiles = VTiles_;
  using SubgroupLayoutQK = decltype(TiledMMAQK{}.get_atom_layout_mnk());
  using SGPerWG = decltype(cute::product(
      cute::take<1, 4>(cute::shape(typename TiledMMAQK::ThrLayoutVMNK{}))));

  using TensorQ = TensorQ_;
  using TensorK = TensorK_;
  using TensorV = TensorV_;

  using TensorQ2D = decltype(TensorQ_{}(cute::append<cute::rank_v<TensorQ_>>(
      cute::make_coord(cute::_, cute::_),
      0)));
  using TensorK2D = decltype(TensorK_{}(cute::append<cute::rank_v<TensorK_>>(
      cute::make_coord(cute::_, cute::_),
      0)));
  using TensorV2D = decltype(TensorV_{}(cute::append<cute::rank_v<TensorV_>>(
      cute::make_coord(cute::_, cute::_),
      0)));

  using TiledCopyQ = cute::conditional_t<
      cute::is_void_v<TiledCopyQ_>,
      decltype(cute::make_block_2d_copy_A(TiledMMAQK{}, TensorQ2D{})),
      TiledCopyQ_>;
  using TiledCopyK = cute::conditional_t<
      cute::is_void_v<TiledCopyK_>,
      decltype(cute::make_block_2d_copy_B(TiledMMAQK{}, TensorK2D{})),
      TiledCopyK_>;
  using TiledCopyV = cute::conditional_t<
      cute::is_void_v<TiledCopyV_>,
      decltype(cute::make_block_2d_copy_B(TiledMMAPV{}, TensorV2D{})),
      TiledCopyV_>;
  // TODO: static_asserts on TiledMMAPV here...

  //
  // Accumulator types
  //
  // FragS:    accumulator for Q*K MMA
  // FragO:    accumulator for P*V MMAs.
  //           Note: v mode may be split into multiple pieces
  //             to reduce register pressure.
  // Frag*Row types are reductions of the corresponding Frag* types
  //   over rows.
  //
  template <typename TiledMMA>
  using FragC = decltype(TiledMMA{}.get_slice(0).partition_sg_fragment_C(
      cute::make_identity_tensor(cute::select<0, 1>(TiledMMA{}.tile_mnk()))));

  using FragS = FragC<TiledMMAQK>;
  using FragSRow = decltype(cute::reduce<1>(FragS{}, sycl::plus<void>{}));
  using ElementS = typename TiledMMAQK::ValTypeD;

  using SingleFragA = FragC<TiledMMAPV>; // (atom val,q',v')
  using FragA =
      cute::expand_sg_fragment_t<SingleFragA, 1, VTiles>; // (atom val,q',v',VV)
  using FragARow = decltype(cute::reduce<1>(FragA{}, sycl::plus<void>{}));
  using ElementA = typename TiledMMAPV::ValTypeD;

  static constexpr bool CausalMask = CausalMask_;
  static constexpr bool IsDropout = IsDropout_;

  // User-facing arguments
  struct Arguments {
    // Softmax scale factor.
    ElementS const scale;
    // Random state for dropout.
    at::PhiloxXpuState philox_args;
    // Pointer to the RNG seed and offset.
    uint64_t* rng_seed;
    uint64_t* rng_offset;
    // The dropout probability (probability of keeping an activation).
    float p_dropout;
    uint16_t p_dropout_in_uint16_t;
    // Storing dropout mask for debug accuracy.
    float* p_ptr;
    // Row stride of p_ptr, set per tile by the kernel: seq_len_kv for dense,
    // max_seqlen_k for varlen ([B, Hq, max_q, max_k]).
    int p_row_stride = 0;
  };

  // Kernel-facing parameters
  using Params = Arguments;

  // SLM data
  struct SharedStorage {};

  Params params;

  //
  // Methods
  //

  FMHAFwdMainloop(Params const& params_, SharedStorage&) : params(params_) {}

  static constexpr Params to_underlying_arguments(
      Arguments const& args,
      void* /* workspace */) {
    ElementS val = args.scale * std::numbers::log2e_v<ElementS>;
    return Params{
        val,
        args.philox_args,
        args.rng_seed,
        args.rng_offset,
        args.p_dropout,
        args.p_dropout_in_uint16_t,
        args.p_ptr};
  }

  CUTLASS_HOST_DEVICE static bool can_implement(Arguments const&) {
    return true;
  }

  template <typename QVCoord>
  CUTLASS_DEVICE void operator()(
      TensorQ2D const& Q_2D, // (q,d)
      TensorK2D const& K_2D, // (k,d)
      TensorV2D const& V_2D, // (d,k)
      FragA& tArA, // Output accumulator (q,v)
      FragARow& tA_max, // Softmax row-wise max accumulator
      FragARow& tA_sum, // Softmax row-wise sum accumulator
      QVCoord blk_qv, // WG tile indices: (Q,V)
      int blk_k0, // K block range: [K0,K1)
      int blk_k1,
      int total_blk, // Total # of K blocks
      int thr_id,
      int seq_len,
      int seq_len_qo,
      int seq_len_kv,
      // For LSE
      int& tile_row_idx,
      const int& rows_of_maxima,
      // For dropout (unused when IsDropout == false)
      sycltla::detail::Dropout* dropout) {
    using namespace cute;
    using namespace sycl::ext::oneapi::this_work_item;

    // Short dimension names:
    //    q = sequence len dimension for Q
    //    k = sequence len dimension for K
    //    d = head size dimension for K/Q
    //    v = head size dimension for V
    //   VV = MMA tile indices for V
    // Capital letters (Q, K, ...) refer to WG block indices.
    // Primed letters (q', k', ...) refer to atom block indices.

    auto tile_shape_v =
        make_shape(get<1>(TileShapePV{}) * C<VTiles>{}, get<2>(TileShapePV{}));

    /* Create proxy coordinate tensors for Q/K/P/V */
    Tensor cQ = make_identity_tensor(Q_2D.shape()); // (q,d)
    Tensor cK = make_identity_tensor(K_2D.shape()); // (k,d)
    Tensor cV = make_identity_tensor(V_2D.shape()); // (v,k)
    Tensor cP = make_identity_tensor(take<0, 2>(TileShapeQK{})); // (q,k)

    /* Partition global tensors into workgroup tiles */
    Tensor gQ = local_tile(
        cQ, TileShapeQK{}, append(blk_qv, _), Step<_1, X, _1>{}); // (q,d,D)
    Tensor gK = local_tile(
        cK, TileShapeQK{}, make_coord(_, _, _), Step<X, _1, _1>{}); // (k,d,K,D)
    Tensor gV =
        local_tile(cV, tile_shape_v, make_coord(get<1>(blk_qv), _)); // (v,k,K)
    Tensor gV_split = local_tile(
        gV,
        TileShapePV{},
        make_coord(_, _, 0),
        Step<X, _1, _1>{}); // (v,k,VV,K)

    /* Create global -> register copies */
    TiledCopyQ copy_q{Q_2D};
    TiledCopyK copy_k{K_2D};
    TiledCopyV copy_v{V_2D};

    /* Create MMAs */
    TiledMMAQK mma_qk{};
    TiledMMAPV mma_pv{};

    /* Slice TiledCopy/TiledMMA operations down to to work-item level */
    auto thr_copy_q = copy_q.get_slice(thr_id);
    auto thr_copy_k = copy_k.get_slice(thr_id);
    auto thr_copy_v = copy_v.get_slice(thr_id);
    auto thr_mma_qk = mma_qk.get_slice(thr_id);
    auto thr_mma_pv = mma_pv.get_slice(thr_id);

    /* Partition coordinate tensors for copy */
    auto tQgQ = thr_copy_q.partition_S(gQ); // (atom_val,q',d',D)
    auto tKgK = thr_copy_k.partition_S(gK); // (atom_val,k',d',K,D)
    auto tVgV = thr_copy_v.partition_S(gV_split); // (atom_val,v',k',VV,K)

    /* Create register fragments for MMA and copies */
    auto tQrQ = thr_copy_q.partition_sg_fragment_D(gQ(_, _, 0));
    auto tSrQ = thr_mma_qk.partition_sg_fragment_A(gQ(_, _, 0));

    auto tKrK = thr_copy_k.partition_sg_fragment_D(gK(_, _, 0, 0));
    auto tSrK = thr_mma_qk.partition_sg_fragment_B(gK(_, _, 0, 0));

    auto tSrS = thr_mma_qk.partition_sg_fragment_C(cP);
    auto tArP = thr_mma_pv.partition_sg_fragment_A(cP);

    auto tVrV = thr_copy_v.partition_sg_fragment_D(gV_split(_, _, 0, 0));
    auto tArV = thr_mma_pv.partition_sg_fragment_B(gV_split(_, _, 0, 0));

    /* Create TiledCopy objects for prefetches */
    auto prefetch_q = make_block_2d_prefetch(copy_q);
    auto prefetch_k = make_block_2d_prefetch(copy_k);
    auto prefetch_v = make_block_2d_prefetch(copy_v);

    /* Partition global tensors for prefetch */
    auto pQgQ = prefetch_q.get_slice(thr_id).partition_S(gQ);
    auto pKgK = prefetch_k.get_slice(thr_id).partition_S(gK);
    auto pVgV = prefetch_v.get_slice(thr_id).partition_S(gV_split);

    // ------
    // Kernel
    // ------

    /* Initialization steps for first block: Q/K prefetch, O init */
    /* TODO: limit D prefetch for large head size, and reorder K prefetches */
    for (int D = 0; D < size<3>(pQgQ); D++) {
      prefetch(prefetch_q, pQgQ(_, _, _, D));
    }
    // Compute how many K blocks are actually available for this tile/range,
    // and cap the initial K prefetch to that count to avoid out-of-bounds.
    int prefetch_k_stages = (total_blk < Stages ? total_blk : Stages);
    for (int D = 0; D < size<4>(pKgK); D++) {
      CUTLASS_PRAGMA_UNROLL
      for (int K = blk_k0; K < blk_k0 + prefetch_k_stages; K++) {
        prefetch(prefetch_k, pKgK(_, _, _, K, D));
      }
    }
    if (blk_k0 == 0) {
      clear(tArA);
      fill(tA_max, cutlass::platform::numeric_limits<ElementA>::lowest());
      clear(tA_sum);
    }

    /* Check if */
    bool check_remainder_k = (seq_len % get<1>(TileShapeQK{}) != 0);

    /* Masking coordinate tensor (hoisted from inner loop) */
    Tensor cPgP = make_identity_tensor(make_shape(seq_len_qo, seq_len_kv));
    Tensor gP_all = local_tile(
        cPgP, take<0, 2>(TileShapeQK{}), make_coord(get<0>(blk_qv), _));

    /* Main loop, blocked in k. */
    for (int K = blk_k0; K < blk_k1; K++) {
      /* GEMM 1: S = K * Q */
      clear(tSrS);
      CUTLASS_PRAGMA_UNROLL
      for (int D = 0; D < size<4>(tKgK); D++) {
        copy(copy_q, tQgQ(_, _, _, D), tQrQ);
        copy(copy_k, tKgK(_, _, _, K, D), tKrK);
        reorder(tQrQ, tSrQ);
        reorder(tKrK, tSrK);

        cute::gemm(mma_qk, tSrQ, tSrK, tSrS);
      }

      /* V prefetch for GEMM 2 */
      CUTLASS_PRAGMA_UNROLL
      for (int VV = 0; VV < VTiles; VV++) {
        prefetch(prefetch_v, pVgV(_, _, _, VV, K));
      }

      /* Masking */
      auto cS_thread = thr_mma_qk.partition_C(gP_all(_, _, K));

      /* Masking for remainder tiles */
      if (check_remainder_k && K == blk_k1 - 1) {
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < tSrS.size(); ++i) {
          int col_idx = get<1>(cS_thread(i));
          if (col_idx >= seq_len_kv) {
            tSrS(i) = ElementS(-INFINITY);
          }
        }
      }

      /* Causal masking */
      if constexpr (CausalMask) {
        const int diagonal_offset = seq_len_kv - seq_len_qo;
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < tSrS.size(); ++i) {
          int row_idx = get<0>(cS_thread(i));
          int col_idx = get<1>(cS_thread(i));
          if (col_idx > row_idx + diagonal_offset) {
            tSrS(i) = ElementS(-INFINITY);
          }
        }
      }

      /* Apply softmax and scaling (tA rescaling fused into GEMM2 VTile loop) */
      auto rescale = softmax(K == blk_k0, tSrS, tA_max, tA_sum);

      /* Apply Dropout on S
       *
       * The Philox PRNG produces 4x uint32 per call, reinterpretable as
       * 8x uint16 — exactly enough for the 8 elements each lane holds in
       * one m8×n16 MMA atomic block (subgroup_size = 16).
       *
       * To guarantee identical dropout masks in forward and backward
       * regardless of TiledMMA tile size or subgroup layout, we treat
       * the m8×n16 mma atomic block as the fundamental unit of dropout:
       *
       *   Philox(seed,
       *          offset  = f(batch_id, head_id, lane_id),
       *          subseq  = f(block_row_id, block_col_id))
       *
       * where block_row/col_id is the atomic block's position in the
       * global S matrix.  Because both forward and backward use the
       * same XE_DPAS m8×n16 atomic block, each lane owns the same 8 elements
       * within a given atomic block, so the generated mask matches.
       */
      if constexpr (IsDropout) {
        static_assert(size<0>(typename TiledMMAQK::AtomShape_MNK{}) == 8);
        int block_row_id = get<0>(cS_thread(0)) / 8;
        int block_col_id = get<1>(cS_thread(0)) / intel::sg_size;
        if (params.p_ptr != nullptr) {
          // Store the S matrix for debug purposes.
          auto rP_drop = make_fragment_like(tSrS);
          cute::copy(tSrS, rP_drop);
          dropout->template apply_dropout</*encode_dropout_in_sign_bit=*/true>(
              rP_drop, block_row_id, block_col_id);
          float* p_ptr = params.p_ptr;
          for (int i = 0; i < rP_drop.size(); ++i) {
            auto row_idx = get<0>(cS_thread(i));
            auto col_idx = get<1>(cS_thread(i));
            if (row_idx < seq_len_qo && col_idx < seq_len_kv) {
              int64_t idx = int64_t(row_idx) * params.p_row_stride + col_idx;
              p_ptr[idx] = rP_drop(i);
            }
          }
        }
        dropout->apply_dropout(tSrS, block_row_id, block_col_id);
      } else {
        (void)dropout;
      }

      reorder(tSrS, tArP);

      /* Apply softmax and scaling (tA rescaling fused into GEMM2 VTile loop) */
      CUTLASS_PRAGMA_UNROLL
      for (int VV = 0; VV < VTiles; VV++) {
        copy(copy_v, tVgV(_, _, _, VV, K), tVrV);
        reorder(tVrV, tArV);
        if (K != blk_k0) {
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < tArA.size() / VTiles; i++)
            tArA(_, _, _, VV)(i) *= broadcast<0>(rescale, tArA, i);
        }
        cute::gemm(mma_pv, tArP, tArV, tArA(_, _, _, VV));
      }

      /* K prefetch */
      int K_next = K + Stages;
      if (K_next < blk_k1) {
        CUTLASS_PRAGMA_UNROLL
        for (int D = 0; D < size<4>(pKgK); D++) {
          prefetch(prefetch_k, pKgK(_, _, _, K_next, D));
        }
      }
    }

    /* Get necessary metadata for LSE*/
    get_LSE_metadata(
        thr_id, TileShapePV{}, thr_mma_pv, rows_of_maxima, tile_row_idx);
  }

  // Prepare the accumulators of a Q tile that the causal mask rejects in full,
  // so the epilogue can be run without the main loop. A zero accumulator and
  // a zero softmax sum drive the epilogue's existing fully-masked handling,
  // which emits O = 0 and LSE = +inf.
  CUTLASS_DEVICE void init_fully_masked_tile(
      FragA& tArA,
      FragARow& tA_max,
      FragARow& tA_sum,
      int thr_id,
      const int& rows_of_maxima,
      int& tile_row_idx) {
    using namespace cute;
    clear(tArA);
    fill(tA_max, cutlass::platform::numeric_limits<ElementA>::lowest());
    clear(tA_sum);
    get_LSE_metadata(
        thr_id,
        TileShapePV{},
        TiledMMAPV{}.get_slice(thr_id),
        rows_of_maxima,
        tile_row_idx);
  }

  // Find the metadata for constructing the mapping between lane_id, local row
  // index and row_maxima for this thread These data will be used to calculate
  // the LSE pointer offset.
  template <class Shape, class ThrMMA>
  CUTLASS_DEVICE void get_LSE_metadata(
      const int& thr_id,
      const Shape& tile_shape_PV,
      const ThrMMA& thr_mma_pv,
      const int& rows_of_maxima,
      int& tile_row_idx) {
    using namespace cute;
    auto sg = compat::get_nd_item<1>().get_sub_group();
    int lane_id = static_cast<int>(sg.get_local_linear_id());
    auto coord_tensor = make_identity_tensor(tile_shape_PV);
    auto thr_mma = thr_mma_pv.get_slice(thr_id);
    auto tC_coords = thr_mma.partition_C(coord_tensor);

    tile_row_idx = -1; // means invalid row idx
    if (lane_id < rows_of_maxima) {
      auto coord = tC_coords(lane_id);
      tile_row_idx = get<0>(coord);
    }
  }

  // Single step of blocked softmax.
  CUTLASS_DEVICE
  FragSRow softmax(
      bool first_block, // First softmax block?
      FragS& tS, // Softmax src/dst block
      FragSRow& tS_max, // Softmax row-wise max accumulator
      FragSRow& tS_sum // Softmax row-wise sum accumulator
  ) {
    using namespace cute;
    /* Compute row-wise maxima for this block */
    auto tS_bmax = reduce<1>(tS, sycl::maximum{});

    /* Update (scaled) maxima */
    FragSRow rescale;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS_max.size(); i++) {
      ElementS new_max = sycl::max(tS_max(i), params.scale * tS_bmax(i));
      rescale(i) = sycl::native::exp2(tS_max(i) - new_max);
      tS_max(i) = new_max;
    }

    /* Scale S and subtract maxima, then exponentiate */
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS.size(); i++)
      tS(i) = sycl::native::exp2(
          params.scale * tS(i) -
          broadcast<0>(tS_max, tS, i)); // Local exponentials

    /* Rescale existing S sums */
    if (!first_block) {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < tS_max.size(); i++) {
        tS_sum(i) *= rescale(i);
      }
    }

    /* Update sums */
    auto tS_bsum = reduce<1>(tS, sycl::plus<void>{}); // local sum
    for (int i = 0; i < tS_sum.size(); i++) // Add for each row
      tS_sum(i) += tS_bsum(i);

    return rescale;
  }
};

template <typename SGLayoutQK>
CUTLASS_HOST_DEVICE constexpr auto get_sg_layout_pv(SGLayoutQK const&) {
  using namespace cute;
  return make_layout(
      get<0>(SGLayoutQK{}), Layout<_1, _0>{}, get<1>(SGLayoutQK{}));
}

} // namespace sycltla::fmha::collective
