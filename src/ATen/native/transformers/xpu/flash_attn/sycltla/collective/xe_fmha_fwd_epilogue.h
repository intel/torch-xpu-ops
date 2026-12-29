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
#include <cutlass/detail/layout.hpp>
#include <cutlass/epilogue/collective/collective_epilogue.hpp>
#include <cutlass/epilogue/collective/detail.hpp>
#include <cutlass/epilogue/dispatch_policy.hpp>

#include <cute/algorithm/subgroup_algorithms.hpp>
#include <cute/algorithm/tensor_algorithms.hpp>

#include <sycl/sycl.hpp>
#include <limits>
#include <numbers>

namespace sycltla::fmha::collective {

template <
    class CollectiveMainloop, // Attention mainloop
    class TileShapeO_, // Shape of output tile, may be larger than P*V GEMM
    class TensorO_, // 2D slice of global output tensor
    class TiledCopyO_ = void> // Optional TiledCopy for loading O
class FMHAFwdEpilogue {
 public:
  //
  // Type Aliases
  //
  using TiledMMAPV = typename CollectiveMainloop::TiledMMAPV;
  using TileShapePV = decltype(TiledMMAPV{}.tile_mnk());
  using TileShapeO = TileShapeO_;
  using SGPerWG = decltype(cute::product(
      cute::take<1, 4>(cute::shape(typename TiledMMAPV::ThrLayoutVMNK{}))));

  using TensorO = TensorO_;
  using TensorO2D = decltype(TensorO_{}(cute::append<cute::rank_v<TensorO_>>(
      cute::make_coord(cute::_, cute::_),
      0)));
  using ElementO = typename TensorO_::value_type;

  using FragA = typename CollectiveMainloop::FragA;
  using FragARow = typename CollectiveMainloop::FragARow;
  using ElementA = typename FragA::value_type;

  // Split k-reduced tiles between participating subgroups.
  // Assumption: the A tile is contiguous.
  using ReduceK = decltype(cute::size<3>(typename TiledMMAPV::ThrLayoutVMNK{}));

  static auto reduce_sg_v_helper() {
    using namespace cute;
    constexpr auto v_total_sg = get<1>(SGTileShapeA{}) / intel::_SGSize{};
    constexpr auto v_avail_sg = ReduceK{} / ReduceSGQ{};
    return Int < (v_total_sg > v_avail_sg) ? cute::gcd(v_total_sg, v_avail_sg)
                                           : v_total_sg > {};
  }

  using SGTileShapeA = decltype(cute::atuple_coshape(FragA{}.tv_layout()));
  using ReduceSGQ =
      decltype(cute::gcd(cute::get<0>(SGTileShapeA{}), ReduceK{}));
  using ReduceSGV = decltype(reduce_sg_v_helper());
  using ReduceSGLayout =
      decltype(cute::make_identity_layout(cute::Shape<ReduceSGQ, ReduceSGV>{}));

  using SGTileShapeO = decltype(cute::shape_div(
      cute::take<0, 2>(SGTileShapeA{}),
      cute::shape(ReduceSGLayout{})));

  using ReduceFragA =
      decltype(cute::make_subgroup_tensor<ElementA>(cute::make_layout(
          cute::select<1, 0>(SGTileShapeO{}),
          cute::Stride<cute::E<1>, cute::E<0>>{})));
  using ReduceFragARow =
      decltype(cute::reduce<1>(ReduceFragA{}, sycl::plus<void>{}));

  static auto default_tiled_copy_O_helper() {
    using namespace cute;
    auto default_copy = [&]() {
      if constexpr (ReduceK{} == _1{})
        return make_block_2d_copy_D(TiledMMAPV{}, TensorO2D{});
      else
        return make_block_2d_copy_D_subtiled(
            TiledMMAPV{},
            ReduceFragA{}.tv_layout(),
            ReduceSGLayout{},
            TensorO2D{});
    }();
    // For 16-bit outputs, pack two values into each d32 block 2D store to
    // increase bytes per message and avoid the slower d16 store path.
    using DefaultStoreOp = typename decltype(default_copy)::CopyOp;
    if constexpr (
        sizeof_bits_v<ElementO> == 16 && DefaultStoreOp::AtomWidth <= 16) {
      static_assert(
          DefaultStoreOp::CopyBits == 16 && DefaultStoreOp::AtomWidth % 2 == 0);
      using D32StoreOp = XE_STORE_2D<
          32,
          DefaultStoreOp::AtomHeight,
          DefaultStoreOp::AtomWidth>;
      if constexpr (ReduceK{} == _1{}) {
        return make_block_2d_copy_CD(D32StoreOp{}, TiledMMAPV{}, TensorO2D{});
      } else {
        return make_block_2d_copy_CD_subtiled<ElementO>(
                   D32StoreOp{},
                   TiledMMAPV{},
                   atuple_coshape(ReduceFragA{}.tv_layout()),
                   ReduceSGLayout{},
                   TensorO2D{}.stride())
            .with(TensorO2D{});
      }
    } else {
      return default_copy;
    }
  }

  using DefaultTiledCopyO = decltype(default_tiled_copy_O_helper());
  using TiledCopyO = cute::conditional_t<
      cute::is_void_v<TiledCopyO_>,
      DefaultTiledCopyO,
      TiledCopyO_>;

  struct Arguments {
    float rp_dropout;
  };

  using Params = Arguments;

  // Shared memory storage
  // Note sum/max tiles are padded to 16 elements, due to limitations in CuTe
  // block load infrastructure.
  using AlignedSGTileA_Q = cute::C<
      ((cute::size<0>(SGTileShapeA{}) + cute::intel::sg_size - 1) /
       cute::intel::sg_size) *
      cute::intel::sg_size>;

  struct SharedStorageNone {};
  struct SharedStorageReduceK {
    cute::array<ElementA, cute::size(SGTileShapeA{}) * SGPerWG{}> a_data;
    cute::array<ElementA, AlignedSGTileA_Q{} * SGPerWG{}> a_sum_data,
        a_max_data;
  };

  using SharedStorage = cute::conditional_t<
      (ReduceK{} > cute::_1{}),
      SharedStorageReduceK,
      SharedStorageNone>;

 private:
  Params params;
  SharedStorage& shared;

 public:
  static constexpr Params to_underlying_arguments(
      Arguments const& args,
      void* /* workspace */) {
    return args;
  }

  CUTLASS_HOST_DEVICE static bool can_implement(Arguments const&) {
    return true;
  }

  CUTLASS_HOST_DEVICE
  FMHAFwdEpilogue(Params const& params_, SharedStorage& shared_)
      : params(params_), shared(shared_) {}

  template <typename QVCoord>
  CUTLASS_DEVICE void operator()(
      TensorO2D const& O, // Global O tensor: (q,v)
      FragA& tArA, // O accumulator:   (q,v)
      FragARow& tA_max, // Softmax row-wise max accumulator
      FragARow& tA_sum, // Softmax row-wise sum accumulator
      QVCoord blk_qv, // WG tile indices: (q,v)
      int thr_id, // Work-item ID
      float* pLSE, // Global LSE Ptr (nullptr skips LSE computation and store)
      const std::tuple<int, int64_t, int, int, int>&
          metadata_for_lse // Metadata for LSE to calculate offset
  ) {
    using namespace cute;
    using ElementA = typename FragA::element_type;

    // Reduce k-blocks of A and A_sum across WG, if needed.
    auto [rA, rA_sum, active] = reduce_A(tArA, tA_max, tA_sum, thr_id);

    /* Some subgroups may not have any work to do; if so, quit early. */
    if (!active)
      return;

    auto non_reciprocal_rAsum = rA_sum(0);
    /* Complete softmax, dividing out sums.
       A sum of exactly zero therefore means the row is fully masked. Scale
       those rows by zero to emit O = 0 directly. */
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < rA_sum.size(); i++)
      rA_sum(i) =
          rA_sum(i) == ElementA(0) ? ElementA(0) : ElementA(1) / rA_sum(i);

    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < rA.size(); i++) {
      rA(i) *= broadcast<0>(rA_sum, rA, i);
      if constexpr (CollectiveMainloop::IsDropout) {
        rA(i) *= params.rp_dropout;
      }
    }

    /* Tile output */
    Tensor cO = make_identity_tensor(O.shape()); // (q,v)
    Tensor gO = local_tile(cO, TileShapeO{}, blk_qv); // (q,v)

    /* Prepare slices */
    TiledCopyO copy_o{O};
    auto thr_copy_o = copy_o.get_slice(thr_id);

    auto tOrO = thr_copy_o.partition_sg_fragment_S(gO);
    auto tOgO = thr_copy_o.partition_D(gO);

    /* Reorder tile and write out */
    reorder(rA, tOrO);
    copy(copy_o, tOrO, tOgO);

    /* Calculate and store LSE when requested */
    if (pLSE != nullptr) {
      auto [blk_q, lse_base, seq_len_qo, tile_row_idx, rows_of_maxima] =
          metadata_for_lse;
      int blk_q_coord = get<0>(blk_qv);
      size_t lse_offset = lse_base + // start of this (batch, head) row
          blk_q_coord * blk_q; // shift to the particular tile
      size_t seq_coord = blk_q_coord * blk_q + tile_row_idx;

      // There is an implicit mapping that lane_id 0 will map to the first row
      // maxima
      auto sg = compat::get_nd_item<1>().get_sub_group();
      int lane_id = static_cast<int>(sg.get_local_linear_id());

      if (tile_row_idx != -1 && seq_coord < seq_len_qo &&
          (tile_row_idx % rows_of_maxima) ==
              lane_id) { // only 1 lane contain the correct row maxima for that
                         // particular row
        // The softmax scale was multiplied by log2(e) in the mainloop
        // Multiply by ln(2) == 1/log2(e) to restore the value
        tA_max[0] = tA_max[0] * std::numbers::ln2_v<float>;
        // A zero softmax sum means the row is fully masked. Write +inf,
        // matching upstream FA2's fully-masked path. This is a sentinel, not
        // the mathematical value: log(0) is -inf, but the backward evaluates
        // exp(S - LSE), which collapses to zero for +inf and blows up to NaN
        // for -inf.
        *(pLSE + lse_offset + tile_row_idx) = non_reciprocal_rAsum == 0
            ? std::numeric_limits<float>::infinity()
            : tA_max[0] + logf(non_reciprocal_rAsum);
      }
    }
  }

  // Reduce k-blocks of A and A_sum across WG, if needed.
  // Note that each k block has its own scale factor based on A_max,
  //   so A/A_sum contributions need to be rescaled to match.
  template <typename FragA, typename FragARow>
  CUTLASS_DEVICE decltype(auto) reduce_A(
      FragA& tArA, // O accumulator:   (q,v)
      FragARow& tA_max, // Softmax row-wise max accumulator
      FragARow& tA_sum, // Softmax row-wise sum accumulator
      int thr_id) { // Work-item ID

    using namespace cute;
    using namespace sycl::ext::oneapi::this_work_item;

    if constexpr (ReduceK{} == _1{}) {
      (void)tA_max;
      (void)thr_id;
      return std::make_tuple(tArA, tA_sum, true);
    } else {
      static_assert(
          ReduceK{} == _1{},
          "ReduceK > 1 cross-subgroup SLM reduction is currently disabled");
#if 0
      /* Identify A tile ID and k block for this subgroup. */
      auto thr_vak = group<1, 3>(TiledMMAPV{}.get_thr_layout_vmnk())
                         .get_flat_coord(assert_uniform(
                             thr_id)); // compress VMNK to V(MN)K. Use the
                                       // threadID to get the value.
      auto a_tile = get<1>(thr_vak); // m,n
      auto k_blk = get<2>(thr_vak); // k

      /* Set up SLM tensors and partition A tiles among participating subgroups
       */
      auto shape_A = append(
          append(SGTileShapeA{}, ReduceK{}),
          SGPerWG{} / ReduceK{}); // M, K, L/stage for pipelining --
      auto shape_A_row = make_shape(
          get<0>(SGTileShapeO{}),
          shape(ReduceSGLayout{}),
          ReduceK{},
          SGPerWG{} / ReduceK{}); // M, N, K, L

      /* Physical layouts, with subtile modes broken out */
      auto sA_layout = group<2, 4>(flat_divide(
          make_ordered_layout(shape_A, Step<_1, _0, _2, _3>{}),
          SGTileShapeO{}));
      auto sA_row_stride = make_stride(
          _1{},
          make_stride(get<0>(shape_A_row), _0{}),
          AlignedSGTileA_Q{},
          AlignedSGTileA_Q{} * ReduceK{});
      auto sA_row_layout = make_layout(shape_A_row, sA_row_stride);

      /* Coordinate layouts, with subtile modes broken out */
      auto basis2 = make_basis_like(SGTileShapeO{});
      auto sA_coords = make_layout(
          append(SGTileShapeO{}, shape(ReduceSGLayout{})),
          append(basis2, product_each(zip(SGTileShapeO{}, basis2))));

      auto sA = make_tensor(
          make_smem_ptr<ElementA>(&shared.a_data),
          sA_layout); // (q,v,rblk_dst,rblk_src,a_tile)
      auto sA_max = make_tensor(
          make_smem_ptr<ElementA>(&shared.a_max_data),
          sA_row_layout); // (q,rblk_dst,rblk_src,a_tile)
      auto sA_sum = make_tensor(
          make_smem_ptr<ElementA>(&shared.a_sum_data),
          sA_row_layout); // (q,rblk_dst,rblk_src,a_tile)

      /* Write my contributions to SLM. */
      copy_block_r2s(tA_max, sA_max(_, _, k_blk, a_tile));
      barrier_arrive(ScopeWorkgroup, SemanticsRelease | SemanticsWGMemory);
      copy_block_r2s(tA_sum, sA_sum(_, _, k_blk, a_tile));
      copy_block_r2s(tArA, sA(_, _, _, k_blk, a_tile), sA_coords);

      bool active = (k_blk < size(ReduceSGLayout{})) ||
          (ReduceK{} == size(ReduceSGLayout{})); // help compiler out

      /* Wait for maxima to be available, signal other data available */
      barrier_wait(ScopeWorkgroup, SemanticsAcquire | SemanticsWGMemory);
      barrier_arrive(ScopeWorkgroup, SemanticsRelease | SemanticsWGMemory);

      ReduceFragA rA;
      ReduceFragARow rA_sum, rA_max, rA_kmax[ReduceK{}];

      if (active) {
        /* Read A_max back from SLM and reduce. */
        CUTLASS_PRAGMA_UNROLL
        for (int kr = 0; kr < ReduceK{}; kr++) {
          copy_block_s2r(sA_max(_, k_blk, kr, a_tile), rA_kmax[kr]);
        }

        rA_max = rA_kmax[0];
        for (int kr = 1; kr < ReduceK{}; kr++)
          cute::transform(
              rA_max,
              rA_kmax[kr],
              rA_max,
              cute::max_fn{}); // Finding the max from the K-block

        /* Calculate scale factors for aligning per-block maxima. */
        for (int kr = 0; kr < ReduceK{}; kr++) {
          cute::transform(
              rA_max, rA_kmax[kr], rA_kmax[kr], [](auto gmax, auto kmax) {
                return sycl::native::exp2(kmax - gmax);
              });
        }
      }

      /* Wait for A/A_sum data to be available */
      barrier_wait(ScopeWorkgroup, SemanticsAcquire | SemanticsWGMemory);

      if (active) {
        /* Read A/A_sum back from SLM, align scaling to new maxima, and reduce.
         */
        clear(rA_sum);

        CUTLASS_PRAGMA_UNROLL
        for (int kr = 0; kr < ReduceK{}; kr++) {
          ReduceFragARow rA_sum_read;
          copy_block_s2r(sA_sum(_, k_blk, kr, a_tile), rA_sum_read);

          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < rA_sum_read.size(); i++) {
            rA_sum(i) += rA_sum_read(i) * rA_kmax[kr](i);
          }
        }

        clear(rA);

        CUTLASS_PRAGMA_UNROLL
        for (int kr = 0; kr < ReduceK{}; kr++) {
          ReduceFragA rA_read;
          copy_block_s2r(
              sA(_, _, k_blk, kr, a_tile), sA_coords(_, _, 0), rA_read);

          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < rA_read.size(); i++) {
            rA(i) += rA_read(i) * broadcast<0>(rA_kmax[kr], rA, i);
          }
        }
      }
      return std::make_tuple(rA, rA_sum, active);
#endif
    }
  }
};

} // namespace sycltla::fmha::collective
