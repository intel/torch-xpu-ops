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

#include <cute/util/type_traits.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/gemm/dispatch_policy.hpp>
#include <cutlass/gemm/gemm.h>
#include <cutlass/kernel_hardware_info.hpp>

#include <sycltla/collective/xe_fmha_fwd_epilogue.h>
#include <sycltla/collective/xe_fmha_fwd_mainloop.h>
#include <sycltla/kernel/xe_tile_scheduler.h>

namespace sycltla::fmha::kernel {

///////////////////////////////////////////////////////////////////////////////
struct FMHAProblemShape {
  int batch;
  int num_heads_q, num_heads_kv;
  int seq_len_qo, seq_len_kv;
  int head_size_qk, head_size_vo;
  const int* cu_seqlens_q = nullptr;
  const int* cu_seqlens_k = nullptr;
  int total_seq_len_qo = 0; // varlen only: rows in the packed Q, for LSE
};

///////////////////////////////////////////////////////////////////////////////

template <
    class ProblemShape_,
    class CollectiveMainloop_,
    class CollectiveEpilogue_,
    class TileScheduler_>
class XeFMHAFwdKernel {
 public:
  //
  // Type Aliases
  //
  using ProblemShape = ProblemShape_;
  // Mainloop derived types
  using CollectiveMainloop = CollectiveMainloop_;
  using MainloopArguments = typename CollectiveMainloop::Arguments;
  using MainloopParams = typename CollectiveMainloop::Params;
  static constexpr bool IsDropout = CollectiveMainloop::IsDropout;

  using TiledMMAQK = typename CollectiveMainloop::TiledMMAQK;
  using TiledMMAPV = typename CollectiveMainloop::TiledMMAPV;
  using TileShapeQK = typename CollectiveMainloop::TileShapeQK;
  using TileShapePV = typename CollectiveMainloop::TileShapePV;
  using SubgroupLayoutQK = typename CollectiveMainloop::SubgroupLayoutQK;
  using ElementQ = typename CollectiveMainloop::TensorQ::element_type;
  using ElementK = typename CollectiveMainloop::TensorK::element_type;
  using ElementV = typename CollectiveMainloop::TensorV::element_type;

  using SGPerWG = typename CollectiveMainloop::SGPerWG;

  using FragA = typename CollectiveMainloop::FragA;
  using FragARow = typename CollectiveMainloop::FragARow;

  // Tile scheduler derived types
  using TileScheduler = TileScheduler_;
  using TileSchedulerParams = typename TileScheduler::Params;

  // Epilogue derived types
  using CollectiveEpilogue = CollectiveEpilogue_;
  using EpilogueArguments = typename CollectiveEpilogue::Arguments;
  using EpilogueParams = typename CollectiveEpilogue::Params;

  using TileShapeO = typename CollectiveEpilogue::TileShapeO;
  using ElementO = typename CollectiveEpilogue::TensorO::element_type;

  // Kernel level shared memory storage
  using MainloopSharedStorage = typename CollectiveMainloop::SharedStorage;
  using EpilogueSharedStorage = typename CollectiveEpilogue::SharedStorage;
  union SharedStorage {
    MainloopSharedStorage mainloop;
    EpilogueSharedStorage epilogue;
  };

  static constexpr int SharedStorageSize =
      cute::is_empty_v<SharedStorage> ? size_t(0) : sizeof(SharedStorage);

  // Device side arguments
  struct KernelArguments {
    ProblemShape shape;
    const ElementQ* Q;
    const int64_t q_batch_stride;
    const int64_t q_head_stride;
    const int64_t q_row_stride;
    const ElementK* K;
    const int64_t k_batch_stride;
    const int64_t k_head_stride;
    const int64_t k_row_stride;
    const ElementV* V;
    const int64_t v_batch_stride;
    const int64_t v_head_stride;
    const int64_t v_row_stride;
    ElementO* O;
    const int64_t o_batch_stride;
    const int64_t o_head_stride;
    const int64_t o_row_stride;
    float* pLSE;
  };
  using KernelParams = KernelArguments;

  struct Arguments {
    KernelArguments kernel{};
    MainloopArguments mainloop{};
    EpilogueArguments epilogue{};
    cutlass::KernelHardwareInfo hw_info{};
  };

  // Kernel entry point API
  struct Params {
    KernelParams kernel;
    MainloopParams mainloop;
    EpilogueParams epilogue;
    TileSchedulerParams scheduler;
  };

  //
  // Methods
  //

  static Params to_underlying_arguments(
      Arguments const& args,
      void* workspace) {
    return {
        args.kernel,
        CollectiveMainloop::to_underlying_arguments(args.mainloop, workspace),
        CollectiveEpilogue::to_underlying_arguments(args.epilogue, workspace),
        TileScheduler::to_underlying_arguments(
            args.kernel.shape, args.hw_info, TileShapeO{})};
  }

  static bool can_implement(Arguments const& args) {
    return CollectiveMainloop::can_implement(args.mainloop) &&
        CollectiveEpilogue::can_implement(args.epilogue);
  }

  static int get_workspace_size(Arguments const& args) {
    return 0;
  }

  static cutlass::Status initialize_workspace(
      Arguments const& args,
      void* workspace = nullptr,
      cutlass::cudaStream_t stream = nullptr,
      cutlass::CudaHostAdapter* cuda_adapter = nullptr) {
    return cutlass::Status::kSuccess;
  }

  static cutlass::dim3 get_grid_shape(Params const& params) {
    return TileScheduler::template get_grid_shape<SGPerWG::value>(
        params.scheduler);
  }

  static cutlass::dim3 get_block_shape() {
    return cutlass::dim3(SGPerWG::value * cute::intel::sg_size, 1, 1);
  }

  CUTLASS_DEVICE
  cute::Shape<int, int> get_sequence_length_shape(
      ProblemShape const& problem_shape,
      int const& batch) {
    using namespace cute;
    if (problem_shape.cu_seqlens_q != nullptr) {
      return Shape<int, int>{
          problem_shape.cu_seqlens_q[batch + 1] -
              problem_shape.cu_seqlens_q[batch],
          problem_shape.cu_seqlens_k[batch + 1] -
              problem_shape.cu_seqlens_k[batch]};
    } else {
      return Shape<int, int>{
          problem_shape.seq_len_qo, problem_shape.seq_len_kv};
    }
  }

  // Find the length of the longest non masked sequence within that subgroup.
  // Under the bottom-right causal mask the last row of the tile attends to
  // columns up to last_seq_coord + (seq_len_kv - seq_len_qo).
  CUTLASS_DEVICE
  int calculate_longest_non_masked_length(
      const int& seq_len_kv,
      const int& seq_len_qo,
      const int& last_seq_coord) {
    const int diagonal_offset = seq_len_kv - seq_len_qo;
    return cute::min(
        seq_len_kv, cute::max(0, last_seq_coord + diagonal_offset + 1));
  }

  CUTLASS_DEVICE
  void operator()(Params const& params, char* smem_buf) {
    using namespace cute;
    using namespace sycl::ext::oneapi::this_work_item;

    SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(smem_buf);

    int thr_id = int(ThreadIdxX());

    std::tuple<uint64_t, uint64_t> seed_offset{0, 0};
    if constexpr (IsDropout) {
      seed_offset = at::xpu::philox::unpack(params.mainloop.philox_args);
      // Save seed and offset for backward, before any early exiting. Otherwise
      // the 0-th thread block might exit early and no one saves the rng states.
      if (BlockIdxX() == 0 && BlockIdxY() == 0 && BlockIdxZ() == 0 &&
          thr_id == 0) {
        params.mainloop.rng_seed[0] = std::get<0>(seed_offset);
        params.mainloop.rng_offset[0] = std::get<1>(seed_offset);
      }
    }

    auto& p = params.kernel;
    ProblemShape const& s = p.shape;
    const bool is_varlen = s.cu_seqlens_q != nullptr;
    int head_group_q = s.num_heads_q / s.num_heads_kv;
    int q_sg_tile = get<0>(shape_div(TileShapeQK{}, shape(SubgroupLayoutQK{})));

    auto cS = make_identity_tensor(take<0, 2>(TiledMMAQK{}.tile_mnk()));
    auto tScS = TiledMMAQK{}.get_slice(thr_id).partition_C(cS);
    auto q_offset_wi = get<0>(tScS(0));
    auto q_offset_sg = group_broadcast(
        sycl::ext::oneapi::this_work_item::get_sub_group(), q_offset_wi, 0);

    TileScheduler tile_scheduler{params.scheduler};

    CUTLASS_PRAGMA_NO_UNROLL
    for (; tile_scheduler.is_valid(); ++tile_scheduler) {
      auto [blk_q, blk_v, head_q, idx_b] =
          tile_scheduler.get_block_coord(); // (Q,V,h,b)
      auto blk_qv = make_coord(blk_q, blk_v);
      int head = head_q / head_group_q;

      auto [seq_len_qo, seq_len_kv] = get_sequence_length_shape(s, idx_b);
      if (blk_q * get<0>(TileShapeQK{}) >= seq_len_qo)
        continue;
      if constexpr (
          CollectiveMainloop::CausalMask && cute::is_empty_v<SharedStorage>) {
        if (blk_q * get<0>(TileShapeQK{}) + q_offset_sg >= seq_len_qo)
          continue;
      }

      int seq_coord =
          cute::min(seq_len_qo, (blk_q * get<0>(TileShapeQK{}) + q_offset_sg));
      int last_seq_coord = seq_coord + q_sg_tile - 1;

      const int seq_len = CollectiveMainloop::CausalMask
          ? calculate_longest_non_masked_length(
                seq_len_kv, seq_len_qo, last_seq_coord)
          : seq_len_kv;
      const int k_blocks = cute::ceil_div(seq_len, get<1>(TileShapeQK{}));

      // Skip the main loop when this tile sees no key: the causal mask rejects
      // every column, or (varlen) the document has no keys. The epilogue still
      // runs, so that O and LSE are written for these rows instead of being
      // left uninitialized.
      const bool fully_masked = seq_len == 0;

      int64_t offset_q = 0, offset_k = 0, offset_v = 0, offset_o = 0;
      if (is_varlen) {
        // Row offset only: the head is applied by Q(_, _, head_q, 0) below.
        offset_q = p.q_row_stride * s.cu_seqlens_q[idx_b];
        offset_k = p.k_row_stride * s.cu_seqlens_k[idx_b];
        offset_v = p.v_row_stride * s.cu_seqlens_k[idx_b];
        offset_o = p.o_row_stride * s.cu_seqlens_q[idx_b];
      }

      auto batch_dim = is_varlen ? 1 : s.batch;
      auto shape_Q =
          make_shape(seq_len_qo, s.head_size_qk, s.num_heads_q, batch_dim);
      auto shape_K =
          make_shape(seq_len_kv, s.head_size_qk, s.num_heads_kv, batch_dim);
      auto shape_V =
          make_shape(s.head_size_vo, seq_len_kv, s.num_heads_kv, batch_dim);
      auto shape_O =
          make_shape(seq_len_qo, s.head_size_vo, s.num_heads_q, batch_dim);

      auto dcQ = p.Q + offset_q;
      auto dcK = p.K + offset_k;
      auto dcV = p.V + offset_v;
      auto ptrO = p.O + offset_o;
      auto dpLSE = p.pLSE;

      auto stride_q = cutlass::make_stride(
          p.q_row_stride, Int<1>{}, p.q_head_stride, p.q_batch_stride);
      auto stride_k = cutlass::make_stride(
          p.k_row_stride, Int<1>{}, p.k_head_stride, p.k_batch_stride);
      auto stride_v = cutlass::make_stride(
          Int<1>{}, p.v_row_stride, p.v_head_stride, p.v_batch_stride);
      auto stride_o = cutlass::make_stride(
          p.o_row_stride, Int<1>{}, p.o_head_stride, p.o_batch_stride);

      Tensor Q =
          make_tensor(make_gmem_ptr(dcQ), make_layout(shape_Q, stride_q));
      Tensor K =
          make_tensor(make_gmem_ptr(dcK), make_layout(shape_K, stride_k));
      Tensor V =
          make_tensor(make_gmem_ptr(dcV), make_layout(shape_V, stride_v));
      Tensor O =
          make_tensor(make_gmem_ptr(ptrO), make_layout(shape_O, stride_o));

      // O accumulator types
      FragA tArA;
      FragARow tA_max, tA_sum;
      int tile_row_idx = -1;
      int rows_of_maxima =
          get<0>(shape_div(TileShapeQK{}, shape(SubgroupLayoutQK{})));

      // Main loop
      int l_coord = is_varlen ? 0 : idx_b;
      CollectiveMainloop mainloop(params.mainloop, shared_storage.mainloop);
      if (fully_masked) {
        mainloop.init_fully_masked_tile(
            tArA, tA_max, tA_sum, thr_id, rows_of_maxima, tile_row_idx);
      } else {
        if constexpr (IsDropout) {
          if (mainloop.params.p_ptr) {
            if (is_varlen) {
              // [B, Hq, max_q, max_k]: each document fills its top-left corner.
              const int max_q = s.seq_len_qo;
              const int max_k = s.seq_len_kv;
              mainloop.params.p_ptr +=
                  (int64_t(idx_b) * s.num_heads_q + head_q) * max_q * max_k;
              mainloop.params.p_row_stride = max_k;
            } else {
              mainloop.params.p_ptr +=
                  (int64_t(l_coord) * s.num_heads_q + head_q) * seq_len_qo *
                  seq_len_kv;
              mainloop.params.p_row_stride = seq_len_kv;
            }
          }
          sycltla::detail::Dropout dropout(
              std::get<0>(seed_offset),
              std::get<1>(seed_offset),
              params.mainloop.p_dropout_in_uint16_t,
              idx_b,
              head_q,
              thr_id,
              s.num_heads_q);
          mainloop(
              Q(_, _, head_q, l_coord),
              K(_, _, head, l_coord),
              V(_, _, head, l_coord),
              tArA,
              tA_max,
              tA_sum,
              blk_qv,
              0,
              k_blocks,
              k_blocks,
              thr_id,
              seq_len,
              seq_len_qo,
              seq_len_kv,
              tile_row_idx,
              rows_of_maxima,
              &dropout);
        } else {
          mainloop(
              Q(_, _, head_q, l_coord),
              K(_, _, head, l_coord),
              V(_, _, head, l_coord),
              tArA,
              tA_max,
              tA_sum,
              blk_qv,
              0,
              k_blocks,
              k_blocks,
              thr_id,
              seq_len,
              seq_len_qo,
              seq_len_kv,
              tile_row_idx,
              rows_of_maxima,
              nullptr);
        }
      }

      if constexpr (
          !is_empty_v<MainloopSharedStorage> &&
          !is_empty_v<EpilogueSharedStorage>) {
        sycl::group_barrier(get_work_group<3>());
      }

      // Epilogue
      CollectiveEpilogue epilogue{params.epilogue, shared_storage.epilogue};
      // LSE is [B, Hq, S] for dense and [Hq, total_q] for varlen.
      int64_t lse_base;
      if (is_varlen) {
        lse_base = int64_t(head_q) * s.total_seq_len_qo + s.cu_seqlens_q[idx_b];
      } else {
        lse_base = (int64_t(idx_b) * s.num_heads_q + head_q) * seq_len_qo;
      }
      auto metadata_for_lse = std::make_tuple(
          get<0>(TileShapePV{}),
          lse_base,
          seq_len_qo,
          tile_row_idx,
          rows_of_maxima);
      epilogue(
          O(_, _, head_q, l_coord),
          tArA,
          tA_max,
          tA_sum,
          blk_qv,
          thr_id,
          dpLSE,
          metadata_for_lse);
    }
  }
};

} // namespace sycltla::fmha::kernel
