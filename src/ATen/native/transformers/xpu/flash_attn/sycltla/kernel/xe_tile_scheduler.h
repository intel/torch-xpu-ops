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
#include <cutlass/fast_math.h>
#include <cutlass/kernel_hardware_info.h>

namespace sycltla::fmha::kernel {

template <bool CausalMask = false>
struct XeFMHAIndividualTileScheduler {
  struct Params {
    cutlass::dim3 grid;
    cutlass::FastDivmod divmod_num_heads;
  };

  bool valid_ = true;
  Params params;

  CUTLASS_DEVICE
  XeFMHAIndividualTileScheduler(Params const& params) : params(params) {}

  template <class ProblemShape, class TileShape>
  static Params to_underlying_arguments(
      ProblemShape const& shape,
      cutlass::KernelHardwareInfo,
      TileShape const& tile_shape) {
    using namespace cute;

    int const v_tiles =
        int(size(ceil_div(shape.head_size_vo, get<1>(tile_shape))));
    int const q_tiles =
        int(size(ceil_div(shape.seq_len_qo, get<0>(tile_shape))));
    int const bh = int(size(shape.batch * shape.num_heads_q));
    cutlass::dim3 grid;
    if constexpr (CausalMask) {
      // Group all heads for the same Q tile adjacent for wave-level load
      // balancing under causal mask.
      grid = cutlass::dim3(v_tiles, bh, q_tiles);
    } else {
      // Keep Q tiles of the same head adjacent for KV L2 locality.
      grid = cutlass::dim3(v_tiles, q_tiles, bh);
    }
    return Params{grid, {shape.num_heads_q}};
  }

  template <int Num_SGs>
  static cutlass::dim3 get_grid_shape(Params const& params) {
    return params.grid;
  }

  CUTLASS_DEVICE
  bool is_valid() {
    return valid_;
  }

  CUTLASS_DEVICE
  auto get_block_coord() {
    using namespace cute;
    if constexpr (CausalMask) {
      int idx_b = BlockIdxY();
      int head;
      params.divmod_num_heads(idx_b, head, idx_b);
      // Reverse Q dispatch: launch heaviest causal Q tiles first.
      int q_tile = params.grid.z - 1 - BlockIdxZ();
      return make_coord(q_tile, BlockIdxX(), head, idx_b);
    } else {
      int idx_b = BlockIdxZ();
      int head;
      params.divmod_num_heads(idx_b, head, idx_b);
      return make_coord(BlockIdxY(), BlockIdxX(), head, idx_b);
    }
  }

  CUTLASS_DEVICE
  XeFMHAIndividualTileScheduler& operator++() {
    valid_ = false;
    return *this;
  }
};

} // namespace sycltla::fmha::kernel
