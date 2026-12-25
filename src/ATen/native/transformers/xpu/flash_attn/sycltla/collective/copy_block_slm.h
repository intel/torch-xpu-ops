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

#include <cute/arch/copy_xe.hpp>
#include <cute/atom/copy_atom.hpp>
#include <cute/tensor.hpp>

namespace sycltla::fmha::collective {

/* Flat copies */
template <class SrcEngine, class SrcLayout, class DstEngine, class DstLayout>
CUTE_HOST_DEVICE void copy_block_r2s(
    cute::Tensor<SrcEngine, SrcLayout> const& src,
    cute::Tensor<DstEngine, DstLayout>& dst) {
  using namespace cute;
  static_assert(
      is_rmem_v<SrcEngine> && is_smem_v<DstEngine>, "Expected rmem->smem copy");

  auto atom_r2s = Copy_Atom<XE_1D_STSM<float>, float>{};
  using _SG = intel::_SGSize;
  int lane_id = int(ThreadIdxX()) % _SG{};

  auto atom_shape = make_shape(_1{}, size(src));
  auto src_v = src.compose(make_layout(atom_shape));
  auto dst_composed = dst.compose(make_layout(atom_shape, Stride<_1, _SG>{}));
  auto dst_v =
      make_tensor(dst_composed.data() + lane_id, dst_composed.layout());

  copy(atom_r2s, src_v, dst_v);
}

template <class SrcEngine, class SrcLayout, class DstEngine, class DstLayout>
CUTE_HOST_DEVICE void copy_block_s2r(
    cute::Tensor<SrcEngine, SrcLayout> const& src,
    cute::Tensor<DstEngine, DstLayout>& dst) {
  using namespace cute;
  static_assert(
      is_smem_v<SrcEngine> && is_rmem_v<DstEngine>, "Expected smem->rmem copy");

  auto atom_s2r = Copy_Atom<XE_1D_LDSM<float>, float>{};
  using _SG = intel::_SGSize;
  int lane_id = int(ThreadIdxX()) % _SG{};

  auto atom_shape = make_shape(_1{}, size(dst));
  auto src_composed = src.compose(make_layout(atom_shape, Stride<_1, _SG>{}));
  auto src_v =
      make_tensor(src_composed.data() + lane_id, src_composed.layout());
  auto dst_v = dst.compose(make_layout(atom_shape));

  copy(atom_s2r, src_v, dst_v);
}

/* Coordinate-aware copies */
template <
    class SrcEngine,
    class SrcLayout,
    class SrcCoordLayout,
    class DstEngine,
    class DstLayout,
    class DstCoordLayout>
CUTE_HOST_DEVICE void copy_block_r2s(
    cute::SubgroupTensor<SrcEngine, SrcLayout, SrcCoordLayout> const& src,
    cute::Tensor<DstEngine, DstLayout>& dst,
    DstCoordLayout const& dst_c) {
  using namespace cute;
  using _SG = intel::_SGSize;

  static_assert(
      is_rmem_v<SrcEngine> && is_smem_v<DstEngine>, "Expected rmem->smem copy");
  static_assert(
      sizeof_bits_v<typename SrcEngine::value_type> == 32,
      "Only 32-bit data supported");

  auto atom_r2s = Copy_Atom<XE_1D_STSM<float>, float>{};
  int lane_id = int(ThreadIdxX()) % _SG{};

  auto atom_shape = make_shape(_1{}, size(SrcLayout{}));

  auto src_c_wi0 = composition(
      project_strides(SrcCoordLayout{}),
      make_layout(atom_shape, Stride<_1, _SG>{}));
  auto rlayout = composition(right_inverse(project_strides(dst_c)), src_c_wi0);

  auto src_v = src.compose(make_layout(atom_shape));
  auto dst_composed = dst.compose(rlayout);
  auto dst_v =
      make_tensor(dst_composed.data() + lane_id, dst_composed.layout());

  copy(atom_r2s, src_v, dst_v);
}

template <
    class SrcEngine,
    class SrcLayout,
    class SrcCoordLayout,
    class DstEngine,
    class DstLayout,
    class DstCoordLayout>
CUTE_HOST_DEVICE void copy_block_s2r(
    cute::Tensor<SrcEngine, SrcLayout> const& src,
    SrcCoordLayout const& src_c,
    cute::SubgroupTensor<DstEngine, DstLayout, DstCoordLayout>& dst) {
  using namespace cute;
  using _SG = intel::_SGSize;

  static_assert(
      is_smem_v<SrcEngine> && is_rmem_v<DstEngine>, "Expected smem->rmem copy");
  static_assert(
      sizeof_bits_v<typename SrcEngine::value_type> == 32,
      "Only 32-bit data supported");

  auto atom_s2r = Copy_Atom<XE_1D_LDSM<float>, float>{};
  int lane_id = int(ThreadIdxX()) % _SG{};

  auto atom_shape = make_shape(_1{}, size(DstLayout{}));

  auto dst_c_wi0 = composition(
      project_strides(DstCoordLayout{}),
      make_layout(atom_shape, Stride<_1, _SG>{}));
  auto rlayout = composition(right_inverse(project_strides(src_c)), dst_c_wi0);

  auto src_composed = src.compose(rlayout);
  auto src_v =
      make_tensor(src_composed.data() + lane_id, src_composed.layout());
  auto dst_v = dst.compose(make_layout(atom_shape));

  copy(atom_s2r, src_v, dst_v);
}

/* Variants accepting rvalue dst */
template <class SrcEngine, class SrcLayout, class DstEngine, class DstLayout>
CUTE_HOST_DEVICE void copy_block_r2s(
    cute::Tensor<SrcEngine, SrcLayout> const& src,
    cute::Tensor<DstEngine, DstLayout>&& dst) {
  return copy_block_r2s(src, dst);
}

template <class SrcEngine, class SrcLayout, class DstEngine, class DstLayout>
CUTE_HOST_DEVICE void copy_block_s2r(
    cute::Tensor<SrcEngine, SrcLayout> const& src,
    cute::Tensor<DstEngine, DstLayout>&& dst) {
  return copy_block_s2r(src, dst);
}

template <
    class SrcEngine,
    class SrcLayout,
    class SrcCoordLayout,
    class DstEngine,
    class DstLayout,
    class DstCoordLayout>
CUTE_HOST_DEVICE void copy_block_r2s(
    cute::SubgroupTensor<SrcEngine, SrcLayout, SrcCoordLayout> const& src,
    cute::Tensor<DstEngine, DstLayout>&& dst,
    DstCoordLayout const& dst_c) {
  return copy_block_r2s(src, dst, dst_c);
}

template <
    class SrcEngine,
    class SrcLayout,
    class SrcCoordLayout,
    class DstEngine,
    class DstLayout,
    class DstCoordLayout>
CUTE_HOST_DEVICE void copy_block_s2r(
    cute::Tensor<SrcEngine, SrcLayout> const& src,
    SrcCoordLayout const& src_c,
    cute::SubgroupTensor<DstEngine, DstLayout, DstCoordLayout>&& dst) {
  return copy_block_s2r(src, src_c, dst);
}

} // namespace sycltla::fmha::collective
