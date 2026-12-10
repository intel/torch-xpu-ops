/*
 * Copyright 2020-2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Copyright (c) 2024 - 2025 Codeplay Software Ltd. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 * this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 */

#include <sycltla/mha_common.h>
#include <sycltla/mha_fwd.h>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#else
#include <ATen/ops/constant_pad_nd.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <ATen/ops/full.h>
#endif

namespace cute {

// Declared but not defined here -- explicit specializations are provided by
// the per-headdim compilation units (mha_fwd_hdim*.cpp).
template <typename T, int Headdim, bool IS_CAUSAL, bool IS_VARLEN>
void run_mha_fwd_(sycl::queue& queue, FLASH_FWD_params& params);

void run_mha_fwd(sycl::queue& queue, FLASH_FWD_params& params) {
  FP16_SWITCH(params.is_fp16, [&] {
    BOOL_SWITCH(params.is_causal, IS_CAUSAL, [&] {
      BOOL_SWITCH(params.is_varlen, IS_VARLEN, [&] {
        HEADDIM_SWITCH(params.head_size_vo, [&] {
          run_mha_fwd_<elem_type, Headdim, IS_CAUSAL, IS_VARLEN>(queue, params);
        });
      });
    });
  });
}
} // namespace cute

namespace sycltla {

static void check_device_architecture(sycl::queue& sycl_queue) {
  auto device_architecture =
      sycl_queue.get_device()
          .get_info<
              sycl::ext::oneapi::experimental::info::device::architecture>();
  constexpr auto supported_architectures =
      std::array<sycl::ext::oneapi::experimental::architecture, 4>{
          sycl::ext::oneapi::experimental::architecture::intel_gpu_pvc,
          sycl::ext::oneapi::experimental::architecture::intel_gpu_pvc_vg,
          sycl::ext::oneapi::experimental::architecture::intel_gpu_bmg_g21,
          sycl::ext::oneapi::experimental::architecture::intel_gpu_bmg_g31};
  if (std::find(
          supported_architectures.begin(),
          supported_architectures.end(),
          device_architecture) == supported_architectures.end()) {
    TORCH_CHECK(
        false,
        "XPU device architecture does not support flash attention. Supported architectures are: intel_gpu_pvc, intel_gpu_pvc_vg, intel_gpu_bmg_g21, intel_gpu_bmg_g31.");
  }
}

std::tuple<
    at::Tensor,
    at::Tensor,
    at::Tensor,
    at::Tensor,
    at::Tensor,
    at::Tensor,
    at::Tensor,
    at::Tensor>
mha_fwd(
    const at::Tensor& q, // batch_size x seqlen_q x num_heads x head_size
    const at::Tensor& k, // batch_size x seqlen_k x num_heads_k x head_size
    const at::Tensor& v, // batch_size x seqlen_k x num_heads_k x head_size
    std::optional<at::Tensor>&
        out_, // batch_size x seqlen_q x num_heads x head_size
    std::optional<at::Tensor>&
        alibi_slopes_, // num_heads or batch_size x num_heads
    const float p_dropout,
    const float softmax_scale,
    bool is_causal,
    int window_size_left,
    int window_size_right,
    const float softcap,
    const bool return_softmax,
    const std::optional<at::Generator>& gen_) {
  TORCH_CHECK(
      alibi_slopes_.has_value() == false,
      "mha_fwd on xpu does not support alibi_slopes yet");
  TORCH_CHECK(
      window_size_left == -1 && window_size_right == -1,
      "mha_fwd on xpu does not support window_size yet");
  TORCH_CHECK(softcap == 0.0, "mha_fwd on xpu does not support softcap yet");
  TORCH_CHECK(
      !gen_.has_value(),
      "mha_fwd on xpu does not support custom generator yet");

  auto sycl_queue = at::xpu::getCurrentXPUStream().queue();
  check_device_architecture(sycl_queue);

  TORCH_CHECK(
      !q.is_nested() && !k.is_nested() && !v.is_nested(),
      "mha_fwd on xpu only supports dense inputs");

  auto dtype = q.scalar_type();
  TORCH_CHECK(
      dtype == at::kHalf || dtype == at::kBFloat16,
      "mha_fwd on xpu only support fp16 and bf16 data type");
  TORCH_CHECK(
      k.scalar_type() == dtype,
      "mha_fwd on xpu: query and key must have the same dtype");
  TORCH_CHECK(
      v.scalar_type() == dtype,
      "mha_fwd on xpu: query and value must have the same dtype");

  CHECK_DEVICE(q);
  CHECK_DEVICE(k);
  CHECK_DEVICE(v);

  TORCH_CHECK(
      q.stride(-1) == 1,
      "mha_fwd on xpu: input tensor must have contiguous last dimension");
  TORCH_CHECK(
      k.stride(-1) == 1,
      "mha_fwd on xpu: input tensor must have contiguous last dimension");
  TORCH_CHECK(
      v.stride(-1) == 1,
      "mha_fwd on xpu: input tensor must have contiguous last dimension");

  TORCH_CHECK(
      q.dim() == 4 && k.dim() == 4 && v.dim() == 4,
      "mha_fwd on xpu requires query, key, value to be 4 dimensional");

  const int batch_size = q.sizes()[0];
  const int seqlen_qo = q.sizes()[1];
  const int seqlen_kv = k.sizes()[1];
  const int numhead_qo = q.sizes()[2];
  const int numhead_kv = k.sizes()[2];
  const int headsize_qk = q.sizes()[3];
  const int headsize_vo = v.sizes()[3];

  CHECK_SHAPE(q, batch_size, seqlen_qo, numhead_qo, headsize_qk);
  CHECK_SHAPE(k, batch_size, seqlen_kv, numhead_kv, headsize_qk);
  CHECK_SHAPE(v, batch_size, seqlen_kv, numhead_kv, headsize_vo);

  if (batch_size == 0) {
    auto opts = q.options();
    at::Tensor out = at::empty({0, seqlen_qo, numhead_qo, headsize_qk}, opts);
    at::Tensor q_padded =
        at::empty({0, seqlen_qo, numhead_qo, headsize_qk}, opts);
    at::Tensor k_padded =
        at::empty({0, seqlen_kv, numhead_kv, headsize_qk}, opts);
    at::Tensor v_padded =
        at::empty({0, seqlen_kv, numhead_kv, headsize_vo}, opts);
    at::Tensor softmax_lse =
        at::empty({0, numhead_qo, seqlen_qo}, opts.dtype(at::kFloat));
    at::Tensor philox_seed = at::empty({}, opts.dtype(at::kLong));
    at::Tensor philox_offset = at::empty({}, opts.dtype(at::kLong));
    at::Tensor p = at::empty({0}, opts);
    if (return_softmax) {
      p = at::empty({0, numhead_qo, seqlen_qo, seqlen_kv}, opts);
    }
    return {
        std::move(out),
        std::move(q_padded),
        std::move(k_padded),
        std::move(v_padded),
        std::move(softmax_lse),
        std::move(philox_seed),
        std::move(philox_offset),
        std::move(p)};
  }
  TORCH_CHECK(batch_size > 0, "mha_fwd on xpu: batch size must be positive");
  TORCH_CHECK(
      numhead_qo % numhead_kv == 0,
      "mha_fwd on xpu: numhead_qo must be divisible by numhead_kv");
  TORCH_CHECK(
      headsize_vo == headsize_qk,
      "mha_fwd on xpu: only support headsize_qk equal to headsize_vo");
  TORCH_CHECK(
      headsize_qk <= 256,
      "mha_fwd on xpu: only support head dimension at most 256");

  const int headsize_padded = round_up_headdim(headsize_qk);
  const bool needs_headsize_pad = headsize_padded > headsize_qk;

  at::Tensor q_padded = q;
  at::Tensor k_padded = k;
  at::Tensor v_padded = v;
  if (needs_headsize_pad) {
    int pad = headsize_padded - headsize_qk;
    q_padded = at::constant_pad_nd(q, {0, pad}, 0);
    k_padded = at::constant_pad_nd(k, {0, pad}, 0);
    v_padded = at::constant_pad_nd(v, {0, pad}, 0);
  }

  auto opts = q.options();
  at::Tensor out;
  if (out_.has_value()) {
    out = out_.value();
    TORCH_CHECK(
        out.dtype() == dtype, "Output must have the same dtype as inputs");
    CHECK_DEVICE(out);
    TORCH_CHECK(
        out.stride(-1) == 1,
        "Output tensor must have contiguous last dimension");
    CHECK_SHAPE(out, batch_size, seqlen_qo, numhead_qo, headsize_vo);
  } else {
    out = at::empty_like(q);
  }

  at::Tensor out_padded = needs_headsize_pad
      ? at::empty({batch_size, seqlen_qo, numhead_qo, headsize_padded}, opts)
      : out;

  // Base pointers must be 64-byte aligned for block 2D load
  q_padded = ensure_alignment_for_sdpa(q_padded);
  k_padded = ensure_alignment_for_sdpa(k_padded);
  v_padded = ensure_alignment_for_sdpa(v_padded);
  out_padded = ensure_alignment_for_sdpa(out_padded);

  at::Tensor logsumexp =
      at::empty({batch_size, numhead_qo, seqlen_qo}, opts.dtype(at::kFloat));

  at::Tensor p;
  if (return_softmax) {
    TORCH_CHECK(
        p_dropout > 0.0f,
        "return_softmax is only supported when p_dropout > 0.0");
    p = at::full(
        {batch_size, numhead_qo, seqlen_qo, seqlen_kv},
        -1.f,
        opts.dtype(at::kFloat));
  } else {
    p = at::empty({0}, opts);
  }

  FLASH_FWD_params params;
  set_params_fprop(
      params,
      batch_size,
      numhead_qo,
      numhead_kv,
      seqlen_qo,
      seqlen_kv,
      headsize_padded,
      headsize_padded,
      0, // unused seqlen_qo_pad
      0, // unused seqlen_kv_pad
      q_padded,
      k_padded,
      v_padded,
      out_padded,
      logsumexp,
      return_softmax ? std::optional<at::Tensor>(p) : std::nullopt,
      softmax_scale,
      p_dropout,
      is_causal);

  at::Tensor philox_seed =
      at::empty({}, at::dtype(c10::kLong).device(at::kXPU));
  at::Tensor philox_offset =
      at::empty({}, at::dtype(c10::kLong).device(at::kXPU));
  if (p_dropout > 0.0) {
    auto gen = at::get_generator_or_default<at::XPUGeneratorImpl>(
        std::nullopt, at::xpu::detail::getDefaultXPUGenerator());
    // Advance the Philox counter so that successive kernel launches
    // draw non-overlapping random sequences.
    //
    // Our dropout scheme assigns each (batch, head, subgroup_lane_id) triple a
    // unique Philox offset, and uses (block_row_id, block_col_id)
    // as the subsequence to generate 8×uint16 for the 8 elements
    // each lane holds in one m8×n16 MMA atomic block.
    //
    // Total unique offsets = batch_size × nheads × subgroup_size.
    int64_t counter_offset =
        params.batch_size * params.num_heads_qo * kSubgroupSize;
    std::lock_guard<std::mutex> lock(gen->mutex_);
    at::PhiloxXpuState philox_state = gen->philox_xpu_state(counter_offset);
    params.rng_seed = reinterpret_cast<uint64_t*>(philox_seed.data_ptr());
    params.rng_offset = reinterpret_cast<uint64_t*>(philox_offset.data_ptr());
    params.philox_args = philox_state;
  }

  if (seqlen_kv > 0) {
    cute::run_mha_fwd(sycl_queue, params);
  } else {
    // If seqlen_k == 0, then we have an empty tensor. We need to set the output
    // to 0.
    out_padded.zero_();
    logsumexp.fill_(-std::numeric_limits<float>::infinity());
  }

  if (!out_padded.is_same(out)) {
    out.copy_(out_padded.slice(/*dim=*/3, /*start=*/0, /*end=*/headsize_qk));
  }

  return {
      std::move(out),
      std::move(q_padded),
      std::move(k_padded),
      std::move(v_padded),
      std::move(logsumexp),
      std::move(philox_seed),
      std::move(philox_offset),
      std::move(p)};
}

std::tuple<
    at::Tensor,
    at::Tensor,
    at::Tensor,
    at::Tensor,
    at::Tensor,
    at::Tensor,
    at::Tensor,
    at::Tensor>
mha_varlen_fwd(
    const at::Tensor& q, // total_q x num_heads x head_size
    const at::Tensor& k, // total_k x num_heads_k x head_size
    const at::Tensor& v, // total_k x num_heads_k x head_size
    std::optional<at::Tensor>& out_, // total_q x num_heads x head_size
    const at::Tensor& cu_seqlens_q, // batch_size + 1
    const at::Tensor& cu_seqlens_k, // batch_size + 1
    std::optional<at::Tensor>& alibi_slopes_,
    int max_seqlen_q,
    const int max_seqlen_k,
    const float p_dropout,
    const float softmax_scale,
    bool is_causal,
    int window_size_left,
    int window_size_right,
    const float softcap,
    const bool return_softmax,
    const std::optional<at::Generator>& gen_) {
  TORCH_CHECK(
      !alibi_slopes_.has_value(),
      "mha_varlen_fwd on xpu does not support alibi_slopes yet");
  TORCH_CHECK(
      softcap == 0.0, "mha_varlen_fwd on xpu does not support softcap yet");
  TORCH_CHECK(
      !gen_.has_value(),
      "mha_varlen_fwd on xpu does not support custom generator yet");
  TORCH_CHECK(
      !return_softmax || p_dropout > 0.0f,
      "mha_varlen_fwd on xpu: return_softmax is only supported when p_dropout > 0.0");

  auto sycl_queue = at::xpu::getCurrentXPUStream().queue();
  check_device_architecture(sycl_queue);

  auto dtype = q.scalar_type();
  TORCH_CHECK(
      dtype == at::kHalf || dtype == at::kBFloat16,
      "mha_varlen_fwd on xpu only support fp16 and bf16 data type");
  TORCH_CHECK(
      k.scalar_type() == dtype && v.scalar_type() == dtype,
      "mha_varlen_fwd on xpu: query, key and value must have the same dtype");
  TORCH_CHECK(
      cu_seqlens_q.scalar_type() == at::kInt &&
          cu_seqlens_k.scalar_type() == at::kInt,
      "mha_varlen_fwd on xpu: cu_seqlens must have dtype int32");

  CHECK_DEVICE(q);
  CHECK_DEVICE(k);
  CHECK_DEVICE(v);
  CHECK_DEVICE(cu_seqlens_q);
  CHECK_DEVICE(cu_seqlens_k);

  TORCH_CHECK(
      q.stride(-1) == 1 && k.stride(-1) == 1 && v.stride(-1) == 1,
      "mha_varlen_fwd on xpu: input tensor must have contiguous last dimension");
  TORCH_CHECK(
      cu_seqlens_q.is_contiguous() && cu_seqlens_k.is_contiguous(),
      "mha_varlen_fwd on xpu: cu_seqlens must be contiguous");
  TORCH_CHECK(
      q.dim() == 3 && k.dim() == 3 && v.dim() == 3,
      "mha_varlen_fwd on xpu requires query, key, value to be 3 dimensional");

  const int batch_size = cu_seqlens_q.numel() - 1;
  const int total_q = q.sizes()[0];
  const int total_k = k.sizes()[0];
  const int numhead_qo = q.sizes()[1];
  const int numhead_kv = k.sizes()[1];
  const int headsize_qk = q.sizes()[2];
  const int headsize_vo = v.sizes()[2];

  TORCH_CHECK(
      batch_size > 0, "mha_varlen_fwd on xpu: batch size must be positive");
  CHECK_SHAPE(q, total_q, numhead_qo, headsize_qk);
  CHECK_SHAPE(k, total_k, numhead_kv, headsize_qk);
  CHECK_SHAPE(v, total_k, numhead_kv, headsize_vo);
  CHECK_SHAPE(cu_seqlens_q, batch_size + 1);
  CHECK_SHAPE(cu_seqlens_k, batch_size + 1);
  TORCH_CHECK(
      numhead_qo % numhead_kv == 0,
      "mha_varlen_fwd on xpu: numhead_qo must be divisible by numhead_kv");
  TORCH_CHECK(
      headsize_vo == headsize_qk,
      "mha_varlen_fwd on xpu: only support headsize_qk equal to headsize_vo");
  TORCH_CHECK(
      headsize_qk <= 256,
      "mha_varlen_fwd on xpu: only support head dimension at most 256");

  // Causal can arrive as is_causal or as window (-1, 0), as in FA2.
  if (is_causal) {
    window_size_right = 0;
  }
  TORCH_CHECK(
      window_size_left == -1 &&
          (window_size_right == -1 || window_size_right == 0),
      "mha_varlen_fwd on xpu only supports window_size (-1, -1), or (-1, 0) for causal");
  is_causal = window_size_right == 0;
  // With one query per sequence the bottom-right causal mask keeps every key.
  if (max_seqlen_q == 1) {
    is_causal = false;
  }

  const int headsize_padded = round_up_headdim(headsize_qk);
  const bool needs_headsize_pad = headsize_padded > headsize_qk;

  at::Tensor q_padded = q;
  at::Tensor k_padded = k;
  at::Tensor v_padded = v;
  if (needs_headsize_pad) {
    int pad = headsize_padded - headsize_qk;
    q_padded = at::constant_pad_nd(q, {0, pad}, 0);
    k_padded = at::constant_pad_nd(k, {0, pad}, 0);
    v_padded = at::constant_pad_nd(v, {0, pad}, 0);
  }

  auto opts = q.options();
  at::Tensor out;
  if (out_.has_value()) {
    out = out_.value();
    TORCH_CHECK(
        out.dtype() == dtype, "Output must have the same dtype as inputs");
    CHECK_DEVICE(out);
    TORCH_CHECK(
        out.stride(-1) == 1,
        "Output tensor must have contiguous last dimension");
    CHECK_SHAPE(out, total_q, numhead_qo, headsize_vo);
  } else {
    out = at::empty_like(q);
  }

  at::Tensor out_padded = needs_headsize_pad
      ? at::empty({total_q, numhead_qo, headsize_padded}, opts)
      : out;

  // Base pointers must be 64-byte aligned for block 2D load
  q_padded = ensure_alignment_for_sdpa(q_padded);
  k_padded = ensure_alignment_for_sdpa(k_padded);
  v_padded = ensure_alignment_for_sdpa(v_padded);
  out_padded = ensure_alignment_for_sdpa(out_padded);

  at::Tensor logsumexp =
      at::empty({numhead_qo, total_q}, opts.dtype(at::kFloat));

  // Debug softmax (dropout mask in the sign bit) is [B, Hq, max_q, max_k] as
  // in FA2; each document fills its top-left [len_q, len_k] corner.
  at::Tensor p;
  if (return_softmax) {
    p = at::full(
        {batch_size, numhead_qo, max_seqlen_q, max_seqlen_k},
        -1.f,
        opts.dtype(at::kFloat));
  } else {
    p = at::empty({0}, opts);
  }

  // A [1, total, heads, dim] view gives set_params_fprop the row stride in
  // dim 1 and the head stride in dim 2, as for dense; the batch stride is
  // unused because each document is located through cu_seqlens.
  at::Tensor out_4d = out_padded.unsqueeze(0);
  FLASH_FWD_params params;
  set_params_fprop(
      params,
      batch_size,
      numhead_qo,
      numhead_kv,
      max_seqlen_q,
      max_seqlen_k,
      headsize_padded,
      headsize_padded,
      0, // unused seqlen_qo_pad
      0, // unused seqlen_kv_pad
      q_padded.unsqueeze(0),
      k_padded.unsqueeze(0),
      v_padded.unsqueeze(0),
      out_4d,
      logsumexp,
      return_softmax ? std::optional<at::Tensor>(p) : std::nullopt,
      softmax_scale,
      p_dropout,
      is_causal);
  params.cu_seqlens_q = static_cast<int*>(cu_seqlens_q.data_ptr());
  params.cu_seqlens_k = static_cast<int*>(cu_seqlens_k.data_ptr());
  params.total_q = total_q;
  params.is_varlen = true;

  at::Tensor philox_seed =
      at::empty({}, at::dtype(c10::kLong).device(at::kXPU));
  at::Tensor philox_offset =
      at::empty({}, at::dtype(c10::kLong).device(at::kXPU));
  if (p_dropout > 0.0) {
    auto gen = at::get_generator_or_default<at::XPUGeneratorImpl>(
        std::nullopt, at::xpu::detail::getDefaultXPUGenerator());
    // Same scheme as mha_fwd: one Philox offset per (document, head,
    // subgroup lane). The mask depends only on the document index and the
    // position inside the document, so the backward rebuilds it the same way.
    int64_t counter_offset =
        params.batch_size * params.num_heads_qo * kSubgroupSize;
    std::lock_guard<std::mutex> lock(gen->mutex_);
    at::PhiloxXpuState philox_state = gen->philox_xpu_state(counter_offset);
    params.rng_seed = reinterpret_cast<uint64_t*>(philox_seed.data_ptr());
    params.rng_offset = reinterpret_cast<uint64_t*>(philox_offset.data_ptr());
    params.philox_args = philox_state;
  }

  if (max_seqlen_q > 0 && max_seqlen_k > 0) {
    cute::run_mha_fwd(sycl_queue, params);
  } else {
    // No keys: O = 0 and LSE = +inf, matching FA2's varlen path and the
    // kernel's fully-masked rows.
    out_padded.zero_();
    logsumexp.fill_(std::numeric_limits<float>::infinity());
  }

  if (!out_padded.is_same(out)) {
    out.copy_(out_padded.slice(/*dim=*/2, /*start=*/0, /*end=*/headsize_qk));
  }

  return {
      std::move(out),
      std::move(q_padded),
      std::move(k_padded),
      std::move(v_padded),
      std::move(logsumexp),
      std::move(philox_seed),
      std::move(philox_offset),
      std::move(p)};
}

std::tuple<
    at::Tensor,
    at::Tensor,
    at::Tensor,
    at::Tensor,
    c10::SymInt,
    c10::SymInt,
    at::Tensor,
    at::Tensor>
flash_attention_forward_sycltla(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const double dropout,
    const bool is_causal,
    const float scale) {
  // Query (Batch x Num_heads x Q_seq_len  x Dim_per_head)
  // Key   (Batch x Num_heads x KV_seq_len x Dim_per_head)
  // Value (Batch x Num_heads x KV_seq_len x Dim_per_head)
  const int seqlen_qo = query.sizes()[2];
  const int seqlen_kv = key.sizes()[2];

  // Query -> Query(Batch x Q_seq_len  x Num_heads x Dim_per_head)
  // Key   -> Key  (Batch x KV_seq_len x Num_heads x Dim_per_head)
  // Value -> Value(Batch x KV_seq_len x Num_heads x Dim_per_head)
  at::Tensor q_t = query.transpose(1, 2);
  at::Tensor k_t = key.transpose(1, 2);
  at::Tensor v_t = value.transpose(1, 2);

  std::optional<at::Tensor> _out = std::nullopt;
  std::optional<at::Tensor> _alibi_slopes = std::nullopt;

  auto
      [out,
       q_padded,
       k_padded,
       v_padded,
       logsumexp,
       philox_seed,
       philox_offset,
       debug_attn_mask] =
          mha_fwd(
              q_t,
              k_t,
              v_t,
              _out,
              _alibi_slopes,
              dropout,
              scale,
              is_causal,
              -1,
              -1,
              0.0,
              false,
              std::nullopt);

  // Reshape output to convert nnz to batch_size and seq_len
  at::Tensor attention = out.transpose(1, 2);
  return {
      std::move(attention),
      std::move(logsumexp),
      /* cumulative_sequence_length_q */ at::Tensor(),
      /* cumulative_sequence_length_k */ at::Tensor(),
      /* max_seqlen_batch_q */ c10::SymInt(seqlen_qo),
      /* max_seqlen_batch_k */ c10::SymInt(seqlen_kv),
      std::move(philox_seed),
      std::move(philox_offset)};
}

} // namespace sycltla
