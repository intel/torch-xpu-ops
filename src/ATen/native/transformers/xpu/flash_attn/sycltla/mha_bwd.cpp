/*
 * Copyright 2020-2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 */

#include <sycltla/mha_bwd.h>
#include <sycltla/mha_common.h>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#else
#include <ATen/ops/constant_pad_nd.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <ATen/ops/reshape.h>
#include <ATen/ops/sum.h>
#endif

namespace cute {

// Declared but not defined here -- explicit specializations are provided by
// the per-headdim compilation units (mha_bwd_hdim*.cpp).
template <typename T, int Headdim, bool is_causal>
void run_mha_bwd_(sycl::queue& queue, FLASH_BWD_params& params);

void run_mha_bwd(sycl::queue& queue, FLASH_BWD_params& params) {
  FP16_SWITCH(params.is_fp16, [&] {
    BOOL_SWITCH(params.is_causal, IS_CAUSAL, [&] {
      HEADDIM_SWITCH(params.head_size_vo, [&] {
        run_mha_bwd_<elem_type, Headdim, IS_CAUSAL>(queue, params);
      });
    });
  });
}

} // namespace cute

namespace sycltla {

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> mha_bwd(
    const at::Tensor& dout, // batch_size x seqlen_q x num_heads, x head_size_og
    const at::Tensor& q, // batch_size x seqlen_q x num_heads x head_size
    const at::Tensor& k, // batch_size x seqlen_k x num_heads_k x head_size
    const at::Tensor& v, // batch_size x seqlen_k x num_heads_k x head_size
    const at::Tensor& out, // batch_size x seqlen_q x num_heads x head_size
    const at::Tensor& softmax_lse, // b x h x seqlen_q
    std::optional<at::Tensor>&
        dq_, // batch_size x seqlen_q x num_heads x head_size
    std::optional<at::Tensor>&
        dk_, // batch_size x seqlen_k x num_heads_k x head_size
    std::optional<at::Tensor>&
        dv_, // batch_size x seqlen_k x num_heads_k x head_size
    std::optional<at::Tensor>&
        alibi_slopes_, // num_heads or batch_size x num_heads
    const float p_dropout, // probability to drop
    const float softmax_scale,
    const bool is_causal,
    int window_size_left,
    int window_size_right,
    const float softcap,
    const bool deterministic,
    const at::Tensor philox_seed,
    const at::Tensor philox_offset) {
  TORCH_CHECK(
      !alibi_slopes_.has_value(),
      "mha_bwd on xpu does not support alibi slopes yet");
  TORCH_CHECK(
      window_size_left == -1 && window_size_right == -1,
      "mha_bwd on xpu does not support windowed attention yet");
  TORCH_CHECK(softcap == 0.0, "mha_bwd on xpu does not support softcap yet");
  TORCH_CHECK(
      !deterministic, "mha_bwd on xpu does not support deterministic mode yet");

  auto sycl_queue = at::xpu::getCurrentXPUStream().queue();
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
        "XPU device architecture does not support flash attention backward. Supported architectures are: intel_gpu_pvc, intel_gpu_pvc_vg, intel_gpu_bmg_g21, intel_gpu_bmg_g31.");
  }

  TORCH_CHECK(
      !q.is_nested() && !k.is_nested() && !v.is_nested() && !out.is_nested() &&
          !dout.is_nested() && !softmax_lse.is_nested(),
      "mha_bwd on xpu only support dense inputs");

  auto dtype = q.scalar_type();
  TORCH_CHECK(
      dtype == at::kHalf || dtype == at::kBFloat16,
      "mha_bwd on xpu only support fp16 and bf16 data type");
  TORCH_CHECK(
      softmax_lse.scalar_type() == at::kFloat,
      "mha_bwd on xpu: logsumexp must have the dtype float32");
  TORCH_CHECK(
      k.scalar_type() == dtype,
      "mha_bwd on xpu: query and key must have the same dtype");
  TORCH_CHECK(
      v.scalar_type() == dtype,
      "mha_bwd on xpu: query and value must have the same dtype");
  TORCH_CHECK(
      out.scalar_type() == dtype,
      "mha_bwd on xpu: query and out must have the same dtype");
  TORCH_CHECK(
      dout.scalar_type() == dtype,
      "mha_bwd on xpu: query and grad_out must have the same dtype");

  TORCH_CHECK(
      q.dim() == 4 && k.dim() == 4 && v.dim() == 4 && out.dim() == 4 &&
          dout.dim() == 4 && softmax_lse.dim() == 3,
      "mha_bwd on xpu requires query, key, value, out, grad_out to be 4 dimensional and logsumexp to be 3 dimensional");

  CHECK_DEVICE(q);
  CHECK_DEVICE(k);
  CHECK_DEVICE(v);
  CHECK_DEVICE(out);
  CHECK_DEVICE(dout);
  CHECK_DEVICE(softmax_lse);

  TORCH_CHECK(
      q.stride(-1) == 1,
      "mha_bwd on xpu: input tensor must have contiguous last dimension");
  TORCH_CHECK(
      k.stride(-1) == 1,
      "mha_bwd on xpu: input tensor must have contiguous last dimension");
  TORCH_CHECK(
      v.stride(-1) == 1,
      "mha_bwd on xpu: input tensor must have contiguous last dimension");
  TORCH_CHECK(
      out.stride(-1) == 1,
      "mha_bwd on xpu: out tensor must have contiguous last dimension");

  const int batch_size = q.sizes()[0];
  const int seqlen_qo = q.sizes()[1];
  const int seqlen_kv = k.sizes()[1];
  const int numhead_qo = q.sizes()[2];
  const int numhead_kv = k.sizes()[2];
  const int headsize_qk = q.sizes()[3];
  const int headsize_vo = v.sizes()[3];

  if (batch_size == 0) {
    auto opts = q.options();
    at::Tensor dq = at::empty_like(q);
    at::Tensor dk = at::empty_like(k);
    at::Tensor dv = at::empty_like(v);
    at::Tensor softmax_d =
        at::empty({0, numhead_qo, seqlen_qo}, opts.dtype(at::kFloat));
    return {dq, dk, dv, softmax_d};
  }

  TORCH_CHECK(
      dout.stride(-1) == 1,
      "mha_bwd on xpu: dout tensor must have contiguous last dimension");
  TORCH_CHECK(
      softmax_lse.stride(-1) == 1,
      "mha_bwd on xpu: softmax_lse tensor must have contiguous last dimension");
  TORCH_CHECK(
      softmax_lse.is_contiguous(),
      "mha_bwd on xpu: softmax_lse must be contiguous in [batch_size, numhead_qo, seqlen_qo]");
  TORCH_CHECK(
      headsize_qk == headsize_vo,
      "mha_bwd on xpu: headsize_qk must be equal to headsize_vo");
  TORCH_CHECK(batch_size > 0, "mha_bwd on xpu: batch size must be positive");
  TORCH_CHECK(
      headsize_qk <= 256,
      "mha_bwd on xpu: only supports head dimension at most 256");
  TORCH_CHECK(
      numhead_qo % numhead_kv == 0,
      "mha_bwd on xpu: number of heads in key/value must divide number of heads in query");

  CHECK_SHAPE(q, batch_size, seqlen_qo, numhead_qo, headsize_qk);
  CHECK_SHAPE(k, batch_size, seqlen_kv, numhead_kv, headsize_qk);
  CHECK_SHAPE(v, batch_size, seqlen_kv, numhead_kv, headsize_vo);
  CHECK_SHAPE(out, batch_size, seqlen_qo, numhead_qo, headsize_vo);
  CHECK_SHAPE(dout, batch_size, seqlen_qo, numhead_qo, headsize_vo);
  CHECK_SHAPE(softmax_lse, batch_size, numhead_qo, seqlen_qo);

  at::Tensor dq, dk, dv;
  if (dq_.has_value()) {
    dq = dq_.value();
    TORCH_CHECK(dq.dtype() == dtype, "dq must have the same dtype as q");
    CHECK_DEVICE(dq);
    TORCH_CHECK(dq.stride(-1) == 1, "dq must have contiguous last dimension");
    CHECK_SHAPE(dq, batch_size, seqlen_qo, numhead_qo, headsize_qk);
  } else {
    dq = at::empty_like(q);
  }
  if (dk_.has_value()) {
    dk = dk_.value();
    TORCH_CHECK(dk.dtype() == dtype, "dk must have the same dtype as q");
    CHECK_DEVICE(dk);
    TORCH_CHECK(dk.stride(-1) == 1, "dk must have contiguous last dimension");
    CHECK_SHAPE(dk, batch_size, seqlen_kv, numhead_kv, headsize_qk);
  } else {
    dk = at::empty_like(k);
  }
  if (dv_.has_value()) {
    dv = dv_.value();
    TORCH_CHECK(dv.dtype() == dtype, "dv must have the same dtype as q");
    CHECK_DEVICE(dv);
    TORCH_CHECK(dv.stride(-1) == 1, "dv must have contiguous last dimension");
    CHECK_SHAPE(dv, batch_size, seqlen_kv, numhead_kv, headsize_vo);
  } else {
    dv = at::empty_like(v);
  }

  auto softmax_d = at::empty({0}, q.options().dtype(at::kFloat));

  const int headsize_padded = round_up_headdim(headsize_qk);
  const bool needs_headsize_pad = headsize_padded > headsize_qk;

  at::Tensor q_padded = q;
  at::Tensor k_padded = k;
  at::Tensor v_padded = v;
  at::Tensor out_padded = out;
  at::Tensor dout_padded = dout;
  if (needs_headsize_pad) {
    int pad = headsize_padded - headsize_qk;
    q_padded = at::constant_pad_nd(q, {0, pad}, 0);
    k_padded = at::constant_pad_nd(k, {0, pad}, 0);
    v_padded = at::constant_pad_nd(v, {0, pad}, 0);
    out_padded = at::constant_pad_nd(out, {0, pad}, 0);
    dout_padded = at::constant_pad_nd(dout, {0, pad}, 0);
  }

  auto opts = q.options();
  // Allocate padded buffers for the kernel when headsize padding is needed.
  auto dq_padded = needs_headsize_pad
      ? at::empty({batch_size, seqlen_qo, numhead_qo, headsize_padded}, opts)
      : dq;
  auto dk_padded = needs_headsize_pad
      ? at::empty({batch_size, seqlen_kv, numhead_kv, headsize_padded}, opts)
      : dk;
  auto dv_padded = needs_headsize_pad
      ? at::empty({batch_size, seqlen_kv, numhead_kv, headsize_padded}, opts)
      : dv;

  const bool is_gqa = (numhead_kv != numhead_qo);
  at::Tensor dk_expanded, dv_expanded;
  if (is_gqa) {
    dk_expanded =
        at::empty({batch_size, seqlen_kv, numhead_qo, headsize_padded}, opts);
    dv_expanded =
        at::empty({batch_size, seqlen_kv, numhead_qo, headsize_padded}, opts);
  } else {
    dk_expanded = dk_padded;
    dv_expanded = dv_padded;
  }

  q_padded = ensure_alignment_for_sdpa(q_padded);
  k_padded = ensure_alignment_for_sdpa(k_padded);
  v_padded = ensure_alignment_for_sdpa(v_padded);
  out_padded = ensure_alignment_for_sdpa(out_padded);
  dout_padded = ensure_alignment_for_sdpa(dout_padded);
  dq_padded = ensure_alignment_for_sdpa(dq_padded);
  dk_expanded = ensure_alignment_for_sdpa(dk_expanded);
  dv_expanded = ensure_alignment_for_sdpa(dv_expanded);

  int seqlen_qo_pad = (seqlen_qo + kBwdMPad - 1) / kBwdMPad * kBwdMPad;
  int seqlen_kv_pad = (seqlen_kv + kBwdNPad - 1) / kBwdNPad * kBwdNPad;
  auto tensor_odo =
      at::empty({batch_size, numhead_qo, seqlen_qo}, opts.dtype(at::kFloat));
  auto tensor_dqaccum = at::empty(
      {batch_size, numhead_qo, seqlen_qo_pad, headsize_padded},
      opts.dtype(at::kFloat));
  auto tensor_pbuff =
      at::empty({batch_size, numhead_qo, seqlen_kv_pad, 2 * kBwdMPad}, opts);

  FLASH_BWD_params params;
  set_params_dgrad(
      params,
      batch_size,
      numhead_qo,
      numhead_kv,
      seqlen_qo,
      seqlen_kv,
      headsize_padded,
      headsize_padded,
      seqlen_qo_pad,
      seqlen_kv_pad,
      q_padded,
      k_padded,
      v_padded,
      out_padded,
      dout_padded,
      softmax_lse,
      dq_padded,
      dk_expanded,
      dv_expanded,
      tensor_odo,
      tensor_dqaccum,
      tensor_pbuff,
      softmax_scale,
      p_dropout,
      is_causal);

  params.rng_seed = reinterpret_cast<uint64_t*>(philox_seed.data_ptr());
  params.rng_offset = reinterpret_cast<uint64_t*>(philox_offset.data_ptr());

  if (seqlen_qo > 0) {
    cute::run_mha_bwd(sycl_queue, params);
  } else {
    dk_expanded.zero_();
    dv_expanded.zero_();
  }

  if (is_gqa) {
    if (needs_headsize_pad) {
      auto dk_reduced =
          at::empty({batch_size, seqlen_kv, numhead_kv, headsize_padded}, opts);
      auto dv_reduced =
          at::empty({batch_size, seqlen_kv, numhead_kv, headsize_padded}, opts);
      at::sum_out(
          dk_reduced,
          at::reshape(
              dk_expanded,
              {batch_size,
               seqlen_kv,
               numhead_kv,
               numhead_qo / numhead_kv,
               headsize_padded}),
          {3});
      at::sum_out(
          dv_reduced,
          at::reshape(
              dv_expanded,
              {batch_size,
               seqlen_kv,
               numhead_kv,
               numhead_qo / numhead_kv,
               headsize_padded}),
          {3});
      dk_padded = dk_reduced;
      dv_padded = dv_reduced;
    } else {
      at::sum_out(
          dk,
          at::reshape(
              dk_expanded,
              {batch_size,
               seqlen_kv,
               numhead_kv,
               numhead_qo / numhead_kv,
               headsize_padded}),
          {3});
      at::sum_out(
          dv,
          at::reshape(
              dv_expanded,
              {batch_size,
               seqlen_kv,
               numhead_kv,
               numhead_qo / numhead_kv,
               headsize_padded}),
          {3});
    }
  }

  // For non-GQA, dk_expanded/dv_expanded are the tensors written by the kernel;
  // sync dk_padded/dv_padded if alignment created new buffers for them.
  if (!is_gqa && !dk_expanded.is_same(dk_padded)) {
    dk_padded = dk_expanded;
  }
  if (!is_gqa && !dv_expanded.is_same(dv_padded)) {
    dv_padded = dv_expanded;
  }

  if (!dq_padded.is_same(dq)) {
    dq.copy_(dq_padded.slice(/*dim=*/3, /*start=*/0, /*end=*/headsize_qk));
  }
  if (!dk_padded.is_same(dk)) {
    dk.copy_(dk_padded.slice(/*dim=*/3, /*start=*/0, /*end=*/headsize_qk));
  }
  if (!dv_padded.is_same(dv)) {
    dv.copy_(dv_padded.slice(/*dim=*/3, /*start=*/0, /*end=*/headsize_vo));
  }

  return std::make_tuple(
      std::move(dq), std::move(dk), std::move(dv), std::move(softmax_d));
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> mha_varlen_bwd(
    const at::Tensor& dout, // total_q x num_heads x head_size
    const at::Tensor& q, // total_q x num_heads x head_size
    const at::Tensor& k, // total_k x num_heads_k x head_size
    const at::Tensor& v, // total_k x num_heads_k x head_size
    const at::Tensor& out, // total_q x num_heads x head_size
    const at::Tensor& softmax_lse, // num_heads x total_q
    std::optional<at::Tensor>& dq_, // total_q x num_heads x head_size
    std::optional<at::Tensor>& dk_, // total_k x num_heads_k x head_size
    std::optional<at::Tensor>& dv_, // total_k x num_heads_k x head_size
    const at::Tensor& cu_seqlens_q, // batch_size + 1
    const at::Tensor& cu_seqlens_k, // batch_size + 1
    std::optional<at::Tensor>& alibi_slopes_,
    const int max_seqlen_q,
    const int max_seqlen_k,
    const float p_dropout,
    const float softmax_scale,
    bool is_causal,
    int window_size_left,
    int window_size_right,
    const float softcap,
    const bool deterministic,
    const at::Tensor philox_seed,
    const at::Tensor philox_offset) {
  TORCH_CHECK(
      !alibi_slopes_.has_value(),
      "mha_varlen_bwd on xpu does not support alibi slopes yet");
  TORCH_CHECK(
      softcap == 0.0, "mha_varlen_bwd on xpu does not support softcap yet");
  TORCH_CHECK(
      !deterministic,
      "mha_varlen_bwd on xpu does not support deterministic mode yet");

  auto sycl_queue = at::xpu::getCurrentXPUStream().queue();
  check_device_architecture(sycl_queue);

  auto dtype = q.scalar_type();
  TORCH_CHECK(
      dtype == at::kHalf || dtype == at::kBFloat16,
      "mha_varlen_bwd on xpu only support fp16 and bf16 data type");
  TORCH_CHECK(
      k.scalar_type() == dtype && v.scalar_type() == dtype &&
          out.scalar_type() == dtype && dout.scalar_type() == dtype,
      "mha_varlen_bwd on xpu: query, key, value, out and grad_out must have the same dtype");
  TORCH_CHECK(
      softmax_lse.scalar_type() == at::kFloat,
      "mha_varlen_bwd on xpu: logsumexp must have the dtype float32");
  TORCH_CHECK(
      cu_seqlens_q.scalar_type() == at::kInt &&
          cu_seqlens_k.scalar_type() == at::kInt,
      "mha_varlen_bwd on xpu: cu_seqlens must have dtype int32");

  CHECK_DEVICE(q);
  CHECK_DEVICE(k);
  CHECK_DEVICE(v);
  CHECK_DEVICE(out);
  CHECK_DEVICE(dout);
  CHECK_DEVICE(softmax_lse);
  CHECK_DEVICE(cu_seqlens_q);
  CHECK_DEVICE(cu_seqlens_k);

  TORCH_CHECK(
      q.stride(-1) == 1 && k.stride(-1) == 1 && v.stride(-1) == 1 &&
          out.stride(-1) == 1 && dout.stride(-1) == 1,
      "mha_varlen_bwd on xpu: input tensor must have contiguous last dimension");
  TORCH_CHECK(
      softmax_lse.is_contiguous(),
      "mha_varlen_bwd on xpu: softmax_lse must be contiguous in [numhead_qo, total_q]");
  TORCH_CHECK(
      cu_seqlens_q.is_contiguous() && cu_seqlens_k.is_contiguous(),
      "mha_varlen_bwd on xpu: cu_seqlens must be contiguous");
  TORCH_CHECK(
      q.dim() == 3 && k.dim() == 3 && v.dim() == 3 && out.dim() == 3 &&
          dout.dim() == 3 && softmax_lse.dim() == 2,
      "mha_varlen_bwd on xpu requires query, key, value, out, grad_out to be 3 dimensional and logsumexp to be 2 dimensional");

  const int batch_size = cu_seqlens_q.numel() - 1;
  const int total_q = q.sizes()[0];
  const int total_k = k.sizes()[0];
  const int numhead_qo = q.sizes()[1];
  const int numhead_kv = k.sizes()[1];
  const int headsize_qk = q.sizes()[2];
  const int headsize_vo = v.sizes()[2];

  TORCH_CHECK(
      batch_size > 0, "mha_varlen_bwd on xpu: batch size must be positive");
  TORCH_CHECK(
      headsize_qk == headsize_vo,
      "mha_varlen_bwd on xpu: headsize_qk must be equal to headsize_vo");
  TORCH_CHECK(
      headsize_qk <= 256,
      "mha_varlen_bwd on xpu: only supports head dimension at most 256");
  TORCH_CHECK(
      numhead_qo % numhead_kv == 0,
      "mha_varlen_bwd on xpu: number of heads in key/value must divide number of heads in query");

  CHECK_SHAPE(q, total_q, numhead_qo, headsize_qk);
  CHECK_SHAPE(k, total_k, numhead_kv, headsize_qk);
  CHECK_SHAPE(v, total_k, numhead_kv, headsize_vo);
  CHECK_SHAPE(out, total_q, numhead_qo, headsize_vo);
  CHECK_SHAPE(dout, total_q, numhead_qo, headsize_vo);
  CHECK_SHAPE(softmax_lse, numhead_qo, total_q);
  CHECK_SHAPE(cu_seqlens_q, batch_size + 1);
  CHECK_SHAPE(cu_seqlens_k, batch_size + 1);

  // Same causal normalization as mha_varlen_fwd, so both see one mask.
  if (is_causal) {
    window_size_right = 0;
  }
  TORCH_CHECK(
      window_size_left == -1 &&
          (window_size_right == -1 || window_size_right == 0),
      "mha_varlen_bwd on xpu only supports window_size (-1, -1), or (-1, 0) for causal");
  is_causal = window_size_right == 0;
  if (max_seqlen_q == 1) {
    is_causal = false;
  }

  at::Tensor dq, dk, dv;
  if (dq_.has_value()) {
    dq = dq_.value();
    TORCH_CHECK(dq.dtype() == dtype, "dq must have the same dtype as q");
    CHECK_DEVICE(dq);
    TORCH_CHECK(dq.stride(-1) == 1, "dq must have contiguous last dimension");
    CHECK_SHAPE(dq, total_q, numhead_qo, headsize_qk);
  } else {
    dq = at::empty_like(q);
  }
  if (dk_.has_value()) {
    dk = dk_.value();
    TORCH_CHECK(dk.dtype() == dtype, "dk must have the same dtype as q");
    CHECK_DEVICE(dk);
    TORCH_CHECK(dk.stride(-1) == 1, "dk must have contiguous last dimension");
    CHECK_SHAPE(dk, total_k, numhead_kv, headsize_qk);
  } else {
    dk = at::empty_like(k);
  }
  if (dv_.has_value()) {
    dv = dv_.value();
    TORCH_CHECK(dv.dtype() == dtype, "dv must have the same dtype as q");
    CHECK_DEVICE(dv);
    TORCH_CHECK(dv.stride(-1) == 1, "dv must have contiguous last dimension");
    CHECK_SHAPE(dv, total_k, numhead_kv, headsize_vo);
  } else {
    dv = at::empty_like(v);
  }

  auto softmax_d = at::empty({0}, q.options().dtype(at::kFloat));

  const int headsize_padded = round_up_headdim(headsize_qk);
  const bool needs_headsize_pad = headsize_padded > headsize_qk;

  at::Tensor q_padded = q;
  at::Tensor k_padded = k;
  at::Tensor v_padded = v;
  at::Tensor out_padded = out;
  at::Tensor dout_padded = dout;
  if (needs_headsize_pad) {
    int pad = headsize_padded - headsize_qk;
    q_padded = at::constant_pad_nd(q, {0, pad}, 0);
    k_padded = at::constant_pad_nd(k, {0, pad}, 0);
    v_padded = at::constant_pad_nd(v, {0, pad}, 0);
    out_padded = at::constant_pad_nd(out, {0, pad}, 0);
    dout_padded = at::constant_pad_nd(dout, {0, pad}, 0);
  }

  auto opts = q.options();
  auto dq_padded = needs_headsize_pad
      ? at::empty({total_q, numhead_qo, headsize_padded}, opts)
      : dq;
  auto dk_padded = needs_headsize_pad
      ? at::empty({total_k, numhead_kv, headsize_padded}, opts)
      : dk;
  auto dv_padded = needs_headsize_pad
      ? at::empty({total_k, numhead_kv, headsize_padded}, opts)
      : dv;

  // The kernel writes dk/dv per query head; GQA sums them over the group.
  const bool is_gqa = (numhead_kv != numhead_qo);
  at::Tensor dk_expanded, dv_expanded;
  if (is_gqa) {
    dk_expanded = at::empty({total_k, numhead_qo, headsize_padded}, opts);
    dv_expanded = at::empty({total_k, numhead_qo, headsize_padded}, opts);
  } else {
    dk_expanded = dk_padded;
    dv_expanded = dv_padded;
  }

  q_padded = ensure_alignment_for_sdpa(q_padded);
  k_padded = ensure_alignment_for_sdpa(k_padded);
  v_padded = ensure_alignment_for_sdpa(v_padded);
  out_padded = ensure_alignment_for_sdpa(out_padded);
  dout_padded = ensure_alignment_for_sdpa(dout_padded);
  dq_padded = ensure_alignment_for_sdpa(dq_padded);
  dk_expanded = ensure_alignment_for_sdpa(dk_expanded);
  dv_expanded = ensure_alignment_for_sdpa(dv_expanded);

  // Scratch buffers get kBwdMPad / kBwdNPad spare rows per sequence because
  // the kernel writes them in whole tiles (see Boffset::dqaccum_offset).
  auto tensor_odo = at::empty({numhead_qo, total_q}, opts.dtype(at::kFloat));
  auto tensor_dqaccum = at::empty(
      {numhead_qo, total_q + batch_size * kBwdMPad, headsize_padded},
      opts.dtype(at::kFloat));
  auto tensor_pbuff = at::empty(
      {numhead_qo, total_k + batch_size * kBwdNPad, 2 * kBwdMPad}, opts);

  // [1, total, heads, dim] views give set_params_dgrad the row stride in
  // dim 1 and the head stride in dim 2, as for dense; the batch stride is
  // unused because each sequence is located through cu_seqlens.
  at::Tensor dq_4d = dq_padded.unsqueeze(0);
  at::Tensor dk_4d = dk_expanded.unsqueeze(0);
  at::Tensor dv_4d = dv_expanded.unsqueeze(0);
  FLASH_BWD_params params;
  set_params_dgrad(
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
      out_padded.unsqueeze(0),
      dout_padded.unsqueeze(0),
      softmax_lse,
      dq_4d,
      dk_4d,
      dv_4d,
      tensor_odo,
      tensor_dqaccum,
      tensor_pbuff,
      softmax_scale,
      p_dropout,
      is_causal);
  params.cu_seqlens_q = static_cast<int*>(cu_seqlens_q.data_ptr());
  params.cu_seqlens_k = static_cast<int*>(cu_seqlens_k.data_ptr());
  params.total_q = total_q;
  params.total_k = total_k;
  params.is_varlen = true;

  params.rng_seed = reinterpret_cast<uint64_t*>(philox_seed.data_ptr());
  params.rng_offset = reinterpret_cast<uint64_t*>(philox_offset.data_ptr());

  if (max_seqlen_q > 0 && max_seqlen_k > 0) {
    cute::run_mha_bwd(sycl_queue, params);
  } else {
    // No queries: no gradient reaches K/V. No keys: the forward output was
    // zero, so dQ is zero too.
    dq_padded.zero_();
    dk_expanded.zero_();
    dv_expanded.zero_();
  }

  if (is_gqa) {
    const int group = numhead_qo / numhead_kv;
    at::Tensor dk_reduced = needs_headsize_pad ? dk_padded : dk;
    at::Tensor dv_reduced = needs_headsize_pad ? dv_padded : dv;
    at::sum_out(
        dk_reduced,
        at::reshape(dk_expanded, {total_k, numhead_kv, group, headsize_padded}),
        {2});
    at::sum_out(
        dv_reduced,
        at::reshape(dv_expanded, {total_k, numhead_kv, group, headsize_padded}),
        {2});
  } else {
    // dk_expanded/dv_expanded are the tensors written by the kernel; sync
    // dk_padded/dv_padded if alignment created new buffers for them.
    dk_padded = dk_expanded;
    dv_padded = dv_expanded;
  }

  if (!dq_padded.is_same(dq)) {
    dq.copy_(dq_padded.slice(/*dim=*/2, /*start=*/0, /*end=*/headsize_qk));
  }
  if (!dk_padded.is_same(dk)) {
    dk.copy_(dk_padded.slice(/*dim=*/2, /*start=*/0, /*end=*/headsize_qk));
  }
  if (!dv_padded.is_same(dv)) {
    dv.copy_(dv_padded.slice(/*dim=*/2, /*start=*/0, /*end=*/headsize_vo));
  }

  return std::make_tuple(
      std::move(dq), std::move(dk), std::move(dv), std::move(softmax_d));
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> flash_attention_backward_sycltla(
    const at::Tensor& grad_out,
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& out,
    const at::Tensor& logsumexp,
    const at::Tensor& cumulative_sequence_length_q,
    const at::Tensor& cumulative_sequence_length_k,
    const int64_t max_seqlen_batch_q,
    const int64_t max_seqlen_batch_k,
    const double dropout,
    const bool is_causal,
    const at::Tensor& philox_seed,
    const at::Tensor& philox_offset,
    const float scale) {
  at::Tensor q_t = query.transpose(1, 2);
  at::Tensor k_t = key.transpose(1, 2);
  at::Tensor v_t = value.transpose(1, 2);

  at::Tensor grad_out_t = grad_out.transpose(1, 2);
  at::Tensor out_t = out.transpose(1, 2);

  std::optional<at::Tensor> dq = std::nullopt, dk = std::nullopt,
                            dv = std::nullopt, alibi_slopes = std::nullopt;
  auto [grad_q, grad_k, grad_v, softmax_d] = mha_bwd(
      grad_out_t,
      q_t,
      k_t,
      v_t,
      out_t,
      logsumexp,
      dq,
      dk,
      dv,
      alibi_slopes,
      dropout,
      scale,
      is_causal,
      -1,
      -1,
      0.0,
      false,
      philox_seed,
      philox_offset);

  grad_q = grad_q.transpose(1, 2);
  grad_k = grad_k.transpose(1, 2);
  grad_v = grad_v.transpose(1, 2);

  return std::make_tuple(grad_q, grad_k, grad_v);
}
} // namespace sycltla
