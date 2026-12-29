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
#include <algorithm>
#include <array>
#include <cassert>

#include <ATen/xpu/XPUContext.h>
#include <ATen/xpu/XPUGeneratorImpl.h>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#else
#include <ATen/ops/empty_like.h>
#endif

#include <ATen/native/transformers/xpu/flash_attn/flash_api.h>
#include <ATen/native/transformers/xpu/flash_attn/utils.h>
#include <sycltla/flash_api.h>

/**
 * Panic wrapper for unwinding CUTLASS errors
 */
#define CUTLASS_CHECK(status)               \
  do {                                      \
    cutlass::Status error = (status);       \
    TORCH_CHECK(                            \
        error == cutlass::Status::kSuccess, \
        "Got cutlass error: ",              \
        cutlassGetStatusString(error));     \
  } while (0)

#define CHECK_DEVICE(x) TORCH_CHECK(x.is_xpu(), #x " must be on XPU")

#define CHECK_SHAPE(x, ...)                        \
  TORCH_CHECK(                                     \
      x.sizes() == at::IntArrayRef({__VA_ARGS__}), \
      #x " must have shape (" #__VA_ARGS__ ")")

#define BOOL_SWITCH(COND, CONST_NAME, ...)      \
  [&] {                                         \
    if (COND) {                                 \
      constexpr static bool CONST_NAME = true;  \
      return __VA_ARGS__();                     \
    } else {                                    \
      constexpr static bool CONST_NAME = false; \
      return __VA_ARGS__();                     \
    }                                           \
  }()

#define DROPOUT_SWITCH BOOL_SWITCH

#define FP16_SWITCH(COND, ...)            \
  [&] {                                   \
    if (COND) {                           \
      using elem_type = cute::half_t;     \
      return __VA_ARGS__();               \
    } else {                              \
      using elem_type = cute::bfloat16_t; \
      return __VA_ARGS__();               \
    }                                     \
  }()

#define HEADDIM_SWITCH(HEADDIM, ...)                        \
  [&] {                                                     \
    if (HEADDIM <= 32) {                                    \
      constexpr static int Headdim = 32;                    \
      return __VA_ARGS__();                                 \
    } else if (HEADDIM <= 64) {                             \
      constexpr static int Headdim = 64;                    \
      return __VA_ARGS__();                                 \
    } else if (HEADDIM <= 96) {                             \
      constexpr static int Headdim = 96;                    \
      return __VA_ARGS__();                                 \
    } else if (HEADDIM <= 128) {                            \
      constexpr static int Headdim = 128;                   \
      return __VA_ARGS__();                                 \
    } else if (HEADDIM <= 192) {                            \
      constexpr static int Headdim = 192;                   \
      return __VA_ARGS__();                                 \
    } else if (HEADDIM <= 256) {                            \
      constexpr static int Headdim = 256;                   \
      return __VA_ARGS__();                                 \
    } else {                                                \
      TORCH_CHECK(false, "Unsupported headdim: ", HEADDIM); \
    }                                                       \
  }()

namespace sycltla::detail {

struct QKV_params {
  using index_t = int64_t;
  // The QKV matrices.
  void* q_ptr;
  void* k_ptr;
  void* v_ptr;

  // The stride between rows of the Q, K and V matrices.
  index_t q_batch_stride;
  index_t k_batch_stride;
  index_t v_batch_stride;
  index_t q_head_stride;
  index_t k_head_stride;
  index_t v_head_stride;
  index_t q_row_stride;
  index_t k_row_stride;
  index_t v_row_stride;
};

struct FLASH_FWD_params : public QKV_params {
  // The Output matrix.
  void* o_ptr;

  // The stride between rows of the Output matrix.
  index_t o_batch_stride;
  index_t o_head_stride;
  index_t o_row_stride;

  // The pointer to the softmax logsumexp.
  void* lse_ptr;

  // The pointer to the P matrix.
  void* p_ptr;

  // The dimensions of the problem.
  int batch_size;
  int num_heads_qo;
  int num_heads_kv;
  int seqlen_qo;
  int seqlen_kv;
  int head_size_qk;
  int head_size_vo;

  bool is_causal;
  float scale;
  // The dropout probability (probability of keeping an activation).
  float p_dropout;
  uint16_t p_dropout_in_uint16_t;
  // Scale factor of 1 / (1 - p_dropout).
  float rp_dropout;

  // Random state.
  at::PhiloxXpuState philox_args;

  // Pointer to the RNG seed and offset.
  void* rng_seed = nullptr;
  void* rng_offset = nullptr;

  // Varlen: cumulative sequence lengths [batch + 1] and total packed Q rows.
  int* cu_seqlens_q = nullptr;
  int* cu_seqlens_k = nullptr;
  int total_q = 0;
  bool is_varlen = false;

  bool is_fp16;
};

struct FLASH_BWD_params : public FLASH_FWD_params {
  // The dO and dQKV matrices.
  void* do_ptr;
  void* dq_ptr;
  void* dk_ptr;
  void* dv_ptr;

  // To accumulate dQ.
  void* dqaccum_ptr;

  // To precompute o*do.
  void* odo_ptr;

  // The stride between rows of the dO, dQ, dK and dV matrices.
  index_t do_batch_stride;
  index_t dq_batch_stride;
  index_t dk_batch_stride;
  index_t dv_batch_stride;
  index_t do_head_stride;
  index_t dq_head_stride;
  index_t dk_head_stride;
  index_t dv_head_stride;
  index_t do_row_stride;
  index_t dq_row_stride;
  index_t dk_row_stride;
  index_t dv_row_stride;
};

inline void set_params_fprop(
    FLASH_FWD_params& params,
    // sizes
    const int batch_size,
    const int num_heads_qo,
    const int num_heads_kv,
    const int seqlen_qo,
    const int seqlen_kv,
    const int head_size_qk,
    const int head_size_vo,
    // device pointers
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    at::Tensor& out,
    at::Tensor& logsumexp,
    std::optional<at::Tensor> p,
    float scale,
    float p_dropout,
    bool is_causal) {
  // Reset the parameters
  params = {};

  params.is_fp16 = q.dtype() == at::kHalf;

  // Set the pointers and strides.
  params.q_ptr = q.data_ptr();
  params.k_ptr = k.data_ptr();
  params.v_ptr = v.data_ptr();
  params.o_ptr = out.data_ptr();
  params.lse_ptr = logsumexp.data_ptr();
  params.p_ptr = p.has_value() ? p->data_ptr() : nullptr;
  // All stride are in elements, not bytes.
  params.q_batch_stride = q.stride(0);
  params.k_batch_stride = k.stride(0);
  params.v_batch_stride = v.stride(0);
  params.o_batch_stride = out.stride(0);
  params.q_head_stride = q.stride(2);
  params.k_head_stride = k.stride(2);
  params.v_head_stride = v.stride(2);
  params.o_head_stride = out.stride(2);
  params.q_row_stride = q.stride(1);
  params.k_row_stride = k.stride(1);
  params.v_row_stride = v.stride(1);
  params.o_row_stride = out.stride(1);

  // Set the dimensions.
  params.batch_size = batch_size;
  params.num_heads_qo = num_heads_qo;
  params.num_heads_kv = num_heads_kv;
  params.seqlen_qo = seqlen_qo;
  params.seqlen_kv = seqlen_kv;
  params.head_size_qk = head_size_qk;
  params.head_size_vo = head_size_vo;

  // Other params
  params.is_causal = is_causal;
  params.scale = scale;
  // Set this to probability of keeping an element to simplify things.
  TORCH_CHECK(p_dropout >= 0.0f && p_dropout < 1.0f);
  params.p_dropout = 1.f - p_dropout;
  params.p_dropout_in_uint16_t =
      uint16_t(std::floor(params.p_dropout * 65535.0));
  params.rp_dropout = 1.f / params.p_dropout;
}

inline void set_params_dgrad(
    FLASH_BWD_params& params,
    // sizes
    const int batch_size,
    const int num_heads_qo,
    const int num_heads_kv,
    const int seqlen_qo,
    const int seqlen_kv,
    const int head_size_qk,
    const int head_size_vo,
    // device pointers
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& out,
    const at::Tensor& grad_out,
    const at::Tensor& logsumexp,
    at::Tensor& dq,
    at::Tensor& dk,
    at::Tensor& dv,
    // temp buffers
    at::Tensor& tensor_odo,
    at::Tensor& tensor_dqaccum,
    // other params
    float scale,
    float p_dropout,
    bool is_causal) {
  params = {};
  set_params_fprop(
      params,
      batch_size,
      num_heads_qo,
      num_heads_kv,
      seqlen_qo,
      seqlen_kv,
      head_size_qk,
      head_size_vo,
      q,
      k,
      v,
      const_cast<at::Tensor&>(out),
      const_cast<at::Tensor&>(logsumexp),
      std::nullopt, // p is not needed for backward
      scale,
      p_dropout,
      is_causal);

  params.do_ptr = grad_out.data_ptr();
  params.dq_ptr = dq.data_ptr();
  params.dk_ptr = dk.data_ptr();
  params.dv_ptr = dv.data_ptr();

  params.odo_ptr = tensor_odo.data_ptr();
  params.dqaccum_ptr = tensor_dqaccum.data_ptr();

  params.do_batch_stride = grad_out.stride(0);
  params.dq_batch_stride = dq.stride(0);
  params.dk_batch_stride = dk.stride(0);
  params.dv_batch_stride = dv.stride(0);
  params.do_head_stride = grad_out.stride(2);
  params.dq_head_stride = dq.stride(2);
  params.dk_head_stride = dk.stride(2);
  params.dv_head_stride = dv.stride(2);
  params.do_row_stride = grad_out.stride(1);
  params.dq_row_stride = dq.stride(1);
  params.dk_row_stride = dk.stride(1);
  params.dv_row_stride = dv.stride(1);
}

// same as subgroup size used in the kernel, which is 16 for Xe.
constexpr int kSubgroupSize = 16;

// block 2D restrictions:
//
//   1. Base address: per-subgroup base pointer must be cache-line aligned
//      (64 bytes).
//   2. Memory Width: >= 64 bytes and a multiple of 4 bytes.
//   3. Memory Height: > 0.
//   4. Memory Pitch: >= Memory Width and a multiple of 16 bytes.
//   5. Block Width: must be a multiple of 4 bytes.
//   6. Coordinate X: must be a multiple of 4 bytes.
//   7. Out-of-bounds: loads return zero for OOB elements; stores and prefetches
//      silently ignore OOB elements.
//
// See: https://github.khronos.org/SPIRV-Registry/extensions/INTEL/
//      SPV_INTEL_2d_block_io.html#_restrictions

// Max width/pitch in bytes supported by Xe 2D block I/O payload (24-bit).
constexpr int64_t kBlock2DMaxPitchBytes = 0xFFFFFF;

[[maybe_unused]] static bool is_64_bytes_aligned(const at::Tensor& t) {
  return reinterpret_cast<uintptr_t>(t.data_ptr()) % 64 == 0;
}

// Check SPV_INTEL_2d_block_io base-address and pitch requirements for dense
// 4D [B, S, H, D] or varlen 3D [total, H, D] tensors.
[[maybe_unused]] static bool is_block_2d_compliant(
    const at::Tensor& t,
    bool is_varlen,
    bool allow_broadcast = true) {
  if (!is_64_bytes_aligned(t)) {
    return false;
  }
  const int64_t elem_size = t.element_size();
  const int64_t width_bytes = t.size(-1) * elem_size;
  if (width_bytes < 64 || width_bytes % 4 != 0 ||
      width_bytes > kBlock2DMaxPitchBytes) {
    return false;
  }

  auto valid_offset_stride = [&](int64_t stride_bytes) {
    return (allow_broadcast ? stride_bytes >= 0 : stride_bytes > 0) &&
        stride_bytes % 64 == 0;
  };

  if (is_varlen) {
    // Shape: [total, H, D]. Each sequence starts at cu_seqlens[b] * row_stride
    // for arbitrary cu_seqlens[b], so row_stride must be 64-byte aligned.
    const int64_t row_bytes = t.stride(0) * elem_size;
    const int64_t head_bytes = t.stride(1) * elem_size;
    if (row_bytes < width_bytes || row_bytes % 64 != 0 ||
        row_bytes > kBlock2DMaxPitchBytes) {
      return false;
    }
    if (t.size(1) > 1 && !valid_offset_stride(head_bytes)) {
      return false;
    }
  } else {
    // Shape: [B, S, H, D].
    const int64_t batch_bytes = t.stride(0) * elem_size;
    const int64_t row_bytes = t.stride(1) * elem_size;
    const int64_t head_bytes = t.stride(2) * elem_size;
    if (row_bytes < width_bytes || row_bytes % 16 != 0 ||
        row_bytes > kBlock2DMaxPitchBytes) {
      return false;
    }
    if (t.size(0) > 1 && !valid_offset_stride(batch_bytes)) {
      return false;
    }
    if (t.size(2) > 1 && !valid_offset_stride(head_bytes)) {
      return false;
    }
  }
  return true;
}

// Ensure read-only input tensor satisfies block 2D base address and pitch
// requirements. Tries contiguous() first (may reuse storage), falls back to
// clone() which always allocates fresh aligned memory.
[[maybe_unused]] static at::Tensor ensure_alignment_for_sdpa(
    const at::Tensor& t,
    bool is_varlen = false) {
  if (t.numel() == 0 || is_block_2d_compliant(t, is_varlen)) {
    return t;
  }
  at::Tensor out = t.contiguous();
  if (!is_block_2d_compliant(out, is_varlen)) {
    out = out.clone(at::MemoryFormat::Contiguous);
  }
  TORCH_CHECK(
      is_block_2d_compliant(out, is_varlen),
      "FlashAttentionXPU: tensor violates Xe block 2D alignment or pitch limits");
  return out;
}

// Ensure output tensor (out / dq / dk / dv) satisfies block 2D requirements.
// Allocates a fresh contiguous buffer when non-compliant rather than copying
// uninitialized output data; callers copy back when !padded.is_same(orig).
[[maybe_unused]] static at::Tensor ensure_output_alignment_for_sdpa(
    const at::Tensor& t,
    bool is_varlen = false) {
  if (t.numel() == 0 ||
      is_block_2d_compliant(t, is_varlen, /*allow_broadcast=*/false)) {
    return t;
  }
  at::Tensor out = at::empty_like(t, t.options(), at::MemoryFormat::Contiguous);
  TORCH_CHECK(
      is_block_2d_compliant(out, is_varlen, /*allow_broadcast=*/false),
      "FlashAttentionXPU: output tensor violates Xe block 2D alignment or pitch limits");
  return out;
}

// The kernel is dispatched by Headdim template parameter (32, 64, 96, ...),
// and its tile sizes are chosen accordingly. Pad headsize to the matching
// Headdim so that:
//   1. Tensor dimensions are consistent with the kernel's tile sizes.
//   2. Memory Width >= 64 bytes.
//   3. Memory Pitch >= Memory Width. Without
//      padding, a headdim smaller than the kernel's Headdim would have
//      Pitch (= real headdim * elem_size) < Width (= Headdim * elem_size).
inline int round_up_headdim(int d) {
  if (d <= 32)
    return 32;
  if (d <= 64)
    return 64;
  if (d <= 96)
    return 96;
  if (d <= 128)
    return 128;
  if (d <= 192)
    return 192;
  if (d <= 256)
    return 256;
  TORCH_CHECK(
      false,
      "FlashAttentionXPU: head dimension ",
      d,
      " exceeds maximum supported (256)");
  return -1;
}

inline void check_device_architecture(sycl::queue& sycl_queue) {
  auto device_architecture =
      sycl_queue.get_device()
          .get_info<
              sycl::ext::oneapi::experimental::info::device::architecture>();
  constexpr auto supported_architectures =
      std::to_array<sycl::ext::oneapi::experimental::architecture>({
        sycl::ext::oneapi::experimental::architecture::intel_gpu_pvc,
            sycl::ext::oneapi::experimental::architecture::intel_gpu_pvc_vg,
            sycl::ext::oneapi::experimental::architecture::intel_gpu_bmg_g21,
            sycl::ext::oneapi::experimental::architecture::intel_gpu_bmg_g31,
#if SYCL_COMPILER_VERSION >= 20260200
            sycl::ext::oneapi::experimental::architecture::intel_gpu_cri,
#endif
      });
  if (std::find(
          supported_architectures.begin(),
          supported_architectures.end(),
          device_architecture) == supported_architectures.end()) {
    TORCH_CHECK(
        false,
#if SYCL_COMPILER_VERSION >= 20260200
        "XPU device architecture does not support flash attention. Supported architectures are: intel_gpu_pvc, intel_gpu_pvc_vg, intel_gpu_bmg_g21, intel_gpu_bmg_g31, intel_gpu_cri."
#else
        "XPU device architecture does not support flash attention. Supported architectures are: intel_gpu_pvc, intel_gpu_pvc_vg, intel_gpu_bmg_g21, intel_gpu_bmg_g31."
#endif
    );
  }
}

} // namespace sycltla::detail
