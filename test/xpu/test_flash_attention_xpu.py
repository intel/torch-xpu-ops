# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: sdpa"]
"""Dense forward and backward regression tests for XPU SYCL-TLA flash attention.

Calls aten::_flash_attention_forward, _flash_attention_forward_no_dropout_inplace,
and _flash_attention_backward directly with dense [B, S, H, D] inputs and checks
out, lse, and dq/dk/dv against an fp32 reference.
"""

import unittest

import torch
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase
from torch.testing._internal.common_xpu import PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU


def dense_fwd(q, k, v, is_causal, **kwargs):
    return_debug_mask = kwargs.pop("return_debug_mask", False)
    out, lse, rng_state, philox_offset, debug_mask = (
        torch.ops.aten._flash_attention_forward(
            q,
            k,
            v,
            None,
            None,
            q.shape[1],
            k.shape[1],
            kwargs.pop("dropout_p", 0.0),
            is_causal,
            return_debug_mask,
            scale=kwargs.pop("scale", None),
            window_size_left=kwargs.pop("window_size_left", -1),
            window_size_right=kwargs.pop("window_size_right", 0 if is_causal else -1),
            **kwargs,
        )
    )
    if return_debug_mask:
        return out, lse, rng_state, philox_offset, debug_mask
    return out, lse


def dense_bwd(dout, q, k, v, out, lse, is_causal, **kwargs):
    unused = torch.empty(0, device=q.device)
    return torch.ops.aten._flash_attention_backward(
        dout,
        q,
        k,
        v,
        out,
        lse,
        None,
        None,
        q.shape[1],
        k.shape[1],
        kwargs.pop("dropout_p", 0.0),
        is_causal,
        kwargs.pop("rng_state", unused),
        kwargs.pop("philox_offset", unused),
        scale=kwargs.pop("scale", None),
        window_size_left=kwargs.pop("window_size_left", -1),
        window_size_right=kwargs.pop("window_size_right", 0 if is_causal else -1),
    )


def reference(q, k, v, is_causal, dropout_p=0.0, keep=None):
    """fp32 reference attention for dense [B, S, H, D] tensors.

    Causal is bottom-right aligned (FA2): query i sees key j if
    j <= i + seqlen_k - seqlen_q. Rows that see no key get out = 0, lse = +inf.
    """
    device = q.device
    b, sq, hq, d = q.shape
    sk, hkv = k.shape[1], k.shape[2]
    scale = d**-0.5
    qf = q.float().transpose(1, 2)  # [B, Hq, Sq, D]
    kf = k.float().transpose(1, 2).repeat_interleave(hq // hkv, dim=1)
    vf = v.float().transpose(1, 2).repeat_interleave(hq // hkv, dim=1)
    s = (qf @ kf.transpose(-2, -1)) * scale
    if is_causal:
        i = torch.arange(sq, device=device)[:, None]
        j = torch.arange(sk, device=device)[None, :]
        s = s.masked_fill(j > i + (sk - sq), float("-inf"))
    lse = torch.logsumexp(s, dim=-1)  # [B, Hq, Sq], -inf if no key
    p = torch.exp(s - lse[..., None]).nan_to_num(0.0)
    if keep is not None:
        p = p * keep / (1 - dropout_p)
    out = (p @ vf).transpose(1, 2)
    lse = torch.where(torch.isinf(lse), float("inf"), lse)
    return out, lse


def reference_grads(q, k, v, dout, is_causal, dropout_p=0.0, keep=None):
    """fp32 autograd reference for dense [B, S, H, D] tensors."""
    device = q.device
    sq, hq, d = q.shape[1], q.shape[2], q.shape[3]
    sk, hkv = k.shape[1], k.shape[2]
    scale = d**-0.5
    q, k, v = (t.detach().float().requires_grad_() for t in (q, k, v))
    qf = q.transpose(1, 2)
    kf = k.transpose(1, 2).repeat_interleave(hq // hkv, dim=1)
    vf = v.transpose(1, 2).repeat_interleave(hq // hkv, dim=1)
    allowed = torch.ones(sq, sk, dtype=torch.bool, device=device)
    if is_causal:
        i = torch.arange(sq, device=device)[:, None]
        j = torch.arange(sk, device=device)[None, :]
        allowed = j <= i + (sk - sq)
    has_key = allowed.any(dim=-1)[:, None]
    s = (qf @ kf.transpose(-2, -1)) * scale
    s = s.masked_fill(~allowed, float("-inf")).masked_fill(~has_key, 0.0)
    p = torch.softmax(s, dim=-1) * has_key
    if keep is not None:
        p = p * keep / (1 - dropout_p)
    out = (p @ vf).transpose(1, 2)
    out.backward(dout.float())
    return q.grad, k.grad, v.grad


@unittest.skipIf(
    not PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU, "SYCL-TLA flash attention unsupported"
)
class TestFlashAttention(TestCase):
    @parametrize("is_causal", [False, True])
    def test_empty_keys(self, device, is_causal):
        # seqlen_k == 0: O = 0 and LSE = +inf (matching FA2 and varlen).
        q = torch.randn(2, 16, 4, 64, dtype=torch.bfloat16, device=device)
        k = torch.randn(2, 0, 2, 64, dtype=torch.bfloat16, device=device)
        v = torch.randn(2, 0, 2, 64, dtype=torch.bfloat16, device=device)
        out, lse = dense_fwd(q, k, v, is_causal)
        self.assertEqual(out, torch.zeros_like(q))
        self.assertEqual(lse.shape, (2, 4, 16))
        self.assertTrue(torch.isposinf(lse).all())

    def test_empty_queries(self, device):
        # seqlen_q == 0: must not launch a zero-sized grid.
        q = torch.randn(2, 0, 4, 64, dtype=torch.bfloat16, device=device)
        k = torch.randn(2, 16, 2, 64, dtype=torch.bfloat16, device=device)
        v = torch.randn(2, 16, 2, 64, dtype=torch.bfloat16, device=device)
        out, lse = dense_fwd(q, k, v, False)
        self.assertEqual(out.shape, q.shape)
        self.assertEqual(lse.shape, (2, 4, 0))

    def test_window_causal(self, device):
        # window (-1, 0) without is_causal=True must match is_causal=True.
        torch.manual_seed(0)
        q = torch.randn(2, 130, 4, 64, dtype=torch.bfloat16, device=device)
        k = torch.randn(2, 130, 2, 64, dtype=torch.bfloat16, device=device)
        v = torch.randn(2, 130, 2, 64, dtype=torch.bfloat16, device=device)
        out_c, lse_c = dense_fwd(q, k, v, True)
        out_w, lse_w = dense_fwd(
            q, k, v, False, window_size_left=-1, window_size_right=0
        )
        torch.testing.assert_close(out_w, out_c, atol=0, rtol=0)
        torch.testing.assert_close(lse_w, lse_c, atol=0, rtol=0)

        with self.assertRaisesRegex(RuntimeError, "window_size"):
            dense_fwd(q, k, v, False, window_size_left=4, window_size_right=-1)

    def test_decode_one_query(self, device):
        # seqlen_q == 1 with is_causal=True must match non-causal (bottom-right
        # causal mask keeps all keys when seqlen_q == 1).
        torch.manual_seed(0)
        b, sq, sk, hq, hkv, d = 3, 1, 64, 4, 2, 128
        q = torch.randn(b, sq, hq, d, dtype=torch.bfloat16, device=device)
        k = torch.randn(b, sk, hkv, d, dtype=torch.bfloat16, device=device)
        v = torch.randn(b, sk, hkv, d, dtype=torch.bfloat16, device=device)
        out_c, lse_c = dense_fwd(q, k, v, True)
        out_nc, lse_nc = dense_fwd(q, k, v, False)
        torch.testing.assert_close(out_c, out_nc, atol=0, rtol=0)
        torch.testing.assert_close(lse_c, lse_nc, atol=0, rtol=0)

        ref_out, ref_lse = reference(q, k, v, False)
        torch.testing.assert_close(out_c.float(), ref_out, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(lse_c, ref_lse, atol=1e-2, rtol=1e-3)

    @parametrize("is_causal", [False, True])
    def test_non_compliant_strides_and_inplace_out(self, device, is_causal):
        # Inputs and caller-provided out with 64-byte aligned base pointers
        # (passing the old base-only check) that fail the new stride/pitch
        # checks:
        #   1) head_bytes % 64 != 0 (80 * 2 = 160B)
        #   2) row_bytes % 16 != 0  (66 * 2 = 132B with H=1)
        #   3) broadcast input (batch stride == 0)
        torch.manual_seed(0)
        for h, padded_d in ((4, 80), (1, 66)):
            q_big = torch.randn(2, 33, h, padded_d, dtype=torch.bfloat16, device=device)
            k_big = torch.randn(2, 33, h, padded_d, dtype=torch.bfloat16, device=device)
            v_big = torch.randn(2, 33, h, padded_d, dtype=torch.bfloat16, device=device)
            q, k, v = q_big[:, :, :, :64], k_big[:, :, :, :64], v_big[:, :, :, :64]
            self.assertEqual(q.data_ptr() % 64, 0)
            if h > 1:
                self.assertNotEqual((q.stride(2) * q.element_size()) % 64, 0)
            else:
                self.assertNotEqual((q.stride(1) * q.element_size()) % 16, 0)

            ref_out, ref_lse = dense_fwd(
                q.contiguous(), k.contiguous(), v.contiguous(), is_causal
            )
            out, lse = dense_fwd(q, k, v, is_causal)
            torch.testing.assert_close(out, ref_out, atol=0, rtol=0)
            torch.testing.assert_close(lse, ref_lse, atol=0, rtol=0)

            # Caller-provided non-compliant out exercises
            # ensure_output_alignment_for_sdpa and copy-back.
            out_big = torch.full(
                (2, 33, h, padded_d), 42.0, dtype=torch.bfloat16, device=device
            )
            out_nc = out_big[:, :, :, :64]
            self.assertEqual(out_nc.data_ptr() % 64, 0)
            lse_ip = torch.ops.aten._flash_attention_forward_no_dropout_inplace(
                out_nc,
                q,
                k,
                v,
                None,
                None,
                33,
                33,
                0.0,
                is_causal,
                False,
                window_size_left=-1,
                window_size_right=0 if is_causal else -1,
            )
            torch.testing.assert_close(out_nc, ref_out, atol=0, rtol=0)
            torch.testing.assert_close(lse_ip, ref_lse, atol=0, rtol=0)
            self.assertTrue((out_big[:, :, :, 64:] == 42.0).all())

        # Broadcast input along batch (stride(0) == 0).
        q_b = torch.randn(1, 33, 4, 64, dtype=torch.bfloat16, device=device).expand(
            2, 33, 4, 64
        )
        k_b = torch.randn(2, 33, 4, 64, dtype=torch.bfloat16, device=device)
        v_b = torch.randn(2, 33, 4, 64, dtype=torch.bfloat16, device=device)
        out_b, lse_b = dense_fwd(q_b, k_b, v_b, is_causal)
        ref_b, ref_lse_b = dense_fwd(q_b.contiguous(), k_b, v_b, is_causal)
        torch.testing.assert_close(out_b, ref_b, atol=0, rtol=0)
        torch.testing.assert_close(lse_b, ref_lse_b, atol=0, rtol=0)


@unittest.skipIf(
    not PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU, "SYCL-TLA flash attention unsupported"
)
class TestFlashAttentionBackward(TestCase):
    def _assert_grad_close(self, got, ref):
        atol = 2e-2 * max(ref.abs().max().item(), 1.0)
        torch.testing.assert_close(got.float(), ref, atol=atol, rtol=2e-2)

    @parametrize("is_causal", [False, True])
    def test_empty_keys(self, device, is_causal):
        # seqlen_k == 0: must short-circuit without launching a zero-sized grid.
        q = torch.randn(2, 16, 4, 64, dtype=torch.bfloat16, device=device)
        k = torch.randn(2, 0, 2, 64, dtype=torch.bfloat16, device=device)
        v = torch.randn(2, 0, 2, 64, dtype=torch.bfloat16, device=device)
        dout = torch.randn_like(q)
        out, lse = dense_fwd(q, k, v, is_causal)
        dq, dk, dv = dense_bwd(dout, q, k, v, out, lse, is_causal)
        self.assertEqual(dq, torch.zeros_like(q))
        self.assertEqual(dk.shape, k.shape)
        self.assertEqual(dv.shape, v.shape)

    def test_empty_queries(self, device):
        # seqlen_q == 0: dk = dv = 0 without launching a zero-sized grid.
        q = torch.randn(2, 0, 4, 64, dtype=torch.bfloat16, device=device)
        k = torch.randn(2, 16, 2, 64, dtype=torch.bfloat16, device=device)
        v = torch.randn(2, 16, 2, 64, dtype=torch.bfloat16, device=device)
        dout = torch.randn_like(q)
        out, lse = dense_fwd(q, k, v, False)
        dq, dk, dv = dense_bwd(dout, q, k, v, out, lse, False)
        self.assertEqual(dq.shape, q.shape)
        self.assertEqual(dk, torch.zeros_like(k))
        self.assertEqual(dv, torch.zeros_like(v))

    def test_window_causal(self, device):
        # window (-1, 0) without is_causal=True must match is_causal=True.
        torch.manual_seed(0)
        q = torch.randn(2, 130, 4, 64, dtype=torch.bfloat16, device=device)
        k = torch.randn(2, 130, 2, 64, dtype=torch.bfloat16, device=device)
        v = torch.randn(2, 130, 2, 64, dtype=torch.bfloat16, device=device)
        dout = torch.randn_like(q)
        out, lse = dense_fwd(q, k, v, True)
        dq_c, dk_c, dv_c = dense_bwd(dout, q, k, v, out, lse, True)
        dq_w, dk_w, dv_w = dense_bwd(
            dout,
            q,
            k,
            v,
            out,
            lse,
            False,
            window_size_left=-1,
            window_size_right=0,
        )
        torch.testing.assert_close(dq_w, dq_c)
        torch.testing.assert_close(dk_w, dk_c, atol=0, rtol=0)
        torch.testing.assert_close(dv_w, dv_c, atol=0, rtol=0)

        with self.assertRaisesRegex(RuntimeError, "window_size"):
            dense_bwd(
                dout,
                q,
                k,
                v,
                out,
                lse,
                False,
                window_size_left=4,
                window_size_right=-1,
            )

    def test_decode_one_query(self, device):
        # seqlen_q == 1 with is_causal=True must match non-causal in backward.
        torch.manual_seed(0)
        b, sq, sk, hq, hkv, d = 3, 1, 64, 4, 2, 128
        q = torch.randn(b, sq, hq, d, dtype=torch.bfloat16, device=device)
        k = torch.randn(b, sk, hkv, d, dtype=torch.bfloat16, device=device)
        v = torch.randn(b, sk, hkv, d, dtype=torch.bfloat16, device=device)
        dout = torch.randn_like(q)
        out, lse = dense_fwd(q, k, v, True)
        dq_c, dk_c, dv_c = dense_bwd(dout, q, k, v, out, lse, True)
        dq_nc, dk_nc, dv_nc = dense_bwd(dout, q, k, v, out, lse, False)
        torch.testing.assert_close(dq_c, dq_nc)
        torch.testing.assert_close(dk_c, dk_nc, atol=0, rtol=0)
        torch.testing.assert_close(dv_c, dv_nc, atol=0, rtol=0)

        ref_dq, ref_dk, ref_dv = reference_grads(q, k, v, dout, False)
        self._assert_grad_close(dq_c, ref_dq)
        self._assert_grad_close(dk_c, ref_dk)
        self._assert_grad_close(dv_c, ref_dv)

    def test_non_compliant_strides(self, device):
        # Inputs (q, k, v, out, dout) with 64-byte aligned base pointers but
        # non-compliant head/row strides in dense backward.
        torch.manual_seed(0)
        b, s = 2, 33
        for h, padded_d in ((4, 80), (1, 66)):
            q = torch.randn(b, s, h, padded_d, dtype=torch.bfloat16, device=device)[
                :, :, :, :64
            ]
            k = torch.randn(b, s, h, padded_d, dtype=torch.bfloat16, device=device)[
                :, :, :, :64
            ]
            v = torch.randn(b, s, h, padded_d, dtype=torch.bfloat16, device=device)[
                :, :, :, :64
            ]
            dout = torch.randn(b, s, h, padded_d, dtype=torch.bfloat16, device=device)[
                :, :, :, :64
            ]
            self.assertEqual(q.data_ptr() % 64, 0)

            out_nc = torch.empty(
                b, s, h, padded_d, dtype=torch.bfloat16, device=device
            )[:, :, :, :64]
            lse = torch.ops.aten._flash_attention_forward_no_dropout_inplace(
                out_nc, q, k, v, None, None, s, s, 0.0, True, False
            )
            dq, dk, dv = dense_bwd(dout, q, k, v, out_nc, lse, True)
            ref_dq, ref_dk, ref_dv = reference_grads(
                q.contiguous(), k.contiguous(), v.contiguous(), dout.contiguous(), True
            )
            self._assert_grad_close(dq, ref_dq)
            self._assert_grad_close(dk, ref_dk)
            self._assert_grad_close(dv, ref_dv)

    @parametrize("is_causal", [False, True])
    @parametrize("d", [64, 128])
    def test_multi_wave_tail_m_gqa_dropout(self, device, d, is_causal):
        # Large B * Hq * N_BLOCK >> num_wgs with seq_len_q % kBlockM != 0, GQA,
        # and dropout: exercises persistent per-WG pb_ptr reuse across tiles
        # and unpadded tail-M dqaccum paths (compute_o_dot_do, gemm_dQ<false>,
        # convert_dq<false>).
        torch.manual_seed(0)
        p_drop = 0.2
        b, hq, hkv = 8, 8, 2
        sq = 197 if d == 64 else 261  # % 64 == 5, % 128 == 5
        sk = 512  # N_BLOCK = 16 (d=64 -> 1024 tiles) or 4 (d=128 -> 256 tiles)
        q = torch.randn(b, sq, hq, d, dtype=torch.bfloat16, device=device)
        k = torch.randn(b, sk, hkv, d, dtype=torch.bfloat16, device=device)
        v = torch.randn(b, sk, hkv, d, dtype=torch.bfloat16, device=device)
        dout = torch.randn_like(q)

        out, lse, rng_state, philox_offset, debug = dense_fwd(
            q, k, v, is_causal, dropout_p=p_drop, return_debug_mask=True
        )
        dq, dk, dv = dense_bwd(
            dout,
            q,
            k,
            v,
            out,
            lse,
            is_causal,
            dropout_p=p_drop,
            rng_state=rng_state,
            philox_offset=philox_offset,
        )
        ref_dq, ref_dk, ref_dv = reference_grads(
            q, k, v, dout, is_causal, p_drop, debug >= 0
        )
        self._assert_grad_close(dq, ref_dq)
        self._assert_grad_close(dk, ref_dk)
        self._assert_grad_close(dv, ref_dv)

    def test_invalid_philox_errors(self, device):
        # p_dropout > 0 must validate philox_seed / philox_offset.
        q = torch.randn(2, 16, 2, 64, dtype=torch.bfloat16, device=device)
        out, lse = dense_fwd(q, q, q, False)
        dout = torch.randn_like(q)
        empty = torch.empty(0, dtype=torch.int64, device=device)
        cpu_seed = torch.zeros(1, dtype=torch.int64, device="cpu")
        bad_dtype = torch.zeros(1, dtype=torch.int32, device=device)
        with self.assertRaisesRegex(RuntimeError, "philox_seed"):
            dense_bwd(
                dout,
                q,
                q,
                q,
                out,
                lse,
                False,
                dropout_p=0.1,
                rng_state=empty,
                philox_offset=empty,
            )
        with self.assertRaisesRegex(RuntimeError, "XPU"):
            dense_bwd(
                dout,
                q,
                q,
                q,
                out,
                lse,
                False,
                dropout_p=0.1,
                rng_state=cpu_seed,
                philox_offset=cpu_seed,
            )
        with self.assertRaisesRegex(RuntimeError, "int64 or uint64"):
            dense_bwd(
                dout,
                q,
                q,
                q,
                out,
                lse,
                False,
                dropout_p=0.1,
                rng_state=bad_dtype,
                philox_offset=bad_dtype,
            )


instantiate_device_type_tests(
    TestFlashAttention, globals(), only_for="xpu", allow_xpu=True
)
instantiate_device_type_tests(
    TestFlashAttentionBackward, globals(), only_for="xpu", allow_xpu=True
)

if __name__ == "__main__":
    run_tests()
