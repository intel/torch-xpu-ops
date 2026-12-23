# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: sdpa"]
"""Varlen (cu_seqlens) forward and backward of the XPU SYCL-TLA flash attention.

Calls aten::_flash_attention_forward / _flash_attention_backward with
cum_seq_q/k, as torch/nn/attention/varlen.py does, and checks out, lse and
dq/dk/dv against an fp32 per-document reference.
"""

import unittest

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase
from torch.testing._internal.common_xpu import PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU


def make_cu(lens, device):
    cu = [0]
    for n in lens:
        cu.append(cu[-1] + n)
    return torch.tensor(cu, dtype=torch.int32, device=device)


def varlen_fwd(q, k, v, cu_q, cu_k, max_q, max_k, is_causal, **kwargs):
    # Same call as torch/nn/attention/varlen.py: causal means window (-1, 0).
    return_debug_mask = kwargs.pop("return_debug_mask", False)
    out, lse, _, _, debug_mask = torch.ops.aten._flash_attention_forward(
        q,
        k,
        v,
        cu_q,
        cu_k,
        max_q,
        max_k,
        kwargs.pop("dropout_p", 0.0),
        is_causal,
        return_debug_mask,
        scale=kwargs.pop("scale", None),
        window_size_left=kwargs.pop("window_size_left", -1),
        window_size_right=kwargs.pop("window_size_right", 0 if is_causal else -1),
        **kwargs,
    )
    return (out, lse, debug_mask) if return_debug_mask else (out, lse)


def varlen_bwd(dout, q, k, v, out, lse, cu_q, cu_k, max_q, max_k, is_causal, **kwargs):
    # Same call as torch/nn/attention/varlen.py. With dropout, pass the
    # forward's rng_state / philox_offset so the backward rebuilds its mask.
    unused = torch.empty(0, device=q.device)
    return torch.ops.aten._flash_attention_backward(
        dout,
        q,
        k,
        v,
        out,
        lse,
        cu_q,
        cu_k,
        max_q,
        max_k,
        kwargs.pop("dropout_p", 0.0),
        is_causal,
        kwargs.pop("rng_state", unused),
        kwargs.pop("philox_offset", unused),
        scale=kwargs.pop("scale", None),
        window_size_left=kwargs.pop("window_size_left", -1),
        window_size_right=kwargs.pop("window_size_right", 0 if is_causal else -1),
    )


def reference_grads(q, k, v, dout, lens_q, lens_k, is_causal, dropout_p=0.0, keep=None):
    """fp32 autograd of the same per-document attention as reference().

    Rows that see no key have out = 0, so they get no gradient. They are
    filled with a finite score and zeroed after the softmax, so autograd
    does not produce NaN for them.
    """
    device = q.device
    hq, hkv = q.shape[1], k.shape[1]
    scale = q.shape[-1] ** -0.5
    q, k, v = (t.detach().float().requires_grad_() for t in (q, k, v))
    outs = []
    sq = sk = 0
    for b, (lq, lk) in enumerate(zip(lens_q, lens_k)):
        qd = q[sq : sq + lq].transpose(0, 1)  # [Hq, lq, D]
        kd = k[sk : sk + lk].transpose(0, 1).repeat_interleave(hq // hkv, dim=0)
        vd = v[sk : sk + lk].transpose(0, 1).repeat_interleave(hq // hkv, dim=0)
        allowed = torch.ones(lq, lk, dtype=torch.bool, device=device)
        if is_causal:
            i = torch.arange(lq, device=device)[:, None]
            j = torch.arange(lk, device=device)[None, :]
            allowed = j <= i + (lk - lq)
        has_key = allowed.any(dim=-1)[:, None]  # [lq, 1]
        s = (qd @ kd.transpose(1, 2)) * scale
        s = s.masked_fill(~allowed, float("-inf")).masked_fill(~has_key, 0.0)
        p = torch.softmax(s, dim=-1) * has_key
        if keep is not None:  # same mask as reference(), see its docstring
            p = p * keep[b, :, :lq, :lk] / (1 - dropout_p)
        outs.append((p @ vd).transpose(0, 1))
        sq += lq
        sk += lk
    torch.cat(outs).backward(dout.float())
    return q.grad, k.grad, v.grad


def reference(q, k, v, lens_q, lens_k, is_causal, dropout_p=0.0, keep=None):
    """fp32 attention, one document at a time.

    Causal is bottom-right aligned (FA2): query i sees key j if
    j <= i + len_k - len_q. Rows that see no key get out = 0, lse = +inf.
    keep ([B, Hq, max_q, max_k] bool) applies the kernel's dropout mask to P;
    lse is taken before dropout, as in the kernel.
    """
    device = q.device
    total_q, hq, d = q.shape
    hkv = k.shape[1]
    out = torch.zeros(total_q, hq, v.shape[2], dtype=torch.float32, device=device)
    lse = torch.full((hq, total_q), float("inf"), dtype=torch.float32, device=device)
    scale = d**-0.5
    sq = sk = 0
    for b, (lq, lk) in enumerate(zip(lens_q, lens_k)):
        if lq > 0 and lk > 0:
            qd = q[sq : sq + lq].float().transpose(0, 1)  # [Hq, lq, D]
            kd = k[sk : sk + lk].float().transpose(0, 1)  # [Hkv, lk, D]
            vd = v[sk : sk + lk].float().transpose(0, 1)
            kd = kd.repeat_interleave(hq // hkv, dim=0)  # GQA
            vd = vd.repeat_interleave(hq // hkv, dim=0)
            s = (qd @ kd.transpose(1, 2)) * scale  # [Hq, lq, lk]
            if is_causal:
                i = torch.arange(lq, device=device)[:, None]
                j = torch.arange(lk, device=device)[None, :]
                s = s.masked_fill(j > i + (lk - lq), float("-inf"))
            row_lse = torch.logsumexp(s, dim=-1)  # [Hq, lq], -inf if no key
            p = torch.exp(s - row_lse[..., None]).nan_to_num(0.0)
            if keep is not None:
                p = p * keep[b, :, :lq, :lk] / (1 - dropout_p)
            out[sq : sq + lq] = (p @ vd).transpose(0, 1)
            lse[:, sq : sq + lq] = torch.where(
                torch.isinf(row_lse), float("inf"), row_lse
            )
        sq += lq
        sk += lk
    return out, lse


# Like the dense flash tests, this skips PVC (pytorch#178131). On PVC the kernels
# are correct when AOT-compiled with a recent IGC (2.30 passes, 2.11 does not).
@unittest.skipIf(
    not PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU, "SYCL-TLA flash attention unsupported"
)
class TestFlashVarlen(TestCase):
    def _run(
        self,
        device,
        lens_q,
        lens_k=None,
        hq=2,
        hkv=None,
        d=128,
        dtype=torch.bfloat16,
        is_causal=True,
    ):
        lens_k = lens_q if lens_k is None else lens_k
        hkv = hq if hkv is None else hkv
        torch.manual_seed(0)
        q = torch.randn(sum(lens_q), hq, d, dtype=dtype, device=device)
        k = torch.randn(sum(lens_k), hkv, d, dtype=dtype, device=device)
        v = torch.randn(sum(lens_k), hkv, d, dtype=dtype, device=device)
        out, lse = varlen_fwd(
            q,
            k,
            v,
            make_cu(lens_q, device),
            make_cu(lens_k, device),
            max(lens_q),
            max(lens_k),
            is_causal,
        )
        ref_out, ref_lse = reference(q, k, v, lens_q, lens_k, is_causal)

        self.assertEqual(out.shape, q.shape)
        self.assertEqual(out.dtype, dtype)
        self.assertEqual(lse.shape, (hq, sum(lens_q)))
        self.assertEqual(lse.dtype, torch.float32)
        # P is rounded to 16 bits before the PV GEMM, so out is looser than lse.
        torch.testing.assert_close(out.float(), ref_out, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(lse, ref_lse, atol=1e-2, rtol=1e-3)

    @parametrize("is_causal", [False, True])
    @parametrize("dtype", [torch.float16, torch.bfloat16])
    @parametrize("d", [32, 64, 80, 96, 128, 192, 256])  # 80 is padded to 96
    def test_head_dims(self, device, d, dtype, is_causal):
        self._run(device, [5, 300, 129], d=d, dtype=dtype, is_causal=is_causal)

    @parametrize("is_causal", [False, True])
    def test_doc_lengths(self, device, is_causal):
        # Empty docs, length 1, tile boundaries (128) and non-multiples.
        self._run(device, [0, 1, 127, 128, 129, 0, 513, 7], is_causal=is_causal)

    def test_single_doc(self, device):
        self._run(device, [1000])

    @parametrize("is_causal", [False, True])
    def test_gqa(self, device, is_causal):
        self._run(device, [5, 300, 64], hq=4, hkv=2, is_causal=is_causal)
        self._run(device, [33, 200], hq=8, hkv=1, is_causal=is_causal)

    @parametrize("is_causal", [False, True])
    def test_q_k_lengths_differ(self, device, is_causal):
        # Causal is bottom-right per document. lq > lk leaves fully masked rows.
        self._run(device, [5, 300, 64], lens_k=[17, 300, 30], is_causal=is_causal)

    @parametrize("is_causal", [False, True])
    def test_doc_without_keys(self, device, is_causal):
        # One document has queries but no keys while max_seqlen_k > 0, so the
        # host does not short-circuit: its rows must still get out = 0, lse = +inf.
        self._run(device, [5, 10], lens_k=[0, 20], is_causal=is_causal)
        self._run(device, [5, 300, 7], lens_k=[17, 0, 30], is_causal=is_causal)

    def test_decode_one_query(self, device):
        # max_seqlen_q == 1 turns causal off, as in FA2.
        self._run(device, [1, 1, 1], lens_k=[50, 200, 1])

    def test_matches_dense(self, device):
        # Equal-length docs: varlen must match the dense kernel.
        b, s, h, d = 3, 200, 2, 128
        torch.manual_seed(0)
        q, k, v = (
            torch.randn(b, s, h, d, dtype=torch.bfloat16, device=device)
            for _ in range(3)
        )
        dense_out, dense_lse, _, _, _ = torch.ops.aten._flash_attention_forward(
            q, k, v, None, None, s, s, 0.0, True, False
        )
        cu = make_cu([s] * b, device)
        out, lse = varlen_fwd(
            q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1), cu, cu, s, s, True
        )
        torch.testing.assert_close(out, dense_out.flatten(0, 1), atol=0, rtol=0)
        # dense lse [B, H, S] -> varlen [H, B*S]
        torch.testing.assert_close(
            lse, dense_lse.transpose(0, 1).flatten(1, 2), atol=0, rtol=0
        )

    def test_custom_scale(self, device):
        q = torch.randn(305, 2, 128, dtype=torch.bfloat16, device=device)
        cu = make_cu([5, 300], device)
        out, lse = varlen_fwd(q, q, q, cu, cu, 300, 300, True, scale=0.05)
        ref_out, ref_lse = reference(
            q * (0.05 * 128**0.5), q, q, [5, 300], [5, 300], True
        )
        torch.testing.assert_close(out.float(), ref_out, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(lse, ref_lse, atol=1e-2, rtol=1e-3)

    def test_num_splits_one(self, device):
        q = torch.randn(305, 2, 128, dtype=torch.bfloat16, device=device)
        cu = make_cu([5, 300], device)
        varlen_fwd(q, q, q, cu, cu, 300, 300, True, num_splits=1)

    def test_empty_keys(self, device):
        # max_seqlen_k == 0: out = 0, lse = +inf (FA2).
        q = torch.randn(10, 2, 64, dtype=torch.bfloat16, device=device)
        k = torch.randn(0, 2, 64, dtype=torch.bfloat16, device=device)
        out, lse = varlen_fwd(
            q, k, k, make_cu([4, 6], device), make_cu([0, 0], device), 6, 0, False
        )
        self.assertEqual(out, torch.zeros_like(q))
        self.assertTrue(torch.isposinf(lse).all())

    @parametrize("is_causal", [False, True])
    def test_dropout(self, device, is_causal):
        # The debug mask [B, Hq, max_q, max_k] stores dropped entries of P with
        # a negative sign; rebuild the reference with the same mask.
        p_drop = 0.3
        cases = [
            ([5, 300, 129], None, 2, 2),
            ([0, 1, 127, 128, 513, 7], None, 2, 2),
            ([5, 300, 64], [17, 300, 30], 4, 2),  # GQA, lq != lk
        ]
        for lens_q, lens_k, hq, hkv in cases:
            lens_k = lens_q if lens_k is None else lens_k
            torch.manual_seed(0)
            q = torch.randn(sum(lens_q), hq, 128, dtype=torch.bfloat16, device=device)
            k = torch.randn(sum(lens_k), hkv, 128, dtype=torch.bfloat16, device=device)
            v = torch.randn(sum(lens_k), hkv, 128, dtype=torch.bfloat16, device=device)
            out, lse, debug = varlen_fwd(
                q,
                k,
                v,
                make_cu(lens_q, device),
                make_cu(lens_k, device),
                max(lens_q),
                max(lens_k),
                is_causal,
                dropout_p=p_drop,
                return_debug_mask=True,
            )
            self.assertEqual(debug.shape, (len(lens_q), hq, max(lens_q), max(lens_k)))
            keep = debug >= 0
            ref_out, ref_lse = reference(
                q, k, v, lens_q, lens_k, is_causal, p_drop, keep
            )
            torch.testing.assert_close(out.float(), ref_out, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(lse, ref_lse, atol=1e-2, rtol=1e-3)
            if not is_causal:
                # Every entry of each document's corner is written; about
                # 1 - p of them are kept.
                kept = torch.cat(
                    [
                        keep[b, :, :lq, :lk].flatten()
                        for b, (lq, lk) in enumerate(zip(lens_q, lens_k))
                    ]
                )
                self.assertLess(abs(kept.float().mean().item() - (1 - p_drop)), 0.01)

    def test_errors(self, device):
        q = torch.randn(305, 2, 128, dtype=torch.bfloat16, device=device)
        cu = make_cu([5, 300], device)
        with self.assertRaisesRegex(RuntimeError, "int32"):
            varlen_fwd(q, q, q, cu.long(), cu.long(), 300, 300, True)
        with self.assertRaisesRegex(RuntimeError, "return_softmax"):
            varlen_fwd(q, q, q, cu, cu, 300, 300, True, return_debug_mask=True)
        with self.assertRaisesRegex(RuntimeError, "num_splits"):
            varlen_fwd(q, q, q, cu, cu, 300, 300, True, num_splits=2)
        with self.assertRaises(RuntimeError):  # sliding window
            varlen_fwd(q, q, q, cu, cu, 300, 300, True, window_size_left=5)
        with self.assertRaisesRegex(RuntimeError, "seqused_k"):
            varlen_fwd(q, q, q, cu, cu, 300, 300, True, seqused_k=cu[1:].contiguous())

    def test_window_causal(self, device):
        # window (-1, 0) without is_causal=True must match is_causal=True.
        torch.manual_seed(0)
        lens = [17, 130, 5]
        q = torch.randn(sum(lens), 4, 64, dtype=torch.bfloat16, device=device)
        k = torch.randn(sum(lens), 2, 64, dtype=torch.bfloat16, device=device)
        v = torch.randn(sum(lens), 2, 64, dtype=torch.bfloat16, device=device)
        cu = make_cu(lens, device)
        out_c, lse_c = varlen_fwd(q, k, v, cu, cu, max(lens), max(lens), True)
        out_w, lse_w = varlen_fwd(
            q,
            k,
            v,
            cu,
            cu,
            max(lens),
            max(lens),
            False,
            window_size_left=-1,
            window_size_right=0,
        )
        torch.testing.assert_close(out_w, out_c, atol=0, rtol=0)
        torch.testing.assert_close(lse_w, lse_c, atol=0, rtol=0)

    @parametrize("is_causal", [False, True])
    def test_non_compliant_strides_and_inplace_out(self, device, is_causal):
        # Sliced tensors with 64-byte aligned base pointer (would pass the old
        # base-only check) but non-64B-aligned head/row strides (80 * 2 = 160B),
        # plus caller-provided non-compliant out exercising
        # ensure_output_alignment_for_sdpa copy-back.
        torch.manual_seed(0)
        lens = [13, 70, 5]
        total = sum(lens)
        cu = make_cu(lens, device)
        q_big = torch.randn(total, 3, 80, dtype=torch.bfloat16, device=device)
        k_big = torch.randn(total, 3, 80, dtype=torch.bfloat16, device=device)
        v_big = torch.randn(total, 3, 80, dtype=torch.bfloat16, device=device)
        q, k, v = q_big[:, :, :64], k_big[:, :, :64], v_big[:, :, :64]
        self.assertEqual(q.data_ptr() % 64, 0)
        self.assertNotEqual((q.stride(0) * q.element_size()) % 64, 0)
        self.assertNotEqual((q.stride(1) * q.element_size()) % 64, 0)

        ref_out, ref_lse = varlen_fwd(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            cu,
            cu,
            max(lens),
            max(lens),
            is_causal,
        )
        out, lse = varlen_fwd(q, k, v, cu, cu, max(lens), max(lens), is_causal)
        torch.testing.assert_close(out, ref_out, atol=0, rtol=0)
        torch.testing.assert_close(lse, ref_lse, atol=0, rtol=0)

        out_big = torch.full((total, 3, 80), 42.0, dtype=torch.bfloat16, device=device)
        out_nc = out_big[:, :, :64]
        self.assertEqual(out_nc.data_ptr() % 64, 0)
        lse_ip = torch.ops.aten._flash_attention_forward_no_dropout_inplace(
            out_nc,
            q,
            k,
            v,
            cu,
            cu,
            max(lens),
            max(lens),
            0.0,
            is_causal,
            False,
            window_size_left=-1,
            window_size_right=0 if is_causal else -1,
        )
        torch.testing.assert_close(out_nc, ref_out, atol=0, rtol=0)
        torch.testing.assert_close(lse_ip, ref_lse, atol=0, rtol=0)
        self.assertTrue((out_big[:, :, 64:] == 42.0).all())


@unittest.skipIf(
    not PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU, "SYCL-TLA flash attention unsupported"
)
class TestFlashVarlenBackward(TestCase):
    def _assert_grad_close(self, got, ref):
        # P and dS are rounded to 16 bits before the GEMMs; scale atol by the
        # gradient's magnitude, which grows with the document length.
        atol = 2e-2 * max(ref.abs().max().item(), 1.0)
        torch.testing.assert_close(got.float(), ref, atol=atol, rtol=2e-2)

    def _run(
        self,
        device,
        lens_q,
        lens_k=None,
        hq=2,
        hkv=None,
        d=128,
        dtype=torch.bfloat16,
        is_causal=True,
    ):
        lens_k = lens_q if lens_k is None else lens_k
        hkv = hq if hkv is None else hkv
        torch.manual_seed(0)
        q = torch.randn(sum(lens_q), hq, d, dtype=dtype, device=device)
        k = torch.randn(sum(lens_k), hkv, d, dtype=dtype, device=device)
        v = torch.randn(sum(lens_k), hkv, d, dtype=dtype, device=device)
        dout = torch.randn_like(q)
        cu_q, cu_k = make_cu(lens_q, device), make_cu(lens_k, device)
        max_q, max_k = max(lens_q), max(lens_k)
        out, lse = varlen_fwd(q, k, v, cu_q, cu_k, max_q, max_k, is_causal)
        dq, dk, dv = varlen_bwd(
            dout, q, k, v, out, lse, cu_q, cu_k, max_q, max_k, is_causal
        )
        ref_dq, ref_dk, ref_dv = reference_grads(
            q, k, v, dout, lens_q, lens_k, is_causal
        )

        for got, like in ((dq, q), (dk, k), (dv, v)):
            self.assertEqual(got.shape, like.shape)
            self.assertEqual(got.dtype, dtype)
        self._assert_grad_close(dq, ref_dq)
        self._assert_grad_close(dk, ref_dk)
        self._assert_grad_close(dv, ref_dv)

    def test_running_example(self, device):
        self._run(device, [5, 300])

    @parametrize("is_causal", [False, True])
    @parametrize("dtype", [torch.float16, torch.bfloat16])
    @parametrize("d", [32, 64, 80, 96, 128, 192, 256])  # 80 is padded to 96
    def test_head_dims(self, device, d, dtype, is_causal):
        self._run(device, [5, 300, 129], d=d, dtype=dtype, is_causal=is_causal)

    @parametrize("is_causal", [False, True])
    def test_doc_lengths(self, device, is_causal):
        # Empty docs, length 1, tile boundaries (128) and non-multiples.
        self._run(device, [0, 1, 127, 128, 129, 0, 513, 7], is_causal=is_causal)

    def test_single_doc(self, device):
        self._run(device, [1000])

    @parametrize("is_causal", [False, True])
    def test_gqa(self, device, is_causal):
        self._run(device, [5, 300, 64], hq=4, hkv=2, is_causal=is_causal)
        self._run(device, [33, 200], hq=8, hkv=1, is_causal=is_causal)

    @parametrize("is_causal", [False, True])
    def test_q_k_lengths_differ(self, device, is_causal):
        # Causal is bottom-right per document. lq > lk leaves fully masked rows,
        # which must get zero gradient.
        self._run(device, [5, 300, 64], lens_k=[17, 300, 30], is_causal=is_causal)

    def test_decode_one_query(self, device):
        self._run(device, [1, 1, 1], lens_k=[50, 200, 1])

    def test_matches_dense(self, device):
        # Equal-length docs: varlen must match the dense backward. dk/dv have
        # one writer per tile, so they are exact; dq is summed with atomics in
        # fp32, so its order (and the final bf16 rounding) can differ.
        b, s, h, d = 3, 200, 2, 128
        torch.manual_seed(0)
        q, k, v, dout = (
            torch.randn(b, s, h, d, dtype=torch.bfloat16, device=device)
            for _ in range(4)
        )
        qd, kd, vd = (t.transpose(1, 2).detach().requires_grad_() for t in (q, k, v))
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            out = torch.nn.functional.scaled_dot_product_attention(
                qd, kd, vd, is_causal=True
            )
        out.backward(dout.transpose(1, 2))
        dense = [t.grad.transpose(1, 2).flatten(0, 1) for t in (qd, kd, vd)]

        cu = make_cu([s] * b, device)
        qv, kv, vv, dov = (t.flatten(0, 1) for t in (q, k, v, dout))
        out_v, lse_v = varlen_fwd(qv, kv, vv, cu, cu, s, s, True)
        dq, dk, dv = varlen_bwd(dov, qv, kv, vv, out_v, lse_v, cu, cu, s, s, True)
        torch.testing.assert_close(dq, dense[0])
        torch.testing.assert_close(dk, dense[1], atol=0, rtol=0)
        torch.testing.assert_close(dv, dense[2], atol=0, rtol=0)

    def test_empty_keys(self, device):
        # max_seqlen_k == 0: out = 0 in the forward, so dq = 0.
        q = torch.randn(10, 2, 64, dtype=torch.bfloat16, device=device)
        k = torch.randn(0, 2, 64, dtype=torch.bfloat16, device=device)
        cu_q, cu_k = make_cu([4, 6], device), make_cu([0, 0], device)
        out, lse = varlen_fwd(q, k, k, cu_q, cu_k, 6, 0, False)
        dq, dk, dv = varlen_bwd(
            torch.randn_like(q), q, k, k, out, lse, cu_q, cu_k, 6, 0, False
        )
        self.assertEqual(dq, torch.zeros_like(q))
        self.assertEqual(dk.shape, k.shape)
        self.assertEqual(dv.shape, k.shape)

    @parametrize("is_causal", [False, True])
    def test_dropout(self, device, is_causal):
        # The backward must rebuild the forward's mask from the saved Philox
        # seed/offset; the reference uses the mask read from the forward's
        # debug P (keep = debug >= 0).
        p_drop = 0.3
        cases = [
            ([5, 300, 129], None, 2, 2),
            ([5, 300, 64], [17, 300, 30], 4, 2),  # GQA, lq != lk
        ]
        for lens_q, lens_k, hq, hkv in cases:
            lens_k = lens_q if lens_k is None else lens_k
            torch.manual_seed(0)
            q = torch.randn(sum(lens_q), hq, 128, dtype=torch.bfloat16, device=device)
            k = torch.randn(sum(lens_k), hkv, 128, dtype=torch.bfloat16, device=device)
            v = torch.randn(sum(lens_k), hkv, 128, dtype=torch.bfloat16, device=device)
            dout = torch.randn_like(q)
            cu_q, cu_k = make_cu(lens_q, device), make_cu(lens_k, device)
            max_q, max_k = max(lens_q), max(lens_k)
            out, lse, rng_state, philox_offset, debug = (
                torch.ops.aten._flash_attention_forward(
                    q,
                    k,
                    v,
                    cu_q,
                    cu_k,
                    max_q,
                    max_k,
                    p_drop,
                    is_causal,
                    True,
                    window_size_left=-1,
                    window_size_right=0 if is_causal else -1,
                )
            )
            dq, dk, dv = varlen_bwd(
                dout,
                q,
                k,
                v,
                out,
                lse,
                cu_q,
                cu_k,
                max_q,
                max_k,
                is_causal,
                dropout_p=p_drop,
                rng_state=rng_state,
                philox_offset=philox_offset,
            )
            ref_dq, ref_dk, ref_dv = reference_grads(
                q, k, v, dout, lens_q, lens_k, is_causal, p_drop, debug >= 0
            )
            self._assert_grad_close(dq, ref_dq)
            self._assert_grad_close(dk, ref_dk)
            self._assert_grad_close(dv, ref_dv)

    def test_errors(self, device):
        q = torch.randn(305, 2, 128, dtype=torch.bfloat16, device=device)
        cu = make_cu([5, 300], device)
        out, lse = varlen_fwd(q, q, q, cu, cu, 300, 300, True)
        args = (torch.randn_like(q), q, q, q, out, lse)
        with self.assertRaisesRegex(RuntimeError, "int32"):
            varlen_bwd(*args, cu.long(), cu.long(), 300, 300, True)
        with self.assertRaisesRegex(RuntimeError, "window_size"):
            varlen_bwd(*args, cu, cu, 300, 300, True, window_size_left=5)
        with self.assertRaisesRegex(RuntimeError, "softmax_lse must be contiguous"):
            varlen_bwd(*args[:5], lse.transpose(0, 1), cu, cu, 300, 300, True)

    def test_window_causal(self, device):
        # window (-1, 0) without is_causal=True must match is_causal=True.
        torch.manual_seed(0)
        lens = [17, 130, 5]
        q = torch.randn(sum(lens), 4, 64, dtype=torch.bfloat16, device=device)
        k = torch.randn(sum(lens), 2, 64, dtype=torch.bfloat16, device=device)
        v = torch.randn(sum(lens), 2, 64, dtype=torch.bfloat16, device=device)
        dout = torch.randn_like(q)
        cu = make_cu(lens, device)
        out, lse = varlen_fwd(q, k, v, cu, cu, max(lens), max(lens), True)
        dq_c, dk_c, dv_c = varlen_bwd(
            dout, q, k, v, out, lse, cu, cu, max(lens), max(lens), True
        )
        dq_w, dk_w, dv_w = varlen_bwd(
            dout,
            q,
            k,
            v,
            out,
            lse,
            cu,
            cu,
            max(lens),
            max(lens),
            False,
            window_size_left=-1,
            window_size_right=0,
        )
        torch.testing.assert_close(dq_w, dq_c)
        torch.testing.assert_close(dk_w, dk_c, atol=0, rtol=0)
        torch.testing.assert_close(dv_w, dv_c, atol=0, rtol=0)

    def test_non_compliant_strides(self, device):
        # Sliced tensors with 64-byte aligned base pointer but non-64B-aligned
        # row/head strides in varlen backward.
        torch.manual_seed(0)
        lens = [13, 70, 5]
        total = sum(lens)
        cu = make_cu(lens, device)
        q = torch.randn(total, 3, 80, dtype=torch.bfloat16, device=device)[:, :, :64]
        k = torch.randn(total, 3, 80, dtype=torch.bfloat16, device=device)[:, :, :64]
        v = torch.randn(total, 3, 80, dtype=torch.bfloat16, device=device)[:, :, :64]
        dout = torch.randn(total, 3, 80, dtype=torch.bfloat16, device=device)[:, :, :64]
        self.assertEqual(q.data_ptr() % 64, 0)
        self.assertNotEqual((q.stride(0) * q.element_size()) % 64, 0)

        out_big = torch.empty(total, 3, 80, dtype=torch.bfloat16, device=device)
        out_nc = out_big[:, :, :64]
        lse = torch.ops.aten._flash_attention_forward_no_dropout_inplace(
            out_nc, q, k, v, cu, cu, max(lens), max(lens), 0.0, True, False
        )
        dq, dk, dv = varlen_bwd(
            dout, q, k, v, out_nc, lse, cu, cu, max(lens), max(lens), True
        )
        ref_dq, ref_dk, ref_dv = reference_grads(q, k, v, dout, lens, lens, True)
        self._assert_grad_close(dq, ref_dq)
        self._assert_grad_close(dk, ref_dk)
        self._assert_grad_close(dv, ref_dv)

    @parametrize("is_causal", [False, True])
    @parametrize("d", [64, 128])
    def test_multi_wave_tail_m_gqa_dropout(self, device, d, is_causal):
        # Many tiles (B * Hq * N_BLOCK >> num_wgs) with non-multiple-of-kBlockM
        # document lengths, GQA, and dropout to exercise persistent per-WG
        # pb_ptr reuse and unpadded tail-M dqaccum paths.
        torch.manual_seed(0)
        p_drop = 0.2
        hq, hkv = 8, 2
        lens_q = [7, 65, 133, 200, 19, 129, 77, 150, 3, 195, 68, 131]
        lens_k = [33, 192, 260, 128, 67, 257, 130, 193, 17, 256, 99, 200]
        q = torch.randn(sum(lens_q), hq, d, dtype=torch.bfloat16, device=device)
        k = torch.randn(sum(lens_k), hkv, d, dtype=torch.bfloat16, device=device)
        v = torch.randn(sum(lens_k), hkv, d, dtype=torch.bfloat16, device=device)
        dout = torch.randn_like(q)
        cu_q, cu_k = make_cu(lens_q, device), make_cu(lens_k, device)
        max_q, max_k = max(lens_q), max(lens_k)

        out, lse, rng_state, philox_offset, debug = (
            torch.ops.aten._flash_attention_forward(
                q,
                k,
                v,
                cu_q,
                cu_k,
                max_q,
                max_k,
                p_drop,
                is_causal,
                True,
                window_size_left=-1,
                window_size_right=0 if is_causal else -1,
            )
        )
        dq, dk, dv = varlen_bwd(
            dout,
            q,
            k,
            v,
            out,
            lse,
            cu_q,
            cu_k,
            max_q,
            max_k,
            is_causal,
            dropout_p=p_drop,
            rng_state=rng_state,
            philox_offset=philox_offset,
        )
        ref_dq, ref_dk, ref_dv = reference_grads(
            q, k, v, dout, lens_q, lens_k, is_causal, p_drop, debug >= 0
        )
        self._assert_grad_close(dq, ref_dq)
        self._assert_grad_close(dk, ref_dk)
        self._assert_grad_close(dv, ref_dv)


instantiate_device_type_tests(
    TestFlashVarlen, globals(), only_for="xpu", allow_xpu=True
)
instantiate_device_type_tests(
    TestFlashVarlenBackward, globals(), only_for="xpu", allow_xpu=True
)

if __name__ == "__main__":
    run_tests()
