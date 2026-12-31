# Owner(s): ["module: intel"]
import torch
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase


class TestReduceOuterSplitK(TestCase):
    @parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
    @parametrize(
        "shape,dims",
        [
            ((1536, 512), (0,)),
            ((2, 512, 1024), (0, 1)),
            ((1024, 1280), (0,)),
            ((1024, 1536), (0,)),
            ((2048, 1536), (0,)),
            ((2304, 3072), (0,)),
            # Non-multiple-of-128 column tails
            ((1024, 513), (0,)),
            ((1536, 769), (0,)),
            ((2048, 1000), (0,)),
            ((1024, 1535), (0,)),
            # Multi-dim outer reduction
            ((4, 8, 32, 640), (0, 1, 2)),
            # Boundary / fallback shapes (small C, large C, small K, large K)
            ((2048, 128), (0,)),
            ((1024, 4096), (0,)),
            ((16, 1024), (0,)),
            ((16384, 512), (0,)),
        ],
    )
    def test_sum_outer_splitk(self, device, dtype, shape, dims):
        x = torch.randn(shape, device=device, dtype=dtype)
        for keepdim in (False, True):
            got = torch.sum(x, dim=dims, keepdim=keepdim)
            ref = torch.sum(x.cpu(), dim=dims, keepdim=keepdim)
            self.assertEqual(got.cpu(), ref, rtol=1e-2, atol=1e-2)

    @parametrize("dtype", [torch.int32, torch.int64])
    def test_sum_outer_splitk_integral(self, device, dtype):
        x = torch.randint(-3, 4, (1024, 769), device=device, dtype=dtype)
        self.assertEqual(torch.sum(x, dim=0).cpu(), torch.sum(x.cpu(), dim=0))

    @parametrize("op", ["sum", "mean", "amax", "amin", "nansum", "vector_norm"])
    @parametrize("dtype", [torch.bfloat16, torch.float32])
    def test_other_reducers_outer_splitk(self, device, op, dtype):
        x = torch.randn(1024, 769, device=device, dtype=dtype)
        if op == "nansum":
            x[0, 0] = float("nan")
            x[511, 768] = float("nan")
        fn = torch.linalg.vector_norm if op == "vector_norm" else getattr(torch, op)
        got = fn(x, dim=0)
        ref = fn(x.cpu(), dim=0)
        self.assertEqual(got.cpu(), ref, rtol=1e-2, atol=1e-2)

    def test_prod_outer_splitk(self, device):
        x = torch.full((64, 513), 1.01, device=device, dtype=torch.float32)
        self.assertEqual(
            torch.prod(x, dim=0).cpu(),
            torch.prod(x.cpu(), dim=0),
            rtol=1e-3,
            atol=1e-3,
        )

    def test_strided_out_outer_splitk(self, device):
        x = torch.randn(1024, 769, device=device, dtype=torch.bfloat16)
        out_buf = torch.empty(769, 2, device=device, dtype=torch.bfloat16)
        out = out_buf[:, 0]
        torch.sum(x, dim=0, out=out)
        ref = torch.sum(x.cpu(), dim=0)
        self.assertEqual(out.cpu(), ref, rtol=1e-2, atol=1e-2)

    @parametrize("op", ["argmax", "argmin"])
    @parametrize(
        "dtype",
        [torch.float16, torch.bfloat16, torch.float32, torch.int32, torch.int64],
    )
    def test_argmax_argmin_outer_splitk(self, device, op, dtype):
        fn = getattr(torch, op)
        if dtype.is_floating_point:
            x = torch.randn(1024, 769, device=device, dtype=dtype)
        else:
            x = torch.randint(-100, 100, (1024, 769), device=device, dtype=dtype)
        # Equal extrema across split boundaries (lowest index must win ties)
        extreme = 1000 if op == "argmax" else -1000
        x[0, 0] = extreme
        x[600, 0] = extreme
        x[200, 513] = extreme
        x[800, 513] = extreme
        x[17, 768] = extreme
        x[950, 768] = extreme
        self.assertEqual(fn(x, dim=0).cpu(), fn(x.cpu(), dim=0))
        self.assertEqual(
            fn(x, dim=0, keepdim=True).cpu(), fn(x.cpu(), dim=0, keepdim=True)
        )
        if dtype.is_floating_point:
            # NaN in a later split must match CPU semantics across split boundaries
            x_nan = x.clone()
            x_nan[700, 10] = float("nan")
            x_nan[700, 513] = float("nan")
            x_nan[900, 768] = float("nan")
            self.assertEqual(fn(x_nan, dim=0).cpu(), fn(x_nan.cpu(), dim=0))

    def test_strided_multidim_out_outer_splitk(self, device):
        x = torch.randn(1024, 2, 384, device=device, dtype=torch.bfloat16)
        out_buf = torch.empty(1, 2, 384, 2, device=device, dtype=torch.bfloat16)
        out = out_buf[..., 0]
        torch.sum(x, dim=0, keepdim=True, out=out)
        ref = torch.sum(x.cpu(), dim=0, keepdim=True)
        self.assertEqual(out.cpu(), ref, rtol=1e-2, atol=1e-2)


instantiate_device_type_tests(
    TestReduceOuterSplitK, globals(), only_for="xpu", allow_xpu=True
)

if __name__ == "__main__":
    run_tests()
