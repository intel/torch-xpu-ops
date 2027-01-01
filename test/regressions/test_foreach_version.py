# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]
import torch
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase

# At least one overload for each in-place kernel that writes through raw pointers.
_INPLACE_CALLS = {
    "neg": lambda ts, others: torch._foreach_neg_(ts),
    "zero": lambda ts, others: torch._foreach_zero_(ts),
    "mul_scalar": lambda ts, others: torch._foreach_mul_(ts, 3.0),
    "mul_scalar_list": lambda ts, others: torch._foreach_mul_(ts, [3.0] * len(ts)),
    "mul_cpu_scalar_tensor": lambda ts, others: torch._foreach_mul_(
        ts, torch.tensor(3.0, device="cpu")
    ),
    "div_cpu_scalar_tensor": lambda ts, others: torch._foreach_div_(
        ts, torch.tensor(3.0, device="cpu")
    ),
    "addcmul_scalar_list": lambda ts, others: torch._foreach_addcmul_(
        ts, others, others, [3.0] * len(ts)
    ),
    "lerp_scalar": lambda ts, others: torch._foreach_lerp_(ts, others, 0.5),
    "lerp_scalar_list": lambda ts, others: torch._foreach_lerp_(
        ts, others, [0.5] * len(ts)
    ),
}


class TestForeachVersion(TestCase):
    @parametrize("call", sorted(_INPLACE_CALLS))
    def test_inplace_increases_version(self, device, call):
        for shapes in (((2, 3), (4,)), ((0,), (3,)), ((0,), (0, 2))):
            tensors = [torch.ones(shape, device=device) for shape in shapes]
            others = [torch.ones_like(t) for t in tensors]
            versions = [t._version for t in tensors]
            _INPLACE_CALLS[call](tensors, others)
            for t, version in zip(tensors, versions):
                self.assertGreater(t._version, version, msg=f"{shapes=}")

    @parametrize("call", sorted(_INPLACE_CALLS))
    @parametrize("grad_mode", (True, False))
    def test_backward_detects_inplace_change(self, device, call, grad_mode):
        x = torch.tensor([1.0, 2.0], device=device, requires_grad=True)
        saved = x.clone()
        loss = (saved * saved).sum()
        with torch.set_grad_enabled(grad_mode):
            _INPLACE_CALLS[call]([saved], [torch.ones_like(x)])
        with self.assertRaisesRegex(RuntimeError, "modified by an inplace operation"):
            loss.backward()


instantiate_device_type_tests(
    TestForeachVersion, globals(), only_for="xpu", allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
