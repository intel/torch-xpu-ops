"""Run an upstream Dynamo accuracy suite with XPU-safe chunked RMSE.

``torch._dynamo.utils.rmse()`` materializes full-size fp64 temporaries. For
large outputs such as ``hf_Longformer`` logits of shape (4, 4096, 50265), the
accuracy check can exceed 24 GB on Arc Pro B60 and raise an XPU out-of-resources
error, which the benchmark reports as ``fail_accuracy``. Compute the same RMSE
in chunks for large XPU tensors instead.

The suite to run is selected with ``XPU_BENCHMARK_SUITE`` so this script can be
used as a drop-in replacement for ``benchmarks/dynamo/<suite>.py``.
"""

import importlib
import os

import torch
import torch._dynamo.utils as dynamo_utils

_CHUNK_SIZE = 1 << 24
_SUITES = {
    "huggingface": "huggingface_main",
    "timm_models": "timm_main",
    "torchbench": "torchbench_main",
}
_ORIG_RMSE = dynamo_utils.rmse


def _chunked_rmse(ref: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
    if (
        not isinstance(ref, torch.Tensor)
        or not isinstance(res, torch.Tensor)
        or ref.device.type != "xpu"
        or res.device != ref.device
        or ref.shape != res.shape
        or not ref.is_contiguous()
        or not res.is_contiguous()
        or ref.numel() <= _CHUNK_SIZE
        or torch.promote_types(ref.dtype, res.dtype) != torch.float64
    ):
        return _ORIG_RMSE(ref, res)

    ref_flat = ref.reshape(-1)
    res_flat = res.reshape(-1)
    numel = ref_flat.numel()
    sum_sq = torch.zeros((), dtype=torch.float64, device=ref.device)

    for start in range(0, numel, _CHUNK_SIZE):
        end = min(start + _CHUNK_SIZE, numel)
        diff = ref_flat[start:end] - res_flat[start:end].to(torch.float64)
        sum_sq = sum_sq + torch.square(diff).sum()

    return torch.sqrt(sum_sq / numel)


def main() -> None:
    suite = os.environ.get("XPU_BENCHMARK_SUITE")
    if suite not in _SUITES:
        raise SystemExit(
            f"XPU_BENCHMARK_SUITE must be one of {', '.join(_SUITES)}, got {suite!r}"
        )

    dynamo_utils.rmse = _chunked_rmse
    module = importlib.import_module(suite)
    getattr(module, _SUITES[suite])()


if __name__ == "__main__":
    main()
