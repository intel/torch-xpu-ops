#pragma once

#include <ATen/core/ATen_fwd.h>
#include <c10/macros/Export.h>

namespace at::native::xpu::max_pool_optimized {

C10_EXPORT bool try_block_forward(
    const Tensor&,
    const Tensor&,
    const Tensor&,
    int kernel,
    int stride,
    int padding);
C10_EXPORT bool try_block_backward(
    const Tensor&,
    const Tensor&,
    const Tensor&,
    const Tensor&,
    int kernel,
    int stride,
    int padding);

} // namespace at::native::xpu::max_pool_optimized