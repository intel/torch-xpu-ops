#pragma once

#include <ATen/core/ATen_fwd.h>
#include <c10/macros/Export.h>

namespace at::native::xpu::avg_pool_backward {

C10_EXPORT bool try_mixed_block(
    const Tensor& go,
    const Tensor& out,
    int stride);
C10_EXPORT bool try_planar_block7(const Tensor& go, const Tensor& out);

} // namespace at::native::xpu::avg_pool_backward