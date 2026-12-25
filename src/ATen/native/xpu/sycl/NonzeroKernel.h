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

#include <ATen/core/Tensor.h>

namespace at::native::xpu {

TORCH_XPU_API void nonzero_kernel(const Tensor& self, Tensor& out);

TORCH_XPU_API void nonzero_static_kernel(
    const Tensor& self,
    int64_t size,
    int64_t fill_value,
    Tensor& out);

} // namespace at::native::xpu
