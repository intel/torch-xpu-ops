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

#include <ATen/native/RoundedConversion.h>
#include <ATen/native/TensorIterator.h>

namespace at::native::xpu {

TORCH_XPU_API void to_dtype_rounded_kernel(
    TensorIteratorBase& iter,
    torch::headeronly::detail::FloatFormat dst,
    ScalarType bits_dtype,
    c10::FloatRoundingMode mode);

} // namespace at::native::xpu
