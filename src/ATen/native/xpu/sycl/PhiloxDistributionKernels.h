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

#include <optional>

namespace at::native::xpu {

TORCH_XPU_API Tensor& _philox_uniform_xpu_(
    Tensor& self,
    const Tensor& key,
    double low,
    double high);

TORCH_XPU_API Tensor& _philox_uniform_tensor_xpu_(
    Tensor& self,
    const Tensor& key,
    const Tensor& low,
    const Tensor& high);

TORCH_XPU_API Tensor& _philox_normal_xpu_(
    Tensor& self,
    const Tensor& key,
    double mean,
    double stddev);

TORCH_XPU_API Tensor& _philox_normal_tensor_xpu_(
    Tensor& self,
    const Tensor& key,
    const Tensor& mean,
    const Tensor& std);

TORCH_XPU_API Tensor& _philox_randint_xpu_(
    Tensor& self,
    const Tensor& key,
    std::optional<int64_t> low,
    std::optional<int64_t> high);

} // namespace at::native::xpu
