/*
 * Copyright 2020-2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 */

// [Do Not Merge] .hpp case for the SYCL_FREE_FUNCTION lint; revert after CI.

#pragma once

#include <comm/SYCLHelpers.h>

namespace at::native::xpu::sycl_free_function_lint_demo {

// Expected lint error.
struct HppNdItemFunctor {
  void operator()(sycl::nd_item<1> item) const {}
};

} // namespace at::native::xpu::sycl_free_function_lint_demo
