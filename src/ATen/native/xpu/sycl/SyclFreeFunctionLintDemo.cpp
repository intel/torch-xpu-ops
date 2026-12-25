/*
 * Copyright 2020-2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 */

// [Do Not Merge] Cases for the SYCL_FREE_FUNCTION lint; revert after CI.

#include <comm/SYCLHelpers.h>

namespace at::native::xpu::sycl_free_function_lint_demo {

// Expected lint errors.

struct NdItemFunctor {
  void operator()(sycl::nd_item<1> item) const {}
};

struct WrappedNdItemFunctor {
  void operator()(
      sycl::nd_item<2> item_with_a_long_name_to_force_line_wrapping) const {}
};

struct KerConfigFunctor : public __SYCL_KER_CONFIG_CONVENTION__ {
  void sycl_ker_config_convention(sycl::handler& cgh) {}
};

[[maybe_unused]] static void lambda_kernels() {
  [[maybe_unused]] auto k = [=](sycl::nd_item<1> it) {};
  [[maybe_unused]] auto wrapped =
      [=](const sycl::item<1>& item_with_a_long_name_to_force_line_wrapping) {};
  [[maybe_unused]] auto id_lambda = [=](sycl::id<1> i) {};
}

struct GlobalQualifiedFunctor {
  void operator()(::sycl::nd_item<1> item) const {}
};

struct UnnamedItemFunctor {
  void operator()(sycl::nd_item<1>) const {}
};

struct EastConstFunctor {
  void operator()(sycl::nd_item<1> const& item) const {}
};

struct IdFunctor {
  void operator()(sycl::id<1> idx) const {}
};

// Expected to pass.

struct ScalarFunctor {
  float operator()(float a) const {
    return a;
  }
};

struct ItemHelperFunctor {
  void operator()(sycl::nd_item<1> item, int n, float& v) const {}
};

struct MultiArgFunctor {
  template <typename T, typename Y, typename Item>
  void operator()(int64_t k, T a, Y b, Item item) const {}
};

struct TemplatedItemFunctor {
  template <typename Item>
  void operator()(Item item) const {}
};

// void operator()(sycl::nd_item<1> item) const {}

} // namespace at::native::xpu::sycl_free_function_lint_demo
