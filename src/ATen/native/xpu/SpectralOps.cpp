/*
 * Copyright 2020-2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 */

#define TORCH_ASSERT_ONLY_METHOD_OPERATORS

#if defined(USE_ONEMKL_XPU)
#include <ATen/native/xpu/mkl/SpectralOps.h>
#else
#include <ATen/native/Resize.h>
#include <ATen/ops/_fft_c2c_native.h>
#include <ATen/ops/_fft_c2r_native.h>
#include <ATen/ops/_fft_r2c_native.h>
#endif // USE_ONEMKL_XPU
#include <ATen/native/xpu/sycl/FFTKernelFunctor.h>
#include <c10/util/env.h>

#include <algorithm>
#include <cctype>
#include <string>
#include <unordered_map>

namespace at::native {
namespace {

bool to_bool(std::string str) {
  static const std::unordered_map<std::string, bool> bool_map = {
      {"1", true},
      {"0", false},
      {"on", true},
      {"off", false},
      {"true", true},
      {"false", false}};

  std::transform(str.begin(), str.end(), str.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });

  auto it = bool_map.find(str);
  if (it != bool_map.end()) {
    return it->second;
  }
  return false;
}

bool use_sycl_spectral() {
#ifndef USE_ONEMKL_XPU
  constexpr bool default_value = true;
#else
  constexpr bool default_value = false;
#endif
  const bool enabled = [] {
    auto env = c10::utils::get_env("USE_SYCL_SPECTRAL");
    return env.has_value() ? to_bool(*env) : default_value;
  }();
  return enabled;
}

} // anonymous namespace

Tensor _fft_c2c_xpu(
    const Tensor& self,
    IntArrayRef dim,
    int64_t normalization,
    bool forward) {
  TORCH_CHECK(self.is_complex());

  if (use_sycl_spectral() &&
      native::xpu::_is_fft_size_supported_sycl(self, dim)) {
    return native::xpu::_fft_c2c_sycl(self, dim, normalization, forward);
  }
#if defined(USE_ONEMKL_XPU)
  return native::xpu::_fft_c2c_mkl(self, dim, normalization, forward);
#else
  Tensor out_cpu = native::_fft_c2c_mkl(
      self.to(Device(at::kCPU)), dim, normalization, forward);
  return out_cpu.to(Device(at::kXPU));
#endif // USE_ONEMKL_XPU
}

Tensor& _fft_c2c_xpu_out(
    const Tensor& self,
    IntArrayRef dim,
    int64_t normalization,
    bool forward,
    Tensor& out) {
  TORCH_CHECK(self.is_complex());

  if (use_sycl_spectral() &&
      native::xpu::_is_fft_size_supported_sycl(self, dim)) {
    return native::xpu::_fft_c2c_sycl_out(
        self, dim, normalization, forward, out);
  }
#if defined(USE_ONEMKL_XPU)
  return native::xpu::_fft_c2c_mkl_out(self, dim, normalization, forward, out);
#else
  Tensor out_cpu = native::_fft_c2c_mkl(
      self.to(Device(at::kCPU)), dim, normalization, forward);
  at::native::resize_output(out, out_cpu.sizes());
  out.copy_(out_cpu);
  return out;
#endif // USE_ONEMKL_XPU
}

Tensor _fft_c2r_xpu(
    const Tensor& self,
    IntArrayRef dim,
    int64_t normalization,
    int64_t last_dim_size) {
  TORCH_CHECK(self.is_complex());

#if defined(USE_ONEMKL_XPU)
  return native::xpu::_fft_c2r_mkl(self, dim, normalization, last_dim_size);
#else
  Tensor out_cpu = native::_fft_c2r_mkl(
      self.to(Device(at::kCPU)), dim, normalization, last_dim_size);
  return out_cpu.to(Device(at::kXPU));
#endif // USE_ONEMKL_XPU
}

Tensor& _fft_c2r_xpu_out(
    const Tensor& self,
    IntArrayRef dim,
    int64_t normalization,
    int64_t last_dim_size,
    Tensor& out) {
  TORCH_CHECK(self.is_complex());

#if defined(USE_ONEMKL_XPU)
  return native::xpu::_fft_c2r_mkl_out(
      self, dim, normalization, last_dim_size, out);
#else
  Tensor out_cpu = native::_fft_c2r_mkl(
      self.to(Device(at::kCPU)), dim, normalization, last_dim_size);
  at::native::resize_output(out, out_cpu.sizes());
  out.copy_(out_cpu);
  return out;
#endif // USE_ONEMKL_XPU
}

Tensor _fft_r2c_xpu(
    const Tensor& self,
    IntArrayRef dim,
    int64_t normalization,
    bool onesided) {
  TORCH_CHECK(self.is_floating_point());

#if defined(USE_ONEMKL_XPU)
  return native::xpu::_fft_r2c_mkl(self, dim, normalization, onesided);
#else
  Tensor out_cpu = native::_fft_r2c_mkl(
      self.to(Device(at::kCPU)), dim, normalization, onesided);
  return out_cpu.to(Device(at::kXPU));
#endif // USE_ONEMKL_XPU
}

Tensor& _fft_r2c_xpu_out(
    const Tensor& self,
    IntArrayRef dim,
    int64_t normalization,
    bool onesided,
    Tensor& out) {
  TORCH_CHECK(self.is_floating_point());

#if defined(USE_ONEMKL_XPU)
  return native::xpu::_fft_r2c_mkl_out(self, dim, normalization, onesided, out);
#else
  Tensor out_cpu = native::_fft_r2c_mkl(
      self.to(Device(at::kCPU)), dim, normalization, onesided);
  at::native::resize_output(out, out_cpu.sizes());
  out.copy_(out_cpu);
  return out;
#endif // USE_ONEMKL_XPU
}

} // namespace at::native
