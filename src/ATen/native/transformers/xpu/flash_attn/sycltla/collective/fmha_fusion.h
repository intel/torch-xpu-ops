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

#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>

namespace sycltla::fmha::collective {

struct VariableLength {
  int max_length;
  int* cumulative_length = nullptr;

  CUTE_HOST_DEVICE operator int() const {
    return max_length;
  }
};

template <class T>
struct is_variable_length : std::false_type {};
template <>
struct is_variable_length<VariableLength> : std::true_type {};
template <class T>
constexpr bool is_variable_length_v = is_variable_length<T>::value;

template <class Shape, class Idx>
CUTE_HOST_DEVICE constexpr auto apply_variable_length(
    Shape const& shape,
    Idx const& idx) {
  return cute::transform_leaf(shape, [&](auto const& s) {
    if constexpr (is_variable_length_v<cute::remove_cvref_t<decltype(s)>>) {
      return s.cumulative_length[idx + 1] - s.cumulative_length[idx];
    } else {
      return s;
    }
  });
}

} // namespace sycltla::fmha::collective

namespace cute {

template <>
struct is_integral<sycltla::fmha::collective::VariableLength> : true_type {};

CUTE_HOST_DEVICE
inline void print(sycltla::fmha::collective::VariableLength a) {
  printf("Varlen<%d, %p>", a.max_length, a.cumulative_length);
}

} // namespace cute
