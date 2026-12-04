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

// Element-wise invoke. Invoking data load (`data`) and custom function (`f`)
// for an element specified by a logical index (`i`). Return the result of
// custom function. Custom function is a user-defined functor for
// scalar calculation.

#include <type_traits>

#include <ATen/detail/FunctionTraits.h>
#include <c10/core/DynamicCast.h>
#include <c10/core/ScalarType.h>
#include <c10/macros/Macros.h>

template <typename traits, typename func_t, typename index_t, size_t... INDEX>
C10_HOST_DEVICE typename traits::result_type invoke_impl(
    const func_t& f,
    char* const C10_RESTRICT data[],
    const index_t strides[],
    int i,
    std::index_sequence<INDEX...>) {
  (void)strides;
  (void)i;
  return f(c10::load<typename traits::template arg<INDEX>::type>(
      data[INDEX] + i * strides[INDEX])...);
}

template <
    typename func_t,
    typename index_t,
    typename traits = function_traits<func_t>>
C10_HOST_DEVICE typename traits::result_type invoke(
    const func_t& f,
    char* const C10_RESTRICT data[],
    const index_t strides[],
    int i) {
  using Indices = std::make_index_sequence<traits::arity>;
  return invoke_impl<traits>(f, data, strides, i, Indices{});
}

template <typename traits, typename func_t, typename index_t, size_t... I>
C10_HOST_DEVICE typename traits::result_type invoke_impl(
    const func_t& f,
    char* const C10_RESTRICT data[],
    const index_t strides[],
    const c10::ScalarType dtypes[],
    int i,
    std::index_sequence<I...>) {
  (void)strides;
  (void)i;
  return f(c10::fetch_and_cast<typename traits::template arg<I>::type>(
      dtypes[I], data[I] + i * strides[I])...);
}

template <
    typename func_t,
    typename index_t,
    typename traits = function_traits<func_t>>
C10_HOST_DEVICE typename traits::result_type invoke(
    const func_t& f,
    char* const C10_RESTRICT data[],
    const index_t strides[],
    const c10::ScalarType dtypes[],
    int i) {
  using Indices = std::make_index_sequence<traits::arity>;
  return invoke_impl<traits>(f, data, strides, dtypes, i, Indices{});
}

template <typename dest_t>
C10_HOST_DEVICE dest_t
fetch_and_cast_fp(const c10::ScalarType src_type, const void* ptr) {
  if constexpr (std::is_same_v<dest_t, float>) {
    switch (src_type) {
      case c10::ScalarType::Float:
        return c10::load<float>(ptr);
      case c10::ScalarType::Half:
        return c10::convert<float>(c10::load<c10::Half>(ptr));
      case c10::ScalarType::BFloat16:
        return c10::convert<float>(c10::load<c10::BFloat16>(ptr));
      default:
        break;
    }
  }
  // Satisfy compiler for non-float instantiations that never run.
  return dest_t{};
}

template <typename traits, typename func_t, typename index_t, size_t... I>
C10_HOST_DEVICE typename traits::result_type invoke_fp_cast_impl(
    const func_t& f,
    char* const C10_RESTRICT data[],
    const index_t strides[],
    const c10::ScalarType dtypes[],
    int i,
    std::index_sequence<I...>) {
  (void)strides;
  (void)i;
  return f(fetch_and_cast_fp<typename traits::template arg<I>::type>(
      dtypes[I], data[I] + i * strides[I])...);
}

template <
    typename func_t,
    typename index_t,
    typename traits = function_traits<func_t>>
C10_HOST_DEVICE typename traits::result_type invoke_fp_cast(
    const func_t& f,
    char* const C10_RESTRICT data[],
    const index_t strides[],
    const c10::ScalarType dtypes[],
    int i) {
  using Indices = std::make_index_sequence<traits::arity>;
  return invoke_fp_cast_impl<traits>(f, data, strides, dtypes, i, Indices{});
}
