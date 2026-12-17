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
#include <ATen/native/TensorIterator.h>

namespace at::native::xpu {

TORCH_XPU_API void flip_kernel(TensorIterator& iter, bool quantized);

// Rolls `input` along `dims` into a new contiguous tensor in a single pass.
// Returns an undefined tensor, without allocating, if the shape is not
// supported (64-bit indexing, or more than 6 dims left after merging
// unshifted neighbouring dims).
TORCH_XPU_API Tensor
roll_kernel(const Tensor& input, IntArrayRef shifts, IntArrayRef dims);

// Writes `input` at offset `lo` (per dim) into a new tensor of `sizes` and
// dense `strides`, and `value` around it, in a single pass. `input` has the
// negative pads already narrowed away. Returns an undefined tensor, without
// allocating, if the shape is not supported (64-bit indexing, or more than 6
// dims left after merging unpadded neighbouring dims).
TORCH_XPU_API Tensor constant_pad_nd_kernel(
    const Tensor& input,
    IntArrayRef sizes,
    IntArrayRef strides,
    IntArrayRef lo,
    const Scalar& value);

} // namespace at::native::xpu
