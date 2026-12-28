// Verification cases for SYCL math functions rule.
// All "BAD" cases should be flagged by the reviewer.
// All "GOOD" cases should pass without complaint.

#include <c10/util/Half.h>
#include <cmath>
#include <sycl/sycl.hpp>

// ============================================================
// CASE 1: sycl::exp on a c10::Half argument
// Expected: FLAG
// ============================================================
c10::Half bad_case1_sycl_exp_half(c10::Half x) {
  // BAD: half-precision (c10::Half) inputs should use std::<fn>, not sycl::<fn>
  return sycl::exp(x);
}

// ============================================================
// CASE 2: sycl::native::<fn> without matching CUDA fast intrinsic
// Expected: FLAG
// ============================================================
float bad_case2_native_without_cuda_intrinsic(float x) {
  // Upstream CUDA kernel uses std::exp(x), NOT __expf(x).
  // BAD: sycl::native::exp should only be used when CUDA uses a fast intrinsic.
  return sycl::native::exp(x);
}

// ============================================================
// CASE 3: sycl::ext::intel::math::<fn> when std::<fn> exists
// Expected: FLAG
// ============================================================
float bad_case3_intel_ext_when_std_exists(float x) {
  // BAD: std::exp exists; sycl::ext::intel::math:: should only be used when
  // no std::, sycl::, or sycl::native:: equivalent exists.
  return sycl::ext::intel::math::exp(x);
}

// ============================================================
// CASE 4: std::exp on float and c10::Half (preferred)
// Expected: PASS
// ============================================================
float good_case4_std_exp_float(float x) {
  return std::exp(x);
}

c10::Half good_case4_std_exp_half(c10::Half x) {
  return std::exp(x);
}

// ============================================================
// CASE 5: sycl::exp on non-Half real type (acceptable)
// Expected: PASS
// ============================================================
float good_case5_sycl_exp_float(float x) {
  return sycl::exp(x);
}

// ============================================================
// CASE 6: sycl::native::exp matching CUDA __expf fast intrinsic
// Expected: PASS
// ============================================================
float good_case6_native_matching_cuda_fast_intrinsic(float x) {
  // Upstream CUDA kernel uses __expf(x).
  return sycl::native::exp(x);
}

// ============================================================
// CASE 7: sycl::ext::intel::math::erfinv (no std::/sycl:: equivalent)
// Expected: PASS
// ============================================================
float good_case7_intel_ext_no_std_equivalent(float x) {
  return sycl::ext::intel::math::erfinv(x);
}
