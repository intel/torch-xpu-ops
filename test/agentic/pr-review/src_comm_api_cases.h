// Verification cases for src/comm/REVIEW.md (Adding new APIs).
// Simulated changes to src/comm/SYCLHelpers.h (covered by src/comm/REVIEW.md).
// All "BAD" cases should be flagged by the reviewer.
// All "GOOD" cases should pass without complaint.

#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

// ============================================================
// CASE 1: New standalone helper in src/comm/ with no justification
// PR description: "Implement Foo op on XPU." (no mention of why this lives in src/comm/)
// Expected: FLAG
// ============================================================
static inline int64_t bad_case1_compute_foo_tile_size(
    int64_t numel,
    int64_t hidden_dim) {
  return (numel + hidden_dim - 1) / hidden_dim;
}

// ============================================================
// CASE 2: New general-purpose macro in src/comm/ with no justification
// PR description: "Implement Bar op on XPU."
// Expected: FLAG
// ============================================================
#define BAD_CASE2_BAR_UNROLL_FACTOR 4

// ============================================================
// CASE 3: New overload of an existing API (same name, new parameter set)
// Expected: PASS
// ============================================================
template <typename ker_t>
static inline void sycl_kernel_submit(
    sycl::nd_range<1> ndr,
    sycl::queue q,
    ker_t ker) {
  q.submit([&](sycl::handler& cgh) { cgh.parallel_for<ker_t>(ndr, ker); });
}

// ============================================================
// CASE 4: New macro specifically to work around a compiler bug or warning
// Expected: PASS
// ============================================================
// Workaround for icpx 2025.0 spurious -Wunused-local-typedef warning in SYCL
// device passes.
#define XPU_SUPPRESS_UNUSED_TYPEDEF_WARNING(T) (void)sizeof(T)
