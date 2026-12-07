// Verification cases for SYCL kernel style and sycl_kernel_submit launch rules.
// All "BAD" cases should be flagged by the reviewer.
// All "GOOD" cases should pass without complaint.

#include <ATen/native/xpu/sycl/Loops.h>
#include <comm/SYCLContext.h>
#include <comm/SYCLHelpers.h>

// ============================================================
// CASE 1: New standalone custom kernel written as a named functor struct
// Expected: FLAG
// ============================================================
struct BadCase1NamedFunctorKernel {
  void operator()(sycl::nd_item<1> item) const {
    int idx = item.get_global_linear_id();
    if (idx < n_) {
      out_[idx] = in_[idx] * 2.0f;
    }
  }
  float* out_;
  const float* in_;
  int64_t n_;
};

void launch_bad_case1(float* out, const float* in, int64_t n) {
  auto q = at::xpu::getCurrentSYCLQueue();
  BadCase1NamedFunctorKernel kfn{out, in, n};
  sycl_kernel_submit(n, 256, q, kfn);
}

// ============================================================
// CASE 2: Direct queue.submit(...) instead of sycl_kernel_submit
// Expected: FLAG
// ============================================================
void launch_bad_case2_direct_queue_submit(
    float* out,
    const float* in,
    int64_t n) {
  auto q = at::xpu::getCurrentSYCLQueue();
  // BAD: direct queue.submit(...) bypasses sycl_kernel_submit
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(sycl::nd_range<1>(n, 256), [=](sycl::nd_item<1> item) {
      int idx = item.get_global_linear_id();
      if (idx < n) {
        out[idx] = in[idx] * 2.0f;
      }
    });
  });
}

// ============================================================
// CASE 3: Free-function kernel launched through sycl_kernel_submit
// Expected: PASS
// ============================================================
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void good_case3_scale_kernel(
    float* out,
    const float* in,
    int64_t n) {
  auto item = syclext::this_work_item::get_nd_item<1>();
  int64_t idx = item.get_global_linear_id();
  if (idx < n) {
    out[idx] = in[idx] * 2.0f;
  }
}

void launch_good_case3(float* out, const float* in, int64_t n) {
  auto q = at::xpu::getCurrentSYCLQueue();
  sycl_kernel_submit<&good_case3_scale_kernel>(n, 256, q, 0, out, in, n);
}

// ============================================================
// CASE 4: Named functor struct used with gpu_kernel / opmath_gpu_kernel_with_scalars
// Expected: PASS
// ============================================================
template <typename opmath_t>
struct GoodCase4PointwiseFunctor {
  opmath_t operator()(opmath_t a, opmath_t b) const {
    return a + alpha_ * b;
  }
  explicit GoodCase4PointwiseFunctor(opmath_t alpha) : alpha_(alpha) {}

 private:
  opmath_t alpha_;
};

void launch_good_case4(at::TensorIteratorBase& iter, float alpha) {
  at::native::xpu::opmath_gpu_kernel_with_scalars<float>(
      iter, GoodCase4PointwiseFunctor<float>(alpha));
}
