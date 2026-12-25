/*
 * Copyright 2020-2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 */

#include <ATen/Dispatch.h>
#include <ATen/detail/FunctionTraits.h>
#include <ATen/native/CanUse32BitIndexMath.h>
#include <ATen/native/Math.h>
#include <ATen/native/TensorIterator.h>
#include <ATen/native/xpu/sycl/CachedRowNorm.h>
#include <ATen/native/xpu/sycl/GroupReduceUtils.h>
#include <ATen/native/xpu/sycl/Reduce.h>
#include <ATen/ops/empty.h>
#include <ATen/xpu/XPUContext.h>

#include <ATen/native/xpu/sycl/Loops.h>
#include <ATen/native/xpu/sycl/Norm.h>
#include <comm/SYCLContext.h>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <ATen/native/xpu/sycl/LayerNormKernels.h>

namespace at {
namespace native {
namespace xpu {

namespace intelex = sycl::ext::intel::experimental;

template <typename scalar_t, typename mean_t, typename weight_t, bool rms_norm>
class LayerNormBackward
    : public NormBackward<scalar_t, mean_t, weight_t, rms_norm> {
 public:
  using accscalar_t = acc_type_device<scalar_t, kXPU>;
  LayerNormBackward() = delete;
  LayerNormBackward(
      const scalar_t* X_data,
      const scalar_t* dY_data,
      scalar_t* dX_data,
      const mean_t* mean_data,
      const mean_t* var_data,
      const weight_t* gamma_data,
      int64_t M,
      int64_t N)
      : NormBackward<scalar_t, mean_t, weight_t, rms_norm>(
            X_data,
            dY_data,
            dX_data,
            mean_data,
            var_data,
            gamma_data,
            nullptr,
            nullptr),
        M(M),
        N(N) {}

  LayerNormBackward(
      const scalar_t* X_data,
      const scalar_t* dY_data,
      scalar_t* dX_data,
      const mean_t* mean_data,
      const mean_t* var_data,
      const weight_t* gamma_data,
      accscalar_t* a_data,
      accscalar_t* b_data,
      int64_t M,
      int64_t N)
      : NormBackward<scalar_t, mean_t, weight_t, rms_norm>(
            X_data,
            dY_data,
            dX_data,
            mean_data,
            var_data,
            gamma_data,
            a_data,
            b_data),
        M(M),
        N(N) {}
  using NB = NormBackward<scalar_t, mean_t, weight_t, rms_norm>;

  template <
      int vec_size,
      typename vec_t,
      typename weight_vec_t,
      typename index_t,
      typename nd_item_id>
  void reduce_combine(
      nd_item_id item_id,
      const NormConfig& cfg,
      accscalar_t& sum1,
      accscalar_t& sum2) const {
    auto group_id = item_id.get_group(0);
    auto group_id_foreach = item_id.get_group(1);
    auto local_id = item_id.get_local_id(2);
    index_t group_offset = group_id * cfg.problem_size;

    mean_t mean_val = NB::mean_data[group_id];
    mean_t rstd_val = NB::var_data[group_id];
    for (index_t j = local_id * vec_size; j < cfg.workgroup_work_size;
         j += cfg.workgroup_size * vec_size) {
      index_t plane_offset = group_id_foreach * cfg.workgroup_work_size + j;
      if (plane_offset < cfg.problem_size) {
        weight_vec_t gamma_val;
        if (NB::gamma_data != nullptr) {
          gamma_val = *(reinterpret_cast<const weight_vec_t*>(
              NB::gamma_data + plane_offset));
        }
        vec_t dY_val = *(reinterpret_cast<const vec_t*>(
            NB::dY_data + group_offset + plane_offset));
        vec_t X_val = *(reinterpret_cast<const vec_t*>(
            NB::X_data + group_offset + plane_offset));
        for (int v = 0; v < vec_size; ++v) {
          accscalar_t value = (NB::gamma_data == nullptr)
              ? static_cast<accscalar_t>(dY_val[v])
              : (static_cast<accscalar_t>(dY_val[v]) *
                 static_cast<accscalar_t>(gamma_val[v]));
          if constexpr (!rms_norm) {
            sum1 += value;
            sum2 += value * static_cast<accscalar_t>(X_val[v] - mean_val) *
                rstd_val;
          } else {
            sum2 += value * static_cast<accscalar_t>(X_val[v]) * rstd_val;
          }
        }
      }
    }
  };

  template <
      int vec_size,
      typename index_t,
      typename vec_t,
      typename weight_vec_t,
      typename nd_item_id>
  void update(
      nd_item_id item_id,
      const NormConfig& cfg,
      accscalar_t sum1 = 0,
      accscalar_t sum2 = 0) const {
    auto local_id = item_id.get_local_id(2);
    auto group_id_foreach = item_id.get_group(1);
    auto group_id = item_id.get_group(0);
    if (cfg.workgroup_num_foreach > 1) {
      if constexpr (!rms_norm) {
        sum1 = NB::a_data[group_id];
      }
      sum2 = NB::b_data[group_id];
    }

    index_t group_offset = group_id * cfg.problem_size;
    mean_t mean_val = NB::mean_data[group_id];
    mean_t var_val = NB::var_data[group_id];

    accscalar_t fH = cfg.problem_size;
    accscalar_t term1 = (accscalar_t(1) / fH) * var_val;
    for (index_t j = local_id * vec_size; j < cfg.workgroup_work_size;
         j += cfg.workgroup_size * vec_size) {
      index_t plane_offset = group_id_foreach * cfg.workgroup_work_size + j;
      if (plane_offset < (index_t)cfg.problem_size) {
        vec_t dY_val = *(reinterpret_cast<const vec_t*>(
            NB::dY_data + group_offset + plane_offset));
        vec_t X_val = *(reinterpret_cast<const vec_t*>(
            NB::X_data + group_offset + plane_offset));
        weight_vec_t gamma_val;
        if (NB::gamma_data != nullptr) {
          gamma_val = *(reinterpret_cast<const weight_vec_t*>(
              NB::gamma_data + plane_offset));
        }

        vec_t dX_val;
        for (int v = 0; v < vec_size; ++v) {
          accscalar_t f_grad_input = (NB::gamma_data == nullptr)
              ? fH * static_cast<accscalar_t>(dY_val[v])
              : fH * static_cast<accscalar_t>(gamma_val[v]) *
                  static_cast<accscalar_t>(dY_val[v]);
          if constexpr (!rms_norm) {
            f_grad_input -= (X_val[v] - mean_val) * var_val * sum2;
            f_grad_input -= sum1;
          } else {
            f_grad_input -= X_val[v] * var_val * sum2;
          }
          dX_val[v] = static_cast<scalar_t>(f_grad_input * term1);
        }
        *(reinterpret_cast<vec_t*>(NB::dX_data + group_offset + plane_offset)) =
            dX_val;
      }
    }
  };

  int64_t M;
  int64_t N;
};

template <typename T>
static constexpr int vec_size = sizeof(T) <= 2 ? 8 : 4;

// Checks alignment of buffers for using vectorized loads / stores
template <typename T>
bool can_vectorize(const T* ptr, int alignment) {
  uint64_t addr = reinterpret_cast<uint64_t>(ptr);
  return addr % alignment == 0;
};

template <typename T, typename T_ACC, bool rms_norm>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::sub_group_size<SIMD>))
void layer_norm_rowwise_moments_kernel_impl(
    int64_t N,
    T_ACC eps,
    const T* X,
    T_ACC* mean,
    T_ACC* rstd) {
  using WelfordType = WelfordData<T_ACC, int64_t>;
  using WelfordOp = WelfordOps<T_ACC, T_ACC, int64_t, std::pair<T_ACC, T_ACC>>;

  auto item_id = syclext::this_work_item::get_nd_item<1>();
  WelfordType* shared =
      reinterpret_cast<WelfordType*>(syclexp::get_work_group_scratch_memory());
  const int64_t i = item_id.get_group(0);
  WelfordOp welford_op = {/*correction=*/0, /*take_sqrt=*/false};
  WelfordType val(0, 0, 0, 0);
  for (int64_t j = item_id.get_local_id(0); j < N;
       j += item_id.get_local_range(0)) {
    const int64_t index = i * N + j;
    val = welford_op.reduce(val, static_cast<T_ACC>(X[index]), index);
  }

  val = GroupReduceWithoutBroadcast<WelfordType, WelfordOp, SIMD>(
      item_id, val, welford_op, shared);

  if (item_id.get_local_id(0) == 0) {
    auto [m2, m1] = welford_op.project(val);
    if constexpr (!rms_norm) {
      mean[i] = m1;
      rstd[i] = c10::xpu::compat::rsqrt(m2 + eps);
    } else {
      rstd[i] = c10::xpu::compat::rsqrt(m2 + m1 * m1 + eps);
    }
  }
}

template <typename T, typename T_ACC, bool rms_norm>
void launch_layer_norm_rowwise_moments_kernel(
    int64_t N,
    int64_t M,
    T_ACC eps,
    const T* X_data,
    T_ACC* mean_data,
    T_ACC* rstd_data) {
  using WelfordType = WelfordData<T_ACC, int64_t>;

  int64_t sg_size = SIMD;
  int64_t wg_size = get_group_reduce_group_size(sg_size);
  sycl::range<1> local_range{size_t(wg_size)};
  sycl::range<1> global_range{size_t(M * wg_size)};

  int slm_sz = sizeof(WelfordType) * SIMD;
  sycl_kernel_submit<
      layer_norm_rowwise_moments_kernel_impl<T, T_ACC, rms_norm>>(
      global_range,
      local_range,
      getCurrentXPUStream(),
      slm_sz,
      N,
      eps,
      X_data,
      mean_data,
      rstd_data);
}

template <typename T, typename T_ACC, bool rms_norm>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void layer_norm_forward_kernel_impl(
    int64_t N,
    const T* X,
    const T_ACC* mean,
    const T_ACC* rstd,
    const T* gamma,
    const T* beta,
    T* Y) {
  auto item_id = syclext::this_work_item::get_nd_item<1>();
  const int64_t i = item_id.get_group(0);
  for (int64_t j = item_id.get_local_id(0); j < N;
       j += item_id.get_local_range(0)) {
    const int64_t index = i * N + j;
    const T_ACC gamma_v =
        gamma == nullptr ? T_ACC(1) : static_cast<T_ACC>(gamma[j]);
    if constexpr (!rms_norm) {
      const T_ACC beta_v =
          beta == nullptr ? T_ACC(0) : static_cast<T_ACC>(beta[j]);
      Y[index] = (static_cast<T_ACC>(X[index]) - static_cast<T_ACC>(mean[i])) *
              static_cast<T_ACC>(rstd[i]) * gamma_v +
          beta_v;
    } else {
      Y[index] = (static_cast<T_ACC>(X[index])) * static_cast<T_ACC>(rstd[i]) *
          gamma_v;
    }
  }
}

template <typename T, typename T_ACC, bool rms_norm>
void launch_layer_norm_forward_kernel(
    int64_t N,
    int64_t M,
    const T* X_data,
    const T_ACC* mean_data,
    const T_ACC* rstd_data,
    const T* gamma_data,
    const T* beta_data,
    T* Y_data) {
  int64_t sg_size = SIMD;
  int64_t wg_size = get_group_reduce_group_size(sg_size);
  sycl::range<1> local_range{size_t(wg_size)};
  sycl::range<1> global_range(M * size_t(wg_size));

  sycl_kernel_submit<layer_norm_forward_kernel_impl<T, T_ACC, rms_norm>>(
      global_range,
      local_range,
      getCurrentXPUStream(),
      0,
      N,
      X_data,
      mean_data,
      rstd_data,
      gamma_data,
      beta_data,
      Y_data);
}

struct WelfordDataLN {
  float mean;
  float sigma2;
  float count;
  WelfordDataLN() : mean(0.f), sigma2(0.f), count(0.f) {}
  WelfordDataLN(float mean, float sigma2, float count)
      : mean(mean), sigma2(sigma2), count(count) {}
};

template <typename U, bool rms_norm>
WelfordDataLN WelfordOnlineSum(const U val, const WelfordDataLN& curr_sum) {
  if constexpr (!rms_norm) {
    U delta = val - curr_sum.mean;
    U new_count = curr_sum.count + 1.f;
    // proper division is slow, this is less accurate but noticeably faster
    U new_mean = curr_sum.mean + delta * sycl::native::recip(new_count);
    return {
        static_cast<float>(new_mean),
        static_cast<float>(curr_sum.sigma2 + delta * (val - new_mean)),
        static_cast<float>(new_count)};
  } else {
    return {0.f, static_cast<float>(curr_sum.sigma2 + val * val), 0.f};
  }
}

template <bool rms_norm>
WelfordDataLN WelfordCombine(
    const WelfordDataLN dataB,
    const WelfordDataLN dataA) {
  if constexpr (!rms_norm) {
    using U = decltype(dataB.count);
    U delta = dataB.mean - dataA.mean;
    U count = dataA.count + dataB.count;
    U mean, sigma2;
    if (count > decltype(dataB.count){0}) {
      auto coef = sycl::native::recip(count);
      auto nA = dataA.count * coef;
      auto nB = dataB.count * coef;
      mean = nA * dataA.mean + nB * dataB.mean;
      sigma2 = dataA.sigma2 + dataB.sigma2 + delta * delta * dataA.count * nB;
    } else {
      mean = U(0);
      sigma2 = U(0);
    }
    return {mean, sigma2, count};
  } else {
    return {0.f, dataB.sigma2 + dataA.sigma2, 0.f};
  }
}

template <typename T, typename T_ACC, bool rms_norm>
WelfordDataLN compute_stats(
    const T* RESTRICT X,
    const int N,
    T_ACC* buf,
    sycl::nd_item<2>& item_id) {
  // X points to the row to read
  using vec_t = aligned_vector<T, vec_size<T>>;
  using acc_t = acc_type_device<T, kXPU>;
  const vec_t* X_vec = reinterpret_cast<const vec_t*>(X);
  const int numx = item_id.get_local_range(1) * item_id.get_local_range(0);
  const int thrx = item_id.get_local_linear_id();
  const int n_vec_to_read = N / vec_size<T>;
  WelfordDataLN wd(0.f, 0.f, 0.f);
  // no tail, we check that N is multiple of vec_size
  for (int i = thrx; i < n_vec_to_read; i += numx) {
    vec_t data = X_vec[i];
#pragma unroll
    for (int ii = 0; ii < vec_size<T>; ii++) {
      wd = WelfordOnlineSum<acc_t, rms_norm>(
          static_cast<acc_t>(data.val[ii]), wd);
    }
  }
  // intra-subgroup reduction
  auto sg = item_id.get_sub_group();
  for (int offset = (SIMD >> 1); offset > 0; offset >>= 1) {
    WelfordDataLN wdB{
        sycl::shift_group_left(sg, wd.mean, offset),
        sycl::shift_group_left(sg, wd.sigma2, offset),
        sycl::shift_group_left(sg, wd.count, offset)};
    wd = WelfordCombine<rms_norm>(wd, wdB);
  }

  const int num_sg = item_id.get_local_range(0);
  const int sg_id = item_id.get_local_id(0);
  const int lane_id = item_id.get_local_id(1);
  // lane 0 of each subgroup holds that subgroup's reduced value
  // inter-subgroup reductions
  if (num_sg == SIMD) {
    // fast path: subgroup 0 reduces all subgroup partials via shuffles

    if (lane_id == 0) {
      buf[sg_id] = wd.mean;
      buf[sg_id + num_sg] = wd.sigma2;
      buf[sg_id + 2 * num_sg] = wd.count;
    }
    sycl::group_barrier(item_id.get_group());

    if (sg_id == 0) {
      WelfordDataLN w{
          static_cast<float>(buf[lane_id]),
          static_cast<float>(buf[lane_id + num_sg]),
          static_cast<float>(buf[lane_id + 2 * num_sg])};
      for (int offset = (SIMD >> 1); offset > 0; offset >>= 1) {
        WelfordDataLN other{
            sycl::shift_group_left(sg, w.mean, offset),
            sycl::shift_group_left(sg, w.sigma2, offset),
            sycl::shift_group_left(sg, w.count, offset)};
        w = WelfordCombine<rms_norm>(w, other);
      }
      wd = w;
    }

    if (sg_id == 0 && lane_id == 0) {
      buf[0] = wd.mean;
      buf[1] = wd.sigma2 / float(N);
    }
    sycl::group_barrier(item_id.get_group());
    return WelfordDataLN{
        static_cast<float>(buf[0]), static_cast<float>(buf[1]), 0.f};
  } else if (num_sg > 1) {
    // Tree reduce via SLM
    auto addr_offset = num_sg;
    for (int offset = addr_offset / 2; offset > 0; offset /= 2) {
      // upper half of subgroups write to shared
      if (lane_id == 0 && sg_id >= offset && sg_id < 2 * offset) {
        const int wrt_y = sg_id - offset;
        buf[2 * wrt_y] = wd.mean;
        buf[2 * wrt_y + 1] = wd.sigma2;
        buf[wrt_y + addr_offset] = wd.count;
      }
      sycl::group_barrier(item_id.get_group());

      // lower half merges
      if (lane_id == 0 && sg_id < offset) {
        const int rd_y = sg_id;
        WelfordDataLN wdB{
            static_cast<float>(buf[2 * rd_y]),
            static_cast<float>(buf[2 * rd_y + 1]),
            static_cast<float>(buf[rd_y + addr_offset])};
        wd = WelfordCombine<rms_norm>(wd, wdB);
      }
      sycl::group_barrier(item_id.get_group());
    }

    if (lane_id == 0 && sg_id == 0) {
      buf[0] = wd.mean;
      buf[1] = wd.sigma2 / float(N);
    }
    sycl::group_barrier(item_id.get_group());
    return WelfordDataLN{
        static_cast<float>(buf[0]), static_cast<float>(buf[1]), 0.f};
  } else {
    return WelfordDataLN{
        sycl::select_from_group(sg, wd.mean, 0),
        sycl::select_from_group(sg, wd.sigma2, 0) / float(N),
        0.f};
  }
}

template <typename T, typename T_ACC, bool rms_norm>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<2>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::sub_group_size<SIMD>))
void vectorized_layer_norm_kernel_impl(
    const int N,
    T_ACC eps,
    const T* RESTRICT X,
    const T* gamma,
    const T* beta,
    T_ACC* mean,
    T_ACC* rstd,
    T* Y) {
  auto item_id = syclext::this_work_item::get_nd_item<2>();
  T_ACC* buf =
      reinterpret_cast<T_ACC*>(syclexp::get_work_group_scratch_memory());

  auto i1 = item_id.get_group(1);
  const T* block_row = X + i1 * N;
  WelfordDataLN wd =
      compute_stats<T, T_ACC, rms_norm>(block_row, N, buf, item_id);

  using vec_t = aligned_vector<T, vec_size<T>>;
  const vec_t* X_vec = reinterpret_cast<const vec_t*>(block_row);
  const vec_t* gamma_vec =
      (gamma != nullptr) ? reinterpret_cast<const vec_t*>(gamma) : nullptr;
  const vec_t* beta_vec =
      (beta != nullptr) ? reinterpret_cast<const vec_t*>(beta) : nullptr;
  vec_t* Y_vec = reinterpret_cast<vec_t*>(Y + i1 * N);

  const int numx = item_id.get_local_range(1) * item_id.get_local_range(0);
  const int thrx = item_id.get_local_linear_id();
  const int n_vec_to_read = N / vec_size<T>;

  T_ACC rstd_val = c10::xpu::compat::rsqrt(wd.sigma2 + eps);

  // No tail, N is guaranteed to be multiple of vec size
  for (int i = thrx; i < n_vec_to_read; i += numx) {
    vec_t data = X_vec[i];
    vec_t out;

    // Computation is performed in T_ACC, X is cast to T_ACC and result is
    // implicitly cast to T
    if (gamma_vec != nullptr && beta_vec != nullptr) {
      vec_t gamma_data = gamma_vec[i];
      if constexpr (!rms_norm) {
        vec_t beta_data = beta_vec[i];
#pragma unroll
        for (int ii = 0; ii < vec_size<T>; ii++) {
          out.val[ii] = static_cast<T_ACC>(gamma_data.val[ii]) *
                  (rstd_val * (static_cast<T_ACC>(data.val[ii]) - wd.mean)) +
              static_cast<T_ACC>(beta_data.val[ii]);
        }
      } else {
#pragma unroll
        for (int ii = 0; ii < vec_size<T>; ii++) {
          out.val[ii] = static_cast<T_ACC>(gamma_data.val[ii]) *
              (rstd_val * static_cast<T_ACC>(data.val[ii]));
        }
      }
    } else if (gamma_vec != nullptr) {
      vec_t gamma_data = gamma_vec[i];
#pragma unroll
      for (int ii = 0; ii < vec_size<T>; ii++) {
        if constexpr (!rms_norm) {
          out.val[ii] = static_cast<T_ACC>(gamma_data.val[ii]) *
              (rstd_val * (static_cast<T_ACC>(data.val[ii]) - wd.mean));
        } else {
          out.val[ii] = static_cast<T_ACC>(gamma_data.val[ii]) *
              (rstd_val * static_cast<T_ACC>(data.val[ii]));
        }
      }
    } else if (beta_vec != nullptr) {
      vec_t beta_data = beta_vec[i];
#pragma unroll
      for (int ii = 0; ii < vec_size<T>; ii++) {
        out.val[ii] =
            (rstd_val * (static_cast<T_ACC>(data.val[ii]) - wd.mean)) +
            static_cast<T_ACC>(beta_data.val[ii]);
      }
    } else {
#pragma unroll
      for (int ii = 0; ii < vec_size<T>; ii++) {
        if constexpr (!rms_norm) {
          out.val[ii] = rstd_val * (static_cast<T_ACC>(data.val[ii]) - wd.mean);
        } else {
          out.val[ii] = rstd_val * static_cast<T_ACC>(data.val[ii]);
        }
      }
    }
    Y_vec[i] = out;
  }
  if (thrx == 0) {
    if constexpr (!rms_norm) {
      mean[i1] = wd.mean;
    }
    rstd[i1] = rstd_val;
  }
}
// For short rows (N / vec_size < SIMD), a work-group of one sub-group
// normalizes ROWS_PER_WG rows, each owned by SIMD / ROWS_PER_WG contiguous
// lanes, so fewer lanes idle than with one row per work-group.
template <typename T, typename T_ACC, bool rms_norm, int ROWS_PER_WG>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::sub_group_size<SIMD>))
void vectorized_layer_norm_small_kernel_impl(
    const int N,
    const int64_t M,
    T_ACC eps,
    const T* RESTRICT X,
    const T* gamma,
    const T* beta,
    T_ACC* mean,
    T_ACC* rstd,
    T* Y) {
  static_assert(
      ROWS_PER_WG > 0 && ROWS_PER_WG <= SIMD &&
          (ROWS_PER_WG & (ROWS_PER_WG - 1)) == 0,
      "ROWS_PER_WG must be a power of two no larger than SIMD");
  static constexpr int kLanesPerRow = SIMD / ROWS_PER_WG;
  auto item_id = syclext::this_work_item::get_nd_item<1>();
  using vec_t = aligned_vector<T, vec_size<T>>;
  using acc_t = acc_type_device<T, kXPU>;
  auto sg = item_id.get_sub_group();
  const int lane_id = sg.get_local_linear_id();
  const int row_in_wg = lane_id / kLanesPerRow;
  const int lane_in_row = lane_id % kLanesPerRow;
  const int64_t row =
      static_cast<int64_t>(item_id.get_group(0)) * ROWS_PER_WG + row_in_wg;
  // Lanes of a row past M must still take part in the sub-group shuffles.
  const bool row_valid = row < M;
  const int n_vec_to_read = N / vec_size<T>;
  const vec_t* X_vec = reinterpret_cast<const vec_t*>(X + row * N);

  WelfordDataLN wd(0.f, 0.f, 0.f);
  if (row_valid) {
    // no tail, we check that N is multiple of vec_size
    for (int i = lane_in_row; i < n_vec_to_read; i += kLanesPerRow) {
      vec_t data = X_vec[i];
#pragma unroll
      for (int ii = 0; ii < vec_size<T>; ii++) {
        wd = WelfordOnlineSum<acc_t, rms_norm>(
            static_cast<acc_t>(data.val[ii]), wd);
      }
    }
  }

  // Reduce within each row's lane segment; the segment's first lane ends up
  // holding the row statistics and broadcasts them to the segment.
  for (int offset = kLanesPerRow >> 1; offset > 0; offset >>= 1) {
    WelfordDataLN wdB{
        sycl::shift_group_left(sg, wd.mean, offset),
        sycl::shift_group_left(sg, wd.sigma2, offset),
        sycl::shift_group_left(sg, wd.count, offset)};
    wd = WelfordCombine<rms_norm>(wd, wdB);
  }
  const int row_leader = row_in_wg * kLanesPerRow;
  const T_ACC mean_val = sycl::select_from_group(sg, wd.mean, row_leader);
  const T_ACC var_val =
      sycl::select_from_group(sg, wd.sigma2, row_leader) / float(N);
  const T_ACC rstd_val = c10::xpu::compat::rsqrt(var_val + eps);

  if (!row_valid) {
    return;
  }

  const vec_t* gamma_vec =
      (gamma != nullptr) ? reinterpret_cast<const vec_t*>(gamma) : nullptr;
  const vec_t* beta_vec =
      (beta != nullptr) ? reinterpret_cast<const vec_t*>(beta) : nullptr;
  vec_t* Y_vec = reinterpret_cast<vec_t*>(Y + row * N);

  for (int i = lane_in_row; i < n_vec_to_read; i += kLanesPerRow) {
    vec_t data = X_vec[i];
    vec_t gamma_data, beta_data;
    if (gamma_vec != nullptr) {
      gamma_data = gamma_vec[i];
    }
    if constexpr (!rms_norm) {
      if (beta_vec != nullptr) {
        beta_data = beta_vec[i];
      }
    }
    vec_t out;
    // Computation is performed in T_ACC, X is cast to T_ACC and result is
    // implicitly cast to T
#pragma unroll
    for (int ii = 0; ii < vec_size<T>; ii++) {
      T_ACC y = static_cast<T_ACC>(data.val[ii]);
      if constexpr (!rms_norm) {
        y -= mean_val;
      }
      y *= rstd_val;
      if (gamma_vec != nullptr) {
        y = static_cast<T_ACC>(gamma_data.val[ii]) * y;
      }
      if constexpr (!rms_norm) {
        if (beta_vec != nullptr) {
          y += static_cast<T_ACC>(beta_data.val[ii]);
        }
      }
      out.val[ii] = y;
    }
    Y_vec[i] = out;
  }
  if (lane_in_row == 0) {
    if constexpr (!rms_norm) {
      mean[row] = mean_val;
    }
    rstd[row] = rstd_val;
  }
}

int64_t layer_norm_wg_size_select(
    int64_t max_wg_size,
    const int64_t M,
    const int n) {
  // compute_stats tree-reduces subgroups by halving, so keep wg_size a power
  // of two even if the kernel max work-group size is not (e.g. 768).
  max_wg_size = last_pow2(max_wg_size);
  if (n >= max_wg_size)
    return max_wg_size;

  int64_t wg_size = max_wg_size;
  while (wg_size > n && wg_size > SIMD) {
    wg_size >>= 1;
  }

  // To reduce the barrier overhead during tree-reduce
  // with 4 subgroups per workgroup
  constexpr int64_t threads_per_wg = 4;
  constexpr int64_t preferred_wg_size = SIMD * threads_per_wg;

  // keep wg_size when n is not large enough to utilize preferred_wg_size
  if (wg_size <= preferred_wg_size)
    return wg_size;

  // (XeCore count * XVEs per XeCore) * XVE threads per XVE
  int64_t total_hw_threads = at::xpu::getDeviceHWThreads();
  // Only use preferred_wg_size when less than 50% HW threads would be left idle
  if (M * threads_per_wg > total_hw_threads / 2)
    return preferred_wg_size;

  return wg_size;
}

template <typename T, typename T_ACC, bool rms_norm, int ROWS_PER_WG>
void launch_vectorized_layer_norm_small_kernel(
    int N,
    int64_t M,
    T_ACC eps,
    const T* X_data,
    const T* gamma_data,
    const T* beta_data,
    T* Y_data,
    T_ACC* mean_data,
    T_ACC* rstd_data) {
  const int64_t num_wg = (M + ROWS_PER_WG - 1) / ROWS_PER_WG;
  sycl::range<1> local_range{size_t(SIMD)};
  sycl::range<1> global_range{size_t(num_wg) * SIMD};
  sycl_kernel_submit<
      vectorized_layer_norm_small_kernel_impl<T, T_ACC, rms_norm, ROWS_PER_WG>>(
      global_range,
      local_range,
      getCurrentXPUStream(),
      0,
      N,
      M,
      eps,
      X_data,
      gamma_data,
      beta_data,
      mean_data,
      rstd_data,
      Y_data);
}

template <typename T, typename T_ACC, bool rms_norm>
void launch_vectorized_layer_norm_kernel(
    int N,
    int64_t M,
    T_ACC eps,
    const T* X_data,
    const T* gamma_data,
    const T* beta_data,
    T* Y_data,
    T_ACC* mean_data,
    T_ACC* rstd_data) {
  const int n_vec = N / vec_size<T>;

  // (XeCore count * XVEs per XeCore) * XVE threads per XVE
  const int64_t total_hw_threads = at::xpu::getDeviceHWThreads();

  // `n_vec <= SIMD / 2` ensures `rows_per_wg >= 2` below, and
  // `M > total_hw_threads` keeps `rows_per_wg = 2` above the occupancy bound,
  // so each work-group of small kernel packs at least two rows.
  if (n_vec <= SIMD / 2 && M > total_hw_threads) {
    // Each work-group of small kernel contains only one sub-group.
    int lanes_per_row = 1;
    while (lanes_per_row < n_vec) {
      lanes_per_row <<= 1;
    }

    // Ensure that at least 50% XVE threads would not be left idle
    int rows_per_wg = SIMD / lanes_per_row;
    while (rows_per_wg > 2 &&
           (M + rows_per_wg - 1) / rows_per_wg <= total_hw_threads / 2) {
      rows_per_wg >>= 1;
    }

#define LAUNCH_SMALL(ROWS)                                               \
  case ROWS:                                                             \
    launch_vectorized_layer_norm_small_kernel<T, T_ACC, rms_norm, ROWS>( \
        N,                                                               \
        M,                                                               \
        eps,                                                             \
        X_data,                                                          \
        gamma_data,                                                      \
        beta_data,                                                       \
        Y_data,                                                          \
        mean_data,                                                       \
        rstd_data);                                                      \
    return;

    switch (rows_per_wg) {
      LAUNCH_SMALL(32)
      LAUNCH_SMALL(16)
      LAUNCH_SMALL(8)
      LAUNCH_SMALL(4)
      LAUNCH_SMALL(2)
      default:
        TORCH_INTERNAL_ASSERT(false, "unexpected rows_per_wg ", rows_per_wg);
    }
#undef LAUNCH_SMALL
  }
  constexpr auto* kptr = vectorized_layer_norm_kernel_impl<T, T_ACC, rms_norm>;
  auto wg_size = layer_norm_wg_size_select(
      at::xpu::getKernelMaxWorkGroupSize<kptr>(), M, N / vec_size<T>);
  sycl::range<2> local_range{size_t(wg_size / SIMD), SIMD};
  sycl::range<2> global_range(size_t(wg_size / SIMD), M * SIMD);
  auto queue = getCurrentXPUStream();

  const int64_t num_sg = wg_size / SIMD;
  const size_t buf_size = (num_sg == SIMD) ? num_sg * 3 : num_sg * 2;
  size_t slm_sz = sizeof(T_ACC) * buf_size;

  sycl_kernel_submit<kptr>(
      global_range,
      local_range,
      queue,
      slm_sz,
      N,
      eps,
      X_data,
      gamma_data,
      beta_data,
      mean_data,
      rstd_data,
      Y_data);
}

template <typename T, typename T_ACC, bool rms_norm = false>
void do_layer_norm_kernel(
    const Tensor& X,
    const Tensor& gamma,
    const Tensor& beta,
    int64_t M,
    int64_t N,
    T_ACC eps,
    Tensor* Y,
    Tensor* mean,
    Tensor* rstd) {
  const T* X_data = X.const_data_ptr<T>();
  const T* gamma_data = gamma.defined() ? gamma.const_data_ptr<T>() : nullptr;
  const T* beta_data = beta.defined() ? beta.const_data_ptr<T>() : nullptr;
  T* Y_data = Y->data_ptr<T>();
  T_ACC* mean_data = nullptr;
  if constexpr (!rms_norm) {
    mean_data = mean->data_ptr<T_ACC>();
  }
  T_ACC* rstd_data = rstd->data_ptr<T_ACC>();

  constexpr int num_vec_elems = vec_size<T>;
  constexpr int alignment = num_vec_elems * sizeof(T);
  bool can_vec_X = can_vectorize(X_data, alignment);
  bool can_vec_Y = can_vectorize(Y_data, alignment);
  bool can_vec_gamma =
      gamma.defined() ? can_vectorize(gamma_data, alignment) : true;
  bool can_vec_beta =
      beta.defined() ? can_vectorize(beta_data, alignment) : true;

  if ((std::is_same_v<T, float> || std::is_same_v<T, at::Half> ||
       std::is_same_v<T, at::BFloat16>)&&N <=
          static_cast<int64_t>(1ULL << std::numeric_limits<float>::digits) &&
      N % num_vec_elems == 0 && can_vec_X && can_vec_Y && can_vec_gamma &&
      can_vec_beta) {
    launch_vectorized_layer_norm_kernel<T, T_ACC, rms_norm>(
        static_cast<int>(N),
        M,
        eps,
        X_data,
        gamma_data,
        beta_data,
        Y_data,
        mean_data,
        rstd_data);
  } else {
    launch_layer_norm_rowwise_moments_kernel<T, T_ACC, rms_norm>(
        N, M, eps, X_data, mean_data, rstd_data);
    launch_layer_norm_forward_kernel<T, T_ACC, rms_norm>(
        N, M, X_data, mean_data, rstd_data, gamma_data, beta_data, Y_data);
  }
}

// Flatten the leading dimensions only when advancing one logical row
// always advances by the same physical pitch.
static bool has_regular_rows(const Tensor& x, int64_t rows) {
  const int64_t pitch = x.stride(-2);
  if (x.stride(-1) != 1 || pitch % 8 || pitch < x.size(-1) ||
      pitch > std::numeric_limits<int64_t>::max() / rows) {
    return false;
  }
  int64_t stride = pitch;
  for (int64_t i = x.dim() - 3; i >= 0; --i) {
    stride *= x.size(i + 1);
    if (x.size(i) > 1 && x.stride(i) != stride) {
      return false;
    }
  }
  return true;
}

bool try_cached_layer_norm(
    const Tensor& input,
    const Tensor& weight,
    const Tensor& bias,
    int64_t M,
    int64_t N,
    double eps,
    Tensor& y,
    Tensor& mean,
    Tensor& rstd) {
  using row_norm::Layout;
  const auto dtype = input.scalar_type();
  if (M == 0 || N == 0 || N > 4096 || N % 8 || input.dim() < 2 ||
      (dtype != kHalf && dtype != kBFloat16) || !weight.defined() ||
      !bias.defined() || weight.scalar_type() != dtype ||
      bias.scalar_type() != dtype || !weight.is_contiguous() ||
      !bias.is_contiguous() || !row_norm::aligned(input) ||
      !row_norm::aligned(weight) || !row_norm::aligned(bias) ||
      at::xpu::getDeviceMaxSubGroupSize() != 32) {
    return false;
  }
  const bool transposed = input.dim() == 3 && N <= 32 && input.stride(1) == 1 &&
      input.stride(2) == input.size(1) && input.stride(0) == input.size(1) * N;
  if (!transposed && !has_regular_rows(input, M)) {
    return false;
  }

  y = at::empty(input.sizes(), input.options());
  auto shape = input.sizes().vec();
  shape.back() = 1;
  mean = at::empty(shape, input.options().dtype(kFloat));
  rstd = at::empty(shape, input.options().dtype(kFloat));

  auto run = [&]<typename T>() {
    auto launch = [&]<int K, int L, Layout layout = Layout::RowMajor>() {
      row_norm::launch<T, K, L, layout>(
          input, weight, bias, y, mean, rstd, M, N / 8, eps);
    };
    // Prefer a subgroup reduction for small batches. Larger batches
    // benefit from the lower register pressure of one vector per lane.
    if (transposed) {
      launch.template operator()<1, 4, Layout::Transposed>();
    } else if (N <= 64) {
      launch.template operator()<1, 8>();
    } else if (N <= 128) {
      launch.template operator()<1, 16>();
    } else if (M <= 4096 && N <= 256) {
      launch.template operator()<1, 32>();
    } else if (N > 256 && N < 512) {
      launch.template operator()<2, 32>();
    } else if (M <= 4096 && N <= 1024) {
      launch.template operator()<4, 32>();
    } else if (M <= 4096) {
      launch.template operator()<2, 0>();
    } else {
      launch.template operator()<1, 0>();
    }
  };
  if (dtype == kHalf) {
    run.template operator()<at::Half>();
  } else {
    run.template operator()<at::BFloat16>();
  }
  return true;
}

// Each work-item loads vec contiguous columns per row; a work-group covers
// rows_per_iter * (lanes_n * vec) elements per iteration, so each sub-group
// reads SIMD / lanes_n rows.
template <
    typename scalar_t,
    typename accscalar_t,
    typename mean_t,
    typename weight_t,
    int vec,
    bool have_gamma = true,
    bool have_beta = true,
    bool rms_norm = false>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<2>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::sub_group_size<SIMD>))
void gamma_beta_reduce_kernel_impl(
    const mean_t* mean_data,
    const mean_t* var_data,
    const scalar_t* dY_data,
    const scalar_t* X_data,
    accscalar_t* dg_data,
    accscalar_t* db_data,
    int num_tile_m,
    int num_tile_n,
    int64_t tile_size_m,
    int lanes_n,
    int rows_per_iter,
    int64_t M,
    int64_t N) {
  auto item = syclext::this_work_item::get_nd_item<2>();

  accscalar_t* lsm =
      reinterpret_cast<accscalar_t*>(syclexp::get_work_group_scratch_memory());
  size_t local_sum_beta_size = rows_per_iter * lanes_n * vec;
  accscalar_t* local_sum_beta = lsm;
  accscalar_t* local_sum_gamma = local_sum_beta + local_sum_beta_size;

  using vec_t = aligned_vector<scalar_t, vec>;
  const int local_m = item.get_local_id(0);
  const int local_n = item.get_local_id(1);
  const int lid = item.get_local_linear_id();
  const int wg_size = item.get_local_range().size();
  const int tile_size_n = lanes_n * vec;
  // N is a multiple of vec whenever vec > 1.
  const int64_t n_vec = N / vec;
  for (int64_t tile_id = item.get_group(0);
       tile_id < int64_t(num_tile_m) * num_tile_n;
       tile_id += item.get_group_range(0)) {
    const int64_t tile_id_m = tile_id / num_tile_n;
    const int tile_id_n = tile_id % num_tile_n;
    const int64_t col_vec = int64_t(tile_id_n) * lanes_n + local_n;
    accscalar_t sum_gamma[vec] = {};
    accscalar_t sum_beta[vec] = {};
    if (col_vec < n_vec) {
      const int64_t row_end =
          std::min<int64_t>(M, (tile_id_m + 1) * tile_size_m);
      for (int64_t row = tile_id_m * tile_size_m + local_m; row < row_end;
           row += rows_per_iter) {
        const int64_t offset = row * n_vec + col_vec;
        const vec_t dy = reinterpret_cast<const vec_t*>(dY_data)[offset];
        vec_t x;
        accscalar_t mean_val = accscalar_t(0);
        accscalar_t rstd_val = accscalar_t(0);
        if constexpr (have_gamma) {
          x = reinterpret_cast<const vec_t*>(X_data)[offset];
          if constexpr (!rms_norm) {
            mean_val = static_cast<accscalar_t>(mean_data[row]);
          }
          rstd_val = static_cast<accscalar_t>(var_data[row]);
        }
#pragma unroll
        for (int v = 0; v < vec; ++v) {
          const accscalar_t dy_val = static_cast<accscalar_t>(dy[v]);
          if constexpr (have_beta && !rms_norm) {
            sum_beta[v] += dy_val;
          }
          if constexpr (have_gamma) {
            sum_gamma[v] +=
                dy_val * (static_cast<accscalar_t>(x[v]) - mean_val) * rstd_val;
          }
        }
      }
    }

    // [rows_per_iter][vec][lanes_n]: lanes stay contiguous for each v.
#pragma unroll
    for (int v = 0; v < vec; ++v) {
      const int idx = (local_m * vec + v) * lanes_n + local_n;
      if constexpr (have_beta && !rms_norm) {
        local_sum_beta[idx] = sum_beta[v];
      }
      if constexpr (have_gamma) {
        local_sum_gamma[idx] = sum_gamma[v];
      }
    }
    sycl::group_barrier(item.get_group());
    for (int c = lid; c < tile_size_n; c += wg_size) {
      const int ln = c / vec;
      const int v = c % vec;
      const int64_t col = (int64_t(tile_id_n) * lanes_n + ln) * vec + v;
      if (col < N) {
        accscalar_t out_beta = accscalar_t(0);
        accscalar_t out_gamma = accscalar_t(0);
        for (int r = 0; r < rows_per_iter; ++r) {
          const int idx = (r * vec + v) * lanes_n + ln;
          if constexpr (have_beta && !rms_norm) {
            out_beta += local_sum_beta[idx];
          }
          if constexpr (have_gamma) {
            out_gamma += local_sum_gamma[idx];
          }
        }
        if constexpr (have_beta && !rms_norm) {
          db_data[tile_id_m * N + col] = out_beta;
        }
        if constexpr (have_gamma) {
          dg_data[tile_id_m * N + col] = out_gamma;
        }
      }
    }
    // SLM must be fully read before the next tile overwrites it.
    sycl::group_barrier(item.get_group());
  }
}

// Row strands per column: each work-item sums ceil(num_rows / 8) partials.
constexpr int kGammaBetaFinalizeRows = 8;
// One sub-group reads one contiguous row segment of the partials.
constexpr int kGammaBetaFinalizeCols = SIMD;

// Sums the [num_rows, N] per-tile partials of GammaBetaReduceFunctor into
// dgamma / dbeta; a null pointer skips that gradient.
template <typename accscalar_t, typename weight_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<2>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::sub_group_size<SIMD>))
void gamma_beta_finalize_kernel(
    const accscalar_t* dg_blocks,
    const accscalar_t* db_blocks,
    weight_t* dg_out,
    weight_t* db_out,
    int64_t num_rows,
    int64_t N) {
  constexpr int kRows = kGammaBetaFinalizeRows;
  constexpr int kCols = kGammaBetaFinalizeCols;
  auto item = syclext::this_work_item::get_nd_item<2>();
  syclexp::work_group_static<accscalar_t[kRows * kCols]> local_gamma;
  syclexp::work_group_static<accscalar_t[kRows * kCols]> local_beta;

  const int local_m = item.get_local_id(0);
  const int local_n = item.get_local_id(1);
  const int64_t col = item.get_group(1) * kCols + local_n;
  accscalar_t sum_gamma = accscalar_t(0);
  accscalar_t sum_beta = accscalar_t(0);

  if (col < N) {
    for (int64_t r = local_m; r < num_rows; r += kRows) {
      if (dg_blocks != nullptr) {
        sum_gamma += dg_blocks[r * N + col];
      }
      if (db_blocks != nullptr) {
        sum_beta += db_blocks[r * N + col];
      }
    }
  }

  local_gamma[local_m * kCols + local_n] = sum_gamma;
  local_beta[local_m * kCols + local_n] = sum_beta;

  sycl::group_barrier(item.get_group());

  if (local_m == 0 && col < N) {
    for (int i = 1; i < kRows; ++i) {
      sum_gamma += local_gamma[i * kCols + local_n];
      sum_beta += local_beta[i * kCols + local_n];
    }
    if (dg_out != nullptr) {
      dg_out[col] = static_cast<weight_t>(sum_gamma);
    }
    if (db_out != nullptr) {
      db_out[col] = static_cast<weight_t>(sum_beta);
    }
  }
}

template <
    typename scalar_t,
    typename accscalar_t,
    typename mean_t,
    typename weight_t,
    int vec_size,
    bool rms_norm>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<3>))
void gamma_beta_backward_simple_kernel_impl(
    const mean_t* mean_data,
    const mean_t* var_data,
    NormConfig cfg,
    const scalar_t* dY_data,
    const scalar_t* X_data,
    weight_t* dg_data,
    weight_t* db_data) {
  using vec_t = at::native::memory::aligned_vector<scalar_t, vec_size>;
  using weight_vec_t = at::native::memory::aligned_vector<weight_t, vec_size>;
  auto item_id = syclext::this_work_item::get_nd_item<3>();

  accscalar_t* lsm =
      reinterpret_cast<accscalar_t*>(syclexp::get_work_group_scratch_memory());

  size_t local_sum1_size = cfg.block_row * cfg.workgroup_size * vec_size;

  accscalar_t* local_sum1 = lsm;
  accscalar_t* local_sum2 = local_sum1 + local_sum1_size;

  auto local_row_id = item_id.get_local_id(1);
  auto local_col_id = item_id.get_local_id(2);
  auto group_id = item_id.get_group(0);

  accscalar_t dg_sum1[vec_size], db_sum1[vec_size];
#pragma unroll(vec_size)
  for (int v = 0; v < vec_size; ++v) {
    dg_sum1[v] = 0;
    if constexpr (!rms_norm) {
      db_sum1[v] = 0;
    }
  }

  for (int row_id = local_row_id; row_id < cfg.batch_size;
       row_id += cfg.block_row) {
    accscalar_t mean_val = accscalar_t(0);
    if constexpr (!rms_norm) {
      mean_val = mean_data[row_id];
    }
    accscalar_t rstd_val = var_data[row_id];
    auto plane_offset =
        (group_id * cfg.workgroup_size + local_col_id) * vec_size;
    if (plane_offset < cfg.problem_size) {
      auto offset = row_id * cfg.problem_size + plane_offset;
      vec_t X_val = *(reinterpret_cast<const vec_t*>(X_data + offset));
      vec_t dY_val = *(reinterpret_cast<const vec_t*>(dY_data + offset));
#pragma unroll(vec_size)
      for (int v = 0; v < vec_size; ++v) {
        if constexpr (!rms_norm) {
          dg_sum1[v] += (dg_data == nullptr)
              ? accscalar_t(0)
              : static_cast<accscalar_t>(dY_val[v]) *
                  (static_cast<accscalar_t>(X_val[v]) - mean_val) * rstd_val;
        } else {
          dg_sum1[v] += (dg_data == nullptr)
              ? accscalar_t(0)
              : static_cast<accscalar_t>(dY_val[v]) *
                  (static_cast<accscalar_t>(X_val[v])) * rstd_val;
        }
        if constexpr (!rms_norm) {
          db_sum1[v] += (db_data == nullptr)
              ? accscalar_t(0)
              : static_cast<accscalar_t>(dY_val[v]);
        }
      }
    }
  }

  if (cfg.block_row > 1) {
    norm_group_reduce_row<vec_size, accscalar_t, rms_norm>(
        item_id,
        dg_sum1,
        db_sum1,
        local_sum1,
        local_sum2,
        cfg.block_row,
        cfg.workgroup_size,
        [](accscalar_t a, accscalar_t b) { return a + b; });
  }

  if (local_row_id == 0) {
    auto plane_offset =
        (group_id * cfg.workgroup_size + local_col_id) * vec_size;
    if (plane_offset < cfg.problem_size) {
      weight_vec_t dg_val, db_val;
      if (cfg.block_row > 1) {
#pragma unroll(vec_size)
        for (int v = 0; v < vec_size; ++v) {
          dg_val[v] =
              static_cast<weight_t>(local_sum1[local_col_id * vec_size + v]);
          if constexpr (!rms_norm) {
            db_val[v] =
                static_cast<weight_t>(local_sum2[local_col_id * vec_size + v]);
          }
        }
      } else {
#pragma unroll(vec_size)
        for (int v = 0; v < vec_size; ++v) {
          dg_val[v] = static_cast<weight_t>(dg_sum1[v]);
          if constexpr (!rms_norm) {
            db_val[v] = static_cast<weight_t>(db_sum1[v]);
          }
        }
      }
      if (dg_data != nullptr) {
        *(reinterpret_cast<weight_vec_t*>(dg_data + plane_offset)) = dg_val;
      }
      if constexpr (!rms_norm) {
        if (db_data != nullptr) {
          *(reinterpret_cast<weight_vec_t*>(db_data + plane_offset)) = db_val;
        }
      }
    }
  }
}

template <
    typename scalar_t,
    typename accscalar_t,
    typename mean_t,
    typename weight_t,
    int vec_size,
    bool rms_norm>
void vec_gamma_beta_bwd_simple_kernel(
    const Tensor& dY,
    const Tensor& X,
    const mean_t* mean_data,
    const mean_t* var_data,
    Tensor* dgamma,
    Tensor* dbeta,
    NormConfig& cfg) {
  const scalar_t* dY_data = dY.const_data_ptr<scalar_t>();
  const scalar_t* X_data = X.const_data_ptr<scalar_t>();
  weight_t* dg_data =
      dgamma->defined() ? dgamma->data_ptr<weight_t>() : nullptr;
  weight_t* db_data = dbeta->defined() ? dbeta->data_ptr<weight_t>() : nullptr;

  sycl::range<3> local_range{
      1, (size_t)cfg.block_row, (size_t)cfg.workgroup_size};
  sycl::range<3> global_range{
      (size_t)cfg.workgroup_num,
      (size_t)cfg.block_row,
      (size_t)cfg.workgroup_size};
  size_t lsm_size =
      2 * cfg.block_row * cfg.workgroup_size * vec_size * sizeof(accscalar_t);

  sycl_kernel_submit<gamma_beta_backward_simple_kernel_impl<
      scalar_t,
      accscalar_t,
      mean_t,
      weight_t,
      vec_size,
      rms_norm>>(
      global_range,
      local_range,
      getCurrentXPUStream(),
      lsm_size,
      mean_data,
      var_data,
      cfg,
      dY_data,
      X_data,
      dg_data,
      db_data);
}

template <
    typename scalar_t,
    typename accscalar_t,
    typename mean_t,
    typename weight_t,
    bool rms_norm>
void gamma_beta_bwd_simple_kernel(
    const Tensor& dY,
    const Tensor& X,
    const mean_t* mean_data,
    const mean_t* var_data,
    Tensor* dgamma,
    Tensor* dbeta,
    NormConfig& config) {
#define VECTORIZE_KERNEL(vec_size)                                  \
  vec_gamma_beta_bwd_simple_kernel<                                 \
      scalar_t,                                                     \
      accscalar_t,                                                  \
      mean_t,                                                       \
      weight_t,                                                     \
      vec_size,                                                     \
      rms_norm>(dY, X, mean_data, var_data, dgamma, dbeta, config); \
  break;

  switch (config.max_vec_size) {
    case 8: {
      VECTORIZE_KERNEL(8);
    }
    case 4: {
      VECTORIZE_KERNEL(4);
    }
    case 2: {
      VECTORIZE_KERNEL(2);
    }
    case 1: {
      VECTORIZE_KERNEL(1);
    }
  }
#undef VECTORIZE_KERNEL
}

struct LayerNormBwdTileConfig {
  // Work-items along N per row, each loading vec contiguous columns.
  int lanes_n;
  // Rows a work-group covers per loop iteration.
  int rows_per_iter;
  int64_t tile_size_m;
  int num_tile_m;
  int num_tile_n;
  int num_wg;
  // Useful vectors over vector capacity across all waves of the persistent
  // reduce kernel.
  float eff_occupancy;
};

constexpr int64_t kMaxTileSizeM = 1024;
constexpr int64_t kMinTileSizeM = 32;
constexpr float kMinEffOccupancy = 0.8f;

// Tiles along M by powers of two; along N a tile is one row segment of
// lanes_n * vec columns. Picks the tile_size_m with the highest effective
// occupancy, i.e. useful vectors over vector capacity across all waves, so
// work-items on rows past M or columns past N in tail tiles count as idle.
inline LayerNormBwdTileConfig layer_norm_bwd_tile_config_select(
    int64_t M,
    int64_t N,
    int vec,
    int wg_size,
    int64_t thread_slots,
    int64_t xe_core_count,
    int acc_size) {
  const int64_t n_vec = (N + vec - 1) / vec;
  int lanes_n = 1;
  while (lanes_n < n_vec && lanes_n < SIMD) {
    lanes_n <<= 1;
  }
  const int rows_per_iter = wg_size / lanes_n;
  const int num_tile_n = (n_vec + lanes_n - 1) / lanes_n;
  const int sg_per_wg = wg_size / SIMD;
  const int64_t slm_per_xe_core = at::xpu::getDeviceLocalMemSize();
  const int64_t slm_per_wg = 2 * wg_size * vec * acc_size;
  const int64_t max_num_wg = std::max<int64_t>(
      std::min(
          thread_slots / sg_per_wg,
          xe_core_count * (slm_per_xe_core / slm_per_wg)),
      1);

  // Search tile_size_m by powers of two.
  // TODO: refine the strategy for selecting tile_size_m after subsequent
  // optimization.
  int64_t best_tile_size_m = 0;
  float best_eff_occupancy = 0.f;
  for (int64_t tile_size_m = std::max<int64_t>(kMaxTileSizeM, rows_per_iter);
       tile_size_m >= std::max<int64_t>(kMinTileSizeM, rows_per_iter);
       tile_size_m /= 2) {
    const int64_t num_tile_m = (M + tile_size_m - 1) / tile_size_m;
    const int64_t num_tiles = num_tile_m * num_tile_n;
    const int64_t waves = (num_tiles + max_num_wg - 1) / max_num_wg;
    const int64_t vectors_per_work_item = tile_size_m / rows_per_iter;
    const float eff_occupancy = float(M * n_vec) /
        (waves * thread_slots * SIMD * vectors_per_work_item);
    // Strict '>' keeps the larger tile on ties: fewer partial rows to sum.
    if (eff_occupancy > best_eff_occupancy) {
      best_tile_size_m = tile_size_m;
      best_eff_occupancy = eff_occupancy;
    }
    if (waves > 1 && best_eff_occupancy > kMinEffOccupancy) {
      break;
    }
  }
  const int64_t num_tile_m = (M + best_tile_size_m - 1) / best_tile_size_m;
  const int64_t num_wg = std::min(num_tile_m * num_tile_n, max_num_wg);
  return {
      lanes_n,
      rows_per_iter,
      best_tile_size_m,
      static_cast<int>(num_tile_m),
      num_tile_n,
      static_cast<int>(num_wg),
      best_eff_occupancy};
}

template <
    typename scalar_t,
    typename accscalar_t,
    typename mean_t,
    typename weight_t,
    int vec,
    bool have_gamma,
    bool have_beta,
    bool rms_norm>
void launch_gamma_beta_reduce_kernel_impl(
    const LayerNormBwdTileConfig& cfg,
    const mean_t* mean_data,
    const mean_t* var_data,
    const scalar_t* dY_data,
    const scalar_t* X_data,
    accscalar_t* dg_block_data,
    accscalar_t* db_block_data,
    int64_t M,
    int64_t N) {
  constexpr auto kptr = gamma_beta_reduce_kernel_impl<
      scalar_t,
      accscalar_t,
      mean_t,
      weight_t,
      vec,
      have_gamma,
      have_beta,
      rms_norm>;
  const sycl::range<2> local_range{
      size_t(cfg.rows_per_iter), size_t(cfg.lanes_n)};
  const sycl::range<2> global_range{
      size_t(cfg.num_wg) * cfg.rows_per_iter, size_t(cfg.lanes_n)};
  const size_t lsm_size =
      2 * cfg.rows_per_iter * cfg.lanes_n * vec * sizeof(accscalar_t);

  sycl_kernel_submit<kptr>(
      global_range,
      local_range,
      getCurrentXPUStream(),
      lsm_size,
      mean_data,
      var_data,
      dY_data,
      X_data,
      dg_block_data,
      db_block_data,
      cfg.num_tile_m,
      cfg.num_tile_n,
      cfg.tile_size_m,
      cfg.lanes_n,
      cfg.rows_per_iter,
      M,
      N);
}

template <
    typename scalar_t,
    typename accscalar_t,
    typename mean_t,
    typename weight_t,
    bool have_gamma,
    bool have_beta,
    bool rms_norm>
void launch_gamma_beta_reduce_kernel(
    const LayerNormBwdTileConfig& cfg,
    int vec,
    const mean_t* mean_data,
    const mean_t* var_data,
    const scalar_t* dY_data,
    const scalar_t* X_data,
    accscalar_t* dg_block_data,
    accscalar_t* db_block_data,
    int64_t M,
    int64_t N) {
  if (vec == vec_size<scalar_t>) {
    launch_gamma_beta_reduce_kernel_impl<
        scalar_t,
        accscalar_t,
        mean_t,
        weight_t,
        vec_size<scalar_t>,
        have_gamma,
        have_beta,
        rms_norm>(
        cfg,
        mean_data,
        var_data,
        dY_data,
        X_data,
        dg_block_data,
        db_block_data,
        M,
        N);
  } else {
    launch_gamma_beta_reduce_kernel_impl<
        scalar_t,
        accscalar_t,
        mean_t,
        weight_t,
        1,
        have_gamma,
        have_beta,
        rms_norm>(
        cfg,
        mean_data,
        var_data,
        dY_data,
        X_data,
        dg_block_data,
        db_block_data,
        M,
        N);
  }
}

// TODO: Determine the optimal maximum N for fused layer norm backward kernel.
constexpr int kLayerNormBwdFusedMaxN = 1024;
// Rows per inner dgamma / dbeta partial for bounding accumulation chains.
constexpr int kLayerNormBwdFusedRowsPerFold = 16;

// dX and per-work-group dgamma / dbeta partials from a single read of x and dY.
// Each lane holds one vector of a row in registers; a row spans kLanesInSg
// lanes, or lanes_per_row / SIMD whole sub-groups when it is wider than SIMD.
// Work-groups are persistent and stride over rows; the [num_wg, N] partials
// are summed by gamma_beta_finalize_kernel.
template <
    typename scalar_t,
    typename mean_t,
    typename weight_t,
    typename accscalar_t,
    int kLanesInSg,
    bool rms_norm>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::sub_group_size<SIMD>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((intelex::grf_size<256>))
void layer_norm_bwd_fused_kernel(
    const scalar_t* X,
    const scalar_t* dY,
    const mean_t* mean,
    const mean_t* rstd,
    const weight_t* gamma,
    scalar_t* dX,
    accscalar_t* dg_partials,
    accscalar_t* db_partials,
    int64_t M,
    int N,
    int lanes_per_row) {
  constexpr int kVec = vec_size<scalar_t>;
  using vec_t = aligned_vector<scalar_t, kVec>;
  using weight_vec_t = aligned_vector<weight_t, kVec>;
  auto item = syclext::this_work_item::get_nd_item<1>();
  auto sg = item.get_sub_group();
  const int wg_size = item.get_local_range(0);
  const int lid = item.get_local_id(0);
  const int lane_in_row = lid % lanes_per_row;
  const int rows_per_wg = wg_size / lanes_per_row;
  const int sgs_per_row = lanes_per_row / kLanesInSg;
  const int sg_per_wg = wg_size / SIMD;
  const int sg_id = lid / SIMD;
  const int n_vec = N / kVec;
  const bool col_valid = lane_in_row < n_vec;
  const accscalar_t inv_n = accscalar_t(1) / N;

  // [kVec][wg_size] dgamma then dbeta slots; the row loop borrows the front
  // for double-buffered per-sub-group row sums when sgs_per_row > 1.
  auto* local_dg =
      static_cast<accscalar_t*>(syclexp::get_work_group_scratch_memory());
  auto* local_db = local_dg + kVec * wg_size;

  accscalar_t gamma_val[kVec];
  weight_vec_t gamma_vec{};
  if (gamma != nullptr && col_valid) {
    gamma_vec = reinterpret_cast<const weight_vec_t*>(gamma)[lane_in_row];
  }
#pragma unroll
  for (int v = 0; v < kVec; ++v) {
    gamma_val[v] = gamma != nullptr ? static_cast<accscalar_t>(gamma_vec[v])
                                    : accscalar_t(1);
  }

  accscalar_t dg_sum[kVec] = {};
  accscalar_t db_sum[kVec] = {};
  accscalar_t dg_part[kVec] = {};
  accscalar_t db_part[kVec] = {};
  int rows_in_part = 0;
  auto fold_partials = [&]() {
#pragma unroll
    for (int v = 0; v < kVec; ++v) {
      dg_sum[v] += dg_part[v];
      dg_part[v] = accscalar_t(0);
      if constexpr (!rms_norm) {
        db_sum[v] += db_part[v];
        db_part[v] = accscalar_t(0);
      }
    }
  };
  struct RowData {
    vec_t x;
    vec_t dy;
    accscalar_t mean;
    accscalar_t rstd;
  };
  const int row_in_wg = lid / lanes_per_row;
  auto load_row = [&](int64_t row_base) {
    RowData d{};
    const int64_t row = row_base + row_in_wg;
    if (row < M && col_valid) {
      const int64_t offset = row * n_vec + lane_in_row;
      d.x = reinterpret_cast<const vec_t*>(X)[offset];
      d.dy = reinterpret_cast<const vec_t*>(dY)[offset];
      if constexpr (!rms_norm) {
        d.mean = static_cast<accscalar_t>(mean[row]);
      }
      d.rstd = static_cast<accscalar_t>(rstd[row]);
    }
    return d;
  };

  const int64_t row_stride = int64_t(item.get_group_range(0)) * rows_per_wg;
  int64_t row_base = int64_t(item.get_group(0)) * rows_per_wg;
  RowData next = load_row(row_base);
  int parity = 0;
  // row_base is uniform per work-group, so every lane reaches the shuffles and
  // barriers.
  for (; row_base < M; row_base += row_stride, parity ^= 1) {
    const RowData cur = next;
    if (row_base + row_stride < M) {
      next = load_row(row_base + row_stride);
    }
    const int64_t row = row_base + row_in_wg;
    const bool valid = row < M && col_valid;
    const int64_t offset = row * n_vec + lane_in_row;
    const accscalar_t mean_val = cur.mean;
    const accscalar_t rstd_val = cur.rstd;

    accscalar_t x_hat[kVec];
    accscalar_t g_dy[kVec];
    accscalar_t sum1 = accscalar_t(0);
    accscalar_t sum2 = accscalar_t(0);
#pragma unroll
    for (int v = 0; v < kVec; ++v) {
      const accscalar_t dy = static_cast<accscalar_t>(cur.dy[v]);
      x_hat[v] = (static_cast<accscalar_t>(cur.x[v]) - mean_val) * rstd_val;
      g_dy[v] = dy * gamma_val[v];
      sum2 += g_dy[v] * x_hat[v];
      dg_part[v] += dy * x_hat[v];
      if constexpr (!rms_norm) {
        sum1 += g_dy[v];
        db_part[v] += dy;
      }
    }
    if (++rows_in_part == kLayerNormBwdFusedRowsPerFold) {
      fold_partials();
      rows_in_part = 0;
    }
#pragma unroll
    for (int mask = 1; mask < kLanesInSg; mask <<= 1) {
      if constexpr (!rms_norm) {
        sum1 += sycl::permute_group_by_xor(sg, sum1, mask);
      }
      sum2 += sycl::permute_group_by_xor(sg, sum2, mask);
    }
    if (sgs_per_row > 1) {
      accscalar_t* row_sums = local_dg + parity * 2 * sg_per_wg;
      if (sg.get_local_linear_id() == 0) {
        if constexpr (!rms_norm) {
          row_sums[sg_id] = sum1;
        }
        row_sums[sg_per_wg + sg_id] = sum2;
      }
      sycl::group_barrier(item.get_group());
      const int first_sg = sg_id / sgs_per_row * sgs_per_row;
      sum1 = accscalar_t(0);
      sum2 = accscalar_t(0);
      for (int s = first_sg; s < first_sg + sgs_per_row; ++s) {
        if constexpr (!rms_norm) {
          sum1 += row_sums[s];
        }
        sum2 += row_sums[sg_per_wg + s];
      }
    }

    if (valid) {
      const accscalar_t mean_g_dy = rms_norm ? accscalar_t(0) : sum1 * inv_n;
      const accscalar_t mean_g_dy_x_hat = sum2 * inv_n;
      vec_t dx_vec;
#pragma unroll
      for (int v = 0; v < kVec; ++v) {
        dx_vec[v] = static_cast<scalar_t>(
            (g_dy[v] - mean_g_dy - x_hat[v] * mean_g_dy_x_hat) * rstd_val);
      }
      reinterpret_cast<vec_t*>(dX)[offset] = dx_vec;
    }
  }
  fold_partials();

  // Rows are summed through SLM: cross-lane shuffles of kVec values lower to
  // slow indirect register moves.
  if (sgs_per_row > 1) {
    sycl::group_barrier(item.get_group());
  }
#pragma unroll
  for (int v = 0; v < kVec; ++v) {
    local_dg[v * wg_size + lid] = dg_sum[v];
    if constexpr (!rms_norm) {
      local_db[v * wg_size + lid] = db_sum[v];
    }
  }
  sycl::group_barrier(item.get_group());

  // Column slot c = v * lanes_per_row + lane holds output column
  // lane * kVec + v; slot (v, row, lane) is at v * wg_size + row *
  // lanes_per_row + lane.
  const int num_cols = lanes_per_row * kVec;
  const int64_t out_row = int64_t(item.get_group(0)) * N;
  if (num_cols >= wg_size) {
    for (int c = lid; c < num_cols; c += wg_size) {
      const int lane = c % lanes_per_row;
      const int base = c / lanes_per_row * wg_size + lane;
      accscalar_t dg = accscalar_t(0);
      accscalar_t db = accscalar_t(0);
      for (int r = 0; r < rows_per_wg; ++r) {
        dg += local_dg[base + r * lanes_per_row];
        if constexpr (!rms_norm) {
          db += local_db[base + r * lanes_per_row];
        }
      }
      const int n = lane * kVec + c / lanes_per_row;
      if (n < N) {
        if (dg_partials != nullptr) {
          dg_partials[out_row + n] = dg;
        }
        if constexpr (!rms_norm) {
          if (db_partials != nullptr) {
            db_partials[out_row + n] = db;
          }
        }
      }
    }
  } else {
    // threads_per_col threads split the rows of each slot, then one sums them.
    const int threads_per_col = wg_size / num_cols;
    const int c = lid % num_cols;
    const int base = c / lanes_per_row * wg_size + c % lanes_per_row;
    accscalar_t dg = accscalar_t(0);
    accscalar_t db = accscalar_t(0);
    for (int r = lid / num_cols; r < rows_per_wg; r += threads_per_col) {
      dg += local_dg[base + r * lanes_per_row];
      if constexpr (!rms_norm) {
        db += local_db[base + r * lanes_per_row];
      }
    }
    sycl::group_barrier(item.get_group());
    local_dg[lid] = dg;
    if constexpr (!rms_norm) {
      local_db[lid] = db;
    }
    sycl::group_barrier(item.get_group());
    if (lid < N) {
      const int slot = lid % kVec * lanes_per_row + lid / kVec;
      dg = accscalar_t(0);
      db = accscalar_t(0);
      for (int s = 0; s < threads_per_col; ++s) {
        dg += local_dg[s * num_cols + slot];
        if constexpr (!rms_norm) {
          db += local_db[s * num_cols + slot];
        }
      }
      if (dg_partials != nullptr) {
        dg_partials[out_row + lid] = dg;
      }
      if constexpr (!rms_norm) {
        if (db_partials != nullptr) {
          db_partials[out_row + lid] = db;
        }
      }
    }
  }
}

template <typename scalar_t, typename mean_t, typename weight_t, bool rms_norm>
void launch_layer_norm_bwd_fused_kernel(
    const scalar_t* X_data,
    const scalar_t* dY_data,
    const mean_t* mean_data,
    const mean_t* var_data,
    const weight_t* gamma_data,
    scalar_t* dX_data,
    Tensor* dgamma,
    Tensor* dbeta,
    int wg_size,
    int lanes_per_row,
    int64_t M,
    int N) {
  using accscalar_t = acc_type_device<scalar_t, kXPU>;
  const int64_t rows_per_wg = wg_size / lanes_per_row;
  const size_t slm_bytes =
      (rms_norm ? 1 : 2) * wg_size * vec_size<scalar_t> * sizeof(accscalar_t);
  // The device reports HW threads per EU in 128-GRF mode; the kernel is pinned
  // to 256-GRF mode, which halves them.
  const int64_t sg_per_wg = wg_size / SIMD;
  const int64_t max_num_wg = std::max<int64_t>(
      std::min<int64_t>(
          at::xpu::getDeviceHWThreads() / 2 / sg_per_wg,
          at::xpu::getDeviceXeCoreCount() *
              (at::xpu::getDeviceLocalMemSize() / slm_bytes)),
      1);
  const int64_t num_wg =
      std::min((M + rows_per_wg - 1) / rows_per_wg, max_num_wg);

  constexpr auto acc_dtype = c10::CppTypeToScalarType<accscalar_t>::value;
  Tensor dg_partials;
  Tensor db_partials;
  accscalar_t* dg_partials_ptr = nullptr;
  accscalar_t* db_partials_ptr = nullptr;
  if (dgamma->defined()) {
    dg_partials = at::empty({num_wg, N}, dgamma->options().dtype(acc_dtype));
    dg_partials_ptr = dg_partials.data_ptr<accscalar_t>();
  }
  if constexpr (!rms_norm) {
    if (dbeta->defined()) {
      db_partials = at::empty({num_wg, N}, dbeta->options().dtype(acc_dtype));
      db_partials_ptr = db_partials.data_ptr<accscalar_t>();
    }
  }

#define LAUNCH_BWD_FUSED(LANES)                     \
  case LANES:                                       \
    sycl_kernel_submit<layer_norm_bwd_fused_kernel< \
        scalar_t,                                   \
        mean_t,                                     \
        weight_t,                                   \
        accscalar_t,                                \
        LANES,                                      \
        rms_norm>>(                                 \
        num_wg * wg_size,                           \
        wg_size,                                    \
        getCurrentXPUStream(),                      \
        slm_bytes,                                  \
        X_data,                                     \
        dY_data,                                    \
        mean_data,                                  \
        var_data,                                   \
        gamma_data,                                 \
        dX_data,                                    \
        dg_partials_ptr,                            \
        db_partials_ptr,                            \
        M,                                          \
        N,                                          \
        lanes_per_row);                             \
    break;

  switch (std::min(lanes_per_row, SIMD)) {
    LAUNCH_BWD_FUSED(1)
    LAUNCH_BWD_FUSED(2)
    LAUNCH_BWD_FUSED(4)
    LAUNCH_BWD_FUSED(8)
    LAUNCH_BWD_FUSED(16)
    LAUNCH_BWD_FUSED(32)
    default:
      TORCH_INTERNAL_ASSERT(false, "unexpected lanes_per_row ", lanes_per_row);
  }
#undef LAUNCH_BWD_FUSED

  if (dg_partials_ptr == nullptr && db_partials_ptr == nullptr) {
    return;
  }
  const size_t finalize_cols = (N + kGammaBetaFinalizeCols - 1) /
      kGammaBetaFinalizeCols * kGammaBetaFinalizeCols;
  sycl_kernel_submit<gamma_beta_finalize_kernel<accscalar_t, weight_t>>(
      sycl::range<2>(kGammaBetaFinalizeRows, finalize_cols),
      sycl::range<2>(kGammaBetaFinalizeRows, kGammaBetaFinalizeCols),
      getCurrentXPUStream(),
      0,
      dg_partials_ptr,
      db_partials_ptr,
      dg_partials_ptr ? dgamma->data_ptr<weight_t>() : nullptr,
      db_partials_ptr ? dbeta->data_ptr<weight_t>() : nullptr,
      num_wg,
      int64_t(N));
}

template <
    typename scalar_t,
    typename mean_t,
    typename weight_t,
    bool rms_norm = false>
void do_layer_norm_backward_kernel(
    const Tensor& dY,
    const Tensor& X,
    const Tensor& mean,
    const Tensor& rstd,
    const Tensor& gamma,
    int64_t M,
    int64_t N,
    Tensor* dX,
    Tensor* dgamma,
    Tensor* dbeta) {
  TORCH_CHECK(dY.numel() == M * N);
  if constexpr (!rms_norm) {
    TORCH_CHECK(mean.numel() == M);
  }
  TORCH_CHECK(rstd.numel() == M);

  using accscalar_t = acc_type_device<scalar_t, kXPU>;
  const mean_t* mean_data = mean.const_data_ptr<mean_t>();
  const mean_t* var_data = rstd.const_data_ptr<mean_t>();
  const weight_t* gamma_data =
      gamma.defined() ? gamma.const_data_ptr<weight_t>() : nullptr;
  // One sub-group per XVE of an Xe-core; a multiple of SIMD, so any
  // power-of-two lane count <= SIMD divides it.
  const int wg_size = std::min<int>(
      at::xpu::getDeviceEUCountPerXeCore() * SIMD,
      last_pow2(at::xpu::getDeviceMaxWorkGroupSize()));

  if (dX->defined()) {
    // backward data
    const scalar_t* X_data = X.const_data_ptr<scalar_t>();
    const scalar_t* dY_data = dY.const_data_ptr<scalar_t>();
    scalar_t* dX_data = dX->data_ptr<scalar_t>();

    // fp64 is not tuned for the fused kernel; keep it on the two-pass path.
    if constexpr (!std::is_same_v<scalar_t, double>) {
      constexpr int kVec = vec_size<scalar_t>;
      int lanes_per_row = 1;
      while (lanes_per_row < N / kVec &&
             lanes_per_row < kLayerNormBwdFusedMaxN) {
        lanes_per_row <<= 1;
      }
      const bool need_dg_db =
          dgamma->defined() || (!rms_norm && dbeta->defined());
      // Only pays off once x and dY overflow the LLC, so that a separate
      // dgamma / dbeta pass would re-read them from DRAM.
      const bool overflows_llc = M * N * 2 * sizeof(scalar_t) >=
          at::xpu::getCurrentDeviceProperties()->global_mem_cache_size;
      const bool use_fused = need_dg_db && overflows_llc &&
          N <= kLayerNormBwdFusedMaxN && N % kVec == 0 &&
          wg_size % lanes_per_row == 0 &&
          can_vectorize(X_data, kVec * sizeof(scalar_t)) &&
          can_vectorize(dY_data, kVec * sizeof(scalar_t)) &&
          can_vectorize(dX_data, kVec * sizeof(scalar_t)) &&
          (gamma_data == nullptr ||
           can_vectorize(gamma_data, kVec * sizeof(weight_t)));
      if (use_fused) {
        launch_layer_norm_bwd_fused_kernel<
            scalar_t,
            mean_t,
            weight_t,
            rms_norm>(
            X_data,
            dY_data,
            mean_data,
            var_data,
            gamma_data,
            dX_data,
            dgamma,
            dbeta,
            wg_size,
            lanes_per_row,
            M,
            static_cast<int>(N));
        return;
      }
    }

    auto config = NormConfig(M, N, 1, sizeof(scalar_t));
    bool can_use_32bit_index = canUse32BitIndexMath(X) &&
        canUse32BitIndexMath(dY) && canUse32BitIndexMath(*dX);
    if (config.workgroup_num_foreach == 1) {
      LayerNormBackward<scalar_t, mean_t, weight_t, rms_norm> norm(
          X_data, dY_data, dX_data, mean_data, var_data, gamma_data, M, N);
      vectorized_fused_norm_kernel<
          scalar_t,
          mean_t,
          weight_t,
          LayerNormBackward,
          rms_norm>(norm, config, can_use_32bit_index);
    } else {
      const auto kAccType =
          (X.scalar_type() == kHalf || X.scalar_type() == kBFloat16)
          ? kFloat
          : X.scalar_type();
      Tensor a =
          rms_norm ? Tensor() : at::empty({M}, X.options().dtype(kAccType));
      accscalar_t* a_data = rms_norm ? nullptr : a.data_ptr<accscalar_t>();
      Tensor b = at::empty({M}, X.options().dtype(kAccType));
      accscalar_t* b_data = b.data_ptr<accscalar_t>();

      LayerNormBackward<scalar_t, mean_t, weight_t, rms_norm> norm(
          X_data,
          dY_data,
          dX_data,
          mean_data,
          var_data,
          gamma_data,
          a_data,
          b_data,
          M,
          N);
      Tensor semaphores, scratchpad;
      config.template init_global_reduce<rms_norm>(X, semaphores, scratchpad);
      rowwise_moments_kernel<
          scalar_t,
          mean_t,
          weight_t,
          LayerNormBackward,
          rms_norm>(norm, config, can_use_32bit_index);
      norm_update_kernel<
          scalar_t,
          mean_t,
          weight_t,
          LayerNormBackward,
          rms_norm>(norm, config, can_use_32bit_index);
    }
  }
  auto config_w = NormConfig(M, N, 0, sizeof(scalar_t));
  auto norm_config_global_size =
      config_w.workgroup_num * config_w.block_row * config_w.workgroup_size;
  int thread_slots = at::xpu::getDeviceHWThreads();
  // use two stage col reduction if dtype is float, bfloat16, or half
  bool use_two_stage_col_reduction =
      (dY.dtype() == kFloat || dY.dtype() == kBFloat16 || dY.dtype() == kHalf);
  // The original dispatch condition was copied from cuda, which uses
  // M > 64 * 1024 && N / 32 < sm_count / 2 to parallelize in the M dimension
  // (32 is the SIMD size). On XPU it was
  // M > xe_core_count * 1024 && N / 32 < xe_core_count * 2. The M check is now
  // replaced by the occupancy comparison below.
  int xe_core_count = at::xpu::getDeviceXeCoreCount();
  int tile_n = N / 32;

  const scalar_t* dY_data = dY.const_data_ptr<scalar_t>();
  const scalar_t* X_data = X.const_data_ptr<scalar_t>();
  constexpr int kVec = vec_size<scalar_t>;
  const bool vec_cols = N % kVec == 0 &&
      can_vectorize(dY_data, kVec * sizeof(scalar_t)) &&
      can_vectorize(X_data, kVec * sizeof(scalar_t));
  const int vec = vec_cols ? kVec : 1;
  const auto tile_config = layer_norm_bwd_tile_config_select(
      M, N, vec, wg_size, thread_slots, xe_core_count, sizeof(accscalar_t));
  const int num_tile_m = tile_config.num_tile_m;

  // Compare effective occupancy (useful vectors over vector capacity across
  // all waves) of the two-stage reduce kernel and the simple path.
  const int64_t simple_total_sg =
      norm_config_global_size / at::xpu::getDeviceMaxSubGroupSize();
  const int64_t simple_waves =
      (simple_total_sg + thread_slots - 1) / thread_slots;
  const int64_t simple_n_vec =
      (N + config_w.max_vec_size - 1) / config_w.max_vec_size;
  const int64_t simple_vectors_per_work_item =
      (M + config_w.block_row - 1) / config_w.block_row;
  const float simple_eff_occupancy = float(M * simple_n_vec) /
      (simple_waves * thread_slots * SIMD * simple_vectors_per_work_item);
  const bool two_stage_wins = tile_config.eff_occupancy > simple_eff_occupancy;

  if (use_two_stage_col_reduction && tile_n < xe_core_count * 2 &&
      num_tile_m >= 2 && two_stage_wins) {
    Tensor dgamma_blocks;
    Tensor dbeta_blocks;
    accscalar_t* dgamma_blocks_ptr = nullptr;
    accscalar_t* dbeta_blocks_ptr = nullptr;
    // Keep per-tile partials in accscalar_t; rounding them to a low-precision
    // weight_t before the final sum loses accuracy.
    constexpr auto acc_dtype = c10::CppTypeToScalarType<accscalar_t>::value;
    if (dgamma->defined()) {
      dgamma_blocks =
          at::empty({num_tile_m, N}, dgamma->options().dtype(acc_dtype));
      dgamma_blocks_ptr = dgamma_blocks.data_ptr<accscalar_t>();
    }
    if (dbeta->defined()) {
      if constexpr (!rms_norm) {
        dbeta_blocks =
            at::empty({num_tile_m, N}, dbeta->options().dtype(acc_dtype));
        dbeta_blocks_ptr = dbeta_blocks.data_ptr<accscalar_t>();
      }
    }

#define LAUNCH_GAMMA_BETA_REDUCE(HAVE_GAMMA, HAVE_BETA) \
  launch_gamma_beta_reduce_kernel<                      \
      scalar_t,                                         \
      accscalar_t,                                      \
      mean_t,                                           \
      weight_t,                                         \
      HAVE_GAMMA,                                       \
      HAVE_BETA,                                        \
      rms_norm>(                                        \
      tile_config,                                      \
      vec,                                              \
      mean_data,                                        \
      var_data,                                         \
      dY_data,                                          \
      X_data,                                           \
      dgamma_blocks_ptr,                                \
      dbeta_blocks_ptr,                                 \
      M,                                                \
      N)

    if (dgamma->defined() && dbeta->defined()) {
      LAUNCH_GAMMA_BETA_REDUCE(true, true);
    } else if (dgamma->defined() && !dbeta->defined()) {
      LAUNCH_GAMMA_BETA_REDUCE(true, false);
    } else if (!dgamma->defined() && dbeta->defined()) {
      LAUNCH_GAMMA_BETA_REDUCE(false, true);
    } else {
      return;
    }
#undef LAUNCH_GAMMA_BETA_REDUCE

    // Output pointer is non-null iff its partials buffer was allocated; for
    // rms_norm dbeta is never written. Do not gate on dbeta->defined().
    const size_t finalize_cols = (N + kGammaBetaFinalizeCols - 1) /
        kGammaBetaFinalizeCols * kGammaBetaFinalizeCols;
    sycl_kernel_submit<gamma_beta_finalize_kernel<accscalar_t, weight_t>>(
        sycl::range<2>(kGammaBetaFinalizeRows, finalize_cols),
        sycl::range<2>(kGammaBetaFinalizeRows, kGammaBetaFinalizeCols),
        getCurrentXPUStream(),
        0,
        dgamma_blocks_ptr,
        dbeta_blocks_ptr,
        dgamma_blocks_ptr ? dgamma->data_ptr<weight_t>() : nullptr,
        dbeta_blocks_ptr ? dbeta->data_ptr<weight_t>() : nullptr,
        int64_t(num_tile_m),
        N);

  } else {
    gamma_beta_bwd_simple_kernel<
        scalar_t,
        accscalar_t,
        mean_t,
        weight_t,
        rms_norm>(dY, X, mean_data, var_data, dgamma, dbeta, config_w);
  }
}

void layer_norm_kernel(
    const Tensor& X,
    const Tensor& gamma,
    const Tensor& beta,
    int64_t M,
    int64_t N,
    double eps,
    Tensor* Y,
    Tensor* mean,
    Tensor* rstd) {
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      X.scalar_type(),
      "layer_norm_xpu",
      [&]() {
        using acc_t = acc_type_device<scalar_t, kXPU>;
        do_layer_norm_kernel<scalar_t, acc_t>(
            X, gamma, beta, M, N, static_cast<acc_t>(eps), Y, mean, rstd);
      });
}

void layer_norm_backward_kernel(
    const Tensor& dY,
    const Tensor& X,
    const Tensor& mean,
    const Tensor& rstd,
    const Tensor& gamma,
    int64_t M,
    int64_t N,
    Tensor* dX,
    Tensor* dgamma,
    Tensor* dbeta) {
  if (M > 0 && N > 0) {
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half,
        at::ScalarType::BFloat16,
        X.scalar_type(),
        "layer_norm_backward_xpu",
        [&]() {
          using accscalar_t = acc_type_device<scalar_t, kXPU>;
          do_layer_norm_backward_kernel<scalar_t, accscalar_t, scalar_t>(
              dY.contiguous(), X, mean, rstd, gamma, M, N, dX, dgamma, dbeta);
        });
  }
}

void rms_norm_kernel(
    const Tensor& X,
    const Tensor& gamma,
    int64_t M,
    int64_t N,
    double eps,
    Tensor* Y,
    Tensor* rstd) {
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      X.scalar_type(),
      "rms_norm_xpu",
      [&]() {
        using acc_t = acc_type_device<scalar_t, kXPU>;
        do_layer_norm_kernel<scalar_t, acc_t, true>(
            X,
            gamma,
            at::Tensor(),
            M,
            N,
            static_cast<acc_t>(eps),
            Y,
            nullptr,
            rstd);
      });
}

void rms_norm_backward_kernel(
    const Tensor& dY,
    const Tensor& X,
    const Tensor& rstd,
    const Tensor& gamma,
    int64_t M,
    int64_t N,
    Tensor* dX,
    Tensor* dgamma) {
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      X.scalar_type(),
      "rms_norm_backward_xpu",
      [&]() {
        using accscalar_t = acc_type_device<scalar_t, kXPU>;
        Tensor unused_dbeta;
        do_layer_norm_backward_kernel<scalar_t, accscalar_t, scalar_t, true>(
            dY.contiguous(),
            X,
            rstd,
            rstd,
            gamma,
            M,
            N,
            dX,
            dgamma,
            &unused_dbeta);
      });
}

} // namespace xpu
} // namespace native
} // namespace at
