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
#include <ATen/native/xpu/sycl/GroupReduceUtils.h>
#include <ATen/native/xpu/sycl/Reduce.h>
#include <ATen/xpu/XPUContext.h>
#include <comm/xpu_aten.h>

#include <ATen/native/xpu/sycl/Loops.h>
#include <ATen/native/xpu/sycl/Norm.h>
#include <comm/SYCLContext.h>

#include <ATen/native/xpu/sycl/LayerNormKernels.h>

namespace at {
namespace native {
namespace xpu {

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
struct RowwiseMomentsFunctor : public __SYCL_KER_CONFIG_CONVENTION__ {
  using WelfordType = WelfordData<T_ACC, int64_t>;
  using WelfordOp = WelfordOps<T_ACC, T_ACC, int64_t, std::pair<T_ACC, T_ACC>>;

  SYCL_REQD_SUB_GROUP_SIZE(SIMD)
  void operator()(sycl::nd_item<1> item_id) const {
    const int64_t i = item_id.get_group(0);
    WelfordOp welford_op = {/*correction=*/0, /*take_sqrt=*/false};
    WelfordType val(0, 0, 0, 0);
    for (int64_t j = item_id.get_local_id(0); j < N_;
         j += item_id.get_local_range(0)) {
      const int64_t index = i * N_ + j;
      val = welford_op.reduce(val, static_cast<T_ACC>(X_[index]), index);
    }

    val = GroupReduceWithoutBroadcast<WelfordType, WelfordOp, SIMD>(
        item_id, val, welford_op, shared_);

    if (item_id.get_local_id(0) == 0) {
      auto [m2, m1] = welford_op.project(val);
      if constexpr (!rms_norm) {
        mean_[i] = m1;
        rstd_[i] = c10::xpu::compat::rsqrt(m2 + eps_);
      } else {
        rstd_[i] = c10::xpu::compat::rsqrt(m2 + m1 * m1 + eps_);
      }
    }
  }

  void sycl_ker_config_convention(sycl::handler& cgh) {
    shared_ = sycl_local_acc_t<WelfordType>(SIMD, cgh);
  }

  RowwiseMomentsFunctor(
      int64_t N,
      T_ACC eps,
      const T* X,
      T_ACC* mean,
      T_ACC* rstd)
      : N_(N), eps_(eps), X_(X), mean_(mean), rstd_(rstd) {}

 private:
  int64_t N_;
  T_ACC eps_;
  const T* X_;
  T_ACC* mean_;
  T_ACC* rstd_;
  sycl_local_acc_t<WelfordType> shared_;
};

template <typename T, typename T_ACC, bool rms_norm>
void launch_rowwise_moments_kernel(
    int64_t N,
    int64_t M,
    T_ACC eps,
    const T* X_data,
    T_ACC* mean_data,
    T_ACC* rstd_data) {
  RowwiseMomentsFunctor<T, T_ACC, rms_norm> kfn(
      N, eps, X_data, mean_data, rstd_data);

  int64_t sg_size = SIMD;
  int64_t wg_size = get_group_reduce_group_size(sg_size);
  sycl::range<1> local_range{size_t(wg_size)};
  sycl::range<1> global_range{size_t(M * wg_size)};
  auto queue = getCurrentSYCLQueue();

  sycl_kernel_submit(global_range, local_range, queue, kfn);
}

template <typename T, typename T_ACC, bool rms_norm>
struct LayerNormForwardKernelFunctor {
  void operator()(sycl::nd_item<1> item_id) const {
    const int64_t i = item_id.get_group(0);
    for (int64_t j = item_id.get_local_id(0); j < N_;
         j += item_id.get_local_range(0)) {
      const int64_t index = i * N_ + j;
      const T_ACC gamma_v =
          gamma_ == nullptr ? T_ACC(1) : static_cast<T_ACC>(gamma_[j]);
      if constexpr (!rms_norm) {
        const T_ACC beta_v =
            beta_ == nullptr ? T_ACC(0) : static_cast<T_ACC>(beta_[j]);
        Y_[index] =
            (static_cast<T_ACC>(X_[index]) - static_cast<T_ACC>(mean_[i])) *
                static_cast<T_ACC>(rstd_[i]) * gamma_v +
            beta_v;
      } else {
        Y_[index] = (static_cast<T_ACC>(X_[index])) *
            static_cast<T_ACC>(rstd_[i]) * gamma_v;
      }
    }
  }
  LayerNormForwardKernelFunctor(
      int64_t N,
      const T* X,
      const T_ACC* mean,
      const T_ACC* rstd,
      const T* gamma,
      const T* beta,
      T* Y)
      : N_(N),
        X_(X),
        mean_(mean),
        rstd_(rstd),
        gamma_(gamma),
        beta_(beta),
        Y_(Y) {}

 private:
  int64_t N_;
  const T* X_;
  const T_ACC* mean_;
  const T_ACC* rstd_;
  const T* gamma_;
  const T* beta_;
  T* Y_;
};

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
  LayerNormForwardKernelFunctor<T, T_ACC, rms_norm> kfn(
      N, X_data, mean_data, rstd_data, gamma_data, beta_data, Y_data);

  int64_t sg_size = SIMD;
  int64_t wg_size = get_group_reduce_group_size(sg_size);
  sycl::range<1> local_range{size_t(wg_size)};
  sycl::range<1> global_range(M * size_t(wg_size));
  auto queue = getCurrentSYCLQueue();

  sycl_kernel_submit(global_range, local_range, queue, kfn);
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
    sycl_local_acc_t<T_ACC> buf,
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
struct VectorizedLayerNormKernelFunctor
    : public __SYCL_KER_CONFIG_CONVENTION__ {
  SYCL_REQD_SUB_GROUP_SIZE(SIMD)
  void operator()(sycl::nd_item<2> item_id) const {
    auto i1 = item_id.get_group(1);
    const T* block_row = X_ + i1 * N_;
    WelfordDataLN wd =
        compute_stats<T, T_ACC, rms_norm>(block_row, N_, buf_, item_id);

    using vec_t = aligned_vector<T, vec_size<T>>;
    const vec_t* X_vec = reinterpret_cast<const vec_t*>(block_row);
    const vec_t* gamma_vec =
        (gamma_ != nullptr) ? reinterpret_cast<const vec_t*>(gamma_) : nullptr;
    const vec_t* beta_vec =
        (beta_ != nullptr) ? reinterpret_cast<const vec_t*>(beta_) : nullptr;
    vec_t* Y_vec = reinterpret_cast<vec_t*>(Y_ + i1 * N_);

    const int numx = item_id.get_local_range(1) * item_id.get_local_range(0);
    const int thrx = item_id.get_local_linear_id();
    const int n_vec_to_read = N_ / vec_size<T>;

    T_ACC rstd_val = c10::xpu::compat::rsqrt(wd.sigma2 + eps_);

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
            out.val[ii] =
                rstd_val * (static_cast<T_ACC>(data.val[ii]) - wd.mean);
          } else {
            out.val[ii] = rstd_val * static_cast<T_ACC>(data.val[ii]);
          }
        }
      }
      Y_vec[i] = out;
    }
    if (thrx == 0) {
      if constexpr (!rms_norm) {
        mean_[i1] = wd.mean;
      }
      rstd_[i1] = rstd_val;
    }
  }

  void sycl_ker_config_convention(sycl::handler& cgh) {
    const int64_t num_sg = wg_size_ / SIMD;
    const size_t buf_size = (num_sg == SIMD) ? num_sg * 3 : num_sg * 2;
    // Only the fast path of tree-reduce fills three num_sg wide SLM
    buf_ = sycl_local_acc_t<T_ACC>(buf_size, cgh);
  }

  VectorizedLayerNormKernelFunctor(
      const int N,
      T_ACC eps,
      const T* RESTRICT X,
      const T* gamma,
      const T* beta,
      T_ACC* mean,
      T_ACC* rstd,
      T* Y,
      int64_t wg_size)
      : N_(N),
        eps_(eps),
        X_(X),
        gamma_(gamma),
        beta_(beta),
        mean_(mean),
        rstd_(rstd),
        Y_(Y),
        wg_size_(wg_size) {}

 private:
  const int N_;
  T_ACC eps_;
  const T* RESTRICT X_;
  const T* gamma_;
  const T* beta_;
  T_ACC* mean_;
  T_ACC* rstd_;
  T* Y_;
  int64_t wg_size_;
  sycl_local_acc_t<T_ACC> buf_;
};

// For short rows (N / vec_size < SIMD), a work-group of one sub-group
// normalizes ROWS_PER_WG rows, each owned by SIMD / ROWS_PER_WG contiguous
// lanes, so fewer lanes idle than with one row per work-group.
template <typename T, typename T_ACC, bool rms_norm, int ROWS_PER_WG>
struct VectorizedLayerNormKernelSmallFunctor {
  static_assert(
      ROWS_PER_WG > 0 && ROWS_PER_WG <= SIMD &&
          (ROWS_PER_WG & (ROWS_PER_WG - 1)) == 0,
      "ROWS_PER_WG must be a power of two no larger than SIMD");
  static constexpr int kLanesPerRow = SIMD / ROWS_PER_WG;

  SYCL_REQD_SUB_GROUP_SIZE(SIMD)
  void operator()(sycl::nd_item<1> item_id) const {
    using vec_t = aligned_vector<T, vec_size<T>>;
    using acc_t = acc_type_device<T, kXPU>;
    auto sg = item_id.get_sub_group();
    const int lane_id = sg.get_local_linear_id();
    const int row_in_wg = lane_id / kLanesPerRow;
    const int lane_in_row = lane_id % kLanesPerRow;
    const int64_t row =
        static_cast<int64_t>(item_id.get_group(0)) * ROWS_PER_WG + row_in_wg;
    // Lanes of a row past M must still take part in the sub-group shuffles.
    const bool row_valid = row < M_;
    const int n_vec_to_read = N_ / vec_size<T>;
    const vec_t* X_vec = reinterpret_cast<const vec_t*>(X_ + row * N_);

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
        sycl::select_from_group(sg, wd.sigma2, row_leader) / float(N_);
    const T_ACC rstd_val = c10::xpu::compat::rsqrt(var_val + eps_);

    if (!row_valid) {
      return;
    }

    const vec_t* gamma_vec =
        (gamma_ != nullptr) ? reinterpret_cast<const vec_t*>(gamma_) : nullptr;
    const vec_t* beta_vec =
        (beta_ != nullptr) ? reinterpret_cast<const vec_t*>(beta_) : nullptr;
    vec_t* Y_vec = reinterpret_cast<vec_t*>(Y_ + row * N_);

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
        mean_[row] = mean_val;
      }
      rstd_[row] = rstd_val;
    }
  }

  VectorizedLayerNormKernelSmallFunctor(
      const int N,
      const int64_t M,
      T_ACC eps,
      const T* RESTRICT X,
      const T* gamma,
      const T* beta,
      T_ACC* mean,
      T_ACC* rstd,
      T* Y)
      : N_(N),
        M_(M),
        eps_(eps),
        X_(X),
        gamma_(gamma),
        beta_(beta),
        mean_(mean),
        rstd_(rstd),
        Y_(Y) {}

 private:
  const int N_;
  const int64_t M_;
  T_ACC eps_;
  const T* RESTRICT X_;
  const T* gamma_;
  const T* beta_;
  T_ACC* mean_;
  T_ACC* rstd_;
  T* Y_;
};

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
  using KernelClass =
      VectorizedLayerNormKernelSmallFunctor<T, T_ACC, rms_norm, ROWS_PER_WG>;
  KernelClass kfn(
      N, M, eps, X_data, gamma_data, beta_data, mean_data, rstd_data, Y_data);
  const int64_t num_wg = (M + ROWS_PER_WG - 1) / ROWS_PER_WG;
  sycl::range<1> local_range{size_t(SIMD)};
  sycl::range<1> global_range{size_t(num_wg) * SIMD};
  sycl_kernel_submit(global_range, local_range, getCurrentSYCLQueue(), kfn);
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

  using KernelClass = VectorizedLayerNormKernelFunctor<T, T_ACC, rms_norm>;
  auto wg_size = layer_norm_wg_size_select(
      at::xpu::getKernelMaxWorkGroupSize<KernelClass>(), M, N / vec_size<T>);
  KernelClass kfn(
      N,
      eps,
      X_data,
      gamma_data,
      beta_data,
      mean_data,
      rstd_data,
      Y_data,
      wg_size);
  sycl::range<2> local_range{size_t(wg_size / SIMD), SIMD};
  sycl::range<2> global_range(size_t(wg_size / SIMD), M * SIMD);
  auto queue = getCurrentSYCLQueue();
  sycl_kernel_submit(global_range, local_range, queue, kfn);
}

template <typename T, typename T_ACC, bool rms_norm = false>
void layer_norm_kernel_impl(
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
    launch_rowwise_moments_kernel<T, T_ACC, rms_norm>(
        N, M, eps, X_data, mean_data, rstd_data);
    launch_layer_norm_forward_kernel<T, T_ACC, rms_norm>(
        N, M, X_data, mean_data, rstd_data, gamma_data, beta_data, Y_data);
  }
}

template <
    typename scalar_t,
    typename accscalar_t,
    typename mean_t,
    typename weight_t,
    bool have_gamma = true,
    bool have_beta = true,
    bool rms_norm = false>
struct GammaBetaReduceFunctor : public __SYCL_KER_CONFIG_CONVENTION__ {
  void operator()(sycl::nd_item<3> item) const {
    auto local_n = item.get_local_id(2); // [0, 32)
    auto local_m = item.get_local_id(1); // [0, 8)
    for (auto tile_id = item.get_global_id(0);
         tile_id < num_tile_n_ * num_tile_m_;
         tile_id += item.get_group_range(0)) {
      auto tile_id_n = tile_id % num_tile_n_;
      auto tile_id_m = tile_id / num_tile_n_;
      auto tile_actual_row_base = tile_id_m * tile_size_m_;
      auto tile_actual_col_base = tile_id_n * tile_size_n_;
      auto actual_column = tile_actual_col_base + local_n;
      if (actual_column < N_) {
        // slm_row 0, 8, 16...56
        for (auto slm_row = 0; slm_row < tile_size_m_ / elements_per_thread_;
             slm_row += num_subgroup_) {
          accscalar_t sum_beta = accscalar_t(0);
          accscalar_t sum_gamma = accscalar_t(0);
          // row 0, 128, 256, ...896
          auto row = tile_actual_row_base + slm_row * elements_per_thread_;
          for (int i = 0; i < elements_per_thread_; i++) {
            // row_local: row + 0, 8, 16, ...120
            auto row_local = row + i * num_subgroup_;
            auto actual_row = row_local + local_m;
            // TODO: try tree reduction here if accuracy loss
            if (actual_row < M_) {
              if constexpr (have_beta && !rms_norm) {
                sum_beta += static_cast<accscalar_t>(
                    dY_data_[actual_row * N_ + actual_column]);
              }
              if constexpr (have_gamma) {
                if constexpr (!rms_norm) {
                  sum_gamma += static_cast<accscalar_t>(
                                   dY_data_[actual_row * N_ + actual_column]) *
                      (static_cast<accscalar_t>(
                           X_data_[actual_row * N_ + actual_column]) -
                       static_cast<accscalar_t>(mean_data_[actual_row])) *
                      static_cast<accscalar_t>(var_data_[actual_row]);
                } else {
                  sum_gamma += static_cast<accscalar_t>(
                                   dY_data_[actual_row * N_ + actual_column]) *
                      (static_cast<accscalar_t>(
                          X_data_[actual_row * N_ + actual_column])) *
                      static_cast<accscalar_t>(var_data_[actual_row]);
                }
              }
            }
          }
          if constexpr (have_beta && !rms_norm) {
            local_sum_beta_[(slm_row + local_m) * tile_size_n_ + local_n] =
                sum_beta;
          }
          if constexpr (have_gamma) {
            local_sum_gamma_[(slm_row + local_m) * tile_size_n_ + local_n] =
                sum_gamma;
          }
        }

        // sycl::group_barrier(item.get_group());
        accscalar_t slm_sum_beta = accscalar_t(0);
        accscalar_t slm_sum_gamma = accscalar_t(0);
        // slm row 64, 8 subgroup, i = 0,2,4,6
        // slm row 32, 8 subgroup, i = 0,2
        // slm row 16, 8 subgroup, i = 0
        for (int i = 0; i < tile_size_m_ / elements_per_thread_ / num_subgroup_;
             i = i + 1) {
          if constexpr (have_beta && !rms_norm) {
            slm_sum_beta += local_sum_beta_
                [(i * num_subgroup_ + local_m) * tile_size_n_ + local_n];
          }
          if constexpr (have_gamma) {
            slm_sum_gamma += local_sum_gamma_
                [(i * num_subgroup_ + local_m) * tile_size_n_ + local_n];
          }
        }
        if constexpr (have_beta && !rms_norm) {
          local_sum_beta_[local_m * tile_size_n_ + local_n] = slm_sum_beta;
        }
        if constexpr (have_gamma) {
          local_sum_gamma_[local_m * tile_size_n_ + local_n] = slm_sum_gamma;
        }
      }
      sycl::group_barrier(item.get_group());
      accscalar_t output_sum_beta = accscalar_t(0);
      accscalar_t output_sum_gamma = accscalar_t(0);
      if (local_m == 0 && actual_column < N_) {
        for (int i = 0; i < num_subgroup_; i = i + 1) {
          if constexpr (have_beta && !rms_norm) {
            output_sum_beta += local_sum_beta_[i * tile_size_n_ + local_n];
          }
          if constexpr (have_gamma) {
            output_sum_gamma += local_sum_gamma_[i * tile_size_n_ + local_n];
          }
        }
        if constexpr (have_beta && !rms_norm) {
          db_data_[tile_id_m * N_ + actual_column] = output_sum_beta;
        }

        if constexpr (have_gamma) {
          dg_data_[tile_id_m * N_ + actual_column] = output_sum_gamma;
        }
      }
    }
  }

  void sycl_ker_config_convention(sycl::handler& cgh) {
    local_sum_beta_ = sycl_local_acc_t<accscalar_t, 1>(
        sycl::range<1>(tile_size_n_ * tile_size_m_ / elements_per_thread_),
        cgh);
    local_sum_gamma_ = sycl_local_acc_t<accscalar_t, 1>(
        sycl::range<1>(tile_size_n_ * tile_size_m_ / elements_per_thread_),
        cgh);
  }

  GammaBetaReduceFunctor(
      const mean_t* mean_data,
      const mean_t* var_data,
      const scalar_t* dY_data,
      const scalar_t* X_data,
      accscalar_t* dg_block_data,
      accscalar_t* db_block_data,
      int64_t num_tile_m,
      int64_t num_tile_n,
      int64_t tile_size_m,
      int64_t tile_size_n,
      int64_t elements_per_thread,
      int64_t num_subgroup,
      int64_t M,
      int64_t N)
      : mean_data_(mean_data),
        var_data_(var_data),
        dY_data_(dY_data),
        X_data_(X_data),
        dg_data_(dg_block_data),
        db_data_(db_block_data),
        num_tile_m_(num_tile_m),
        num_tile_n_(num_tile_n),
        tile_size_m_(tile_size_m),
        tile_size_n_(tile_size_n),
        elements_per_thread_(elements_per_thread),
        num_subgroup_(num_subgroup),
        M_(M),
        N_(N),
        local_sum_beta_(),
        local_sum_gamma_() {}

 private:
  const mean_t* mean_data_;
  const mean_t* var_data_;
  const scalar_t* dY_data_;
  const scalar_t* X_data_;
  accscalar_t* dg_data_;
  accscalar_t* db_data_;
  int64_t num_tile_m_;
  int64_t num_tile_n_;
  int64_t tile_size_m_;
  int64_t tile_size_n_;
  int64_t elements_per_thread_;
  int64_t num_subgroup_;
  int64_t M_;
  int64_t N_;
  sycl_local_acc_t<accscalar_t, 1> local_sum_beta_;
  sycl_local_acc_t<accscalar_t, 1> local_sum_gamma_;
};

// Row strands per column: each work-item sums ceil(num_rows / 8) partials.
// Sized for num_tile_m from layer_norm_bwd_tile_config_select; revisit if that
// selection changes how many tiles it produces along M.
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
    typename vec_t,
    typename weight_vec_t,
    bool rms_norm>
struct GammaBetaBackwardSimpleKernelFunctor
    : public __SYCL_KER_CONFIG_CONVENTION__ {
  void operator()(sycl::nd_item<3> item_id) const {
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
            dg_val[v] = static_cast<weight_t>(local_sum1[0][local_col_id][v]);
            if constexpr (!rms_norm) {
              db_val[v] = static_cast<weight_t>(local_sum2[0][local_col_id][v]);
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

  void sycl_ker_config_convention(sycl::handler& cgh) {
    local_sum1 = sycl_local_acc_t<accscalar_t, 3>(
        sycl::range<3>(
            (size_t)cfg.block_row,
            (size_t)cfg.workgroup_size,
            (size_t)vec_size),
        cgh);
    local_sum2 = sycl_local_acc_t<accscalar_t, 3>(
        sycl::range<3>(
            (size_t)cfg.block_row,
            (size_t)cfg.workgroup_size,
            (size_t)vec_size),
        cgh);
  }

  GammaBetaBackwardSimpleKernelFunctor(
      const mean_t* mean_data_,
      const mean_t* var_data_,
      NormConfig cfg_,
      const scalar_t* dY_data_,
      const scalar_t* X_data_,
      weight_t* dg_data_,
      weight_t* db_data_)
      : mean_data(mean_data_),
        var_data(var_data_),
        cfg(cfg_),
        dY_data(dY_data_),
        X_data(X_data_),
        dg_data(dg_data_),
        db_data(db_data_),
        local_sum1(),
        local_sum2() {}

 private:
  const mean_t* mean_data;
  const mean_t* var_data;
  NormConfig cfg;
  const scalar_t* dY_data;
  const scalar_t* X_data;
  weight_t* dg_data;
  weight_t* db_data;
  sycl_local_acc_t<accscalar_t, 3> local_sum1;
  sycl_local_acc_t<accscalar_t, 3> local_sum2;
};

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

  using vec_t = aligned_vector<scalar_t, vec_size>;
  using weight_vec_t = aligned_vector<weight_t, vec_size>;

  sycl::range<3> local_range{
      1, (size_t)cfg.block_row, (size_t)cfg.workgroup_size};
  sycl::range<3> global_range{
      (size_t)cfg.workgroup_num,
      (size_t)cfg.block_row,
      (size_t)cfg.workgroup_size};

  GammaBetaBackwardSimpleKernelFunctor<
      scalar_t,
      accscalar_t,
      mean_t,
      weight_t,
      vec_size,
      vec_t,
      weight_vec_t,
      rms_norm>
      kfn(mean_data, var_data, cfg, dY_data, X_data, dg_data, db_data);

  sycl_kernel_submit(global_range, local_range, getCurrentSYCLQueue(), kfn);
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
  int tile_size_m;
  int tile_size_n;
  int num_tile_m;
  int num_tile_n;
};

inline LayerNormBwdTileConfig layer_norm_bwd_tile_config_select(
    int64_t M,
    int64_t N,
    int64_t thread_slots,
    size_t local_size_x = 8) {
  int tile_size_m = 1024;
  int tile_size_n = N < 32 ? static_cast<int>(N) : 32;
  int num_tile_m = (M + tile_size_m - 1) / tile_size_m;
  int num_tile_n = (N + tile_size_n - 1) / tile_size_n;
  bool adjust_m = true;

  // for M = 64*1024, N = 1, we choose tile size (256, 16) on pvc
  for (int i = 0; i < 3; ++i) {
    // each work-group has local_size_x * SIMD work-items, i.e. local_size_x
    // sub-groups (HW threads) of size SIMD
    if (num_tile_m * num_tile_n * local_size_x * 2 > thread_slots) {
      break;
    }

    // occupancy <= 50%
    if (adjust_m) {
      tile_size_m /= 2;
      num_tile_m = (M + tile_size_m - 1) / tile_size_m;
      adjust_m = false;
    } else {
      tile_size_n = std::max(1, tile_size_n / 2);
      num_tile_n = (N + tile_size_n - 1) / tile_size_n;
      adjust_m = true;
    }
  }

  return {tile_size_m, tile_size_n, num_tile_m, num_tile_n};
}

template <
    typename scalar_t,
    typename mean_t,
    typename weight_t,
    bool rms_norm = false>
void layer_norm_backward_kernel_impl(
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

  if (dX->defined()) {
    // backward data
    const scalar_t* X_data = X.const_data_ptr<scalar_t>();
    const scalar_t* dY_data = dY.const_data_ptr<scalar_t>();
    scalar_t* dX_data = dX->data_ptr<scalar_t>();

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
  // use two stage col reduction if norm config occupancy < 50%
  // TODO: we can relax this restriction in future for better perf
  bool use_two_stage_col_reduction =
      (dY.dtype() == kFloat || dY.dtype() == kBFloat16 ||
       dY.dtype() == kHalf) &&
      norm_config_global_size / at::xpu::getDeviceMaxSubGroupSize() * 2 <=
          thread_slots;
  // The original dispatch condition was copied from cuda, which uses
  // M > 64 * 1024 && N / 32 < sm_count / 2 to parallelize in the M dimension
  // (32 is the SIMD size). On XPU it was
  // M > xe_core_count * 1024 && N / 32 < xe_core_count * 2. The M check is now
  // replaced by the serial chain cost model below.
  int xe_core_count = at::xpu::getDeviceXeCoreCount();
  int tile_n = N / 32;

  const size_t local_size_x = 8;
  const size_t SIMD = 32;
  // workgroup size is 256
  // slm is 16KB, 64*32 float * 2
  // elements_per_thread is at least 16
  const int elements_per_thread = 16;
  // TODO: Consider tuning the tile size selection logic (tile_size_m,
  // tile_size_n) and occupancy calculation
  const auto tile_config =
      layer_norm_bwd_tile_config_select(M, N, thread_slots, local_size_x);
  const int tile_size_m = tile_config.tile_size_m;
  const int tile_size_n = tile_config.tile_size_n;
  const int num_tile_m = tile_config.num_tile_m;
  const int num_tile_n = tile_config.num_tile_n;

  size_t num_workgroup = std::min(
      num_tile_m * num_tile_n, static_cast<int>(thread_slots / local_size_x));

  // Choose two-stage path when its serial chain of each work-item is shorter.
  // Assumption: the serial row iterations per work-item dominate the cost, so
  // only those are compared. The fixed costs of the two-stage path (two
  // {num_tile_m, N} scratch allocations, the finalize kernel launch) are not
  // modeled, so near the crossover point the two-stage path may be chosen
  // even if it is slightly slower end to end.
  int64_t simple_serial_iters_per_item =
      (M + config_w.block_row - 1) / config_w.block_row;
  int64_t two_stage_serial_iters_per_item = tile_size_m / local_size_x *
      ((num_tile_m * num_tile_n + num_workgroup - 1) / num_workgroup);

  if (use_two_stage_col_reduction && tile_n < xe_core_count * 2 &&
      simple_serial_iters_per_item > two_stage_serial_iters_per_item) {
    // tile size can be (1024,32), (512,32), (512,16), (256, 16)
    // Modifying these parameters (num_subgroup, workgroup_size, tile_size,
    // elements_per_thread) will alter the kernel configuration, potentially
    // affecting performance and behavior.
    const scalar_t* dY_data = dY.const_data_ptr<scalar_t>();
    const scalar_t* X_data = X.const_data_ptr<scalar_t>();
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

    if (dgamma->defined() && dbeta->defined()) {
      GammaBetaReduceFunctor<
          scalar_t,
          accscalar_t,
          mean_t,
          weight_t,
          true,
          true,
          rms_norm>
          kfn(mean_data,
              var_data,
              dY_data,
              X_data,
              dgamma_blocks_ptr,
              dbeta_blocks_ptr,
              num_tile_m,
              num_tile_n,
              tile_size_m,
              tile_size_n,
              elements_per_thread,
              local_size_x,
              M,
              N);

      sycl_kernel_submit<
          GammaBetaReduceFunctor<
              scalar_t,
              accscalar_t,
              mean_t,
              weight_t,
              true,
              true,
              rms_norm>,
          3>(
          {num_workgroup,
           local_size_x,
           static_cast<size_t>(tile_size_n < SIMD ? tile_size_n : SIMD)},
          {1,
           local_size_x,
           static_cast<size_t>(tile_size_n < SIMD ? tile_size_n : SIMD)},
          getCurrentSYCLQueue(),
          kfn);
    } else if (dgamma->defined() && !dbeta->defined()) {
      GammaBetaReduceFunctor<
          scalar_t,
          accscalar_t,
          mean_t,
          weight_t,
          true,
          false,
          rms_norm>
          kfn(mean_data,
              var_data,
              dY_data,
              X_data,
              dgamma_blocks_ptr,
              dbeta_blocks_ptr,
              num_tile_m,
              num_tile_n,
              tile_size_m,
              tile_size_n,
              elements_per_thread,
              local_size_x,
              M,
              N);

      sycl_kernel_submit<
          GammaBetaReduceFunctor<
              scalar_t,
              accscalar_t,
              mean_t,
              weight_t,
              true,
              false,
              rms_norm>,
          3>(
          {num_workgroup,
           local_size_x,
           static_cast<size_t>(tile_size_n < SIMD ? tile_size_n : SIMD)},
          {1,
           local_size_x,
           static_cast<size_t>(tile_size_n < SIMD ? tile_size_n : SIMD)},
          getCurrentSYCLQueue(),
          kfn);
    } else if (!dgamma->defined() && dbeta->defined()) {
      GammaBetaReduceFunctor<
          scalar_t,
          accscalar_t,
          mean_t,
          weight_t,
          false,
          true,
          rms_norm>
          kfn(mean_data,
              var_data,
              dY_data,
              X_data,
              dgamma_blocks_ptr,
              dbeta_blocks_ptr,
              num_tile_m,
              num_tile_n,
              tile_size_m,
              tile_size_n,
              elements_per_thread,
              local_size_x,
              M,
              N);

      sycl_kernel_submit<
          GammaBetaReduceFunctor<
              scalar_t,
              accscalar_t,
              mean_t,
              weight_t,
              false,
              true,
              rms_norm>,
          3>(
          {num_workgroup,
           local_size_x,
           static_cast<size_t>(tile_size_n < SIMD ? tile_size_n : SIMD)},
          {1,
           local_size_x,
           static_cast<size_t>(tile_size_n < SIMD ? tile_size_n : SIMD)},
          getCurrentSYCLQueue(),
          kfn);
    } else {
      return;
    }

    // Output pointer is non-null iff its partials buffer was allocated; for
    // rms_norm dbeta is never written. Do not gate on dbeta->defined().
    const size_t finalize_cols = (N + kGammaBetaFinalizeCols - 1) /
        kGammaBetaFinalizeCols * kGammaBetaFinalizeCols;
    sycl_kernel_submit<gamma_beta_finalize_kernel<accscalar_t, weight_t>>(
        sycl::range<2>(kGammaBetaFinalizeRows, finalize_cols),
        sycl::range<2>(kGammaBetaFinalizeRows, kGammaBetaFinalizeCols),
        getCurrentSYCLQueue(),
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
        layer_norm_kernel_impl<scalar_t, acc_t>(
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
          layer_norm_backward_kernel_impl<scalar_t, accscalar_t, scalar_t>(
              dY.contiguous(), X, mean, rstd, gamma, M, N, dX, dgamma, dbeta);
        });
  }
}

// ===================================================================
// RMS Norm kernel implementation (ported from ipex/src/rms_norm.cpp)
// ===================================================================

namespace rms_norm_impl_detail {

constexpr int granularity = 16;

inline int next_pow2(int val) {
  int result = 1;
  while (result < val)
    result <<= 1;
  return result;
}

} // namespace rms_norm_impl_detail

template <
    typename T,
    typename T_ACC,
    int UNROLL,
    int threadsPerGroup,
    int maxThreads>
struct RmsNormKernelFunctor : public __SYCL_KER_CONFIG_CONVENTION__ {
  static constexpr int T_per_load =
      rms_norm_impl_detail::granularity / sizeof(T);

  SYCL_REQD_SUB_GROUP_SIZE(SIMD)
  void operator()(sycl::nd_item<2> item_id) const {
    constexpr int groups_per_block = maxThreads / threadsPerGroup;
    const int row_in_block = item_id.get_local_id(0);
    const int tid = item_id.get_local_id(1);
    const int row_idx =
        item_id.get_group(1) * groups_per_block + row_in_block;

    if (row_idx >= M_)
      return;

    const int thread_offset = tid * T_per_load;
    const int stride = threadsPerGroup * T_per_load;

    float var_sum = 0.f;
    const T* input_base = X_ + static_cast<int64_t>(row_idx) * N_;

    T local_buffer[UNROLL * T_per_load];

#pragma unroll
    for (int i = 0; i < UNROLL; i++) {
      T* iteration_buffer = local_buffer + i * T_per_load;
      const int iter_offset = i * stride + thread_offset;

      if (aligned_mode_) {
        const bool do_loads = (iter_offset < N_);
        if (do_loads) {
          using vec_t = aligned_vector<T, T_per_load>;
          *reinterpret_cast<vec_t*>(iteration_buffer) =
              *reinterpret_cast<const vec_t*>(input_base + iter_offset);
        } else {
#pragma unroll
          for (int j = 0; j < T_per_load; j++)
            iteration_buffer[j] = T(0);
        }
#pragma unroll
        for (int j = 0; j < T_per_load; j++) {
          float up_cast = static_cast<float>(iteration_buffer[j]);
          var_sum += up_cast * up_cast;
        }
      } else {
#pragma unroll
        for (int j = 0; j < T_per_load; j++) {
          const int idx = iter_offset + j;
          T v = (idx < N_) ? input_base[idx] : T(0);
          iteration_buffer[j] = v;
          float up_cast = static_cast<float>(v);
          var_sum += up_cast * up_cast;
        }
      }
    }

    auto sg = item_id.get_sub_group();

    if constexpr (threadsPerGroup <= SIMD) {
      int sg_local_id = sg.get_local_linear_id();
      int local_tid = sg_local_id % threadsPerGroup;

#pragma unroll
      for (int offset = threadsPerGroup / 2; offset > 0; offset >>= 1) {
        float shifted = sycl::shift_group_left(sg, var_sum, offset);
        if (local_tid < offset) {
          var_sum += shifted;
        }
      }

      int partition_in_sg = sg_local_id / threadsPerGroup;
      var_sum = sycl::select_from_group(
          sg, var_sum, partition_in_sg * threadsPerGroup);
    } else {
#pragma unroll
      for (int offset = SIMD / 2; offset > 0; offset >>= 1) {
        var_sum += sycl::shift_group_left(sg, var_sum, offset);
      }

      constexpr int num_warps = threadsPerGroup / SIMD;
      int sg_local_id = sg.get_local_linear_id();
      int warp_id = tid / SIMD;

      if (sg_local_id == 0) {
        shared_[warp_id] = var_sum;
      }
      sycl::group_barrier(item_id.get_group());

      if (warp_id == 0) {
        var_sum =
            (sg_local_id < num_warps) ? shared_[sg_local_id] : 0.f;
#pragma unroll
        for (int offset = SIMD / 2; offset > 0; offset >>= 1) {
          var_sum += sycl::shift_group_left(sg, var_sum, offset);
        }
        if (sg_local_id == 0) {
          shared_[0] = var_sum;
        }
      }
      sycl::group_barrier(item_id.get_group());
      var_sum = shared_[0];
    }

    const float var = var_sum / static_cast<float>(N_);
    const float denom = sycl::rsqrt(var + epsilon_);

    T* block_output = Y_ + static_cast<int64_t>(row_idx) * N_;

#pragma unroll
    for (int i = 0; i < UNROLL; i++) {
      T* iteration_buffer = local_buffer + i * T_per_load;
      const int iter_offset = i * stride + thread_offset;

      T gamma_local[T_per_load];
      if (aligned_mode_) {
        if (gamma_ != nullptr && iter_offset < N_) {
          using vec_t = aligned_vector<T, T_per_load>;
          *reinterpret_cast<vec_t*>(gamma_local) =
              *reinterpret_cast<const vec_t*>(gamma_ + iter_offset);
        } else {
#pragma unroll
          for (int j = 0; j < T_per_load; j++)
            gamma_local[j] = T(0);
        }
      } else {
        if (gamma_ != nullptr) {
#pragma unroll
          for (int j = 0; j < T_per_load; j++) {
            const int idx = iter_offset + j;
            gamma_local[j] = (idx < N_) ? gamma_[idx] : T(0);
          }
        }
      }

#pragma unroll
      for (int j = 0; j < T_per_load; j++) {
        float val = static_cast<float>(iteration_buffer[j]) * denom;
        if (gamma_ != nullptr) {
          val *= static_cast<float>(gamma_local[j]);
        }
        iteration_buffer[j] = static_cast<T>(val);
      }

      if (aligned_mode_) {
        if (iter_offset < N_) {
          using vec_t = aligned_vector<T, T_per_load>;
          *reinterpret_cast<vec_t*>(block_output + iter_offset) =
              *reinterpret_cast<const vec_t*>(iteration_buffer);
        }
      } else {
#pragma unroll
        for (int j = 0; j < T_per_load; j++) {
          const int idx = iter_offset + j;
          if (idx < N_) {
            block_output[idx] = iteration_buffer[j];
          }
        }
      }
    }

    if (tid == 0 && rstd_ != nullptr) {
      rstd_[row_idx] = static_cast<T_ACC>(denom);
    }
  }

  void sycl_ker_config_convention(sycl::handler& cgh) {
    constexpr int shared_size =
        (threadsPerGroup > SIMD) ? (threadsPerGroup / SIMD) : 1;
    shared_ = sycl_local_acc_t<float>(shared_size, cgh);
  }

  RmsNormKernelFunctor(
      int N,
      int M,
      float epsilon,
      const T* X,
      const T* gamma,
      T* Y,
      T_ACC* rstd,
      bool aligned_mode)
      : N_(N),
        M_(M),
        epsilon_(epsilon),
        X_(X),
        gamma_(gamma),
        Y_(Y),
        rstd_(rstd),
        aligned_mode_(aligned_mode) {}

 private:
  int N_;
  int M_;
  float epsilon_;
  const T* X_;
  const T* gamma_;
  T* Y_;
  T_ACC* rstd_;
  bool aligned_mode_;
  sycl_local_acc_t<float> shared_;
};

// Large-N / arbitrary-N RMSNorm kernel: one workgroup per row.
template <typename T, typename T_ACC, int TPB>
struct RmsNormLargeNKernelFunctor
    : public __SYCL_KER_CONFIG_CONVENTION__ {
  static constexpr int T_per_load =
      rms_norm_impl_detail::granularity / sizeof(T);
  static constexpr int NWARPS = TPB / SIMD;

  SYCL_REQD_SUB_GROUP_SIZE(SIMD)
  void operator()(sycl::nd_item<1> item_id) const {
    const int row = static_cast<int>(item_id.get_group(0));
    if (row >= M_)
      return;
    const int tid = static_cast<int>(item_id.get_local_id(0));

    const T* row_in = X_ + static_cast<int64_t>(row) * N_;
    T* row_out = Y_ + static_cast<int64_t>(row) * N_;

    float var_sum = 0.f;
    if (can_vec_) {
      using vec_t = aligned_vector<T, T_per_load>;
      const int n_vec = N_ / T_per_load;
      const int tail_start = n_vec * T_per_load;
      const vec_t* X_vec = reinterpret_cast<const vec_t*>(row_in);
      for (int i = tid; i < n_vec; i += TPB) {
        vec_t v = X_vec[i];
#pragma unroll
        for (int j = 0; j < T_per_load; ++j) {
          float f = static_cast<float>(v.val[j]);
          var_sum += f * f;
        }
      }
      for (int i = tail_start + tid; i < N_; i += TPB) {
        float f = static_cast<float>(row_in[i]);
        var_sum += f * f;
      }
    } else {
      for (int i = tid; i < N_; i += TPB) {
        float f = static_cast<float>(row_in[i]);
        var_sum += f * f;
      }
    }

    auto sg = item_id.get_sub_group();
#pragma unroll
    for (int off = SIMD / 2; off > 0; off >>= 1) {
      var_sum += sycl::shift_group_left(sg, var_sum, off);
    }
    const int sg_lane = static_cast<int>(sg.get_local_linear_id());
    const int wid = tid / SIMD;
    if (sg_lane == 0) {
      shared_[wid] = var_sum;
    }
    sycl::group_barrier(item_id.get_group());
    if (wid == 0) {
      float v = (sg_lane < NWARPS) ? shared_[sg_lane] : 0.f;
#pragma unroll
      for (int off = SIMD / 2; off > 0; off >>= 1) {
        v += sycl::shift_group_left(sg, v, off);
      }
      if (sg_lane == 0) {
        shared_[0] = v;
      }
    }
    sycl::group_barrier(item_id.get_group());
    const float total = shared_[0];
    const float denom =
        sycl::rsqrt(total / static_cast<float>(N_) + epsilon_);

    if (can_vec_) {
      using vec_t = aligned_vector<T, T_per_load>;
      const int n_vec = N_ / T_per_load;
      const int tail_start = n_vec * T_per_load;
      const vec_t* X_vec = reinterpret_cast<const vec_t*>(row_in);
      const vec_t* G_vec = (gamma_ != nullptr)
          ? reinterpret_cast<const vec_t*>(gamma_)
          : nullptr;
      vec_t* Y_vec = reinterpret_cast<vec_t*>(row_out);
      for (int i = tid; i < n_vec; i += TPB) {
        vec_t v = X_vec[i];
        vec_t g;
        if (G_vec != nullptr) {
          g = G_vec[i];
        }
        vec_t out;
#pragma unroll
        for (int j = 0; j < T_per_load; ++j) {
          float val = static_cast<float>(v.val[j]) * denom;
          if (G_vec != nullptr) {
            val *= static_cast<float>(g.val[j]);
          }
          out.val[j] = static_cast<T>(val);
        }
        Y_vec[i] = out;
      }
      for (int i = tail_start + tid; i < N_; i += TPB) {
        float val = static_cast<float>(row_in[i]) * denom;
        if (gamma_ != nullptr) {
          val *= static_cast<float>(gamma_[i]);
        }
        row_out[i] = static_cast<T>(val);
      }
    } else {
      for (int i = tid; i < N_; i += TPB) {
        float val = static_cast<float>(row_in[i]) * denom;
        if (gamma_ != nullptr) {
          val *= static_cast<float>(gamma_[i]);
        }
        row_out[i] = static_cast<T>(val);
      }
    }

    if (tid == 0 && rstd_ != nullptr) {
      rstd_[row] = static_cast<T_ACC>(denom);
    }
  }

  void sycl_ker_config_convention(sycl::handler& cgh) {
    shared_ = sycl_local_acc_t<float>(NWARPS, cgh);
  }

  RmsNormLargeNKernelFunctor(
      int N,
      int M,
      float epsilon,
      const T* X,
      const T* gamma,
      T* Y,
      T_ACC* rstd,
      bool can_vec)
      : N_(N),
        M_(M),
        epsilon_(epsilon),
        X_(X),
        gamma_(gamma),
        Y_(Y),
        rstd_(rstd),
        can_vec_(can_vec) {}

 private:
  int N_;
  int M_;
  float epsilon_;
  const T* X_;
  const T* gamma_;
  T* Y_;
  T_ACC* rstd_;
  bool can_vec_;
  sycl_local_acc_t<float> shared_;
};

template <typename T, typename T_ACC>
void launch_rms_norm_large_n_kernel(
    int N,
    int M,
    float eps,
    const T* X,
    const T* gamma,
    T* Y,
    T_ACC* rstd) {
  constexpr int TPB = 256;
  constexpr int T_per_load =
      rms_norm_impl_detail::granularity / sizeof(T);
  constexpr int alignment = T_per_load * sizeof(T);

  const bool can_vec = (N % T_per_load == 0) && (N >= T_per_load) &&
      can_vectorize(X, alignment) && can_vectorize(Y, alignment) &&
      (gamma == nullptr || can_vectorize(gamma, alignment));

  using KernelClass = RmsNormLargeNKernelFunctor<T, T_ACC, TPB>;
  KernelClass kfn(N, M, eps, X, gamma, Y, rstd, can_vec);
  sycl::range<1> local_range(static_cast<size_t>(TPB));
  sycl::range<1> global_range(static_cast<size_t>(M) * TPB);
  auto queue = getCurrentSYCLQueue();
  sycl_kernel_submit(global_range, local_range, queue, kfn);
}

#define LAUNCH_RMS_NORM_IPEX(UNROLL_VAL, TPG, MAXT)                          \
  do {                                                                       \
    using KernelClass =                                                      \
        RmsNormKernelFunctor<T, T_ACC, UNROLL_VAL, TPG, MAXT>;                \
    KernelClass kfn(                                                         \
        N_int,                                                               \
        M_int,                                                               \
        eps_f,                                                               \
        X_data,                                                              \
        gamma_data,                                                          \
        Y_data,                                                              \
        rstd_data,                                                           \
        aligned_mode);                                                       \
    sycl::range<2> local_range{                                              \
        static_cast<size_t>(groups_per_block), static_cast<size_t>(TPG)};    \
    sycl::range<2> global_range{                                             \
        static_cast<size_t>(groups_per_block),                               \
        static_cast<size_t>(groups_launch) * static_cast<size_t>(TPG)};      \
    sycl_kernel_submit(global_range, local_range, queue, kfn);               \
  } while (0)

template <typename T, typename T_ACC>
void rms_norm_kernel_impl(
    const Tensor& X,
    const Tensor& gamma,
    int64_t M,
    int64_t N,
    T_ACC eps,
    Tensor* Y,
    Tensor* rstd) {
  constexpr int T_per_load =
      rms_norm_impl_detail::granularity / sizeof(T);

  const T* X_data = X.const_data_ptr<T>();
  const T* gamma_data =
      gamma.defined() ? gamma.const_data_ptr<T>() : nullptr;
  T* Y_data = Y->data_ptr<T>();
  T_ACC* rstd_data = rstd->data_ptr<T_ACC>();

  // Dispatch:
  //   N <= 16384: IPEX-ported kernel (arbitrary-N via aligned fast path +
  //               scalar masked fallback).
  //   N >  16384: Large-N kernel (one workgroup per row).
  constexpr int kIpexMaxN = 16384;

  if (N > kIpexMaxN) {
    launch_rms_norm_large_n_kernel<T, T_ACC>(
        static_cast<int>(N),
        static_cast<int>(M),
        static_cast<float>(eps),
        X_data,
        gamma_data,
        Y_data,
        rstd_data);
    return;
  }

  const int N_int = static_cast<int>(N);
  const int M_int = static_cast<int>(M);
  const float eps_f = static_cast<float>(eps);

  constexpr int maxThreads = 256;
  constexpr int internalUnroll = sizeof(T) == 4 ? 4 : 2;

  const bool is_subblock_schedule = (N_int <= 128);
  const int h_per_step =
      is_subblock_schedule ? T_per_load : T_per_load * internalUnroll;

  const int one_step_threads =
      rms_norm_impl_detail::next_pow2((N_int + h_per_step - 1) / h_per_step);
  const int threads_per_group =
      (one_step_threads < maxThreads) ? one_step_threads : maxThreads;

  const int groups_per_block_max = is_subblock_schedule
      ? (maxThreads + threads_per_group - 1) / threads_per_group
      : 1;
  const int groups_per_block =
      (M_int < groups_per_block_max) ? M_int : groups_per_block_max;
  const int groups_launch =
      (M_int + groups_per_block - 1) / groups_per_block;

  const int elems_per_step = threads_per_group * h_per_step;
  const int external_unroll =
      (N_int + elems_per_step - 1) / elems_per_step;

  auto queue = getCurrentSYCLQueue();

  constexpr int kAlignBytes = rms_norm_impl_detail::granularity; // 16
  const bool aligned_mode = (N_int % T_per_load == 0) &&
      can_vectorize(X_data, kAlignBytes) &&
      can_vectorize(Y_data, kAlignBytes) &&
      (gamma_data == nullptr || can_vectorize(gamma_data, kAlignBytes));

  if (is_subblock_schedule) {
    if (threads_per_group == 1) {
      LAUNCH_RMS_NORM_IPEX(1, 1, maxThreads);
    } else if (threads_per_group == 2) {
      LAUNCH_RMS_NORM_IPEX(1, 2, maxThreads);
    } else if (threads_per_group == 4) {
      LAUNCH_RMS_NORM_IPEX(1, 4, maxThreads);
    } else if (threads_per_group == 8) {
      LAUNCH_RMS_NORM_IPEX(1, 8, maxThreads);
    } else if (threads_per_group == 16) {
      LAUNCH_RMS_NORM_IPEX(1, 16, maxThreads);
    } else if (threads_per_group == 32) {
      LAUNCH_RMS_NORM_IPEX(1, 32, maxThreads);
    }
  } else if (external_unroll == 1) {
    LAUNCH_RMS_NORM_IPEX(1 * internalUnroll, maxThreads, maxThreads);
  } else if (external_unroll == 2) {
    LAUNCH_RMS_NORM_IPEX(2 * internalUnroll, maxThreads, maxThreads);
  } else if (external_unroll == 3) {
    LAUNCH_RMS_NORM_IPEX(3 * internalUnroll, maxThreads, maxThreads);
  } else if (external_unroll == 4) {
    LAUNCH_RMS_NORM_IPEX(4 * internalUnroll, maxThreads, maxThreads);
  }
}

#undef LAUNCH_RMS_NORM_IPEX

// ===================================================================
// End of RMS Norm kernel implementation
// ===================================================================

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
        rms_norm_kernel_impl<scalar_t, acc_t>(
            X, gamma, M, N, static_cast<acc_t>(eps), Y, rstd);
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
        layer_norm_backward_kernel_impl<scalar_t, accscalar_t, scalar_t, true>(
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
