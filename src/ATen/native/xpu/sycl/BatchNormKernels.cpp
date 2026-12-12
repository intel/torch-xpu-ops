/*
 * Copyright 2020-2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 */

#include <ATen/AccumulateType.h>
#include <ATen/Dispatch.h>
#include <ATen/ceil_div.h>
#include <ATen/core/TensorAccessor.h>
#include <ATen/native/CanUse32BitIndexMath.h>
#include <ATen/native/ReduceOps.h>
#include <ATen/native/Resize.h>
#include <ATen/native/StridedRandomAccessor.h>
#include <ATen/native/TensorIterator.h>
#include <ATen/native/xpu/sycl/IntegerDivider.h>
#include <ATen/native/xpu/sycl/Loops.h>
#include <ATen/native/xpu/sycl/MemoryAccess.h>
#include <ATen/native/xpu/sycl/Reduce.h>
#include <ATen/native/xpu/sycl/ResizeKernel.h>
#include <ATen/native/xpu/sycl/WelfordNorm.h>
#include <ATen/ops/empty_like.h>
#include <ATen/ops/from_blob.h>
#include <ATen/ops/zeros.h>
#include <ATen/xpu/XPUContext.h>
#include <comm/SYCLContext.h>
#include <comm/SYCLHelpers.h>
#include <comm/XPUMathCompat.h>

#include <ATen/native/xpu/sycl/BatchNormKernels.h>

#include <cstdint>
#include <type_traits>

namespace at {
namespace native {
namespace xpu {

#define SIMD32 32
#define SIMD16 16
#define PREFERRED_VEC_SIZE \
  2 // To reduce register spill, we should not allocate too many

// ========================== batch_norm utils ==========================

ScalarType first_type() {
  return ScalarType::Undefined;
}

template <typename... Args>
ScalarType first_type(const Tensor& arg, const Args&... parameters) {
  return arg.defined() ? arg.scalar_type() : first_type(parameters...);
}

// A transform is mixed type if the parameters are higher precision than the
// input
template <typename... Args>
bool is_mixed_type(const Tensor& input, const Args&... parameters) {
  const auto parameter_type = first_type(parameters...);
  return (
      (parameter_type != ScalarType::Undefined) &&
      (parameter_type != input.scalar_type()));
}

inline bool batch_norm_use_channels_last_kernels(const at::Tensor& self) {
  return (
      self.is_contiguous(at::MemoryFormat::ChannelsLast) ||
      self.is_contiguous(at::MemoryFormat::ChannelsLast3d) ||
      (self.is_contiguous() && self.strides()[1] == 1));
}

enum class Impl {
  Contiguous,
  ChannelsLast,
  General,
};

inline Impl batch_norm_choose_impl(const Tensor& self) {
  if (!canUse32BitIndexMath(self)) {
    return Impl::General;
  }

  if (self.is_contiguous()) {
    return self.strides()[1] == 1 ? Impl::ChannelsLast : Impl::Contiguous;
  }

  if (self.is_contiguous(at::MemoryFormat::ChannelsLast)) {
    return Impl::ChannelsLast;
  }

  return Impl::General;
}

inline Impl batch_norm_choose_impl(const Tensor& in1, const Tensor& in2) {
  auto imp1 = batch_norm_choose_impl(in1);
  if (imp1 == Impl::General) {
    return imp1;
  }
  auto imp2 = batch_norm_choose_impl(in2);
  return imp1 == imp2 ? imp1 : Impl::General;
}

template <
    typename scalar_t,
    int64_t dim,
    template <typename U> class PtrTraits = DefaultPtrTraits,
    typename index_t = int64_t>
static GenericPackedTensorAccessor<scalar_t, dim, PtrTraits, index_t>
get_packed_accessor(const Tensor& t, std::string_view var_name) {
  constexpr auto expect_type =
      c10::CppTypeToScalarType<std::remove_const_t<scalar_t>>::value;
  const auto actual_type = t.scalar_type();
  TORCH_CHECK(
      actual_type == expect_type,
      "Expected ",
      var_name,
      " to have type ",
      expect_type,
      " but got ",
      actual_type);
  return t.generic_packed_accessor<scalar_t, dim, PtrTraits, index_t>();
}

template <
    typename scalar_t,
    int64_t dim,
    template <typename U> class PtrTraits = DefaultPtrTraits,
    typename index_t = int64_t>
static GenericPackedTensorAccessor<scalar_t, dim, PtrTraits, index_t>
packed_accessor_or_dummy(const Tensor& t, std::string_view var_name) {
  if (!t.defined()) {
    const std::array<index_t, dim> zeros{{0}};
    return GenericPackedTensorAccessor<scalar_t, dim, PtrTraits, index_t>(
        nullptr, zeros.data(), zeros.data());
  }
  return get_packed_accessor<scalar_t, dim, PtrTraits, index_t>(t, var_name);
}

struct InvStd {
  template <typename T>
  inline T operator()(T var, double epsilon) const {
    T invstd = 0.0f;
    if (var != static_cast<T>(0.0f) || epsilon != static_cast<T>(0.0f)) {
      invstd = sycl::rsqrt(var + static_cast<T>(epsilon));
    }
    return invstd;
  }
};

struct Var {
  template <typename T>
  inline T operator()(T var, double epsilon) const {
    return var;
  }
};

template <class KernelClass>
int get_max_group_size(int simd = SIMD32) {
  // The max work group size required by batch_norm needs to ensure that the two
  // subgroup reduces can obtain correct results.
  int max_size = at::xpu::getKernelMaxWorkGroupSize<KernelClass>();
  int shfl2_restricted_size = simd * simd;
  return max_size > shfl2_restricted_size ? shfl2_restricted_size : max_size;
}

template <class KernelClass>
int get_num_threads(int nelem, int restricted_simd = SIMD32) {
  int max_size = get_max_group_size<KernelClass>(restricted_simd);
  int thread_sizes[5] = {32, 64, 128, 256, max_size};
  for (int i = 0; i < 5; ++i) {
    if (nelem <= thread_sizes[i]) {
      return thread_sizes[i];
    }
  }
  return max_size;
}

int get_dev_max_group_size(int simd = SIMD32) {
  // The max work group size required by batch_norm needs to ensure that the two
  // subgroup reduces can obtain correct results.
  int max_size = at::xpu::getDeviceMaxWorkGroupSize();
  int shfl2_restricted_size = simd * simd;
  return max_size > shfl2_restricted_size ? shfl2_restricted_size : max_size;
}

int get_num_threads_by_dev_max_group_size(
    int nelem,
    int restricted_simd = SIMD32) {
  int max_size = get_dev_max_group_size(restricted_simd);
  int thread_sizes[5] = {32, 64, 128, 256, max_size};
  for (int i = 0; i < 5; ++i) {
    if (nelem <= thread_sizes[i]) {
      return thread_sizes[i];
    }
  }
  return max_size;
}

int get_prefer_simd(int numPlane, int nHw) {
  // decide SIMD: SIMD32 or SIMD16

  auto dev_id = at::xpu::current_device();
  auto* dev_prop = at::xpu::getDeviceProperties(dev_id);
  const auto& sub_group_sizes = dev_prop->sub_group_sizes;
  const bool supports_simd16 =
      std::find(sub_group_sizes.begin(), sub_group_sizes.end(), SIMD16) !=
      sub_group_sizes.end();
  const bool supports_simd32 =
      std::find(sub_group_sizes.begin(), sub_group_sizes.end(), SIMD32) !=
      sub_group_sizes.end();
  TORCH_CHECK(
      supports_simd16 || supports_simd32,
      "BatchNorm requires a 16- or 32-lane subgroup");
  if (!supports_simd32)
    return SIMD16;
  if (!supports_simd16)
    return SIMD32;

  // Devices that also report SIMD8 (for example Arc A-series) have always been
  // launched with SIMD16 by the kernels that call this function.
  constexpr int SIMD8 = 8;
  if (std::find(sub_group_sizes.begin(), sub_group_sizes.end(), SIMD8) !=
      sub_group_sizes.end())
    return SIMD16;

  // Both subgroup sizes are available: choose based on the workload.
  if (nHw <= SIMD16)
    return SIMD16;
  if (nHw <= SIMD32)
    return SIMD32;

  int64_t target_tile_size = at::xpu::getDeviceMaxWorkItems(dev_id);
  // for work group barrier perf
  int64_t wg_size = at::xpu::getDeviceMaxSubGroupSize(dev_id) *
      dev_prop->gpu_hw_threads_per_eu;
  // When setting wg_size 256 can achieve high occupancy, use SIMD16.
  if (wg_size * numPlane >= target_tile_size)
    return SIMD16;
  // For latency cases.
  if (nHw <= 1024 && numPlane > 128 && SIMD16 * SIMD16 >= wg_size) {
    return SIMD16;
  }
  return SIMD32;
}

template <typename scalar_t, typename accscalar_t>
struct Float2 {
  accscalar_t v1, v2;
  Float2() = default;

  Float2(accscalar_t v1, accscalar_t v2) : v1(v1), v2(v2) {}
  Float2(int v)
      : v1(static_cast<accscalar_t>(v)), v2(static_cast<accscalar_t>(v)) {}
  Float2& operator+=(const Float2& a) {
    v1 += a.v1;
    v2 += a.v2;
    return *this;
  }

  friend Float2 operator+(Float2 a, const Float2& b) {
    a += b;
    return a;
  }
};

template <typename scalar_t, typename accscalar_t, typename PTA>
struct GradOp {
  GradOp(accscalar_t m, const PTA& i, const PTA& g)
      : mean(m), input(i), grad_output(g) {}
  Float2<scalar_t, accscalar_t> operator()(int batch, int plane, int n) const {
    accscalar_t g = grad_output[batch][plane][n];
    accscalar_t c = static_cast<accscalar_t>(input[batch][plane][n]) - mean;
    return Float2<scalar_t, accscalar_t>(g, g * c);
  }
  const accscalar_t mean;
  const PTA& input;
  const PTA& grad_output;
};

template <
    int SIMD,
    typename accscalar_t,
    typename reduce_op,
    typename item_t,
    typename local_shared_t>
static inline void group_reduce(
    item_t item,
    int sub_group_num,
    accscalar_t& val,
    accscalar_t init,
    const local_shared_t& local_data,
    reduce_op bin_op) {
  auto sg = item.get_sub_group();
  uint32_t lane_id = sg.get_local_linear_id();
  uint32_t sg_id = sg.get_group_linear_id();

  // dynamic get SIMD width result in big performance drop
  // uint32_t SIMD = sg.get_local_range()[0];
#pragma unroll
  for (int i = 1; i < SIMD; i <<= 1) {
    val = bin_op(
        val, static_cast<accscalar_t>(sycl::shift_group_left(sg, val, i)));
  }
  if (sub_group_num == 1) {
    if (lane_id == 0) {
      local_data[0] = val;
    }
    sycl::group_barrier(item.get_group());
    val = local_data[0];

    return;
  }

  // reduce internal each subgroup, each subgroup will generate one result
  // there are WGroupSize/subGroupSize elements after this step
  if (lane_id == 0) {
    local_data[sg_id] = val;
  }
  sycl::group_barrier(item.get_group());

  // use one subgroup to reduce WGroupSize/subGroupSize elements
  // into the final result
  if (sg_id == 0) {
    val = init;
    if (lane_id < sub_group_num) {
      val = accscalar_t(local_data[lane_id]);
    }
    for (int i = lane_id + SIMD; i < sub_group_num; i += SIMD) {
      val = bin_op(val, static_cast<accscalar_t>(local_data[i]));
    }
#pragma unroll
    for (int i = 1; i < SIMD; i <<= 1) {
      val = bin_op(
          val, static_cast<accscalar_t>(sycl::shift_group_left(sg, val, i)));
      if (i >= ((sub_group_num + 1) >> 1))
        break;
    }

    // the 0th WI (the 0th WI in the 0th sub_group) generate the final
    // result
    if (lane_id == 0) {
      local_data[0] = val;
    }
  }

  sycl::group_barrier(item.get_group());
  val = local_data[0];
}

template <
    int SIMD,
    typename scalar_t,
    typename item_t,
    typename Op,
    typename PTA,
    typename local_shared_t>
scalar_t plane_reduce(
    item_t item,
    Op grad_op,
    PTA tensor,
    int plane,
    int sub_group_num,
    const local_shared_t& shared) {
  // first the reductions each thread does separately
  scalar_t sum_value = 0;
  for (int batch = item.get_local_id(0); batch < tensor.size(0);
       batch += item.get_local_range(0)) {
    for (int x = item.get_local_id(1); x < tensor.size(2);
         x += item.get_local_range(1)) {
      auto res = grad_op(batch, plane, x);
      sum_value += res;
    }
  }
  group_reduce<SIMD, scalar_t>(
      item,
      sub_group_num,
      sum_value,
      scalar_t(0),
      shared,
      [](scalar_t a, scalar_t b) { return a + b; });
  if (item.get_local_linear_id() == 0) {
    shared[0] = sum_value;
  }
  sycl::group_barrier(item.get_group());
  // Everyone picks it up, should be broadcast into the whole grad_input
  return shared[0];
}

constexpr int ELEMENTS_PER_ITER =
    4; // enables concurrency within each thread to hide latency
constexpr int ELEMENTS_PER_WORK_ITEM = 4;

// Upper bound on the channel count for which the channels-last SLM staging
// path is used by both the forward and backward elementwise kernels. Each
// work-group stages 4 * C * sizeof(accscalar_t) bytes of per-channel data in
// local memory; beyond this many channels the per-channel staging traffic
// outweighs the SLM reuse and the extra local-memory pressure can limit
// occupancy, so larger channel counts take the direct (non-SLM) vectorized
// path. The per-work-group footprint must also fit in local memory; see the
// dispatch helpers for that check.
constexpr int MAX_SLM_STRIDE = 1024;

std::tuple<sycl::range<2>, sycl::range<2>> get_adaptive_launch_config(
    int max_wg_size,
    const int reduction,
    const int stride,
    const bool coop_flag = false,
    const int loops_per_item = 1) {
  // The kernel max work-group size may not be a power of two (e.g. 768),
  // but the vertical merge halves group_y.
  max_wg_size = last_pow2(max_wg_size);
  int group_x = std::min(last_pow2(stride), 32);
  int group_y = std::min(
      last_pow2(at::ceil_div(reduction, loops_per_item)),
      max_wg_size / group_x);
  if (group_x * group_y != max_wg_size) {
    group_x = std::min(last_pow2(stride), max_wg_size / group_y);
  }

  int nwg_x = at::ceil_div(stride, group_x);
  int nwg_y = std::min(
      at::ceil_div(reduction, group_y * loops_per_item),
      int(at::xpu::getDeviceMaxWorkItems()) / (nwg_x * group_x) / (group_y));
  nwg_y = std::max(nwg_y, 1);

  if (coop_flag) {
    // it's not worth having a grid reduction if the reduction dimension is not
    // big enough
    nwg_y = nwg_y < 4 ? 1 : nwg_y;
  }

  sycl::range<2> local_range(group_y, group_x);
  sycl::range<2> global_range(nwg_y * group_y, nwg_x * group_x);

  return std::make_tuple(global_range, local_range);
}

template <typename T, typename C>
inline void welford_merge_element(
    C& count,
    T& mean,
    T& m2n,
    const C& count_new,
    const T& mean_new,
    const T& m2n_new) {
  T factor = T(1.0) / std::max(1, (count + count_new));
  T delta0 = mean - mean_new;
  mean = (mean_new * count_new + mean * count) * factor;
  m2n += m2n_new + delta0 * delta0 * count_new * count * factor;
  count += count_new;
}

// ========================== batch_norm_stats ==========================

template <
    int SIMD,
    typename VarTransform,
    typename input_scalar_t,
    typename stat_scalar_t,
    typename stat_accscalar_t,
    typename index_t>
struct BatchNormCollectStatisticsKernelFunctor
    : public __SYCL_KER_CONFIG_CONVENTION__ {
  SYCL_REQD_SUB_GROUP_SIZE(SIMD) void operator()(sycl::nd_item<2> item) const {
    int plane = item.get_group(1);
    int tid = item.get_local_linear_id();

    auto sg = item.get_sub_group();
    auto sg_lid = sg.get_local_linear_id();
    auto sg_id = sg.get_group_linear_id();

    // Compute the mean and variance across (batch, x/y/z)
    // this uses the Welford (in the for loop)/parallel algorithm (to sum
    // across the group)
    // https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance#Welford's_Online_algorithm
    // and the parallel algorithm on the same page.
    // We use two shuffles to reduce across the entire group.

    // first the reductions each thread does separately
    stat_accscalar_t avg = 0;
    stat_accscalar_t var_n = 0;
    int n = 0;
    for (int batch = item.get_local_id(0); batch < input_.size(0);
         batch += item.get_local_range(0)) {
      for (int x = item.get_local_id(1); x < input_.size(2);
           x += item.get_local_range(1)) {
        stat_accscalar_t v = input_[batch][plane][x];
        stat_accscalar_t d1 = v - avg;
        n++;
        avg += d1 / n;
        var_n += d1 * (v - avg);
      }
    }

    // first subgroupSum to get one value per thread to
    // one value per subgroup
#pragma unroll
    for (int i = 1; i < SIMD; i <<= 1) {
      stat_accscalar_t o_avg = sycl::permute_group_by_xor(sg, avg, i);
      int o_n = sycl::permute_group_by_xor(sg, n, i);
      stat_accscalar_t factor = static_cast<stat_accscalar_t>(1.0) /
          static_cast<stat_accscalar_t>(std::max(1, n + o_n));
      var_n += sycl::permute_group_by_xor(sg, var_n, i) +
          (avg - o_avg) * (avg - o_avg) * n * o_n * factor;
      avg = (n * avg + o_n * o_avg) * factor;
      n += o_n;
    }

    // this writes each subgroups item into shared memory
    if (sg_lid == 0) {
      shared_n_[sg_id] = n;
      shared_avg_var_[sg_id * 2] = avg;
      shared_avg_var_[sg_id * 2 + 1] = var_n;
    }
    sycl::group_barrier(item.get_group());
    // now have a second subgroupSum to reduce the intermediate values
    // from shared memory to a single number. The very first
    // thread writes it to shared memory.
    int num_sg = item.get_local_range(1) * item.get_local_range(0) / SIMD;
    if (tid < num_sg) {
      n = shared_n_[tid];
      avg = shared_avg_var_[2 * tid];
      var_n = shared_avg_var_[2 * tid + 1];
    } else {
      n = 0;
      avg = stat_accscalar_t(0);
      var_n = stat_accscalar_t(0);
    }
#pragma unroll
    for (int i = 1; i < SIMD; i <<= 1) {
      stat_accscalar_t o_avg = sycl::permute_group_by_xor(sg, avg, i);
      int o_n = sycl::permute_group_by_xor(sg, n, i);
      stat_accscalar_t factor = static_cast<stat_accscalar_t>(1.0) /
          static_cast<stat_accscalar_t>(std::max(1, n + o_n));
      var_n += sycl::permute_group_by_xor(sg, var_n, i) +
          (avg - o_avg) * (avg - o_avg) * n * o_n * factor;
      avg = (n * avg + o_n * o_avg) * factor;
      n += o_n;
    }

    // Save the mean, variance, and moving averages
    auto save_mean = save_mean_;
    auto save_transformed_var = save_transformed_var_;
    if (tid == 0) {
      if (save_mean_.data() != NULL) {
        save_mean[plane] = avg;
      }
      if (save_transformed_var_.data() != NULL) {
        save_transformed_var[plane] =
            VarTransform{}(var_n / (input_.size(0) * input_.size(2)), epsilon_);
      }
    }
  }

  void sycl_ker_config_convention(sycl::handler& cgh) {
    shared_n_ = sycl_local_acc_t<int, 1>(sycl::range<1>{(size_t)SIMD}, cgh);
    shared_avg_var_ = sycl_local_acc_t<stat_accscalar_t, 1>(
        sycl::range<1>{(size_t)SIMD * 2 * 2}, cgh);
  }

  BatchNormCollectStatisticsKernelFunctor(
      const GenericPackedTensorAccessor<
          const input_scalar_t,
          3,
          RestrictPtrTraits,
          index_t> input,
      const stat_accscalar_t epsilon,
      const stat_accscalar_t momentum,
      GenericPackedTensorAccessor<
          stat_accscalar_t,
          1,
          RestrictPtrTraits,
          index_t> save_mean,
      GenericPackedTensorAccessor<
          stat_accscalar_t,
          1,
          RestrictPtrTraits,
          index_t> save_transformed_var)
      : input_(input),
        epsilon_(epsilon),
        momentum_(momentum),
        save_mean_(save_mean),
        save_transformed_var_(save_transformed_var) {}

 private:
  const GenericPackedTensorAccessor<
      const input_scalar_t,
      3,
      RestrictPtrTraits,
      index_t>
      input_;
  const stat_accscalar_t epsilon_;
  const stat_accscalar_t momentum_;
  GenericPackedTensorAccessor<stat_accscalar_t, 1, RestrictPtrTraits, index_t>
      save_mean_;
  GenericPackedTensorAccessor<stat_accscalar_t, 1, RestrictPtrTraits, index_t>
      save_transformed_var_;
  sycl_local_acc_t<int, 1> shared_n_;
  sycl_local_acc_t<stat_accscalar_t, 1> shared_avg_var_;
};

template <typename scalar_t, typename index_t, typename VarTransform>
void batch_norm_stats_template(
    const Tensor& out_mean,
    const Tensor& out_invstd,
    const Tensor& input_,
    double epsilon) {
  using accscalar_t = at::acc_type_device<scalar_t, kXPU>;
  int64_t n_input = input_.size(1);
  auto input_reshaped = input_.reshape(
      {input_.size(0),
       input_.size(1),
       -1}); // internally we merge the feature dimensions

  at::native::resize_output(out_mean, {n_input});
  at::native::resize_output(out_invstd, {n_input});

  auto input =
      get_packed_accessor<const scalar_t, 3, RestrictPtrTraits, index_t>(
          input_reshaped, "input");

  TORCH_INTERNAL_ASSERT(
      out_invstd.dim() == 1 && out_invstd.is_contiguous() &&
      out_invstd.sizes()[0]);
  TORCH_INTERNAL_ASSERT(
      out_mean.dim() == 1 && out_mean.is_contiguous() && out_mean.sizes()[0]);

  auto mean =
      packed_accessor_or_dummy<accscalar_t, 1, RestrictPtrTraits, index_t>(
          out_mean, "out_mean");
  auto invstd =
      packed_accessor_or_dummy<accscalar_t, 1, RestrictPtrTraits, index_t>(
          out_invstd, "out_invstd");

  int simd = get_prefer_simd(input.size(1), input.size(0) * input.size(2));

  if (simd == SIMD32) {
    using KernelClass = BatchNormCollectStatisticsKernelFunctor<
        SIMD32,
        VarTransform,
        scalar_t,
        scalar_t,
        accscalar_t,
        index_t>;

    auto kfn = KernelClass(input, epsilon, 0.0, mean, invstd);

    int max_group_size = get_max_group_size<KernelClass>(simd);
    int tf = get_num_threads<KernelClass>(input.size(2), simd);
    int64_t work_group_size_x = tf;
    int64_t work_group_size_y = std::max(1, max_group_size / tf);
    int64_t global_size_x = input.size(1) * work_group_size_x;
    int64_t global_size_y = 1 * work_group_size_y;

    sycl_kernel_submit(
        sycl::range<2>(global_size_y, global_size_x),
        sycl::range<2>(work_group_size_y, work_group_size_x),
        getCurrentXPUStream(),
        kfn);
  } else {
    using KernelClass = BatchNormCollectStatisticsKernelFunctor<
        SIMD16,
        VarTransform,
        scalar_t,
        scalar_t,
        accscalar_t,
        index_t>;

    auto kfn = KernelClass(input, epsilon, 0.0, mean, invstd);

    int max_group_size = get_max_group_size<KernelClass>(simd);
    int tf = get_num_threads<KernelClass>(input.size(2), simd);
    int64_t work_group_size_x = tf;
    int64_t work_group_size_y = std::max(1, max_group_size / tf);
    int64_t global_size_x = input.size(1) * work_group_size_x;
    int64_t global_size_y = 1 * work_group_size_y;

    sycl_kernel_submit(
        sycl::range<2>(global_size_y, global_size_x),
        sycl::range<2>(work_group_size_y, work_group_size_x),
        getCurrentXPUStream(),
        kfn);
  }
}

template <typename T, typename C, typename TACC, typename CACC, typename item_t>
inline void welford_merge_group_vertical(
    item_t item,
    C& count,
    T& mean,
    T& m2n,
    CACC& shmem_count,
    TACC& shmem_mean,
    TACC& shmem_m2n) {
  // write to shared memory
  auto address_base = item.get_local_linear_id();

#pragma unroll
  for (int offset = item.get_local_range(0) / 2; offset > 0; offset >>= 1) {
    if (item.get_local_id(0) < offset * 2) {
      shmem_mean[address_base] = mean;
      shmem_m2n[address_base] = m2n;
      shmem_count[address_base] = count;
    }
    sycl::group_barrier(item.get_group());
    if (item.get_local_id(0) < offset &&
        item.get_local_id(0) + offset < item.get_local_range(0)) {
      auto address = address_base + offset * item.get_local_range(1);
      // read shared memory back to register for reduction
      auto count_new = shmem_count[address];
      auto mean_new = shmem_mean[address];
      auto m2n_new = shmem_m2n[address];

      welford_merge_element(count, mean, m2n, count_new, mean_new, m2n_new);
    }
  }
}

template <
    typename VarTransform,
    typename scalar_t,
    typename accscalar_t,
    int PARALLEL_LOADS>
struct BatchNormCollectStatisticsChannelsLastKernelFunctor
    : public __SYCL_KER_CONFIG_CONVENTION__ {
  void operator()(sycl::nd_item<2> item) const {
    accscalar_t x_mean[PARALLEL_LOADS];
    accscalar_t m_2_n[PARALLEL_LOADS];
    int count[PARALLEL_LOADS];

#pragma unroll
    for (int i = 0; i < PARALLEL_LOADS; i++) {
      x_mean[i] = accscalar_t(0);
      m_2_n[i] = accscalar_t(0);
      count[i] = accscalar_t(0);
    }

    // loop along m dimension
    int inner_loop_stride = item.get_local_range(0) * item.get_group_range(0);

    // offset along m dimension
    int m_offset = item.get_global_id(0);
    int c_offset = item.get_global_id(1);

    int loop_count =
        1 + (reduction_size_ - 1) / (inner_loop_stride * PARALLEL_LOADS);
    int address_base = m_offset * stride_ + c_offset;
    int address_increment = inner_loop_stride * stride_;

    for (int i = 0; i < loop_count; i++) {
      accscalar_t x_math[PARALLEL_LOADS];
      accscalar_t x_count_inv[PARALLEL_LOADS];
      accscalar_t is_valid[PARALLEL_LOADS];

      // load multiple data in
#pragma unroll
      for (int j = 0; j < PARALLEL_LOADS; j++) {
        if (c_offset < stride_ && m_offset < reduction_size_) {
          x_math[j] = input_[address_base];
          count[j]++;
          x_count_inv[j] = accscalar_t(1) / count[j];
          is_valid[j] = accscalar_t(1);
        } else {
          x_math[j] = accscalar_t(0);
          x_count_inv[j] = accscalar_t(0);
          is_valid[j] = accscalar_t(0);
        }
        m_offset += inner_loop_stride;
        address_base += address_increment;
      }

      // calculate mean/m2n with welford
#pragma unroll
      for (int j = 0; j < PARALLEL_LOADS; j++) {
        accscalar_t delta0 = x_math[j] - x_mean[j];
        x_mean[j] += delta0 * x_count_inv[j];
        accscalar_t delta1 = x_math[j] - x_mean[j];
        m_2_n[j] += delta0 * delta1 * is_valid[j];
      }
    }

    // thread reduction to accumulate mean/m_2_n/count between PARALLEL_LOADS
#pragma unroll
    for (int j = 1; j < PARALLEL_LOADS; j++) {
      welford_merge_element(
          count[0], x_mean[0], m_2_n[0], count[j], x_mean[j], m_2_n[j]);
    }

    // release x_mean / m_2_n
    auto mean_th = x_mean[0];
    auto m2_th = m_2_n[0];
    auto count_th = count[0];

    welford_merge_group_vertical(
        item, count_th, mean_th, m2_th, shmem_count_, shmem_mean_, shmem_m2n_);

    if (item.get_group_range(0) > 1) {
      volatile accscalar_t* staging_mean = staging_data_;
      volatile accscalar_t* staging_m2n =
          &staging_data_[stride_ * item.get_group_range(0)];
      volatile int* staging_count = reinterpret_cast<volatile int*>(
          &staging_m2n[stride_ * item.get_group_range(0)]);

      address_base = c_offset + item.get_group(0) * stride_;
      // write data to staging_data;
      if (item.get_local_id(0) == 0 && c_offset < stride_) {
        staging_mean[address_base] = mean_th;
        staging_m2n[address_base] = m2_th;
        staging_count[address_base] = count_th;
      }

      sycl::group_barrier(item.get_group());

      // mark group done
      if (item.get_local_linear_id() == 0) {
        sycl_atomic_ref_rlx_dev_global_t<int> count(
            semaphores_[item.get_group(1)]);
        int old = count.fetch_add(
            1, sycl_mem_odr_acq_rel
            /* , default memory scope is device */);
        is_last_group_done_[0] = (old == (item.get_group_range(0) - 1));
      }

      sycl::group_barrier(item.get_group());

      // check that all data is now available in global memory
      if (is_last_group_done_[0]) {
        count_th = 0;
        mean_th = accscalar_t(0.0);
        m2_th = accscalar_t(0.0);

        for (int y = item.get_local_id(0); y < item.get_group_range(0);
             y += item.get_local_range(0)) {
          address_base = c_offset + y * stride_;
          int count_new = c_offset < stride_ ? staging_count[address_base] : 0;
          accscalar_t mean_new = c_offset < stride_ ? staging_mean[address_base]
                                                    : accscalar_t(0.0);
          accscalar_t m2n_new =
              c_offset < stride_ ? staging_m2n[address_base] : accscalar_t(0.0);

          welford_merge_element(
              count_th, mean_th, m2_th, count_new, mean_new, m2n_new);
        }

        welford_merge_group_vertical(
            item,
            count_th,
            mean_th,
            m2_th,
            shmem_count_,
            shmem_mean_,
            shmem_m2n_);
        if (item.get_local_id(0) == 0 && c_offset < stride_) {
          out_mean_[c_offset] = static_cast<accscalar_t>(mean_th);
          out_invstd_[c_offset] = VarTransform{}(m2_th / count_th, epsilon_);
        }
      }
    } else {
      if (item.get_group(0) == 0 && item.get_local_id(0) == 0 &&
          c_offset < stride_) {
        out_mean_[c_offset] = static_cast<accscalar_t>(mean_th);
        out_invstd_[c_offset] = VarTransform{}(m2_th / count_th, epsilon_);
      }
    }
  }

  void sycl_ker_config_convention(sycl::handler& cgh) {
    shmem_mean_ =
        sycl_local_acc_t<accscalar_t>(sycl::range<1>{(size_t)wg_size_}, cgh);
    shmem_m2n_ =
        sycl_local_acc_t<accscalar_t>(sycl::range<1>{(size_t)wg_size_}, cgh);
    shmem_count_ = sycl_local_acc_t<int>(sycl::range<1>{(size_t)wg_size_}, cgh);
    is_last_group_done_ = sycl_local_acc_t<bool>(sycl::range<1>{1}, cgh);
  }

  BatchNormCollectStatisticsChannelsLastKernelFunctor(
      const scalar_t* RESTRICT input,
      accscalar_t* RESTRICT out_mean,
      accscalar_t* RESTRICT out_invstd,
      volatile accscalar_t* staging_data,
      int* semaphores,
      const int reduction_size,
      const int stride,
      accscalar_t epsilon,
      int wg_size)
      : input_(input),
        out_mean_(out_mean),
        out_invstd_(out_invstd),
        staging_data_(staging_data),
        semaphores_(semaphores),
        reduction_size_(reduction_size),
        stride_(stride),
        epsilon_(epsilon),
        wg_size_(wg_size) {}

 private:
  const scalar_t* RESTRICT input_;
  accscalar_t* RESTRICT out_mean_;
  accscalar_t* RESTRICT out_invstd_;
  volatile accscalar_t* staging_data_;
  int* semaphores_;
  const int reduction_size_;
  const int stride_;
  accscalar_t epsilon_;
  int wg_size_;
  sycl_local_acc_t<accscalar_t> shmem_mean_;
  sycl_local_acc_t<accscalar_t> shmem_m2n_;
  sycl_local_acc_t<int> shmem_count_;
  sycl_local_acc_t<bool> is_last_group_done_;
};

template <typename scalar_t, typename VarTransform>
void batch_norm_stats_channels_last_template(
    Tensor& out_mean,
    Tensor& out_invstd,
    const Tensor& input,
    double epsilon) {
  using accscalar_t = acc_type_device<scalar_t, kXPU>;

  const auto stride = input.sizes()[1];
  const auto reduction_size = input.numel() / stride;
  at::native::resize_output(out_mean, {stride});
  at::native::resize_output(out_invstd, {stride});
  TORCH_INTERNAL_ASSERT(
      out_invstd.dim() == 1 && out_invstd.is_contiguous() &&
      out_invstd.sizes()[0]);
  TORCH_INTERNAL_ASSERT(
      out_mean.dim() == 1 && out_mean.is_contiguous() && out_mean.sizes()[0]);

  at::Tensor staging_data;
  at::Tensor semaphores;

  using VecConfig = WelfordBatchNormStatChannelsLastVecKernelConfig<
      VarTransform,
      scalar_t,
      accscalar_t,
      PREFERRED_VEC_SIZE>;
  auto input_ptr = input.const_data_ptr<scalar_t>();
  auto out_mean_ptr = out_mean.mutable_data_ptr<accscalar_t>();
  auto out_invstd_ptr = out_invstd.mutable_data_ptr<accscalar_t>();

  // Try row-outer kernel first (n_chunks == 2 only)
  using RowOuterKernel =
      WelfordBatchNormStatChannelsLastVecRowOuterKernelFunctor<
          VarTransform,
          scalar_t,
          accscalar_t,
          PREFERRED_VEC_SIZE>;

  if (RowOuterKernel::valid(
          reduction_size, stride, input_ptr, out_mean_ptr, out_invstd_ptr)) {
    auto kfn = RowOuterKernel(
        input_ptr,
        out_mean_ptr,
        out_invstd_ptr,
        reduction_size,
        stride,
        nullptr,
        nullptr,
        epsilon);
    kfn.init();

    staging_data = at::empty({(long)(kfn.staging_size())}, out_mean.options());
    semaphores = at::zeros(
        {(long)(kfn.semaphores_size())}, input.options().dtype(at::kInt));
    accscalar_t* staging_data_ptr = kfn.num_cooperative_groups() > 1
        ? staging_data.mutable_data_ptr<accscalar_t>()
        : nullptr;
    int* semaphores_ptr = kfn.num_cooperative_groups() > 1
        ? semaphores.mutable_data_ptr<int>()
        : nullptr;

    bool use_row_outer = kfn.set_staging_data_check(staging_data_ptr);

    if (use_row_outer) {
      kfn.set_semaphores(semaphores_ptr);
      sycl_kernel_submit(
          kfn.global_range(), kfn.local_range(), getCurrentXPUStream(), kfn);
      return;
    }
  }

  bool use_vec_kernel = false;

  if (VecConfig::valid(
          reduction_size, stride, input_ptr, out_mean_ptr, out_invstd_ptr)) {
    auto cfg = VecConfig(reduction_size, stride);
    cfg.init();

    staging_data = at::empty({(long)(cfg.staging_size())}, out_mean.options());
    semaphores = at::zeros(
        {(long)(cfg.semaphores_size())}, input.options().dtype(at::kInt));
    accscalar_t* staging_data_ptr = cfg.num_cooperative_groups() > 1
        ? staging_data.mutable_data_ptr<accscalar_t>()
        : nullptr;
    int* semaphores_ptr = cfg.num_cooperative_groups() > 1
        ? semaphores.mutable_data_ptr<int>()
        : nullptr;

    use_vec_kernel = cfg.check_staging_data(staging_data_ptr);

    if (use_vec_kernel) {
      constexpr auto kptr = welford_batch_norm_stat_channels_last_vec_kernel<
          VarTransform,
          scalar_t,
          accscalar_t,
          PREFERRED_VEC_SIZE>;
      sycl_kernel_submit<kptr, 2>(
          cfg.global_range(),
          cfg.local_range(),
          getCurrentXPUStream(),
          cfg.scratch_size(),
          input_ptr,
          out_mean_ptr,
          out_invstd_ptr,
          reduction_size,
          stride,
          staging_data_ptr,
          semaphores_ptr,
          epsilon);
      return;
    }
  }

  if (!use_vec_kernel) {
    using KernelT = BatchNormCollectStatisticsChannelsLastKernelFunctor<
        VarTransform,
        scalar_t,
        accscalar_t,
        ELEMENTS_PER_ITER>;

    auto config = get_adaptive_launch_config(
        at::xpu::getKernelMaxWorkGroupSize<KernelT>(),
        reduction_size,
        stride,
        true,
        ELEMENTS_PER_WORK_ITEM);
    auto global_range = std::get<0>(config);
    auto local_range = std::get<1>(config);

    auto wg_size_y = local_range[0];
    auto wg_size_x = local_range[1];
    auto nwg_y = global_range[0] / wg_size_y;
    auto nwg_x = global_range[1] / wg_size_x;
    if (nwg_y > 1) {
      staging_data =
          at::empty({(long)(4 * stride * nwg_y)}, out_mean.options());
      semaphores = at::zeros({(long)nwg_x}, input.options().dtype(at::kInt));
    }
    accscalar_t* staging_data_ptr =
        nwg_y > 1 ? staging_data.mutable_data_ptr<accscalar_t>() : nullptr;
    int* semaphores_ptr =
        nwg_y > 1 ? semaphores.mutable_data_ptr<int>() : nullptr;

    auto kfn = KernelT(
        input_ptr,
        out_mean_ptr,
        out_invstd_ptr,
        staging_data_ptr,
        semaphores_ptr,
        reduction_size,
        stride,
        epsilon,
        wg_size_y * wg_size_x);

    sycl_kernel_submit(global_range, local_range, getCurrentXPUStream(), kfn);
  }
}

std::tuple<Tensor, Tensor> batch_norm_stats_kernel(
    const Tensor& self,
    double epsilon) {
  auto options =
      self.options().dtype(at::toAccumulateType(self.scalar_type(), kXPU));
  auto n_channels = self.size(1);
  auto save_mean = at::empty({n_channels}, options);
  auto save_invstd = at::empty({n_channels}, options);

  bool use_channels_last_kernel = batch_norm_use_channels_last_kernels(self);
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      self.scalar_type(),
      "batch_norm_stats_xpu",
      [&] {
        if (canUse32BitIndexMath(self)) {
          if (use_channels_last_kernel) {
            batch_norm_stats_channels_last_template<scalar_t, InvStd>(
                save_mean, save_invstd, self, epsilon);
          } else {
            batch_norm_stats_template<scalar_t, int32_t, InvStd>(
                save_mean, save_invstd, self, epsilon);
          }
        } else {
          batch_norm_stats_template<scalar_t, int64_t, InvStd>(
              save_mean, save_invstd, self, epsilon);
        }
      });
  return std::tuple<Tensor, Tensor>(save_mean, save_invstd);
}

// ========================== batch_norm_elemt ==========================

template <
    typename input_scalar_t,
    typename stat_scalar_t,
    typename stat_accscalar_t,
    bool train,
    typename index_t>
struct BatchNormTransformInputKernelFunctor {
  void operator()(sycl::nd_item<2> item) const {
    index_t plane = item.get_group(1);

    if (plane >= input_.size(1)) {
      return;
    }

    stat_accscalar_t gamma = weight_.size(0) > 0
        ? static_cast<stat_accscalar_t>(weight_[plane])
        : static_cast<stat_accscalar_t>(1);
    stat_accscalar_t beta = bias_.size(0) > 0
        ? static_cast<stat_accscalar_t>(bias_[plane])
        : static_cast<stat_accscalar_t>(0);
    stat_accscalar_t mean = static_cast<stat_accscalar_t>(mean_[plane]);
    stat_accscalar_t invstd;
    if constexpr (train) {
      invstd = var_or_invstd_[plane];
    } else {
      invstd = sycl::rsqrt(
          static_cast<stat_accscalar_t>(var_or_invstd_[plane]) + epsilon_);
    }

    index_t bs = input_.size(0);
    index_t fs = input_.size(2);

    index_t bstep = item.get_local_range(0) * item.get_group_range(0);
    for (index_t batch = item.get_global_id(0); batch < bs; batch += bstep) {
      auto o = output_[batch][plane];
      auto i = input_[batch][plane];
      for (index_t feature = item.get_local_id(1); feature < fs;
           feature += item.get_local_range(1)) {
        o[feature] = static_cast<input_scalar_t>(
            gamma * (i[feature] - mean) * invstd + beta);
      }
    }
  }

  BatchNormTransformInputKernelFunctor(
      const GenericPackedTensorAccessor<
          const input_scalar_t,
          3,
          RestrictPtrTraits,
          index_t> input,
      GenericPackedTensorAccessor<input_scalar_t, 3, RestrictPtrTraits, index_t>
          output,
      const GenericPackedTensorAccessor<
          std::conditional_t<train, stat_accscalar_t, stat_scalar_t>,
          1,
          RestrictPtrTraits,
          index_t> mean,
      const GenericPackedTensorAccessor<
          std::conditional_t<train, stat_accscalar_t, stat_scalar_t>,
          1,
          RestrictPtrTraits,
          index_t> var_or_invstd,
      const GenericPackedTensorAccessor<
          const stat_scalar_t,
          1,
          RestrictPtrTraits,
          index_t> weight,
      const GenericPackedTensorAccessor<
          const stat_scalar_t,
          1,
          RestrictPtrTraits,
          index_t> bias,
      stat_accscalar_t epsilon)
      : input_(input),
        output_(output),
        mean_(mean),
        var_or_invstd_(var_or_invstd),
        weight_(weight),
        bias_(bias),
        epsilon_(epsilon) {}

 private:
  const GenericPackedTensorAccessor<
      const input_scalar_t,
      3,
      RestrictPtrTraits,
      index_t>
      input_;
  GenericPackedTensorAccessor<input_scalar_t, 3, RestrictPtrTraits, index_t>
      output_;
  const GenericPackedTensorAccessor<
      std::conditional_t<train, stat_accscalar_t, stat_scalar_t>,
      1,
      RestrictPtrTraits,
      index_t>
      mean_;
  const GenericPackedTensorAccessor<
      std::conditional_t<train, stat_accscalar_t, stat_scalar_t>,
      1,
      RestrictPtrTraits,
      index_t>
      var_or_invstd_;
  const GenericPackedTensorAccessor<
      const stat_scalar_t,
      1,
      RestrictPtrTraits,
      index_t>
      weight_;
  const GenericPackedTensorAccessor<
      const stat_scalar_t,
      1,
      RestrictPtrTraits,
      index_t>
      bias_;
  stat_accscalar_t epsilon_;
};

template <
    int VEC_SIZE,
    typename input_scalar_t,
    typename stat_scalar_t,
    typename stat_accscalar_t,
    bool train,
    typename index_t>
struct BatchNormTransformInputVectorizedKernelFunctor {
  void operator()(sycl::nd_item<2> item) const {
    index_t plane = item.get_group(1);

    if (plane >= input_.size(1)) {
      return;
    }

    stat_accscalar_t gamma = weight_.size(0) > 0
        ? static_cast<stat_accscalar_t>(weight_[plane])
        : static_cast<stat_accscalar_t>(1);
    stat_accscalar_t beta = bias_.size(0) > 0
        ? static_cast<stat_accscalar_t>(bias_[plane])
        : static_cast<stat_accscalar_t>(0);
    stat_accscalar_t mean = static_cast<stat_accscalar_t>(mean_[plane]);
    stat_accscalar_t invstd;
    if constexpr (train) {
      invstd = var_or_invstd_[plane];
    } else {
      invstd = sycl::rsqrt(
          static_cast<stat_accscalar_t>(var_or_invstd_[plane]) + epsilon_);
    }

    index_t bs = input_.size(0);
    index_t fs = input_.size(2);

    index_t bstep = item.get_local_range(0) * item.get_group_range(0);
    for (index_t batch = item.get_global_id(0); batch < bs; batch += bstep) {
      auto o = output_[batch][plane];
      auto i = input_[batch][plane];

      for (index_t feature_vec_begin = item.get_local_id(1) * VEC_SIZE;
           feature_vec_begin < fs;
           feature_vec_begin += VEC_SIZE * item.get_local_range(1)) {
        using vec_t = memory::aligned_vector<input_scalar_t, VEC_SIZE>;
        auto i_vec = *reinterpret_cast<vec_t*>(
            const_cast<input_scalar_t*>(&i[feature_vec_begin]));
        vec_t o_vec;
#pragma unroll
        for (int vt = 0; vt < VEC_SIZE; ++vt) {
          o_vec[vt] = static_cast<input_scalar_t>(
              gamma * (i_vec[vt] - mean) * invstd + beta);
        }
        input_scalar_t* write_ptr = &o[feature_vec_begin];
        *(reinterpret_cast<vec_t*>(write_ptr)) = o_vec;
      }
    }
  }

  BatchNormTransformInputVectorizedKernelFunctor(
      const GenericPackedTensorAccessor<
          const input_scalar_t,
          3,
          RestrictPtrTraits,
          index_t> input,
      GenericPackedTensorAccessor<input_scalar_t, 3, RestrictPtrTraits, index_t>
          output,
      const GenericPackedTensorAccessor<
          std::conditional_t<train, stat_accscalar_t, stat_scalar_t>,
          1,
          RestrictPtrTraits,
          index_t> mean,
      const GenericPackedTensorAccessor<
          std::conditional_t<train, stat_accscalar_t, stat_scalar_t>,
          1,
          RestrictPtrTraits,
          index_t> var_or_invstd,
      const GenericPackedTensorAccessor<
          const stat_scalar_t,
          1,
          RestrictPtrTraits,
          index_t> weight,
      const GenericPackedTensorAccessor<
          const stat_scalar_t,
          1,
          RestrictPtrTraits,
          index_t> bias,
      stat_accscalar_t epsilon)
      : input_(input),
        output_(output),
        mean_(mean),
        var_or_invstd_(var_or_invstd),
        weight_(weight),
        bias_(bias),
        epsilon_(epsilon) {}

 private:
  const GenericPackedTensorAccessor<
      const input_scalar_t,
      3,
      RestrictPtrTraits,
      index_t>
      input_;
  GenericPackedTensorAccessor<input_scalar_t, 3, RestrictPtrTraits, index_t>
      output_;
  const GenericPackedTensorAccessor<
      std::conditional_t<train, stat_accscalar_t, stat_scalar_t>,
      1,
      RestrictPtrTraits,
      index_t>
      mean_;
  const GenericPackedTensorAccessor<
      std::conditional_t<train, stat_accscalar_t, stat_scalar_t>,
      1,
      RestrictPtrTraits,
      index_t>
      var_or_invstd_;
  const GenericPackedTensorAccessor<
      const stat_scalar_t,
      1,
      RestrictPtrTraits,
      index_t>
      weight_;
  const GenericPackedTensorAccessor<
      const stat_scalar_t,
      1,
      RestrictPtrTraits,
      index_t>
      bias_;
  stat_accscalar_t epsilon_;
};

template <typename input_scalar_t, typename stat_scalar_t, typename index_t>
void batch_norm_elemt_template(
    const Tensor& output_,
    const Tensor& input_,
    const Tensor& weight_,
    const Tensor& bias_,
    const Tensor& mean_,
    const Tensor& invstd_) {
  using stat_accscalar_t = acc_type_device<stat_scalar_t, kXPU>;
  auto input_reshaped = input_.reshape(
      {input_.size(0),
       input_.size(1),
       -1}); // internally we merge the feature dimensions
  auto output_reshaped = output_.view({input_.size(0), input_.size(1), -1});

  auto input =
      get_packed_accessor<const input_scalar_t, 3, RestrictPtrTraits, index_t>(
          input_reshaped, "input");
  auto output =
      get_packed_accessor<input_scalar_t, 3, RestrictPtrTraits, index_t>(
          output_reshaped, "output");
  auto weight = packed_accessor_or_dummy<
      const stat_scalar_t,
      1,
      RestrictPtrTraits,
      index_t>(weight_, "weight");
  auto bias = packed_accessor_or_dummy<
      const stat_scalar_t,
      1,
      RestrictPtrTraits,
      index_t>(bias_, "bias");
  auto mean =
      packed_accessor_or_dummy<stat_accscalar_t, 1, RestrictPtrTraits, index_t>(
          mean_, "mean");
  auto invstd =
      packed_accessor_or_dummy<stat_accscalar_t, 1, RestrictPtrTraits, index_t>(
          invstd_, "invstd");

  // NOTE: We use transform_input_kernel in training mode, which ignores
  // epsilon
  const double dummy_epsilon = 1e-5;

  int tf = std::max<int>(
      get_num_threads_by_dev_max_group_size(input.size(2) / 4),
      std::min<int>(get_num_threads_by_dev_max_group_size(input.size(2)), 64));
  int tb = std::max<int>(64 / tf, 1);
  sycl::range<2> local_range(tb, tf);
  int nwg_x = input.size(1);
  int nwg_y = std::max<int>(
      1,
      std::min<int>(
          (256 * 1024) / input.size(1), (input.size(0) + tb - 1) / tb));
  nwg_y = std::min<int>(nwg_y, at::xpu::getDeviceMaxWorkItems() / (tf * tb));
  sycl::range<2> global_range(nwg_y * tb, nwg_x * tf);

  auto input_ptr = (char*)input_reshaped.const_data_ptr();
  auto output_ptr = (char*)output_reshaped.mutable_data_ptr();
  if (input_reshaped.is_contiguous() && output_reshaped.is_contiguous() &&
      memory::can_vectorize_up_to<input_scalar_t>(input_ptr) >=
          PREFERRED_VEC_SIZE &&
      memory::can_vectorize_up_to<input_scalar_t>(output_ptr) >=
          PREFERRED_VEC_SIZE &&
      input.size(2) % PREFERRED_VEC_SIZE == 0 && sizeof(input_scalar_t) <= 2) {
    auto kfn = BatchNormTransformInputVectorizedKernelFunctor<
        PREFERRED_VEC_SIZE,
        input_scalar_t,
        stat_scalar_t,
        stat_accscalar_t,
        true,
        index_t>(input, output, mean, invstd, weight, bias, dummy_epsilon);
    sycl_kernel_submit(global_range, local_range, getCurrentXPUStream(), kfn);
  } else {
    auto kfn = BatchNormTransformInputKernelFunctor<
        input_scalar_t,
        stat_scalar_t,
        stat_accscalar_t,
        true,
        index_t>(input, output, mean, invstd, weight, bias, dummy_epsilon);
    sycl_kernel_submit(global_range, local_range, getCurrentXPUStream(), kfn);
  }
}

// 1D kernel for channels-last BN forward transform.
// Flat 1D mapping: consecutive work items access consecutive elements, so a
// sub-group writes whole cache lines regardless of the channel count.
// VEC_SIZE=2: vec2 load/store (avoids the d16u32 penalty on fp16/bf16). The
//   caller must guarantee input/output/z are 2-element aligned. Pairs that
//   straddle a row boundary (odd C) wrap channel_1 back to 0.
// USE_SLM: the four per-channel parameter arrays are staged in SLM once per
//   work-group, turning the irregular per-element gather into SLM reads.
template <
    typename scalar_t,
    typename accscalar_t,
    typename layerscalar_t,
    int VEC_SIZE,
    bool USE_SLM,
    typename index_t>
struct BatchNormTransformInputChannelsLast1DKernelFunctor
    : public __SYCL_KER_CONFIG_CONVENTION__ {
  using local_acc_t = sycl_local_acc_t<accscalar_t, 1>;

  void operator()(sycl::nd_item<1> item) const {
    const index_t global_stride = item.get_global_range(0);

    if constexpr (USE_SLM) {
      const int lid = item.get_local_id(0);
      const int lsize = item.get_local_range(0);
      for (int c = lid; c < stride_; c += lsize) {
        slm_mean_[c] = mean_[c];
        slm_inv_std_[c] = inv_std_[c];
        slm_weight_[c] = weight_ == nullptr
            ? accscalar_t(1.0)
            : static_cast<accscalar_t>(weight_[c]);
        slm_shift_[c] = shift_ == nullptr ? accscalar_t(0.0)
                                          : static_cast<accscalar_t>(shift_[c]);
      }
      sycl::group_barrier(item.get_group());
    }

    const index_t total_elems = static_cast<index_t>(reduction_size_) * stride_;

    if constexpr (VEC_SIZE == 1) {
      for (index_t idx = item.get_global_id(0); idx < total_elems;
           idx += global_stride) {
        const int c = static_cast<int>(
            divider_.divmod(static_cast<unsigned int>(idx)).mod);
        out_[idx] =
            transform(c, input_[idx], z_ == nullptr ? scalar_t(0) : z_[idx]);
      }
    } else {
      using vec2_t = memory::aligned_vector<scalar_t, 2>;
      const index_t total_vecs = total_elems / 2;
      for (index_t id = item.get_global_id(0); id < total_vecs;
           id += global_stride) {
        const index_t flat_pos = id * 2;
        const int c0 = static_cast<int>(
            divider_.divmod(static_cast<unsigned int>(flat_pos)).mod);
        const int c1 = (c0 + 1 < stride_) ? c0 + 1 : 0;

        const vec2_t in_vec =
            *reinterpret_cast<const vec2_t*>(&input_[flat_pos]);
        vec2_t z_vec;
        if (z_ != nullptr) {
          z_vec = *reinterpret_cast<const vec2_t*>(&z_[flat_pos]);
        } else {
          z_vec[0] = scalar_t(0);
          z_vec[1] = scalar_t(0);
        }

        vec2_t out_vec;
        out_vec[0] = transform(c0, in_vec[0], z_vec[0]);
        out_vec[1] = transform(c1, in_vec[1], z_vec[1]);
        *reinterpret_cast<vec2_t*>(&out_[flat_pos]) = out_vec;
      }

      // Scalar tail when the total element count is odd.
      if ((total_elems & 1) && item.get_global_id(0) == 0) {
        const index_t fp = total_elems - 1;
        const int c = static_cast<int>(
            divider_.divmod(static_cast<unsigned int>(fp)).mod);
        out_[fp] =
            transform(c, input_[fp], z_ == nullptr ? scalar_t(0) : z_[fp]);
      }
    }
  }

  void sycl_ker_config_convention(sycl::handler& cgh) {
    if constexpr (USE_SLM) {
      slm_mean_ = local_acc_t(sycl::range<1>(stride_), cgh);
      slm_inv_std_ = local_acc_t(sycl::range<1>(stride_), cgh);
      slm_weight_ = local_acc_t(sycl::range<1>(stride_), cgh);
      slm_shift_ = local_acc_t(sycl::range<1>(stride_), cgh);
    }
  }

  BatchNormTransformInputChannelsLast1DKernelFunctor(
      const scalar_t* RESTRICT input,
      const scalar_t* RESTRICT z,
      const accscalar_t* RESTRICT mean,
      const accscalar_t* RESTRICT inv_std,
      const layerscalar_t* RESTRICT weight,
      const layerscalar_t* RESTRICT shift,
      scalar_t* RESTRICT out,
      const int reduction_size,
      const int stride,
      const bool fuse_relu)
      : input_(input),
        z_(z),
        mean_(mean),
        inv_std_(inv_std),
        weight_(weight),
        shift_(shift),
        out_(out),
        reduction_size_(reduction_size),
        stride_(stride),
        fuse_relu_(fuse_relu),
        divider_(static_cast<unsigned int>(stride)) {}

 private:
  inline scalar_t transform(int c, scalar_t x, scalar_t zv) const {
    accscalar_t m_c, inv_std_c, w_c, s_c;
    if constexpr (USE_SLM) {
      m_c = slm_mean_[c];
      inv_std_c = slm_inv_std_[c];
      w_c = slm_weight_[c];
      s_c = slm_shift_[c];
    } else {
      m_c = mean_[c];
      inv_std_c = inv_std_[c];
      w_c = weight_ == nullptr ? accscalar_t(1.0)
                               : static_cast<accscalar_t>(weight_[c]);
      s_c = shift_ == nullptr ? accscalar_t(0.0)
                              : static_cast<accscalar_t>(shift_[c]);
    }
    accscalar_t tmp =
        w_c * (static_cast<accscalar_t>(x) - m_c) * inv_std_c + s_c;
    if (z_ != nullptr) {
      tmp += static_cast<accscalar_t>(zv);
    }
    return (fuse_relu_ && tmp <= accscalar_t(0.0)) ? scalar_t(0.0)
                                                   : static_cast<scalar_t>(tmp);
  }

  const scalar_t* RESTRICT input_;
  const scalar_t* RESTRICT z_;
  const accscalar_t* RESTRICT mean_;
  const accscalar_t* RESTRICT inv_std_;
  const layerscalar_t* RESTRICT weight_;
  const layerscalar_t* RESTRICT shift_;
  scalar_t* RESTRICT out_;
  const int reduction_size_;
  const int stride_;
  const bool fuse_relu_;
  const at::detail::IntDivider<unsigned int> divider_;
  local_acc_t slm_mean_;
  local_acc_t slm_inv_std_;
  local_acc_t slm_weight_;
  local_acc_t slm_shift_;
};

template <
    typename scalar_t,
    typename accscalar_t,
    typename layerscalar_t,
    int VEC_SIZE,
    bool USE_SLM,
    typename index_t>
static void launch_batch_norm_transform_channels_last_1d(
    const scalar_t* input,
    const scalar_t* z,
    const accscalar_t* mean,
    const accscalar_t* inv_std,
    const layerscalar_t* weight,
    const layerscalar_t* shift,
    scalar_t* output,
    int64_t reduction_size,
    int64_t stride,
    bool fuse_relu) {
  auto kfn = BatchNormTransformInputChannelsLast1DKernelFunctor<
      scalar_t,
      accscalar_t,
      layerscalar_t,
      VEC_SIZE,
      USE_SLM,
      index_t>(
      input,
      z,
      mean,
      inv_std,
      weight,
      shift,
      output,
      static_cast<int>(reduction_size),
      static_cast<int>(stride),
      fuse_relu);

  const int64_t wg_size =
      std::min<int64_t>(1024, at::xpu::getKernelMaxWorkGroupSize(kfn));
  const int64_t work_items = reduction_size * stride / VEC_SIZE;
  const int64_t num_wg = std::max<int64_t>(
      1,
      std::min<int64_t>(
          at::ceil_div(work_items, wg_size),
          static_cast<int64_t>(at::xpu::getDeviceMaxWorkItems()) / wg_size));
  sycl_kernel_submit(num_wg * wg_size, wg_size, getCurrentXPUStream(), kfn);
}

// Selects vector width and SLM usage for the channels-last forward transform.
//   - vec2 is used only for 2-byte types when input/output/z are 2-element
//     aligned (e.g. an odd storage_offset view falls back to scalar).
//   - SLM path (vec2 only): C < MAX_SLM_STRIDE and 4 * C * sizeof(accscalar_t)
//     fits in the device local memory. Handles odd C via channel wrap-around.
//   - Non-SLM vec2 path additionally requires even C to keep the parameter
//     gather monotone; otherwise scalar.
template <
    typename scalar_t,
    typename accscalar_t,
    typename layerscalar_t,
    typename index_t>
static void batch_norm_transform_channels_last_1d(
    const at::Tensor& output,
    const at::Tensor& input,
    const at::Tensor& weight,
    const at::Tensor& shift,
    const at::Tensor& mean,
    const at::Tensor& inv_std,
    const std::optional<at::Tensor>& z,
    const bool fuse_relu) {
  constexpr int VEC_SIZE = sizeof(scalar_t) <= 2 ? 2 : 1;
  const int64_t stride = input.sizes()[1];
  const int64_t reduction_size = input.numel() / stride;

  const scalar_t* input_ptr = input.const_data_ptr<scalar_t>();
  scalar_t* output_ptr = output.mutable_data_ptr<scalar_t>();
  const scalar_t* z_ptr =
      z.has_value() ? z.value().const_data_ptr<scalar_t>() : nullptr;
  const accscalar_t* mean_ptr = mean.const_data_ptr<accscalar_t>();
  const accscalar_t* inv_std_ptr = inv_std.const_data_ptr<accscalar_t>();
  const layerscalar_t* weight_ptr =
      weight.defined() ? weight.const_data_ptr<layerscalar_t>() : nullptr;
  const layerscalar_t* shift_ptr =
      shift.defined() ? shift.const_data_ptr<layerscalar_t>() : nullptr;

#define LAUNCH_BN_CL_1D(VEC, SLM)               \
  launch_batch_norm_transform_channels_last_1d< \
      scalar_t,                                 \
      accscalar_t,                              \
      layerscalar_t,                            \
      VEC,                                      \
      SLM,                                      \
      index_t>(                                 \
      input_ptr,                                \
      z_ptr,                                    \
      mean_ptr,                                 \
      inv_std_ptr,                              \
      weight_ptr,                               \
      shift_ptr,                                \
      output_ptr,                               \
      reduction_size,                           \
      stride,                                   \
      fuse_relu)

  if constexpr (VEC_SIZE == 2) {
    // Only input/output/z are accessed with vector loads/stores; the
    // per-channel parameter arrays are always read element-wise.
    const bool can_vec =
        memory::can_vectorize_up_to<scalar_t>((char*)input_ptr) >= 2 &&
        memory::can_vectorize_up_to<scalar_t>((char*)output_ptr) >= 2 &&
        (z_ptr == nullptr ||
         memory::can_vectorize_up_to<scalar_t>((char*)z_ptr) >= 2);
    const bool use_slm = stride < MAX_SLM_STRIDE &&
        4 * stride * static_cast<int64_t>(sizeof(accscalar_t)) <=
            static_cast<int64_t>(at::xpu::getDeviceLocalMemSize());
    if (can_vec && use_slm) {
      LAUNCH_BN_CL_1D(2, true);
      return;
    }
    if (can_vec && stride % 2 == 0) {
      LAUNCH_BN_CL_1D(2, false);
      return;
    }
  }
  LAUNCH_BN_CL_1D(1, false);
#undef LAUNCH_BN_CL_1D
}

void batch_norm_elemt_channels_last_template(
    const at::Tensor& output,
    const at::Tensor& input,
    const at::Tensor& weight,
    const at::Tensor& shift, // bias of BN
    const at::Tensor& mean,
    const at::Tensor& inv_std,
    const std::optional<at::Tensor>& z = std::nullopt, // bias after BN
    const bool fuse_relu = false) {
  const auto second_dtype = weight.defined()
      ? weight.scalar_type()
      : (shift.defined() ? shift.scalar_type() : input.scalar_type());

  // The CL 1D transform uses a grid-stride loop whose terminating
  // `idx += global_stride` runs one step past the last valid index. Even when
  // every valid index fits in int32, that final increment can exceed INT32_MAX
  // (signed overflow is UB). global_stride is bounded by
  // at::xpu::getDeviceMaxWorkItems(), so only take the int32 fast path when
  // numel leaves that much headroom below INT32_MAX; otherwise use the int64
  // path.
  const int64_t index32_limit =
      static_cast<int64_t>(std::numeric_limits<int32_t>::max()) -
      static_cast<int64_t>(at::xpu::getDeviceMaxWorkItems());
  const bool can_use_32bit_index = canUse32BitIndexMath(input, index32_limit);

  if (input.scalar_type() != second_dtype) {
    AT_DISPATCH_FLOATING_TYPES_AND2(
        kHalf, kBFloat16, input.scalar_type(), "batchnorm_forward_xpu", [&] {
          using accscalar_t = at::acc_type_device<scalar_t, kXPU>;
          if (can_use_32bit_index) {
            batch_norm_transform_channels_last_1d<
                scalar_t,
                accscalar_t,
                accscalar_t,
                int32_t>(
                output, input, weight, shift, mean, inv_std, z, fuse_relu);
          } else {
            batch_norm_transform_channels_last_1d<
                scalar_t,
                accscalar_t,
                accscalar_t,
                int64_t>(
                output, input, weight, shift, mean, inv_std, z, fuse_relu);
          }
        });
  } else {
    if (weight.defined()) {
      TORCH_CHECK(
          input.scalar_type() == weight.scalar_type(),
          "batchnorm_forward: input.scalar_type() ",
          input.scalar_type(),
          " is not supported with weight.scalar_type() ",
          weight.scalar_type());
    }
    AT_DISPATCH_FLOATING_TYPES_AND2(
        kHalf, kBFloat16, input.scalar_type(), "batchnorm_forward_xpu", [&] {
          using accscalar_t = at::acc_type_device<scalar_t, kXPU>;
          if (can_use_32bit_index) {
            batch_norm_transform_channels_last_1d<
                scalar_t,
                accscalar_t,
                scalar_t,
                int32_t>(
                output, input, weight, shift, mean, inv_std, z, fuse_relu);
          } else {
            batch_norm_transform_channels_last_1d<
                scalar_t,
                accscalar_t,
                scalar_t,
                int64_t>(
                output, input, weight, shift, mean, inv_std, z, fuse_relu);
          }
        });
  }
}

template <typename scalar_t, typename acc_t>
struct BatchNormElementwiseLoopsFunctor {
  scalar_t operator()(
      scalar_t input,
      acc_t weight,
      acc_t bias,
      acc_t mean,
      acc_t invstd) const {
    volatile acc_t res = ((acc_t)input - mean) * weight * invstd + bias;
    return res;
  }
};

void batch_norm_elemt_kernel(
    Tensor& out,
    const Tensor& self,
    const std::optional<Tensor>& weight_opt,
    const std::optional<Tensor>& bias_opt,
    const Tensor& mean_,
    const Tensor& invstd_) {
  switch (batch_norm_choose_impl(self)) {
    case Impl::Contiguous: {
      c10::MaybeOwned<Tensor> weight =
          at::borrow_from_optional_tensor(weight_opt);
      c10::MaybeOwned<Tensor> bias = at::borrow_from_optional_tensor(bias_opt);
      at::native::resize_output(out, self.sizes());
      AT_DISPATCH_FLOATING_TYPES_AND2(
          kBFloat16,
          kHalf,
          self.scalar_type(),
          "batch_norm_elementwise_xpu",
          [&] {
            using accscalar_t = acc_type_device<scalar_t, kXPU>;
            const bool mixed_type = is_mixed_type(self, *weight, *bias);
            if (mixed_type) {
              batch_norm_elemt_template<scalar_t, accscalar_t, int32_t>(
                  out, self, *weight, *bias, mean_, invstd_);
            } else {
              batch_norm_elemt_template<scalar_t, scalar_t, int32_t>(
                  out, self, *weight, *bias, mean_, invstd_);
            }
          });
      return;
    }
    case Impl::ChannelsLast: {
      auto weight = at::borrow_from_optional_tensor(weight_opt);
      auto bias = at::borrow_from_optional_tensor(bias_opt);

      if (resize_output_check(out, self.sizes())) {
        resize_impl_xpu_(
            out.unsafeGetTensorImpl(), self.sizes(), self.strides());
      }
      if ((out.strides() == self.strides()) &&
          (!weight->defined() || weight->is_contiguous()) &&
          (!bias->defined() || bias->is_contiguous()) &&
          (!mean_.defined() || mean_.is_contiguous()) &&
          (!invstd_.defined() || invstd_.is_contiguous())) {
        batch_norm_elemt_channels_last_template(
            out, self, *weight, *bias, mean_, invstd_);
        return;
      }
      [[fallthrough]];
    }
    case Impl::General: {
      const int64_t ndim = self.dim();
      DimVector sizes(ndim, 1), strides(ndim, 0);
      // Helper to convert 1d tensors to an nd tensor that broadcasts with
      // input All elements go into the channel dimension
      auto as_nd = [&](const Tensor& t) {
        TORCH_INTERNAL_ASSERT(t.defined() && t.dim() == 1);
        sizes[1] = t.sizes()[0];
        strides[1] = t.strides()[0];
        return t.as_strided(sizes, strides);
      };

      auto weight = weight_opt.has_value() && weight_opt->defined()
          ? as_nd(*weight_opt)
          : at::scalar_tensor(1, mean_.options());
      auto bias = bias_opt.has_value() && bias_opt->defined()
          ? as_nd(*bias_opt)
          : at::scalar_tensor(0, mean_.options());
      auto mean = as_nd(mean_);
      auto invstd = as_nd(invstd_);

      auto iter = TensorIteratorConfig()
                      .add_output(out)
                      .add_input(self)
                      .add_input(weight)
                      .add_input(bias)
                      .add_input(mean)
                      .add_input(invstd)
                      .check_all_same_dtype(false)
                      .promote_inputs_to_common_dtype(false)
                      .build();

      AT_DISPATCH_FLOATING_TYPES_AND2(
          kBFloat16,
          kHalf,
          self.scalar_type(),
          "batch_norm_elementwise_xpu",
          [&] {
            using acc_t = acc_type_device<scalar_t, kXPU>;
            auto f = BatchNormElementwiseLoopsFunctor<scalar_t, acc_t>();
            gpu_kernel(iter, f);
          });
      return;
    }
  }
}

// ====================== batch_norm_backward_reduce ======================

template <
    int SIMD,
    typename input_scalar_t,
    typename stat_scalar_t,
    typename stat_accscalar_t,
    typename index_t>
struct BatchNormBackwardReduceKernelFunctor
    : public __SYCL_KER_CONFIG_CONVENTION__ {
  SYCL_REQD_SUB_GROUP_SIZE(SIMD) void operator()(sycl::nd_item<2> item) const {
    index_t plane = item.get_group(1);

    stat_accscalar_t r_mean = mean_[plane];
    stat_accscalar_t factor = invstd_[plane];

    GradOp<
        input_scalar_t,
        stat_accscalar_t,
        GenericPackedTensorAccessor<
            input_scalar_t,
            3,
            DefaultPtrTraits,
            index_t>>
        g(r_mean, input_, grad_output_);
    int num_sg = item.get_local_range(1) * item.get_local_range(0) / SIMD;
    auto res = plane_reduce<SIMD, Float2<input_scalar_t, stat_accscalar_t>>(
        item, g, grad_output_, plane, num_sg, local_sum_);

    if (item.get_local_id(1) == 0) {
      if (grad_weight_.size(0) > 0) {
        auto grad_weight = grad_weight_;
        grad_weight[plane] = static_cast<stat_scalar_t>(res.v2 * factor);
      }
      if (grad_bias_.size(0) > 0) {
        auto grad_bias = grad_bias_;
        grad_bias[plane] = static_cast<stat_scalar_t>(res.v1);
      }
      if (sum_dy_.size(0) > 0) {
        auto sum_dy = sum_dy_;
        sum_dy[plane] = static_cast<stat_accscalar_t>(res.v1);
      }
      if (sum_dy_xmu_.size(0) > 0) {
        auto sum_dy_xmu = sum_dy_xmu_;
        sum_dy_xmu[plane] = static_cast<stat_accscalar_t>(res.v2);
      }
    }
  }

  void sycl_ker_config_convention(sycl::handler& cgh) {
    local_sum_ = sycl_local_acc_t<Float2<input_scalar_t, stat_accscalar_t>>(
        sycl::range<1>{(size_t)wg_size_ / SIMD}, cgh);
  }

  BatchNormBackwardReduceKernelFunctor(
      const GenericPackedTensorAccessor<
          input_scalar_t,
          3,
          DefaultPtrTraits,
          index_t> input,
      const GenericPackedTensorAccessor<
          input_scalar_t,
          3,
          DefaultPtrTraits,
          index_t> grad_output,
      GenericPackedTensorAccessor<
          stat_accscalar_t,
          1,
          DefaultPtrTraits,
          index_t> mean,
      GenericPackedTensorAccessor<
          stat_accscalar_t,
          1,
          DefaultPtrTraits,
          index_t> invstd,
      GenericPackedTensorAccessor<
          stat_accscalar_t,
          1,
          DefaultPtrTraits,
          index_t> sum_dy,
      GenericPackedTensorAccessor<
          stat_accscalar_t,
          1,
          DefaultPtrTraits,
          index_t> sum_dy_xmu,
      GenericPackedTensorAccessor<stat_scalar_t, 1, DefaultPtrTraits, index_t>
          grad_weight,
      GenericPackedTensorAccessor<stat_scalar_t, 1, DefaultPtrTraits, index_t>
          grad_bias,
      int wg_size)
      : input_(input),
        grad_output_(grad_output),
        mean_(mean),
        invstd_(invstd),
        sum_dy_(sum_dy),
        sum_dy_xmu_(sum_dy_xmu),
        grad_weight_(grad_weight),
        grad_bias_(grad_bias),
        wg_size_(wg_size) {}

 private:
  const GenericPackedTensorAccessor<
      input_scalar_t,
      3,
      DefaultPtrTraits,
      index_t>
      input_;
  const GenericPackedTensorAccessor<
      input_scalar_t,
      3,
      DefaultPtrTraits,
      index_t>
      grad_output_;
  GenericPackedTensorAccessor<stat_accscalar_t, 1, DefaultPtrTraits, index_t>
      mean_;
  GenericPackedTensorAccessor<stat_accscalar_t, 1, DefaultPtrTraits, index_t>
      invstd_;
  GenericPackedTensorAccessor<stat_accscalar_t, 1, DefaultPtrTraits, index_t>
      sum_dy_;
  GenericPackedTensorAccessor<stat_accscalar_t, 1, DefaultPtrTraits, index_t>
      sum_dy_xmu_;
  GenericPackedTensorAccessor<stat_scalar_t, 1, DefaultPtrTraits, index_t>
      grad_weight_;
  GenericPackedTensorAccessor<stat_scalar_t, 1, DefaultPtrTraits, index_t>
      grad_bias_;
  int wg_size_;
  sycl_local_acc_t<Float2<input_scalar_t, stat_accscalar_t>> local_sum_;
};

// supports CF and CL
template <typename input_scalar_t, typename stat_scalar_t, typename index_t>
std::tuple<Tensor, Tensor, Tensor, Tensor> batch_norm_backward_reduce_template(
    const Tensor& grad_out_,
    const Tensor& input_,
    const Tensor& mean_,
    const Tensor& invstd_,
    const Tensor& weight_,
    const bool input_g,
    const bool weight_g,
    const bool bias_g) {
  using stat_accscalar_t = acc_type_device<stat_scalar_t, kXPU>;
  int64_t n_input = input_.size(1);
  Tensor sum_dy_;
  Tensor sum_dy_xmu_;
  Tensor grad_weight_;
  Tensor grad_bias_;

  auto input_reshaped = input_.reshape(
      {input_.size(0),
       input_.size(1),
       -1}); // internally we merge the feature dimensions
  auto grad_output_reshaped = grad_out_.reshape(input_reshaped.sizes());

  if (input_g) {
    sum_dy_ = at::empty_like(mean_, LEGACY_CONTIGUOUS_MEMORY_FORMAT);
    sum_dy_xmu_ = at::empty_like(mean_, LEGACY_CONTIGUOUS_MEMORY_FORMAT);
  }
  if (weight_g) {
    grad_weight_ = at::empty({n_input}, weight_.options());
  }
  if (bias_g) {
    grad_bias_ = at::empty({n_input}, weight_.options());
  }

  auto input =
      get_packed_accessor<input_scalar_t, 3, DefaultPtrTraits, index_t>(
          input_reshaped, "input");
  auto grad_output =
      get_packed_accessor<input_scalar_t, 3, DefaultPtrTraits, index_t>(
          grad_output_reshaped, "grad_output");
  auto grad_weight =
      packed_accessor_or_dummy<stat_scalar_t, 1, DefaultPtrTraits, index_t>(
          grad_weight_, "grad_weight");
  auto grad_bias =
      packed_accessor_or_dummy<stat_scalar_t, 1, DefaultPtrTraits, index_t>(
          grad_bias_, "grad_bias");
  auto mean =
      packed_accessor_or_dummy<stat_accscalar_t, 1, DefaultPtrTraits, index_t>(
          mean_, "mean");
  auto invstd =
      packed_accessor_or_dummy<stat_accscalar_t, 1, DefaultPtrTraits, index_t>(
          invstd_, "invstd");
  auto sum_dy =
      packed_accessor_or_dummy<stat_accscalar_t, 1, DefaultPtrTraits, index_t>(
          sum_dy_, "sum_dy");
  auto sum_dy_xmu =
      packed_accessor_or_dummy<stat_accscalar_t, 1, DefaultPtrTraits, index_t>(
          sum_dy_xmu_, "sum_dy_xmu");

  auto batch_size = input_reshaped.size(0);
  auto feature_size = input_reshaped.size(2);
  int simd = get_prefer_simd(
      input_reshaped.size(1), input_reshaped.size(0) * input_reshaped.size(1));

  if (simd == SIMD32) {
    using KernelClass = BatchNormBackwardReduceKernelFunctor<
        SIMD32,
        input_scalar_t,
        stat_scalar_t,
        stat_accscalar_t,
        index_t>;

    int max_wg_size = get_max_group_size<KernelClass>(simd);
    int wg_size_y = std::min<int>(last_pow2(batch_size), max_wg_size / simd);
    int wg_size_x = std::min<int>(
        std::max<int>(get_num_threads<KernelClass>(feature_size, simd), simd),
        max_wg_size / wg_size_y);
    sycl::range<2> local_range(wg_size_y, wg_size_x);
    sycl::range<2> global_range(1 * wg_size_y, n_input * wg_size_x);

    auto kfn = KernelClass(
        input,
        grad_output,
        mean,
        invstd,
        sum_dy,
        sum_dy_xmu,
        grad_weight,
        grad_bias,
        wg_size_y * wg_size_x);

    sycl_kernel_submit(global_range, local_range, getCurrentXPUStream(), kfn);
  } else {
    using KernelClass = BatchNormBackwardReduceKernelFunctor<
        SIMD16,
        input_scalar_t,
        stat_scalar_t,
        stat_accscalar_t,
        index_t>;

    int max_wg_size = get_max_group_size<KernelClass>(simd);
    int wg_size_y = std::min<int>(last_pow2(batch_size), max_wg_size / simd);
    int wg_size_x = std::min<int>(
        std::max<int>(get_num_threads<KernelClass>(feature_size, simd), simd),
        max_wg_size / wg_size_y);
    sycl::range<2> local_range(wg_size_y, wg_size_x);
    sycl::range<2> global_range(1 * wg_size_y, n_input * wg_size_x);

    auto kfn = KernelClass(
        input,
        grad_output,
        mean,
        invstd,
        sum_dy,
        sum_dy_xmu,
        grad_weight,
        grad_bias,
        wg_size_y * wg_size_x);

    sycl_kernel_submit(global_range, local_range, getCurrentXPUStream(), kfn);
  }
  return std::make_tuple(sum_dy_, sum_dy_xmu_, grad_weight_, grad_bias_);
}

template <typename T, typename TACC, typename item_t>
inline void merge_group_vertical_backward(
    item_t item,
    T& sum_dy,
    T& sum_dy_xmu,
    TACC shmem_sum_dy,
    TACC shmem_sum_dy_xmu,
    const int channel_offset = 0) {
  // write to shared memory
  auto address_base = item.get_local_linear_id();
  int local_id_y = item.get_local_id(0);

#pragma unroll
  for (int offset = item.get_local_range(0) / 2; offset > 0; offset >>= 1) {
    if (local_id_y < offset * 2) {
      shmem_sum_dy[address_base + channel_offset] = sum_dy;
      shmem_sum_dy_xmu[address_base + channel_offset] = sum_dy_xmu;
    }
    sycl::group_barrier(item.get_group());
    if (local_id_y < offset && local_id_y + offset < item.get_local_range(0)) {
      auto address =
          address_base + offset * item.get_local_range(1) + channel_offset;

      sum_dy += shmem_sum_dy[address];
      sum_dy_xmu += shmem_sum_dy_xmu[address];
    }
  }
}

template <
    int PARALLEL_LOADS,
    int VEC_SIZE,
    typename scalar_t,
    typename accscalar_t,
    typename layerscalar_t>
struct BatchNormBackwardReduceChannelsLastKernelFunctor
    : public __SYCL_KER_CONFIG_CONVENTION__ {
  void operator()(sycl::nd_item<2> item) const {
    // hide latency with concurrency
    accscalar_t sum_dy[PARALLEL_LOADS][VEC_SIZE];
    accscalar_t sum_dy_xmu[PARALLEL_LOADS][VEC_SIZE];

#pragma unroll
    for (int i = 0; i < PARALLEL_LOADS; i++) {
      for (int v = 0; v < VEC_SIZE; v++) {
        sum_dy[i][v] = accscalar_t(0);
        sum_dy_xmu[i][v] = accscalar_t(0);
      }
    }
    // tensor dimension (m,c)

    // loop along m dimension
    int inner_loop_stride = item.get_local_range(0) * item.get_group_range(0);

    // offset along m dimension
    int m_offset = item.get_global_id(0);
    int c_offset = item.get_global_id(1) * VEC_SIZE;

    int loop_count =
        1 + (reduction_size_ - 1) / (inner_loop_stride * PARALLEL_LOADS);
    int address_base = m_offset * stride_ + c_offset;
    int address_increment = inner_loop_stride * stride_;

    accscalar_t r_mean[VEC_SIZE];
    accscalar_t factor[VEC_SIZE];
    for (int v = 0; v < VEC_SIZE; v++) {
      r_mean[v] = c_offset + v < stride_ ? mean_[c_offset + v] : accscalar_t(0);
      factor[v] =
          c_offset + v < stride_ ? inv_std_[c_offset + v] : accscalar_t(0);
    }

    for (int i = 0; i < loop_count; i++) {
      accscalar_t x_input[PARALLEL_LOADS][VEC_SIZE];
      accscalar_t x_grad_output[PARALLEL_LOADS][VEC_SIZE];

      // load multiple data in
#pragma unroll
      for (int j = 0; j < PARALLEL_LOADS; j++) {
        if (c_offset < stride_ && m_offset < reduction_size_) {
          if constexpr (VEC_SIZE == 2) {
            using vec2_t = memory::aligned_vector<scalar_t, 2>;
            const vec2_t input_vec =
                *reinterpret_cast<const vec2_t*>(&input_[address_base]);
            const vec2_t grad_output_vec =
                *reinterpret_cast<const vec2_t*>(&grad_output_[address_base]);
#pragma unroll
            for (int v = 0; v < VEC_SIZE; v++) {
              x_input[j][v] = static_cast<accscalar_t>(input_vec[v]);
              x_grad_output[j][v] =
                  static_cast<accscalar_t>(grad_output_vec[v]);
            }
          } else {
            x_input[j][0] = input_[address_base];
            x_grad_output[j][0] = grad_output_[address_base];
          }
        } else {
#pragma unroll
          for (int v = 0; v < VEC_SIZE; v++) {
            x_input[j][v] = accscalar_t(0);
            x_grad_output[j][v] = accscalar_t(0);
          }
        }
        m_offset += inner_loop_stride;
        address_base += address_increment;
      }

      // calculate sum_dy / sum_dy_xmu
#pragma unroll
      for (int j = 0; j < PARALLEL_LOADS; j++) {
        for (int v = 0; v < VEC_SIZE; v++) {
          sum_dy[j][v] += x_grad_output[j][v];
          sum_dy_xmu[j][v] += x_grad_output[j][v] * (x_input[j][v] - r_mean[v]);
        }
      }
    }

#pragma unroll
    for (int j = 1; j < PARALLEL_LOADS; j++) {
      for (int v = 0; v < VEC_SIZE; v++) {
        sum_dy[0][v] += sum_dy[j][v];
        sum_dy_xmu[0][v] += sum_dy_xmu[j][v];
      }
    }

    // release array of registers
    accscalar_t sum_dy_th[VEC_SIZE];
    accscalar_t sum_dy_xmu_th[VEC_SIZE];
    for (int v = 0; v < VEC_SIZE; v++) {
      sum_dy_th[v] = sum_dy[0][v];
      sum_dy_xmu_th[v] = sum_dy_xmu[0][v];
    }

    for (int v = 0; v < VEC_SIZE; v++) {
      merge_group_vertical_backward(
          item,
          sum_dy_th[v],
          sum_dy_xmu_th[v],
          shmem_sum_dy_,
          shmem_sum_dy_xmu_,
          v * wg_size_);
    }

    auto nwg_y = item.get_group_range(0);
    int tid_y = item.get_local_id(0);

    if (nwg_y > 1) {
      volatile accscalar_t* staging_sum_dy = staging_data_;
      volatile accscalar_t* staging_sum_dy_xmu =
          &staging_data_[stride_ * nwg_y];

      address_base = c_offset + item.get_group(0) * stride_;
      // write data to staging_data;
      if (tid_y == 0 && c_offset < stride_) {
        for (int v = 0; v < VEC_SIZE; v++) {
          if (c_offset + v < stride_) {
            staging_sum_dy[address_base + v] = sum_dy_th[v];
            staging_sum_dy_xmu[address_base + v] = sum_dy_xmu_th[v];
          }
        }
      }

      sycl::group_barrier(item.get_group());

      // mark group done
      if (item.get_local_linear_id() == 0) {
        sycl_atomic_ref_rlx_dev_global_t<int> count(
            semaphores_[item.get_group(1)]);
        int old = count.fetch_add(
            1, sycl_mem_odr_acq_rel
            /* , default memory scope is device */);
        is_last_group_done_[0] = (old == (nwg_y - 1));
      }

      sycl::group_barrier(item.get_group());

      // check that all data is now available in global memory
      if (is_last_group_done_[0]) {
        for (int v = 0; v < VEC_SIZE; v++) {
          sum_dy_th[v] = accscalar_t(0.0);
          sum_dy_xmu_th[v] = accscalar_t(0.0);
        }

        for (int y = tid_y; y < nwg_y; y += item.get_local_range(0)) {
          address_base = c_offset + y * stride_;
          for (int v = 0; v < VEC_SIZE; v++) {
            if (c_offset + v < stride_) {
              sum_dy_th[v] += staging_sum_dy[address_base + v];
              sum_dy_xmu_th[v] += staging_sum_dy_xmu[address_base + v];
            }
          }
        }

        for (int v = 0; v < VEC_SIZE; v++) {
          merge_group_vertical_backward(
              item,
              sum_dy_th[v],
              sum_dy_xmu_th[v],
              shmem_sum_dy_,
              shmem_sum_dy_xmu_,
              v * wg_size_);
        }
        if (tid_y == 0) {
          for (int v = 0; v < VEC_SIZE; v++) {
            if (c_offset + v < stride_) {
              if (grad_bias_ != nullptr) {
                grad_bias_[c_offset + v] =
                    static_cast<layerscalar_t>(sum_dy_th[v]);
              }
              if (grad_weight_ != nullptr) {
                grad_weight_[c_offset + v] =
                    static_cast<layerscalar_t>(sum_dy_xmu_th[v] * factor[v]);
              }
              sum_dy_o_[c_offset + v] = sum_dy_th[v];
              sum_dy_xmu_o_[c_offset + v] = sum_dy_xmu_th[v];
            }
          }
        }
      }
    } else {
      if (item.get_group(0) == 0 && tid_y == 0) {
        for (int v = 0; v < VEC_SIZE; v++) {
          if (c_offset + v < stride_) {
            if (grad_bias_ != nullptr) {
              grad_bias_[c_offset + v] =
                  static_cast<layerscalar_t>(sum_dy_th[v]);
            }
            if (grad_weight_ != nullptr) {
              grad_weight_[c_offset + v] =
                  static_cast<layerscalar_t>(sum_dy_xmu_th[v] * factor[v]);
            }
            sum_dy_o_[c_offset + v] = sum_dy_th[v];
            sum_dy_xmu_o_[c_offset + v] = sum_dy_xmu_th[v];
          }
        }
      }
    }
  }

  void sycl_ker_config_convention(sycl::handler& cgh) {
    shmem_sum_dy_ = sycl_local_acc_t<accscalar_t>(
        sycl::range<1>{(size_t)(wg_size_ * VEC_SIZE)}, cgh);
    shmem_sum_dy_xmu_ = sycl_local_acc_t<accscalar_t>(
        sycl::range<1>{(size_t)(wg_size_ * VEC_SIZE)}, cgh);
    is_last_group_done_ = sycl_local_acc_t<bool>(sycl::range<1>{1}, cgh);
  }

  BatchNormBackwardReduceChannelsLastKernelFunctor(
      const scalar_t* RESTRICT input,
      const scalar_t* RESTRICT grad_output,
      const accscalar_t* RESTRICT mean,
      const accscalar_t* RESTRICT inv_std,
      accscalar_t* RESTRICT sum_dy_o,
      accscalar_t* RESTRICT sum_dy_xmu_o,
      layerscalar_t* RESTRICT grad_weight,
      layerscalar_t* RESTRICT grad_bias,
      volatile accscalar_t* staging_data,
      int* semaphores,
      const int reduction_size,
      const int stride,
      const int wg_size)
      : input_(input),
        grad_output_(grad_output),
        mean_(mean),
        inv_std_(inv_std),
        sum_dy_o_(sum_dy_o),
        sum_dy_xmu_o_(sum_dy_xmu_o),
        grad_weight_(grad_weight),
        grad_bias_(grad_bias),
        staging_data_(staging_data),
        semaphores_(semaphores),
        reduction_size_(reduction_size),
        stride_(stride),
        wg_size_(wg_size) {}

 private:
  const scalar_t* RESTRICT input_;
  const scalar_t* RESTRICT grad_output_;
  const accscalar_t* RESTRICT mean_;
  const accscalar_t* RESTRICT inv_std_;
  accscalar_t* RESTRICT sum_dy_o_;
  accscalar_t* RESTRICT sum_dy_xmu_o_;
  layerscalar_t* RESTRICT grad_weight_;
  layerscalar_t* RESTRICT grad_bias_;
  volatile accscalar_t* staging_data_;
  int* semaphores_;
  const int reduction_size_;
  const int stride_;
  const int wg_size_;
  sycl_local_acc_t<accscalar_t> shmem_sum_dy_;
  sycl_local_acc_t<accscalar_t> shmem_sum_dy_xmu_;
  sycl_local_acc_t<bool> is_last_group_done_;
};

std::tuple<Tensor, Tensor, Tensor, Tensor>
batch_norm_backward_reduce_channels_last_template(
    const at::Tensor& grad_output,
    const at::Tensor& input,
    const at::Tensor& mean,
    const at::Tensor& inv_std,
    const at::Tensor& weight,
    const bool input_g,
    const bool weight_g,
    const bool bias_g) {
  const auto stride = input.sizes()[1];
  const auto reduction_size = input.numel() / stride;
  constexpr int VEC_SIZE = PREFERRED_VEC_SIZE;
  constexpr int VEC_LOADS = ELEMENTS_PER_ITER / VEC_SIZE;
  static_assert(ELEMENTS_PER_ITER % VEC_SIZE == 0);
  constexpr int VEC_ALIGNMENT = sizeof(at::Half) * VEC_SIZE;
  const int64_t max_wg_size = at::xpu::getDeviceMaxSubGroupSize() *
      at::xpu::getDeviceEUCountPerXeCore() * 2;
  // Conservatively reject vec2 if two work-groups' SLM arrays exceed the
  // device's local-memory capacity; this is not a full occupancy estimate.
  const bool slm_fits =
      4 * max_wg_size * VEC_SIZE * static_cast<int64_t>(sizeof(float)) <=
      static_cast<int64_t>(at::xpu::getDeviceLocalMemSize());
  const bool use_vec2 = (input.scalar_type() == at::kHalf ||
                         input.scalar_type() == at::kBFloat16) &&
      stride % 2 == 0 &&
      (reinterpret_cast<uintptr_t>(input.const_data_ptr()) % VEC_ALIGNMENT ==
       0) &&
      (reinterpret_cast<uintptr_t>(grad_output.const_data_ptr()) %
           VEC_ALIGNMENT ==
       0) &&
      slm_fits;

  at::Tensor sumn_dy = at::empty({stride}, mean.options());
  at::Tensor sum_dy_xmu = at::empty({stride}, mean.options());

  // Without a weight the gradients are empty rather than undefined, since an
  // undefined Tensor cannot be returned.
  const bool has_weight = weight.defined();
  const auto grad_opts = has_weight ? weight.options() : mean.options();
  const int64_t grad_size = has_weight ? stride : 0;
  at::Tensor grad_weight = at::empty({grad_size}, grad_opts);
  at::Tensor grad_bias = at::empty({grad_size}, grad_opts);

  auto config = get_adaptive_launch_config(
      max_wg_size,
      reduction_size,
      use_vec2 ? (stride / 2) : stride,
      false,
      ELEMENTS_PER_WORK_ITEM);
  auto global_range = std::get<0>(config);
  auto local_range = std::get<1>(config);
  auto wg_size_y = local_range[0];
  auto wg_size_x = local_range[1];
  auto nwg_y = global_range[0] / wg_size_y;
  auto nwg_x = global_range[1] / wg_size_x;

  at::Tensor staging_data;
  at::Tensor semaphores;
  if (nwg_y > 1) {
    staging_data = at::empty({(long)(2 * stride * nwg_y)}, mean.options());
    semaphores = at::zeros({(long)nwg_x}, input.options().dtype(at::kInt));
  }

  if (weight.defined() && input.scalar_type() != weight.scalar_type()) {
    AT_DISPATCH_FLOATING_TYPES_AND2(
        kHalf,
        kBFloat16,
        input.scalar_type(),
        "batchnorm_backward_reduce_xpu",
        [&] {
          using accscalar_t = at::acc_type_device<scalar_t, kXPU>;
          accscalar_t* staging_data_ptr = nwg_y > 1
              ? staging_data.mutable_data_ptr<accscalar_t>()
              : nullptr;
          int* semaphores_ptr =
              nwg_y > 1 ? semaphores.mutable_data_ptr<int>() : nullptr;
          if constexpr (sizeof(scalar_t) == 2) {
            if (use_vec2) {
              auto kfn = BatchNormBackwardReduceChannelsLastKernelFunctor<
                  VEC_LOADS,
                  VEC_SIZE,
                  scalar_t,
                  accscalar_t,
                  accscalar_t>(
                  input.const_data_ptr<scalar_t>(),
                  grad_output.const_data_ptr<scalar_t>(),
                  mean.const_data_ptr<accscalar_t>(),
                  inv_std.const_data_ptr<accscalar_t>(),
                  sumn_dy.mutable_data_ptr<accscalar_t>(),
                  sum_dy_xmu.mutable_data_ptr<accscalar_t>(),
                  grad_weight.mutable_data_ptr<accscalar_t>(),
                  grad_bias.mutable_data_ptr<accscalar_t>(),
                  staging_data_ptr,
                  semaphores_ptr,
                  reduction_size,
                  stride,
                  wg_size_y * wg_size_x);
              sycl_kernel_submit(
                  global_range, local_range, getCurrentXPUStream(), kfn);
              return;
            }
          }
          auto kfn = BatchNormBackwardReduceChannelsLastKernelFunctor<
              ELEMENTS_PER_ITER,
              1,
              scalar_t,
              accscalar_t,
              accscalar_t>(
              input.const_data_ptr<scalar_t>(),
              grad_output.const_data_ptr<scalar_t>(),
              mean.const_data_ptr<accscalar_t>(),
              inv_std.const_data_ptr<accscalar_t>(),
              sumn_dy.mutable_data_ptr<accscalar_t>(),
              sum_dy_xmu.mutable_data_ptr<accscalar_t>(),
              grad_weight.mutable_data_ptr<accscalar_t>(),
              grad_bias.mutable_data_ptr<accscalar_t>(),
              staging_data_ptr,
              semaphores_ptr,
              reduction_size,
              stride,
              wg_size_y * wg_size_x);
          sycl_kernel_submit(
              global_range, local_range, getCurrentXPUStream(), kfn);
        });
  } else {
    if (weight.defined()) {
      TORCH_CHECK(
          input.scalar_type() == weight.scalar_type(),
          "batchnorm_backward_reduce: input.scalar_type() ",
          input.scalar_type(),
          " is not supported with weight.scalar_type() ",
          weight.scalar_type());
    }
    AT_DISPATCH_FLOATING_TYPES_AND2(
        kHalf,
        kBFloat16,
        input.scalar_type(),
        "batchnorm_backward_reduce_xpu",
        [&] {
          using accscalar_t = at::acc_type_device<scalar_t, kXPU>;
          accscalar_t* staging_data_ptr = nwg_y > 1
              ? staging_data.mutable_data_ptr<accscalar_t>()
              : nullptr;
          int* semaphores_ptr =
              nwg_y > 1 ? semaphores.mutable_data_ptr<int>() : nullptr;

          if constexpr (sizeof(scalar_t) == 2) {
            if (use_vec2) {
              auto kfn = BatchNormBackwardReduceChannelsLastKernelFunctor<
                  VEC_LOADS,
                  VEC_SIZE,
                  scalar_t,
                  accscalar_t,
                  scalar_t>(
                  input.const_data_ptr<scalar_t>(),
                  grad_output.const_data_ptr<scalar_t>(),
                  mean.const_data_ptr<accscalar_t>(),
                  inv_std.const_data_ptr<accscalar_t>(),
                  sumn_dy.mutable_data_ptr<accscalar_t>(),
                  sum_dy_xmu.mutable_data_ptr<accscalar_t>(),
                  weight.defined() ? grad_weight.mutable_data_ptr<scalar_t>()
                                   : nullptr,
                  weight.defined() ? grad_bias.mutable_data_ptr<scalar_t>()
                                   : nullptr,
                  staging_data_ptr,
                  semaphores_ptr,
                  reduction_size,
                  stride,
                  wg_size_y * wg_size_x);
              sycl_kernel_submit(
                  global_range, local_range, getCurrentXPUStream(), kfn);
              return;
            }
          }
          auto kfn = BatchNormBackwardReduceChannelsLastKernelFunctor<
              ELEMENTS_PER_ITER,
              1,
              scalar_t,
              accscalar_t,
              scalar_t>(
              input.const_data_ptr<scalar_t>(),
              grad_output.const_data_ptr<scalar_t>(),
              mean.const_data_ptr<accscalar_t>(),
              inv_std.const_data_ptr<accscalar_t>(),
              sumn_dy.mutable_data_ptr<accscalar_t>(),
              sum_dy_xmu.mutable_data_ptr<accscalar_t>(),
              weight.defined() ? grad_weight.mutable_data_ptr<scalar_t>()
                               : nullptr,
              weight.defined() ? grad_bias.mutable_data_ptr<scalar_t>()
                               : nullptr,
              staging_data_ptr,
              semaphores_ptr,
              reduction_size,
              stride,
              wg_size_y * wg_size_x);
          sycl_kernel_submit(
              global_range, local_range, getCurrentXPUStream(), kfn);
        });
  }

  return std::make_tuple(sumn_dy, sum_dy_xmu, grad_weight, grad_bias);
}

std::tuple<Tensor, Tensor, Tensor, Tensor> batch_norm_backward_reduce_kernel(
    const Tensor& grad_output,
    const Tensor& input,
    const Tensor& mean,
    const Tensor& invstd,
    const std::optional<Tensor>& weight_opt,
    bool input_g,
    bool weight_g,
    bool bias_g) {
  // See [Note: hacky wrapper removal for optional tensor]
  c10::MaybeOwned<Tensor> weight_maybe_owned =
      at::borrow_from_optional_tensor(weight_opt);
  const Tensor& weight = *weight_maybe_owned;

  if (canUse32BitIndexMath(grad_output) &&
      batch_norm_use_channels_last_kernels(grad_output) &&
      batch_norm_use_channels_last_kernels(input) &&
      (!weight.defined() || weight.is_contiguous()) && mean.is_contiguous() &&
      invstd.is_contiguous()) {
    return batch_norm_backward_reduce_channels_last_template(
        grad_output, input, mean, invstd, weight, input_g, weight_g, bias_g);
  }
  return AT_DISPATCH_FLOATING_TYPES_AND2(
      kHalf,
      kBFloat16,
      grad_output.scalar_type(),
      "batch_norm_backward_reduce_xpu",
      [&] {
        auto mean_st = mean.dtype();
        auto invstd_st = invstd.dtype();
        TORCH_CHECK(
            mean_st == invstd_st,
            "mean and invstd need to have the same data types");
        const bool mixed_type = is_mixed_type(input, weight);
        using accscalar_t = acc_type_device<scalar_t, kXPU>;

        if (canUse32BitIndexMath(grad_output)) {
          if (mixed_type) {
            return batch_norm_backward_reduce_template<
                scalar_t,
                accscalar_t,
                int32_t>(
                grad_output,
                input,
                mean,
                invstd,
                weight,
                input_g,
                weight_g,
                bias_g);
          } else {
            return batch_norm_backward_reduce_template<
                scalar_t,
                scalar_t,
                int32_t>(
                grad_output,
                input,
                mean,
                invstd,
                weight,
                input_g,
                weight_g,
                bias_g);
          }
        } else {
          if (mixed_type) {
            return batch_norm_backward_reduce_template<
                scalar_t,
                accscalar_t,
                int64_t>(
                grad_output,
                input,
                mean,
                invstd,
                weight,
                input_g,
                weight_g,
                bias_g);
          } else {
            return batch_norm_backward_reduce_template<
                scalar_t,
                scalar_t,
                int64_t>(
                grad_output,
                input,
                mean,
                invstd,
                weight,
                input_g,
                weight_g,
                bias_g);
          }
        }
      });
}

// ====================== batch_norm_backward_elemt ======================

template <
    typename input_scalar_t,
    typename stat_scalar_t,
    typename stat_accscalar_t,
    typename index_t,
    bool USE_COUNTS = false>
struct BatchNormBackwardElemtKernelFunctor {
  void operator()(sycl::nd_item<2> item) const {
    stat_accscalar_t norm_fct;
    if constexpr (USE_COUNTS) {
      int64_t total_numel = 0;
      for (int i = 0; i < world_size_; i++) {
        total_numel += numel_[i];
      }
      norm_fct = static_cast<stat_accscalar_t>(1) /
          static_cast<stat_accscalar_t>(total_numel);
    } else {
      norm_fct = norm_fct_;
    }

    index_t plane = item.get_group(1);

    if (plane >= input_.size(1)) {
      return;
    }

    stat_accscalar_t m_c = mean_[plane];
    stat_accscalar_t m_dy_c = sum_dy_[plane] * norm_fct;
    stat_accscalar_t factor_1_c = invstd_[plane];
    stat_accscalar_t factor_2_c = weight_.size(0) > 0
        ? static_cast<stat_accscalar_t>(weight_[plane])
        : stat_accscalar_t(1);
    factor_2_c *= factor_1_c;
    factor_1_c = factor_1_c * factor_1_c * sum_dy_xmu_[plane] * norm_fct;

    index_t bs = input_.size(0);
    index_t fs = input_.size(2);

    index_t bstep = item.get_local_range(0) * item.get_group_range(0);
    for (index_t batch = item.get_global_id(0); batch < bs; batch += bstep) {
      auto g_i = grad_input_[batch][plane];
      auto g_o = grad_output_[batch][plane];
      auto i = input_[batch][plane];
      for (index_t feature = item.get_local_id(1); feature < fs;
           feature += item.get_local_range(1)) {
        g_i[feature] = static_cast<input_scalar_t>(
            (g_o[feature] - m_dy_c - (i[feature] - m_c) * factor_1_c) *
            factor_2_c);
      }
    }
  }
  BatchNormBackwardElemtKernelFunctor(
      const GenericPackedTensorAccessor<
          input_scalar_t,
          3,
          DefaultPtrTraits,
          index_t> input,
      const GenericPackedTensorAccessor<
          input_scalar_t,
          3,
          DefaultPtrTraits,
          index_t> grad_output,
      const GenericPackedTensorAccessor<
          stat_accscalar_t,
          1,
          DefaultPtrTraits,
          index_t> mean,
      const GenericPackedTensorAccessor<
          stat_accscalar_t,
          1,
          DefaultPtrTraits,
          index_t> invstd,
      const GenericPackedTensorAccessor<
          stat_scalar_t,
          1,
          DefaultPtrTraits,
          index_t> weight,
      const GenericPackedTensorAccessor<
          stat_accscalar_t,
          1,
          DefaultPtrTraits,
          index_t> sum_dy,
      const GenericPackedTensorAccessor<
          stat_accscalar_t,
          1,
          DefaultPtrTraits,
          index_t> sum_dy_xmu,
      GenericPackedTensorAccessor<input_scalar_t, 3, DefaultPtrTraits, index_t>
          grad_input,
      const stat_accscalar_t norm_fct,
      const int* RESTRICT numel = nullptr,
      const int world_size = 0)
      : input_(input),
        grad_output_(grad_output),
        mean_(mean),
        invstd_(invstd),
        weight_(weight),
        sum_dy_(sum_dy),
        sum_dy_xmu_(sum_dy_xmu),
        grad_input_(grad_input),
        norm_fct_(norm_fct),
        numel_(numel),
        world_size_(world_size) {}

 private:
  const GenericPackedTensorAccessor<
      input_scalar_t,
      3,
      DefaultPtrTraits,
      index_t>
      input_;
  const GenericPackedTensorAccessor<
      input_scalar_t,
      3,
      DefaultPtrTraits,
      index_t>
      grad_output_;
  const GenericPackedTensorAccessor<
      stat_accscalar_t,
      1,
      DefaultPtrTraits,
      index_t>
      mean_;
  const GenericPackedTensorAccessor<
      stat_accscalar_t,
      1,
      DefaultPtrTraits,
      index_t>
      invstd_;
  const GenericPackedTensorAccessor<stat_scalar_t, 1, DefaultPtrTraits, index_t>
      weight_;
  const GenericPackedTensorAccessor<
      stat_accscalar_t,
      1,
      DefaultPtrTraits,
      index_t>
      sum_dy_;
  const GenericPackedTensorAccessor<
      stat_accscalar_t,
      1,
      DefaultPtrTraits,
      index_t>
      sum_dy_xmu_;
  GenericPackedTensorAccessor<input_scalar_t, 3, DefaultPtrTraits, index_t>
      grad_input_;
  const stat_accscalar_t norm_fct_;
  const int* RESTRICT numel_;
  const int world_size_;
};

template <
    int VEC_SIZE,
    typename input_scalar_t,
    typename stat_scalar_t,
    typename stat_accscalar_t,
    typename index_t,
    bool USE_COUNTS = false>
struct BatchNormBackwardElemtVectorizedKernelFunctor {
  void operator()(sycl::nd_item<2> item) const {
    stat_accscalar_t norm_fct;
    if constexpr (USE_COUNTS) {
      int64_t total_numel = 0;
      for (int i = 0; i < world_size_; i++) {
        total_numel += numel_[i];
      }
      norm_fct = static_cast<stat_accscalar_t>(1) /
          static_cast<stat_accscalar_t>(total_numel);
    } else {
      norm_fct = norm_fct_;
    }

    index_t plane = item.get_group(1);

    if (plane >= input_.size(1)) {
      return;
    }

    stat_accscalar_t m_c = mean_[plane];
    stat_accscalar_t m_dy_c = sum_dy_[plane] * norm_fct;
    stat_accscalar_t factor_1_c = invstd_[plane];
    stat_accscalar_t factor_2_c = weight_.size(0) > 0
        ? static_cast<stat_accscalar_t>(weight_[plane])
        : stat_accscalar_t(1);
    factor_2_c *= factor_1_c;
    factor_1_c = factor_1_c * factor_1_c * sum_dy_xmu_[plane] * norm_fct;

    index_t bs = input_.size(0);
    index_t fs = input_.size(2);

    index_t bstep = item.get_local_range(0) * item.get_group_range(0);
    for (index_t batch = item.get_global_id(0); batch < bs; batch += bstep) {
      auto g_i = grad_input_[batch][plane];
      auto g_o = grad_output_[batch][plane];
      auto i = input_[batch][plane];

      for (index_t feature_vec_begin = item.get_local_id(1) * VEC_SIZE;
           feature_vec_begin < fs;
           feature_vec_begin += VEC_SIZE * item.get_local_range(1)) {
        using vec_t = memory::aligned_vector<input_scalar_t, VEC_SIZE>;
        auto g_o_vec = *reinterpret_cast<vec_t*>(&g_o[feature_vec_begin]);
        auto i_vec = *reinterpret_cast<vec_t*>(&i[feature_vec_begin]);
        vec_t g_i_vec;
#pragma unroll
        for (int vt = 0; vt < VEC_SIZE; ++vt) {
          g_i_vec[vt] = static_cast<input_scalar_t>(
              (g_o_vec[vt] - m_dy_c - (i_vec[vt] - m_c) * factor_1_c) *
              factor_2_c);
        }
        input_scalar_t* write_ptr = &g_i[feature_vec_begin];
        *(reinterpret_cast<vec_t*>(write_ptr)) = g_i_vec;
      }
    }
  }
  BatchNormBackwardElemtVectorizedKernelFunctor(
      const GenericPackedTensorAccessor<
          input_scalar_t,
          3,
          DefaultPtrTraits,
          index_t> input,
      const GenericPackedTensorAccessor<
          input_scalar_t,
          3,
          DefaultPtrTraits,
          index_t> grad_output,
      const GenericPackedTensorAccessor<
          stat_accscalar_t,
          1,
          DefaultPtrTraits,
          index_t> mean,
      const GenericPackedTensorAccessor<
          stat_accscalar_t,
          1,
          DefaultPtrTraits,
          index_t> invstd,
      const GenericPackedTensorAccessor<
          stat_scalar_t,
          1,
          DefaultPtrTraits,
          index_t> weight,
      const GenericPackedTensorAccessor<
          stat_accscalar_t,
          1,
          DefaultPtrTraits,
          index_t> sum_dy,
      const GenericPackedTensorAccessor<
          stat_accscalar_t,
          1,
          DefaultPtrTraits,
          index_t> sum_dy_xmu,
      GenericPackedTensorAccessor<input_scalar_t, 3, DefaultPtrTraits, index_t>
          grad_input,
      const stat_accscalar_t norm_fct,
      const int* RESTRICT numel = nullptr,
      const int world_size = 0)
      : input_(input),
        grad_output_(grad_output),
        mean_(mean),
        invstd_(invstd),
        weight_(weight),
        sum_dy_(sum_dy),
        sum_dy_xmu_(sum_dy_xmu),
        grad_input_(grad_input),
        norm_fct_(norm_fct),
        numel_(numel),
        world_size_(world_size) {}

 private:
  const GenericPackedTensorAccessor<
      input_scalar_t,
      3,
      DefaultPtrTraits,
      index_t>
      input_;
  const GenericPackedTensorAccessor<
      input_scalar_t,
      3,
      DefaultPtrTraits,
      index_t>
      grad_output_;
  const GenericPackedTensorAccessor<
      stat_accscalar_t,
      1,
      DefaultPtrTraits,
      index_t>
      mean_;
  const GenericPackedTensorAccessor<
      stat_accscalar_t,
      1,
      DefaultPtrTraits,
      index_t>
      invstd_;
  const GenericPackedTensorAccessor<stat_scalar_t, 1, DefaultPtrTraits, index_t>
      weight_;
  const GenericPackedTensorAccessor<
      stat_accscalar_t,
      1,
      DefaultPtrTraits,
      index_t>
      sum_dy_;
  const GenericPackedTensorAccessor<
      stat_accscalar_t,
      1,
      DefaultPtrTraits,
      index_t>
      sum_dy_xmu_;
  GenericPackedTensorAccessor<input_scalar_t, 3, DefaultPtrTraits, index_t>
      grad_input_;
  const stat_accscalar_t norm_fct_;
  const int* RESTRICT numel_;
  const int world_size_;
};

template <typename input_scalar_t, typename stat_scalar_t, typename index_t>
Tensor batch_norm_backward_elemt_template(
    const Tensor& grad_out_,
    const Tensor& input_,
    const Tensor& mean_,
    const Tensor& invstd_,
    const Tensor& weight_,
    const Tensor& sum_dy_,
    const Tensor& sum_dy_xmu_) {
  using stat_accscalar_t = acc_type_device<stat_scalar_t, kXPU>;
  int64_t n_input = input_.size(1);
  auto input_reshaped = input_.reshape(
      {input_.size(0),
       input_.size(1),
       -1}); // internally we merge the feature dimensions
  auto grad_output_reshaped = grad_out_.reshape(input_reshaped.sizes());
  auto grad_input_reshaped =
      at::empty_like(input_reshaped, LEGACY_CONTIGUOUS_MEMORY_FORMAT);

  auto input =
      get_packed_accessor<input_scalar_t, 3, DefaultPtrTraits, index_t>(
          input_reshaped, "input");
  auto grad_input =
      get_packed_accessor<input_scalar_t, 3, DefaultPtrTraits, index_t>(
          grad_input_reshaped, "grad_input");
  auto grad_output =
      get_packed_accessor<input_scalar_t, 3, DefaultPtrTraits, index_t>(
          grad_output_reshaped, "grad_output");
  auto mean =
      packed_accessor_or_dummy<stat_accscalar_t, 1, DefaultPtrTraits, index_t>(
          mean_, "mean");
  auto invstd =
      packed_accessor_or_dummy<stat_accscalar_t, 1, DefaultPtrTraits, index_t>(
          invstd_, "invstd");
  auto weight =
      packed_accessor_or_dummy<stat_scalar_t, 1, DefaultPtrTraits, index_t>(
          weight_, "weight");
  auto sum_dy =
      packed_accessor_or_dummy<stat_accscalar_t, 1, DefaultPtrTraits, index_t>(
          sum_dy_, "sum_dy");
  auto sum_dy_xmu =
      packed_accessor_or_dummy<stat_accscalar_t, 1, DefaultPtrTraits, index_t>(
          sum_dy_xmu_, "sum_dy_xmu");

  int tf = std::max<int>(
      get_num_threads_by_dev_max_group_size(input.size(2) / 4),
      std::min<int>(get_num_threads_by_dev_max_group_size(input.size(2)), 64));
  int tb = std::max<int>(64 / tf, 1);
  int nwg_x = input.size(1);
  int nwg_y = std::max<int>(
      1,
      std::min<int>(
          (256 * 1024) / input.size(1), (input.size(0) + tb - 1) / tb));
  nwg_y = std::min<int>(nwg_y, at::xpu::getDeviceMaxWorkItems() / (tf * tb));
  auto reduction_size = input_.numel() / n_input;
  auto norm_fct = static_cast<stat_accscalar_t>(1.0 / reduction_size);

  sycl::range<2> local_range(tb, tf);
  sycl::range<2> global_range(nwg_y * tb, nwg_x * tf);

  auto input_ptr = (char*)input_reshaped.const_data_ptr();
  auto grad_input_ptr = (char*)grad_input_reshaped.mutable_data_ptr();
  auto grad_output_ptr = (char*)grad_output_reshaped.const_data_ptr();
  if (input_reshaped.is_contiguous() && grad_input_reshaped.is_contiguous() &&
      grad_output_reshaped.is_contiguous() &&
      memory::can_vectorize_up_to<input_scalar_t>(input_ptr) >=
          PREFERRED_VEC_SIZE &&
      memory::can_vectorize_up_to<input_scalar_t>(grad_input_ptr) >=
          PREFERRED_VEC_SIZE &&
      memory::can_vectorize_up_to<input_scalar_t>(grad_output_ptr) >=
          PREFERRED_VEC_SIZE &&
      input.size(2) % PREFERRED_VEC_SIZE == 0 && sizeof(input_scalar_t) <= 2) {
    auto kfn = BatchNormBackwardElemtVectorizedKernelFunctor<
        PREFERRED_VEC_SIZE,
        input_scalar_t,
        stat_scalar_t,
        stat_accscalar_t,
        index_t>(
        input,
        grad_output,
        mean,
        invstd,
        weight,
        sum_dy,
        sum_dy_xmu,
        grad_input,
        norm_fct);
    sycl_kernel_submit(global_range, local_range, getCurrentXPUStream(), kfn);
  } else {
    auto kfn = BatchNormBackwardElemtKernelFunctor<
        input_scalar_t,
        stat_scalar_t,
        stat_accscalar_t,
        index_t>(
        input,
        grad_output,
        mean,
        invstd,
        weight,
        sum_dy,
        sum_dy_xmu,
        grad_input,
        norm_fct);
    sycl_kernel_submit(global_range, local_range, getCurrentXPUStream(), kfn);
  }
  return grad_input_reshaped.view(input_.sizes());
}

template <typename input_scalar_t, typename stat_scalar_t, typename index_t>
Tensor batch_norm_backward_elemt_template(
    const Tensor& grad_out_,
    const Tensor& input_,
    const Tensor& mean_,
    const Tensor& invstd_,
    const Tensor& weight_,
    const Tensor& sum_dy_,
    const Tensor& sum_dy_xmu_,
    const Tensor& count) {
  using stat_accscalar_t = at::acc_type_device<stat_scalar_t, kXPU>;
  auto input_reshaped = input_.reshape(
      {input_.size(0),
       input_.size(1),
       -1}); // internally we merge the feature dimensions
  auto grad_output_reshaped = grad_out_.reshape(input_reshaped.sizes());
  auto grad_input_reshaped =
      at::empty_like(input_reshaped, LEGACY_CONTIGUOUS_MEMORY_FORMAT);

  auto input =
      get_packed_accessor<input_scalar_t, 3, DefaultPtrTraits, index_t>(
          input_reshaped, "input");
  auto grad_input =
      get_packed_accessor<input_scalar_t, 3, DefaultPtrTraits, index_t>(
          grad_input_reshaped, "grad_input");
  auto grad_output =
      get_packed_accessor<input_scalar_t, 3, DefaultPtrTraits, index_t>(
          grad_output_reshaped, "grad_output");
  auto mean =
      packed_accessor_or_dummy<stat_accscalar_t, 1, DefaultPtrTraits, index_t>(
          mean_, "mean");
  auto invstd =
      packed_accessor_or_dummy<stat_accscalar_t, 1, DefaultPtrTraits, index_t>(
          invstd_, "invstd");
  auto weight =
      packed_accessor_or_dummy<stat_scalar_t, 1, DefaultPtrTraits, index_t>(
          weight_, "weight");
  auto sum_dy =
      packed_accessor_or_dummy<stat_accscalar_t, 1, DefaultPtrTraits, index_t>(
          sum_dy_, "sum_dy");
  auto sum_dy_xmu =
      packed_accessor_or_dummy<stat_accscalar_t, 1, DefaultPtrTraits, index_t>(
          sum_dy_xmu_, "sum_dy_xmu");

  int tf = std::max<int>(
      get_num_threads_by_dev_max_group_size(input.size(2) / 4),
      std::min<int>(get_num_threads_by_dev_max_group_size(input.size(2)), 64));
  int tb = std::max<int>(64 / tf, 1);
  int nwg_x = input.size(1);
  int nwg_y = std::max<int>(
      1,
      std::min<int>(
          (256 * 1024) / input.size(1), (input.size(0) + tb - 1) / tb));
  nwg_y = std::min<int>(nwg_y, at::xpu::getDeviceMaxWorkItems() / (tf * tb));

  sycl::range<2> local_range(tb, tf);
  sycl::range<2> global_range(nwg_y * tb, nwg_x * tf);

  auto input_ptr = (char*)input_reshaped.const_data_ptr();
  auto grad_input_ptr = (char*)grad_input_reshaped.mutable_data_ptr();
  auto grad_output_ptr = (char*)grad_output_reshaped.const_data_ptr();
  if (input_reshaped.is_contiguous() && grad_input_reshaped.is_contiguous() &&
      grad_output_reshaped.is_contiguous() &&
      memory::can_vectorize_up_to<input_scalar_t>(input_ptr) >=
          PREFERRED_VEC_SIZE &&
      memory::can_vectorize_up_to<input_scalar_t>(grad_input_ptr) >=
          PREFERRED_VEC_SIZE &&
      memory::can_vectorize_up_to<input_scalar_t>(grad_output_ptr) >=
          PREFERRED_VEC_SIZE &&
      input.size(2) % PREFERRED_VEC_SIZE == 0 && sizeof(input_scalar_t) <= 2) {
    auto kfn = BatchNormBackwardElemtVectorizedKernelFunctor<
        PREFERRED_VEC_SIZE,
        input_scalar_t,
        stat_scalar_t,
        stat_accscalar_t,
        index_t,
        true>(
        input,
        grad_output,
        mean,
        invstd,
        weight,
        sum_dy,
        sum_dy_xmu,
        grad_input,
        0,
        count.const_data_ptr<int>(),
        count.numel());
    sycl_kernel_submit(global_range, local_range, getCurrentXPUStream(), kfn);
  } else {
    auto kfn = BatchNormBackwardElemtKernelFunctor<
        input_scalar_t,
        stat_scalar_t,
        stat_accscalar_t,
        index_t,
        true>(
        input,
        grad_output,
        mean,
        invstd,
        weight,
        sum_dy,
        sum_dy_xmu,
        grad_input,
        0,
        count.const_data_ptr<int>(),
        count.numel());
    sycl_kernel_submit(global_range, local_range, getCurrentXPUStream(), kfn);
  }

  return grad_input_reshaped.view(input_.sizes());
}

// Channels-last backward elementwise using a 1D linearized grid-stride loop.
// Like the forward channels-last elementwise kernel, the per-channel derived
// factors are optionally cached in SLM so each element only does flat vector
// loads/stores. Implemented as a SYCL free function kernel; see the launch
// config below for how VEC_SIZE and USE_SLM are chosen.
//
// Use the fast 32-bit divider only on the int32 index path; the int64 path must
// divide in 64 bits so linear indices > UINT32_MAX are not truncated.
template <typename index_t>
using bn_bwd_elemt_cl_div_t = std::
    conditional_t<sizeof(index_t) <= sizeof(uint32_t), unsigned int, uint64_t>;

template <
    typename scalar_t,
    typename accscalar_t,
    typename layerscalar_t,
    bool USE_SLM>
static inline scalar_t compute_bn_bwd_elemt_channels_last(
    int64_t c,
    scalar_t go,
    scalar_t x,
    accscalar_t norm_fct,
    const accscalar_t* RESTRICT mean,
    const accscalar_t* RESTRICT inv_std,
    const layerscalar_t* RESTRICT weight,
    const accscalar_t* RESTRICT sum_dy,
    const accscalar_t* RESTRICT sum_dy_xmu,
    const accscalar_t* RESTRICT slm_mean,
    const accscalar_t* RESTRICT slm_m_dy,
    const accscalar_t* RESTRICT slm_factor1,
    const accscalar_t* RESTRICT slm_factor2) {
  accscalar_t m_c, m_dy_c, factor_1_c, factor_2_c;
  if constexpr (USE_SLM) {
    m_c = slm_mean[c];
    m_dy_c = slm_m_dy[c];
    factor_1_c = slm_factor1[c];
    factor_2_c = slm_factor2[c];
  } else {
    const accscalar_t inv_std_c = inv_std[c];
    m_c = mean[c];
    m_dy_c = sum_dy[c] * norm_fct;
    factor_1_c = inv_std_c * inv_std_c * sum_dy_xmu[c] * norm_fct;
    factor_2_c = (weight == nullptr ? accscalar_t(1.0)
                                    : static_cast<accscalar_t>(weight[c])) *
        inv_std_c;
  }
  return static_cast<scalar_t>(
      (static_cast<accscalar_t>(go) - m_dy_c -
       (static_cast<accscalar_t>(x) - m_c) * factor_1_c) *
      factor_2_c);
}

template <
    typename scalar_t,
    typename accscalar_t,
    typename layerscalar_t,
    int VEC_SIZE,
    bool USE_SLM,
    bool USE_COUNTS,
    bool HAS_TAIL,
    typename index_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY(
    (sycl::ext::oneapi::experimental::nd_range_kernel<1>))
void batch_norm_backward_elemt_channels_last_1d_kernel(
    const scalar_t* RESTRICT grad_output,
    const scalar_t* RESTRICT input,
    const accscalar_t* RESTRICT mean,
    const accscalar_t* RESTRICT inv_std,
    const layerscalar_t* RESTRICT weight,
    const accscalar_t* RESTRICT sum_dy,
    const accscalar_t* RESTRICT sum_dy_xmu,
    scalar_t* RESTRICT grad_input,
    accscalar_t norm_fct,
    int64_t reduction_size,
    int64_t stride,
    const int* RESTRICT numel,
    int64_t world_size,
    at::detail::IntDivider<bn_bwd_elemt_cl_div_t<index_t>> divider) {
  using div_t = bn_bwd_elemt_cl_div_t<index_t>;

  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<1>();

  // SLM layout (only present when USE_SLM): four accscalar_t arrays of `stride`
  // elements each, carved out of the work-group scratch memory.
  accscalar_t* slm_mean = nullptr;
  accscalar_t* slm_m_dy = nullptr;
  accscalar_t* slm_factor1 = nullptr;
  accscalar_t* slm_factor2 = nullptr;
  if constexpr (USE_SLM) {
    char* scratch =
        static_cast<char*>(syclexp::get_work_group_scratch_memory());
    accscalar_t* slm = reinterpret_cast<accscalar_t*>(scratch);
    slm_mean = slm;
    slm_m_dy = slm_mean + stride;
    slm_factor1 = slm_m_dy + stride;
    slm_factor2 = slm_factor1 + stride;
  }

  accscalar_t eff_norm_fct;
  if constexpr (USE_COUNTS) {
    int64_t total_numel = 0;
    for (int i = 0; i < world_size; i++) {
      total_numel += numel[i];
    }
    eff_norm_fct =
        static_cast<accscalar_t>(1) / static_cast<accscalar_t>(total_numel);
  } else {
    eff_norm_fct = norm_fct;
  }

  const index_t global_stride = item.get_global_range(0);

  auto compute = [&](index_t c, scalar_t go, scalar_t x) {
    return compute_bn_bwd_elemt_channels_last<
        scalar_t,
        accscalar_t,
        layerscalar_t,
        USE_SLM>(
        static_cast<int64_t>(c),
        go,
        x,
        eff_norm_fct,
        mean,
        inv_std,
        weight,
        sum_dy,
        sum_dy_xmu,
        slm_mean,
        slm_m_dy,
        slm_factor1,
        slm_factor2);
  };

  if constexpr (USE_SLM) {
    const index_t lid = item.get_local_id(0);
    const index_t lsize = item.get_local_range(0);
    for (index_t c = lid; c < stride; c += lsize) {
      const accscalar_t inv_std_c = inv_std[c];
      slm_mean[c] = mean[c];
      slm_m_dy[c] = sum_dy[c] * eff_norm_fct;
      slm_factor1[c] = inv_std_c * inv_std_c * sum_dy_xmu[c] * eff_norm_fct;
      slm_factor2[c] =
          (weight == nullptr ? accscalar_t(1.0)
                             : static_cast<accscalar_t>(weight[c])) *
          inv_std_c;
    }
    sycl::group_barrier(item.get_group());
  }

  // The host checks that the product fits before selecting the int32 path.
  const index_t total_elems = static_cast<index_t>(reduction_size * stride);

  if constexpr (VEC_SIZE == 1) {
    for (index_t idx = item.get_global_id(0); idx < total_elems;
         idx += global_stride) {
      const index_t c =
          static_cast<index_t>(divider.divmod(static_cast<div_t>(idx)).mod);
      grad_input[idx] = compute(c, grad_output[idx], input[idx]);
    }
  } else {
    using vec2_t = memory::aligned_vector<scalar_t, 2>;
    const index_t total_vecs = total_elems / 2;
    for (index_t id = item.get_global_id(0); id < total_vecs;
         id += global_stride) {
      const index_t flat_pos = id * 2;
      const index_t c0 = static_cast<index_t>(
          divider.divmod(static_cast<div_t>(flat_pos)).mod);
      const index_t c1 = (c0 + 1 < stride) ? c0 + 1 : 0;

      const vec2_t go_vec =
          *reinterpret_cast<const vec2_t*>(&grad_output[flat_pos]);
      const vec2_t in_vec = *reinterpret_cast<const vec2_t*>(&input[flat_pos]);
      vec2_t gi_vec;
      gi_vec[0] = compute(c0, go_vec[0], in_vec[0]);
      gi_vec[1] = compute(c1, go_vec[1], in_vec[1]);
      *reinterpret_cast<vec2_t*>(&grad_input[flat_pos]) = gi_vec;
    }

    // Scalar tail when the total element count is odd (decided on host).
    if constexpr (HAS_TAIL) {
      if (item.get_global_id(0) == 0) {
        const index_t fp = total_elems - 1;
        const index_t c =
            static_cast<index_t>(divider.divmod(static_cast<div_t>(fp)).mod);
        grad_input[fp] = compute(c, grad_output[fp], input[fp]);
      }
    }
  }
}

template <
    typename scalar_t,
    typename accscalar_t,
    typename layerscalar_t,
    int VEC_SIZE,
    bool USE_SLM,
    bool USE_COUNTS,
    bool HAS_TAIL,
    typename index_t>
static void launch_batch_norm_backward_elemt_channels_last_1d(
    const scalar_t* grad_output,
    const scalar_t* input,
    const accscalar_t* mean,
    const accscalar_t* inv_std,
    const layerscalar_t* weight,
    const accscalar_t* sum_dy,
    const accscalar_t* sum_dy_xmu,
    scalar_t* grad_input,
    accscalar_t norm_fct,
    int64_t reduction_size,
    int64_t stride,
    const int* numel = nullptr,
    int64_t world_size = 0) {
  constexpr auto kptr = batch_norm_backward_elemt_channels_last_1d_kernel<
      scalar_t,
      accscalar_t,
      layerscalar_t,
      VEC_SIZE,
      USE_SLM,
      USE_COUNTS,
      HAS_TAIL,
      index_t>;

  const int64_t wg_size =
      std::min<int64_t>(1024, at::xpu::getKernelMaxWorkGroupSize<kptr>());
  const int64_t work_items = reduction_size * stride / VEC_SIZE;
  const int64_t num_wg = std::max<int64_t>(
      1,
      std::min<int64_t>(
          at::ceil_div(work_items, wg_size),
          at::xpu::getDeviceMaxWorkItems() / wg_size));
  const size_t slm_sz =
      USE_SLM ? static_cast<size_t>(4 * stride * sizeof(accscalar_t)) : 0;
  sycl_kernel_submit<kptr, 1>(
      num_wg * wg_size,
      wg_size,
      getCurrentXPUStream(),
      slm_sz,
      grad_output,
      input,
      mean,
      inv_std,
      weight,
      sum_dy,
      sum_dy_xmu,
      grad_input,
      norm_fct,
      reduction_size,
      stride,
      numel,
      world_size,
      at::detail::IntDivider<bn_bwd_elemt_cl_div_t<index_t>>(
          static_cast<bn_bwd_elemt_cl_div_t<index_t>>(stride)));
}

// Selects vector width and SLM usage for the channels-last backward elementwise
// pass, mirroring batch_norm_transform_channels_last_1d:
//   - vec2 is used only for 2-byte types when grad_output/input/grad_input are
//     2-element aligned (an odd storage_offset view falls back to scalar).
//   - SLM path (vec2 only): C < MAX_SLM_STRIDE and one work-group's SLM
//     footprint 4 * C * sizeof(accscalar_t) fits in local memory. Handles odd
//     C via channel wrap-around; the odd-total scalar tail is selected on host
//     via HAS_TAIL.
//   - Non-SLM vec2 path additionally requires even C to keep the parameter
//     gather monotone; otherwise scalar.
template <
    typename scalar_t,
    typename accscalar_t,
    typename layerscalar_t,
    bool USE_COUNTS,
    typename index_t>
static void batch_norm_backward_elemt_channels_last_1d(
    const scalar_t* grad_output_ptr,
    const scalar_t* input_ptr,
    const accscalar_t* mean_ptr,
    const accscalar_t* inv_std_ptr,
    const layerscalar_t* weight_ptr,
    const accscalar_t* sum_dy_ptr,
    const accscalar_t* sum_dy_xmu_ptr,
    scalar_t* grad_input_ptr,
    accscalar_t norm_fct,
    int64_t reduction_size,
    int64_t stride,
    const int* numel = nullptr,
    int64_t world_size = 0) {
  constexpr int VEC_SIZE = sizeof(scalar_t) <= 2 ? 2 : 1;

#define LAUNCH_BN_BWD_CL_1D(VEC, SLM, TAIL)          \
  launch_batch_norm_backward_elemt_channels_last_1d< \
      scalar_t,                                      \
      accscalar_t,                                   \
      layerscalar_t,                                 \
      VEC,                                           \
      SLM,                                           \
      USE_COUNTS,                                    \
      TAIL,                                          \
      index_t>(                                      \
      grad_output_ptr,                               \
      input_ptr,                                     \
      mean_ptr,                                      \
      inv_std_ptr,                                   \
      weight_ptr,                                    \
      sum_dy_ptr,                                    \
      sum_dy_xmu_ptr,                                \
      grad_input_ptr,                                \
      norm_fct,                                      \
      reduction_size,                                \
      stride,                                        \
      numel,                                         \
      world_size)

  if constexpr (VEC_SIZE == 2) {
    // Only grad_output/input/grad_input use vector loads/stores; the
    // per-channel parameter arrays are always read element-wise.
    const bool can_vec =
        memory::can_vectorize_up_to<scalar_t>((char*)grad_output_ptr) >= 2 &&
        memory::can_vectorize_up_to<scalar_t>((char*)input_ptr) >= 2 &&
        memory::can_vectorize_up_to<scalar_t>((char*)grad_input_ptr) >= 2;
    // SLM is only worthwhile if it does not limit occupancy: require that the
    // SLM footprint of all work-groups that can be resident on one Xe-core
    // (bounded by XVE threads) fits in the Xe-core local memory.
    const int64_t slm_bytes_per_wg =
        4 * stride * static_cast<int64_t>(sizeof(accscalar_t));
    const bool has_tail = (reduction_size * stride) % 2 != 0;
    bool use_slm = false;
    if (stride < MAX_SLM_STRIDE &&
        slm_bytes_per_wg <=
            static_cast<int64_t>(at::xpu::getDeviceLocalMemSize())) {
      auto slm_wg_size = [&](auto tail_tag) {
        constexpr auto kptr = batch_norm_backward_elemt_channels_last_1d_kernel<
            scalar_t,
            accscalar_t,
            layerscalar_t,
            2,
            true,
            USE_COUNTS,
            decltype(tail_tag)::value,
            index_t>;
        return std::min<int64_t>(
            1024, at::xpu::getKernelMaxWorkGroupSize<kptr>());
      };
      const int64_t wg_size = has_tail ? slm_wg_size(std::true_type{})
                                       : slm_wg_size(std::false_type{});
      const int64_t max_items_per_xecore =
          at::xpu::getDeviceMaxWorkItemsPerXeCore();
      const int64_t active_wgs_per_xecore =
          std::max<int64_t>(1, max_items_per_xecore / wg_size);
      use_slm = slm_bytes_per_wg * active_wgs_per_xecore <=
          static_cast<int64_t>(at::xpu::getDeviceLocalMemSize());
    }
    if (can_vec && use_slm) {
      if (has_tail) {
        LAUNCH_BN_BWD_CL_1D(2, true, true);
      } else {
        LAUNCH_BN_BWD_CL_1D(2, true, false);
      }
      return;
    }
    // Even C implies an even total element count, so no tail here.
    if (can_vec && stride % 2 == 0) {
      LAUNCH_BN_BWD_CL_1D(2, false, false);
      return;
    }
  }
  LAUNCH_BN_BWD_CL_1D(1, false, false);
#undef LAUNCH_BN_BWD_CL_1D
}

at::Tensor batch_norm_backward_elemt_channels_last_template(
    const at::Tensor& grad_output,
    const at::Tensor& input,
    const at::Tensor& mean,
    const at::Tensor& inv_std,
    const at::Tensor& weight,
    const at::Tensor& sum_dy,
    const at::Tensor& sum_dy_xmu) {
  const auto stride = input.sizes()[1];
  const auto reduction_size = input.numel() / stride;
  auto norm_fct = 1.0 / reduction_size;

  // Input is guarunteed to be channels-last compatible
  at::Tensor grad_input = at::empty_like(input);

  // See batch_norm_elemt_channels_last_template for why the grid-stride loop's
  // terminating increment forces this headroom check before the int32 path.
  const int64_t index32_limit =
      static_cast<int64_t>(std::numeric_limits<int32_t>::max()) -
      at::xpu::getDeviceMaxWorkItems();
  const bool can_use_32bit_index = canUse32BitIndexMath(input, index32_limit);

  AT_DISPATCH_FLOATING_TYPES_AND2(
      kHalf,
      kBFloat16,
      input.scalar_type(),
      "batchnorm_backward_element_xpu",
      [&] {
        using accscalar_t = at::acc_type_device<scalar_t, kXPU>;
        auto grad_output_ptr = grad_output.const_data_ptr<scalar_t>();
        auto input_ptr = input.const_data_ptr<scalar_t>();
        auto grad_input_ptr = grad_input.mutable_data_ptr<scalar_t>();
        auto mean_ptr = mean.const_data_ptr<accscalar_t>();
        auto inv_std_ptr = inv_std.const_data_ptr<accscalar_t>();
        auto sum_dy_ptr = sum_dy.const_data_ptr<accscalar_t>();
        auto sum_dy_xmu_ptr = sum_dy_xmu.const_data_ptr<accscalar_t>();

        if (weight.defined() && weight.scalar_type() != input.scalar_type()) {
          auto weight_ptr = weight.const_data_ptr<accscalar_t>();
          if (can_use_32bit_index) {
            batch_norm_backward_elemt_channels_last_1d<
                scalar_t,
                accscalar_t,
                accscalar_t,
                false,
                int32_t>(
                grad_output_ptr,
                input_ptr,
                mean_ptr,
                inv_std_ptr,
                weight_ptr,
                sum_dy_ptr,
                sum_dy_xmu_ptr,
                grad_input_ptr,
                static_cast<accscalar_t>(norm_fct),
                reduction_size,
                stride);
          } else {
            batch_norm_backward_elemt_channels_last_1d<
                scalar_t,
                accscalar_t,
                accscalar_t,
                false,
                int64_t>(
                grad_output_ptr,
                input_ptr,
                mean_ptr,
                inv_std_ptr,
                weight_ptr,
                sum_dy_ptr,
                sum_dy_xmu_ptr,
                grad_input_ptr,
                static_cast<accscalar_t>(norm_fct),
                reduction_size,
                stride);
          }
        } else {
          auto weight_ptr =
              weight.defined() ? weight.const_data_ptr<scalar_t>() : nullptr;
          if (can_use_32bit_index) {
            batch_norm_backward_elemt_channels_last_1d<
                scalar_t,
                accscalar_t,
                scalar_t,
                false,
                int32_t>(
                grad_output_ptr,
                input_ptr,
                mean_ptr,
                inv_std_ptr,
                weight_ptr,
                sum_dy_ptr,
                sum_dy_xmu_ptr,
                grad_input_ptr,
                static_cast<accscalar_t>(norm_fct),
                reduction_size,
                stride);
          } else {
            batch_norm_backward_elemt_channels_last_1d<
                scalar_t,
                accscalar_t,
                scalar_t,
                false,
                int64_t>(
                grad_output_ptr,
                input_ptr,
                mean_ptr,
                inv_std_ptr,
                weight_ptr,
                sum_dy_ptr,
                sum_dy_xmu_ptr,
                grad_input_ptr,
                static_cast<accscalar_t>(norm_fct),
                reduction_size,
                stride);
          }
        }
      });
  return grad_input;
}

at::Tensor batch_norm_backward_elemt_channels_last_template(
    const at::Tensor& grad_output,
    const at::Tensor& input,
    const at::Tensor& mean,
    const at::Tensor& inv_std,
    const at::Tensor& weight,
    const at::Tensor& sum_dy,
    const at::Tensor& sum_dy_xmu,
    const at::Tensor& count) {
  const auto stride = input.sizes()[1];
  const auto reduction_size = input.numel() / stride;

  // Input is guarunteed to be channels-last compatible
  at::Tensor grad_input = at::empty_like(input);

  // See batch_norm_elemt_channels_last_template for why the grid-stride loop's
  // terminating increment forces this headroom check before the int32 path.
  const int64_t index32_limit =
      static_cast<int64_t>(std::numeric_limits<int32_t>::max()) -
      at::xpu::getDeviceMaxWorkItems();
  const bool can_use_32bit_index = canUse32BitIndexMath(input, index32_limit);

  if (weight.defined() && weight.scalar_type() != input.scalar_type()) {
    AT_DISPATCH_FLOATING_TYPES_AND2(
        kHalf,
        kBFloat16,
        input.scalar_type(),
        "batchnorm_backward_element_xpu",
        [&] {
          using accscalar_t = acc_type_device<scalar_t, kXPU>;
          auto grad_output_ptr = grad_output.const_data_ptr<scalar_t>();
          auto input_ptr = input.const_data_ptr<scalar_t>();
          auto grad_input_ptr = grad_input.mutable_data_ptr<scalar_t>();
          auto weight_ptr = weight.const_data_ptr<accscalar_t>();
          if (can_use_32bit_index) {
            batch_norm_backward_elemt_channels_last_1d<
                scalar_t,
                accscalar_t,
                accscalar_t,
                true,
                int32_t>(
                grad_output_ptr,
                input_ptr,
                mean.const_data_ptr<accscalar_t>(),
                inv_std.const_data_ptr<accscalar_t>(),
                weight_ptr,
                sum_dy.const_data_ptr<accscalar_t>(),
                sum_dy_xmu.const_data_ptr<accscalar_t>(),
                grad_input_ptr,
                accscalar_t(0),
                reduction_size,
                stride,
                count.const_data_ptr<int>(),
                count.numel());
          } else {
            batch_norm_backward_elemt_channels_last_1d<
                scalar_t,
                accscalar_t,
                accscalar_t,
                true,
                int64_t>(
                grad_output_ptr,
                input_ptr,
                mean.const_data_ptr<accscalar_t>(),
                inv_std.const_data_ptr<accscalar_t>(),
                weight_ptr,
                sum_dy.const_data_ptr<accscalar_t>(),
                sum_dy_xmu.const_data_ptr<accscalar_t>(),
                grad_input_ptr,
                accscalar_t(0),
                reduction_size,
                stride,
                count.const_data_ptr<int>(),
                count.numel());
          }
        });
  } else {
    if (weight.defined()) {
      TORCH_CHECK(
          input.scalar_type() == weight.scalar_type(),
          "batchnorm_backward_element: input.scalar_type() ",
          input.scalar_type(),
          " is not supported with weight.scalar_type() ",
          weight.scalar_type());
    }
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half,
        at::ScalarType::BFloat16,
        input.scalar_type(),
        "batchnorm_backward_element_xpu",
        [&] {
          using accscalar_t = acc_type_device<scalar_t, kXPU>;
          auto grad_output_ptr = grad_output.const_data_ptr<scalar_t>();
          auto input_ptr = input.const_data_ptr<scalar_t>();
          auto grad_input_ptr = grad_input.mutable_data_ptr<scalar_t>();
          auto weight_ptr =
              weight.defined() ? weight.const_data_ptr<scalar_t>() : nullptr;
          if (can_use_32bit_index) {
            batch_norm_backward_elemt_channels_last_1d<
                scalar_t,
                accscalar_t,
                scalar_t,
                true,
                int32_t>(
                grad_output_ptr,
                input_ptr,
                mean.const_data_ptr<accscalar_t>(),
                inv_std.const_data_ptr<accscalar_t>(),
                weight_ptr,
                sum_dy.const_data_ptr<accscalar_t>(),
                sum_dy_xmu.const_data_ptr<accscalar_t>(),
                grad_input_ptr,
                accscalar_t(0),
                reduction_size,
                stride,
                count.const_data_ptr<int>(),
                count.numel());
          } else {
            batch_norm_backward_elemt_channels_last_1d<
                scalar_t,
                accscalar_t,
                scalar_t,
                true,
                int64_t>(
                grad_output_ptr,
                input_ptr,
                mean.const_data_ptr<accscalar_t>(),
                inv_std.const_data_ptr<accscalar_t>(),
                weight_ptr,
                sum_dy.const_data_ptr<accscalar_t>(),
                sum_dy_xmu.const_data_ptr<accscalar_t>(),
                grad_input_ptr,
                accscalar_t(0),
                reduction_size,
                stride,
                count.const_data_ptr<int>(),
                count.numel());
          }
        });
  }

  return grad_input;
}

Tensor batch_norm_backward_elemt_kernel(
    const Tensor& self,
    const Tensor& input,
    const Tensor& mean,
    const Tensor& invstd,
    const std::optional<Tensor>& weight_opt,
    const Tensor& sum_dy,
    const Tensor& sum_dy_xmu,
    const Tensor& count) {
  // See [Note: hacky wrapper removal for optional tensor]
  c10::MaybeOwned<Tensor> weight_maybe_owned =
      at::borrow_from_optional_tensor(weight_opt);
  const Tensor& weight = *weight_maybe_owned;

  if (canUse32BitIndexMath(self) &&
      batch_norm_use_channels_last_kernels(self) &&
      batch_norm_use_channels_last_kernels(input)) {
    return batch_norm_backward_elemt_channels_last_template(
        self, input, mean, invstd, weight, sum_dy, sum_dy_xmu, count);
  }

  return AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      self.scalar_type(),
      "batch_norm_backward_elemt_xpu",
      [&] {
        auto mean_st = mean.dtype();
        auto invstd_st = invstd.dtype();
        TORCH_CHECK(
            mean_st == invstd_st,
            "mean and invstd need to have the same data types");
        bool is_half_float =
            std::is_same_v<scalar_t, at::Half> && mean_st == at::kFloat;
        bool is_bfloat16_float =
            std::is_same_v<scalar_t, at::BFloat16> && mean_st == at::kFloat;
        using accscalar_t = acc_type_device<scalar_t, kXPU>;
        if (canUse32BitIndexMath(self)) {
          if (is_half_float || is_bfloat16_float) {
            return batch_norm_backward_elemt_template<
                scalar_t,
                accscalar_t,
                int32_t>(
                self, input, mean, invstd, weight, sum_dy, sum_dy_xmu, count);
          } else {
            return batch_norm_backward_elemt_template<
                scalar_t,
                scalar_t,
                int32_t>(
                self, input, mean, invstd, weight, sum_dy, sum_dy_xmu, count);
          }
        } else {
          if (is_half_float || is_bfloat16_float) {
            return batch_norm_backward_elemt_template<
                scalar_t,
                accscalar_t,
                int64_t>(
                self, input, mean, invstd, weight, sum_dy, sum_dy_xmu, count);
          } else {
            return batch_norm_backward_elemt_template<
                scalar_t,
                scalar_t,
                int64_t>(
                self, input, mean, invstd, weight, sum_dy, sum_dy_xmu, count);
          }
        }
      });
}

// ====================== batch_norm_update_stats ======================

template <typename scalar_t, typename acc_t>
struct BatchNormUpdateStatsFunctor {
  std::tuple<scalar_t, scalar_t> operator()(
      acc_t mean,
      acc_t var,
      scalar_t running_mean,
      scalar_t running_var) const {
    const auto unbiased_var = var * bessel_correction_factor;
    return std::tuple<scalar_t, scalar_t>{
        mean * momentum + (1 - momentum) * running_mean,
        unbiased_var * momentum + (1 - momentum) * running_var,
    };
  }

  BatchNormUpdateStatsFunctor(
      const acc_t bessel_correction_factor,
      const acc_t momentum)
      : bessel_correction_factor(bessel_correction_factor),
        momentum(momentum) {}

 private:
  const acc_t bessel_correction_factor;
  const acc_t momentum;
};

void batch_norm_update_stats(
    const Tensor& save_mean,
    const Tensor& save_var,
    const Tensor& running_mean,
    const Tensor& running_var,
    double momentum_,
    int64_t N) {
  auto iter = TensorIteratorConfig()
                  .add_output(running_mean)
                  .add_output(running_var)
                  .add_input(save_mean)
                  .add_input(save_var)
                  .add_input(running_mean)
                  .add_input(running_var)
                  .check_all_same_dtype(false)
                  .promote_inputs_to_common_dtype(false)
                  .build();

  AT_DISPATCH_FLOATING_TYPES_AND2(
      kHalf,
      kBFloat16,
      running_mean.scalar_type(),
      "batch_norm_update_stats_xpu",
      [&] {
        using acc_t = acc_type_device<scalar_t, kXPU>;
        const auto bessel_correction_factor = static_cast<acc_t>(
            static_cast<double>(N) / static_cast<double>(N - 1));
        const auto momentum = static_cast<acc_t>(momentum_);
        BatchNormUpdateStatsFunctor<scalar_t, acc_t> f(
            bessel_correction_factor, momentum);
        gpu_kernel_multiple_outputs(iter, f);
      });
}

void batch_norm_mean_var(
    const Tensor& self,
    Tensor& save_mean,
    Tensor& save_var) {
  // NOTE: Epsilon is only used for InvStd, not Var. The value here is ignored.
  const double dummy_epsilon = 1e-5;
  switch (batch_norm_choose_impl(self)) {
    case Impl::Contiguous: {
      if ((!save_mean.defined() || save_mean.is_contiguous()) &&
          (!save_var.defined() || save_var.is_contiguous())) {
        AT_DISPATCH_FLOATING_TYPES_AND2(
            kHalf, kBFloat16, self.scalar_type(), "batch_norm_stats_xpu", [&] {
              batch_norm_stats_template<scalar_t, int32_t, Var>(
                  save_mean, save_var, self, dummy_epsilon);
            });
        return;
      }
      [[fallthrough]];
    }
    case Impl::ChannelsLast: {
      if ((!save_mean.defined() || save_mean.is_contiguous()) &&
          (!save_var.defined() || save_var.is_contiguous())) {
        AT_DISPATCH_FLOATING_TYPES_AND2(
            kHalf, kBFloat16, self.scalar_type(), "batch_norm_stats_xpu", [&] {
              batch_norm_stats_channels_last_template<scalar_t, Var>(
                  save_mean, save_var, self, dummy_epsilon);
            });
        return;
      }
      [[fallthrough]];
    }
    case Impl::General: {
      const int64_t ndim = self.dim();
      DimVector reduce_dims(ndim - 1);
      reduce_dims[0] = 0;
      for (int64_t i = 2; i < ndim; ++i) {
        reduce_dims[i - 1] = i;
      }

      // For some reason this isn't an actual operator but it exists anyway...
      at::native::var_mean_out(
          save_var,
          save_mean,
          self,
          /*dim=*/reduce_dims,
          /*correction=*/false,
          /*keepdim=*/false);
      return;
    }
  }
}

std::tuple<Tensor, Tensor> batch_norm_update_stats_kernel(
    const Tensor& self,
    const std::optional<Tensor>& running_mean_opt,
    const std::optional<Tensor>& running_var_opt,
    double momentum) {
  c10::MaybeOwned<Tensor> running_mean =
      at::borrow_from_optional_tensor(running_mean_opt);
  c10::MaybeOwned<Tensor> running_var =
      at::borrow_from_optional_tensor(running_var_opt);

  const int64_t n_input = self.size(1);
  TORCH_CHECK(
      self.numel() != 0,
      "input tensor must have at least one element, but got input_sizes = ",
      self.sizes());

  auto options =
      self.options().dtype(at::toAccumulateType(self.scalar_type(), kXPU));

  auto save_mean = at::empty({n_input}, options);
  auto save_var = at::empty({n_input}, options);

  batch_norm_mean_var(self, save_mean, save_var);
  TORCH_CHECK(running_mean->defined() == running_var->defined());
  if (running_mean->defined()) {
    const int64_t N = self.numel() / save_mean.numel();
    batch_norm_update_stats(
        save_mean, save_var, *running_mean, *running_var, momentum, N);
  }
  return std::tuple<Tensor, Tensor>(save_mean, save_var);
}

// ====================== native_batch_norm ======================

template <typename scalar_t, typename acc_t>
struct BatchNormUpdateStatsAndInvertFunctor {
  std::tuple<scalar_t, scalar_t, acc_t> operator()(
      acc_t mean,
      acc_t var,
      scalar_t running_mean,
      scalar_t running_var) const {
    const acc_t unbiased_var = var * bessel_correction_factor_;
    volatile acc_t a = mean * momentum_ + (1 - momentum_) * (acc_t)running_mean;
    volatile acc_t b =
        unbiased_var * momentum_ + (1 - momentum_) * (acc_t)running_var;
    volatile acc_t c = c10::xpu::compat::rsqrt(var + eps_);
    return std::tuple<scalar_t, scalar_t, acc_t>{a, b, c};
  }

  BatchNormUpdateStatsAndInvertFunctor(
      const acc_t bessel_correction_factor,
      const acc_t eps,
      const acc_t momentum)
      : bessel_correction_factor_(bessel_correction_factor),
        eps_(eps),
        momentum_(momentum) {}

 private:
  const acc_t bessel_correction_factor_;
  const acc_t eps_;
  const acc_t momentum_;
};

void batch_norm_update_stats_and_invert(
    const Tensor& save_mean,
    const Tensor& save_var,
    const Tensor& running_mean,
    const Tensor& running_var,
    double momentum_,
    double epsilon,
    int64_t N) {
  auto iter = TensorIteratorConfig()
                  .add_output(running_mean)
                  .add_output(running_var)
                  .add_output(save_var)
                  .add_const_input(save_mean)
                  .add_input(save_var)
                  .add_input(running_mean)
                  .add_input(running_var)
                  .check_all_same_dtype(false)
                  .promote_inputs_to_common_dtype(false)
                  .build();

  AT_DISPATCH_FLOATING_TYPES_AND2(
      kHalf,
      kBFloat16,
      running_mean.scalar_type(),
      "batch_norm_update_stats_and_invert_xpu",
      [&] {
        using acc_t = acc_type_device<scalar_t, kXPU>;
        const auto bessel_correction_factor = static_cast<acc_t>(
            static_cast<double>(N) / static_cast<double>(N - 1));
        const auto eps = static_cast<acc_t>(epsilon);
        const auto momentum = static_cast<acc_t>(momentum_);
        BatchNormUpdateStatsAndInvertFunctor<scalar_t, acc_t> f(
            bessel_correction_factor, eps, momentum);
        gpu_kernel_multiple_outputs(iter, f);
      });
}

template <typename scalar_t, typename acc_t>
struct BatchNormCalcInvstdFunctor {
  acc_t operator()(scalar_t var) const {
    volatile acc_t v = var + eps_;
    return sycl::rsqrt(v);
  }

  BatchNormCalcInvstdFunctor(acc_t eps) : eps_(eps) {}

 private:
  acc_t eps_;
};

void batch_norm_calc_invstd(
    const Tensor& out_invstd,
    const Tensor& running_var,
    double epsilon) {
  auto iter = TensorIteratorConfig()
                  .add_output(out_invstd)
                  .add_input(running_var)
                  .check_all_same_dtype(false)
                  .build();

  AT_DISPATCH_FLOATING_TYPES_AND2(
      kHalf,
      kBFloat16,
      running_var.scalar_type(),
      "batch_norm_invert_std_xpu",
      [&] {
        using acc_t = at::acc_type_device<scalar_t, kXPU>;
        auto eps = static_cast<acc_t>(epsilon);
        BatchNormCalcInvstdFunctor<scalar_t, acc_t> f(eps);
        gpu_kernel(iter, f);
      });
}

template <typename scalar_t, typename acc_t>
struct BatchNormElementwiseFunctor {
  scalar_t operator()(
      scalar_t input,
      acc_t weight,
      acc_t bias,
      acc_t mean,
      acc_t invstd) const {
    return ((input - mean) * invstd) * weight + bias;
  }
};

void batch_norm_elementwise(
    const Tensor& out,
    const Tensor& self,
    const std::optional<Tensor>& weight_opt,
    const std::optional<Tensor>& bias_opt,
    const Tensor& mean_,
    const Tensor& invstd_) {
  switch (batch_norm_choose_impl(self)) {
    case Impl::Contiguous: {
      c10::MaybeOwned<Tensor> weight =
          at::borrow_from_optional_tensor(weight_opt);
      c10::MaybeOwned<Tensor> bias = at::borrow_from_optional_tensor(bias_opt);
      at::native::resize_output(out, self.sizes());
      AT_DISPATCH_FLOATING_TYPES_AND2(
          kBFloat16,
          kHalf,
          self.scalar_type(),
          "batch_norm_elementwise_xpu",
          [&] {
            using accscalar_t = at::acc_type_device<scalar_t, kXPU>;
            const bool mixed_type = is_mixed_type(self, *weight, *bias);
            if (mixed_type) {
              batch_norm_elemt_template<scalar_t, accscalar_t, int32_t>(
                  out, self, *weight, *bias, mean_, invstd_);
            } else {
              batch_norm_elemt_template<scalar_t, scalar_t, int32_t>(
                  out, self, *weight, *bias, mean_, invstd_);
            }
          });
      return;
    }
    case Impl::ChannelsLast: {
      auto weight = at::borrow_from_optional_tensor(weight_opt);
      auto bias = at::borrow_from_optional_tensor(bias_opt);

      if (resize_output_check(out, self.sizes())) {
        resize_impl_xpu_(
            out.unsafeGetTensorImpl(), self.sizes(), self.strides());
      }
      if ((out.strides() == self.strides()) &&
          (!weight->defined() || weight->is_contiguous()) &&
          (!bias->defined() || bias->is_contiguous()) &&
          (!mean_.defined() || mean_.is_contiguous()) &&
          (!invstd_.defined() || invstd_.is_contiguous())) {
        batch_norm_elemt_channels_last_template(
            out, self, *weight, *bias, mean_, invstd_);
        return;
      }
      [[fallthrough]];
    }
    case Impl::General: {
      const int64_t ndim = self.dim();
      DimVector sizes(ndim, 1), strides(ndim, 0);
      // Helper to convert 1d tensors to an nd tensor that broadcasts with input
      // All elements go into the channel dimension
      auto as_nd = [&](const Tensor& t) {
        TORCH_INTERNAL_ASSERT(t.defined() && t.dim() == 1);
        sizes[1] = t.sizes()[0];
        strides[1] = t.strides()[0];
        return t.as_strided(sizes, strides);
      };

      auto weight = weight_opt.has_value() && weight_opt->defined()
          ? as_nd(*weight_opt)
          : at::scalar_tensor(1, mean_.options());
      auto bias = bias_opt.has_value() && bias_opt->defined()
          ? as_nd(*bias_opt)
          : at::scalar_tensor(0, mean_.options());
      auto mean = as_nd(mean_);
      auto invstd = as_nd(invstd_);

      auto iter = TensorIteratorConfig()
                      .add_output(out)
                      .add_input(self)
                      .add_input(weight)
                      .add_input(bias)
                      .add_input(mean)
                      .add_input(invstd)
                      .check_all_same_dtype(false)
                      .promote_inputs_to_common_dtype(false)
                      .build();

      AT_DISPATCH_FLOATING_TYPES_AND2(
          kBFloat16,
          kHalf,
          self.scalar_type(),
          "batch_norm_elementwise_xpu",
          [&] {
            using acc_t = at::acc_type_device<scalar_t, kXPU>;
            BatchNormElementwiseFunctor<scalar_t, acc_t> f;
            gpu_kernel(iter, f);
          });
      return;
    }
  }
}

std::tuple<Tensor&, Tensor&, Tensor&> batch_norm_kernel(
    const Tensor& self,
    const std::optional<Tensor>& weight_opt,
    const std::optional<Tensor>& bias_opt,
    const std::optional<Tensor>& running_mean_opt,
    const std::optional<Tensor>& running_var_opt,
    bool train,
    double momentum,
    double epsilon,
    Tensor& output,
    Tensor& save_mean,
    Tensor& save_invstd) {
  const bool has_running_mean =
      (running_mean_opt.has_value() && running_mean_opt->defined());
  const bool has_running_var =
      (running_var_opt.has_value() && running_var_opt->defined());
  TORCH_CHECK(has_running_mean == has_running_var);

  if (train) {
    batch_norm_mean_var(self, save_mean, save_invstd);
    if (has_running_mean) {
      const int64_t N = self.numel() / save_mean.numel();
      batch_norm_update_stats_and_invert(
          save_mean,
          save_invstd,
          *running_mean_opt,
          *running_var_opt,
          momentum,
          epsilon,
          N);
    } else {
      batch_norm_calc_invstd(save_invstd, save_invstd, epsilon);
    }
  } else {
    TORCH_CHECK(has_running_mean);
    at::native::resize_output(save_mean, running_mean_opt->sizes());
    save_mean.copy_(*running_mean_opt, /*non_blocking=*/true);
    batch_norm_calc_invstd(save_invstd, running_var_opt.value(), epsilon);
  }

  batch_norm_elementwise(
      output, self, weight_opt, bias_opt, save_mean, save_invstd);
  return std::tuple<Tensor&, Tensor&, Tensor&>(output, save_mean, save_invstd);
}

// ====================== native_batch_norm_bw ======================

template <
    int SIMD,
    typename input_scalar_t,
    typename stat_scalar_t,
    typename stat_accscalar_t,
    typename index_t>
struct BatchNormBackwardKernelFunctor : public __SYCL_KER_CONFIG_CONVENTION__ {
  SYCL_REQD_SUB_GROUP_SIZE(SIMD) void operator()(sycl::nd_item<2> item) const {
    int nwg_x = item.get_group_range(1);
    int C = input_.size(1);
    int planes_per_wg = (C + nwg_x - 1) / nwg_x;
    index_t base_plane = item.get_group(1) * planes_per_wg;
    index_t last_plane = std::min(base_plane + planes_per_wg, (index_t)C);

    index_t N = grad_output_.size(0) * grad_output_.size(2);
    stat_accscalar_t norm = stat_accscalar_t(1) / N;
    int num_sg = item.get_local_range(1) * item.get_local_range(0) / SIMD;
    auto grad_input = grad_input_;

    for (index_t plane = base_plane; plane < last_plane; plane++) {
      stat_accscalar_t mean, invstd;
      if (train_) {
        mean = save_mean_[plane];
        invstd = save_invstd_[plane];
      } else {
        mean = static_cast<stat_accscalar_t>(running_mean_[plane]);
        invstd = sycl::rsqrt(
            static_cast<stat_accscalar_t>(running_var_[plane]) + epsilon_);
      }

      stat_accscalar_t weight_val = weight_.size(0) > 0
          ? static_cast<stat_accscalar_t>(weight_[plane])
          : stat_accscalar_t(1);

      GradOp<
          input_scalar_t,
          stat_accscalar_t,
          GenericPackedTensorAccessor<
              const input_scalar_t,
              3,
              DefaultPtrTraits,
              index_t>>
          g(mean, input_, grad_output_);
      auto res = plane_reduce<SIMD, Float2<input_scalar_t, stat_accscalar_t>>(
          item, g, grad_output_, plane, num_sg, local_sum_);
      // All work-items must finish reading the previous channel's result
      // before another channel reuses local_sum_.
      sycl::group_barrier(item.get_group());

      stat_accscalar_t grad_output_sum = res.v1;
      stat_accscalar_t dot_p = res.v2;

      stat_accscalar_t grad_mean = grad_output_sum * norm;
      stat_accscalar_t proj_scale = dot_p * norm * invstd * invstd;
      stat_accscalar_t grad_scale = invstd * weight_val;

      if (grad_input_.data() != NULL) {
        for (int batch = item.get_local_id(0); batch < grad_output_.size(0);
             batch += item.get_local_range(0)) {
          for (int x = item.get_local_id(1); x < grad_output_.size(2);
               x += item.get_local_range(1)) {
            input_scalar_t go = grad_output_[batch][plane][x];
            if (train_) {
              stat_accscalar_t inp = input_[batch][plane][x];
              stat_accscalar_t proj = (inp - mean) * proj_scale;
              grad_input[batch][plane][x] = static_cast<input_scalar_t>(
                  (go - proj - grad_mean) * grad_scale);
            } else {
              grad_input[batch][plane][x] =
                  static_cast<input_scalar_t>(go * grad_scale);
            }
          }
        }
      }

      if (grad_weight_.size(0) > 0) {
        if (item.get_local_linear_id() == 0) {
          auto grad_weight = grad_weight_;
          grad_weight[plane] = static_cast<stat_scalar_t>(dot_p * invstd);
        }
      }

      if (grad_bias_.size(0) > 0) {
        if (item.get_local_linear_id() == 0) {
          auto grad_bias = grad_bias_;
          grad_bias[plane] = static_cast<stat_scalar_t>(grad_output_sum);
        }
      }
    }
  }

  void sycl_ker_config_convention(sycl::handler& cgh) {
    local_sum_ = sycl_local_acc_t<Float2<input_scalar_t, stat_accscalar_t>>(
        sycl::range<1>{(size_t)wg_size_}, cgh);
  }

  BatchNormBackwardKernelFunctor(
      const GenericPackedTensorAccessor<
          const input_scalar_t,
          3,
          DefaultPtrTraits,
          index_t> input,
      const GenericPackedTensorAccessor<
          const input_scalar_t,
          3,
          DefaultPtrTraits,
          index_t> grad_output,
      GenericPackedTensorAccessor<input_scalar_t, 3, DefaultPtrTraits, index_t>
          grad_input,
      GenericPackedTensorAccessor<stat_scalar_t, 1, DefaultPtrTraits, index_t>
          grad_weight,
      GenericPackedTensorAccessor<stat_scalar_t, 1, DefaultPtrTraits, index_t>
          grad_bias,
      const GenericPackedTensorAccessor<
          const stat_scalar_t,
          1,
          DefaultPtrTraits,
          index_t> weight,
      const GenericPackedTensorAccessor<
          const stat_scalar_t,
          1,
          DefaultPtrTraits,
          index_t> running_mean,
      const GenericPackedTensorAccessor<
          const stat_scalar_t,
          1,
          DefaultPtrTraits,
          index_t> running_var,
      const GenericPackedTensorAccessor<
          const stat_accscalar_t,
          1,
          DefaultPtrTraits,
          index_t> save_mean,
      const GenericPackedTensorAccessor<
          const stat_accscalar_t,
          1,
          DefaultPtrTraits,
          index_t> save_invstd,
      bool train,
      stat_accscalar_t epsilon,
      int wg_size)
      : input_(input),
        grad_output_(grad_output),
        grad_input_(grad_input),
        grad_weight_(grad_weight),
        grad_bias_(grad_bias),
        weight_(weight),
        running_mean_(running_mean),
        running_var_(running_var),
        save_mean_(save_mean),
        save_invstd_(save_invstd),
        train_(train),
        epsilon_(epsilon),
        wg_size_(wg_size) {}

 private:
  const GenericPackedTensorAccessor<
      const input_scalar_t,
      3,
      DefaultPtrTraits,
      index_t>
      input_;
  const GenericPackedTensorAccessor<
      const input_scalar_t,
      3,
      DefaultPtrTraits,
      index_t>
      grad_output_;
  GenericPackedTensorAccessor<input_scalar_t, 3, DefaultPtrTraits, index_t>
      grad_input_;
  GenericPackedTensorAccessor<stat_scalar_t, 1, DefaultPtrTraits, index_t>
      grad_weight_;
  GenericPackedTensorAccessor<stat_scalar_t, 1, DefaultPtrTraits, index_t>
      grad_bias_;
  const GenericPackedTensorAccessor<
      const stat_scalar_t,
      1,
      DefaultPtrTraits,
      index_t>
      weight_;
  const GenericPackedTensorAccessor<
      const stat_scalar_t,
      1,
      DefaultPtrTraits,
      index_t>
      running_mean_;
  const GenericPackedTensorAccessor<
      const stat_scalar_t,
      1,
      DefaultPtrTraits,
      index_t>
      running_var_;
  const GenericPackedTensorAccessor<
      const stat_accscalar_t,
      1,
      DefaultPtrTraits,
      index_t>
      save_mean_;
  const GenericPackedTensorAccessor<
      const stat_accscalar_t,
      1,
      DefaultPtrTraits,
      index_t>
      save_invstd_;
  bool train_;
  stat_accscalar_t epsilon_;
  int wg_size_;
  sycl_local_acc_t<Float2<input_scalar_t, stat_accscalar_t>> local_sum_;
};

template <
    int SIMD,
    int VEC_SIZE,
    typename input_scalar_t,
    typename stat_scalar_t,
    typename stat_accscalar_t,
    typename index_t>
struct BatchNormBackwardVectorizedKernelFunctor
    : public __SYCL_KER_CONFIG_CONVENTION__ {
  SYCL_REQD_SUB_GROUP_SIZE(SIMD) void operator()(sycl::nd_item<2> item) const {
    int nwg_x = item.get_group_range(1);
    int C = input_.size(1);
    int planes_per_wg = (C + nwg_x - 1) / nwg_x;
    index_t base_plane = item.get_group(1) * planes_per_wg;
    index_t last_plane = std::min(base_plane + planes_per_wg, (index_t)C);

    index_t N = grad_output_.size(0) * grad_output_.size(2);
    stat_accscalar_t norm = stat_accscalar_t(1) / N;
    int num_sg = item.get_local_range(1) * item.get_local_range(0) / SIMD;
    auto grad_input = grad_input_;

    for (index_t plane = base_plane; plane < last_plane; plane++) {
      stat_accscalar_t mean, invstd;
      if (train_) {
        mean = save_mean_[plane];
        invstd = save_invstd_[plane];
      } else {
        mean = static_cast<stat_accscalar_t>(running_mean_[plane]);
        invstd = sycl::rsqrt(
            static_cast<stat_accscalar_t>(running_var_[plane]) + epsilon_);
      }

      stat_accscalar_t weight_val = weight_.size(0) > 0
          ? static_cast<stat_accscalar_t>(weight_[plane])
          : stat_accscalar_t(1);

      GradOp<
          input_scalar_t,
          stat_accscalar_t,
          GenericPackedTensorAccessor<
              const input_scalar_t,
              3,
              DefaultPtrTraits,
              index_t>>
          g(mean, input_, grad_output_);
      auto res = plane_reduce<SIMD, Float2<input_scalar_t, stat_accscalar_t>>(
          item, g, grad_output_, plane, num_sg, local_sum_);
      sycl::group_barrier(item.get_group());

      stat_accscalar_t grad_output_sum = res.v1;
      stat_accscalar_t dot_p = res.v2;

      stat_accscalar_t grad_mean = grad_output_sum * norm;
      stat_accscalar_t proj_scale = dot_p * norm * invstd * invstd;
      stat_accscalar_t grad_scale = invstd * weight_val;

      if (grad_input_.data() != NULL) {
        for (int batch = item.get_local_id(0); batch < grad_output_.size(0);
             batch += item.get_local_range(0)) {
          for (int x_vec_begin = item.get_local_id(1) * VEC_SIZE;
               x_vec_begin < grad_output_.size(2);
               x_vec_begin += VEC_SIZE * item.get_local_range(1)) {
            using vec_t = memory::aligned_vector<input_scalar_t, VEC_SIZE>;
            auto go_vec = *reinterpret_cast<vec_t*>(const_cast<input_scalar_t*>(
                &grad_output_[batch][plane][x_vec_begin]));
            vec_t grad_input_vec;
            if (train_) {
              auto inp_vec =
                  *reinterpret_cast<vec_t*>(const_cast<input_scalar_t*>(
                      &input_[batch][plane][x_vec_begin]));
#pragma unroll
              for (int vt = 0; vt < VEC_SIZE; ++vt) {
                stat_accscalar_t proj =
                    ((stat_accscalar_t)inp_vec[vt] - mean) * proj_scale;
                grad_input_vec[vt] = static_cast<input_scalar_t>(
                    (go_vec[vt] - proj - grad_mean) * grad_scale);
              }
            } else {
#pragma unroll
              for (int vt = 0; vt < VEC_SIZE; ++vt) {
                grad_input_vec[vt] =
                    static_cast<input_scalar_t>(go_vec[vt] * grad_scale);
              }
            }
            input_scalar_t* write_ptr = &grad_input[batch][plane][x_vec_begin];
            *(reinterpret_cast<vec_t*>(write_ptr)) = grad_input_vec;
          }
        }
      }

      if (grad_weight_.size(0) > 0) {
        if (item.get_local_linear_id() == 0) {
          auto grad_weight = grad_weight_;
          grad_weight[plane] = static_cast<stat_scalar_t>(dot_p * invstd);
        }
      }

      if (grad_bias_.size(0) > 0) {
        if (item.get_local_linear_id() == 0) {
          auto grad_bias = grad_bias_;
          grad_bias[plane] = static_cast<stat_scalar_t>(grad_output_sum);
        }
      }
    }
  }

  void sycl_ker_config_convention(sycl::handler& cgh) {
    local_sum_ = sycl_local_acc_t<Float2<input_scalar_t, stat_accscalar_t>>(
        sycl::range<1>{(size_t)wg_size_}, cgh);
  }

  BatchNormBackwardVectorizedKernelFunctor(
      const GenericPackedTensorAccessor<
          const input_scalar_t,
          3,
          DefaultPtrTraits,
          index_t> input,
      const GenericPackedTensorAccessor<
          const input_scalar_t,
          3,
          DefaultPtrTraits,
          index_t> grad_output,
      GenericPackedTensorAccessor<input_scalar_t, 3, DefaultPtrTraits, index_t>
          grad_input,
      GenericPackedTensorAccessor<stat_scalar_t, 1, DefaultPtrTraits, index_t>
          grad_weight,
      GenericPackedTensorAccessor<stat_scalar_t, 1, DefaultPtrTraits, index_t>
          grad_bias,
      const GenericPackedTensorAccessor<
          const stat_scalar_t,
          1,
          DefaultPtrTraits,
          index_t> weight,
      const GenericPackedTensorAccessor<
          const stat_scalar_t,
          1,
          DefaultPtrTraits,
          index_t> running_mean,
      const GenericPackedTensorAccessor<
          const stat_scalar_t,
          1,
          DefaultPtrTraits,
          index_t> running_var,
      const GenericPackedTensorAccessor<
          const stat_accscalar_t,
          1,
          DefaultPtrTraits,
          index_t> save_mean,
      const GenericPackedTensorAccessor<
          const stat_accscalar_t,
          1,
          DefaultPtrTraits,
          index_t> save_invstd,
      bool train,
      stat_accscalar_t epsilon,
      int wg_size)
      : input_(input),
        grad_output_(grad_output),
        grad_input_(grad_input),
        grad_weight_(grad_weight),
        grad_bias_(grad_bias),
        weight_(weight),
        running_mean_(running_mean),
        running_var_(running_var),
        save_mean_(save_mean),
        save_invstd_(save_invstd),
        train_(train),
        epsilon_(epsilon),
        wg_size_(wg_size) {}

 private:
  const GenericPackedTensorAccessor<
      const input_scalar_t,
      3,
      DefaultPtrTraits,
      index_t>
      input_;
  const GenericPackedTensorAccessor<
      const input_scalar_t,
      3,
      DefaultPtrTraits,
      index_t>
      grad_output_;
  GenericPackedTensorAccessor<input_scalar_t, 3, DefaultPtrTraits, index_t>
      grad_input_;
  GenericPackedTensorAccessor<stat_scalar_t, 1, DefaultPtrTraits, index_t>
      grad_weight_;
  GenericPackedTensorAccessor<stat_scalar_t, 1, DefaultPtrTraits, index_t>
      grad_bias_;
  const GenericPackedTensorAccessor<
      const stat_scalar_t,
      1,
      DefaultPtrTraits,
      index_t>
      weight_;
  const GenericPackedTensorAccessor<
      const stat_scalar_t,
      1,
      DefaultPtrTraits,
      index_t>
      running_mean_;
  const GenericPackedTensorAccessor<
      const stat_scalar_t,
      1,
      DefaultPtrTraits,
      index_t>
      running_var_;
  const GenericPackedTensorAccessor<
      const stat_accscalar_t,
      1,
      DefaultPtrTraits,
      index_t>
      save_mean_;
  const GenericPackedTensorAccessor<
      const stat_accscalar_t,
      1,
      DefaultPtrTraits,
      index_t>
      save_invstd_;
  bool train_;
  stat_accscalar_t epsilon_;
  int wg_size_;
  sycl_local_acc_t<Float2<input_scalar_t, stat_accscalar_t>> local_sum_;
};

// ---------------------------------------------------------------------------
// Physical channel-tile kernel for contiguous NCHW with small HW.
//
// A tile covers C_TILE adjacent channels. For every batch row n, the tile is
// one contiguous segment of span = C_TILE * HW elements, so the tile is
// [N, span] with row stride C * HW. Each work-item owns VEC consecutive
// columns r .. r + VEC - 1 of the span and walks rows n = row0,
// row0 + rows_per_it, ... All divisions happen once per work-item; adjacent
// work-items touch adjacent addresses. With an odd HW a vector may straddle
// two channels, so every element keeps its own bucket.
// ---------------------------------------------------------------------------
template <
    int SIMD,
    int C_TILE,
    int VEC,
    int UNROLL,
    typename input_scalar_t,
    typename stat_scalar_t,
    typename accscalar_t>
struct BatchNormBackwardChannelTileKernelFunctor
    : public __SYCL_KER_CONFIG_CONVENTION__ {
  using vec_t = memory::aligned_vector<input_scalar_t, VEC>;
  // Rows whose loads are issued before use (more bytes in flight when the
  // device is not filled with work-groups).
  static constexpr int kUnroll = UNROLL;

  SYCL_REQD_SUB_GROUP_SIZE(SIMD) void operator()(sycl::nd_item<1> item) const {
    const int t = item.get_local_linear_id();
    const int wg = item.get_local_range(0);
    auto sg = item.get_sub_group();
    const int lane = sg.get_local_linear_id();
    const int sg_id = sg.get_group_linear_id();
    const int n_sg = wg / SIMD;
    const int n_tiles = (C_ + C_TILE - 1) / C_TILE;
    const accscalar_t norm = accscalar_t(1) / (accscalar_t(N_) * HW_);
    // run() guarantees 32-bit indexable tensors.
    const int row_stride = C_ * HW_;

    // Tile order. Interleaved (g, g + nwg, ...) keeps adjacent channels on
    // adjacent work-groups at the same time, so lines / DRAM blocks shared by
    // unaligned tile rows are fetched once. Blocked (WG g owns a contiguous
    // run of tiles) spreads the concurrent tiles over the whole row stride,
    // which avoids concentrating the in-flight data in a narrow address
    // window when tile rows are 256 B aligned and nothing is shared.
    const int nwg = item.get_group_range(0);
    const int g = item.get_group(0);
    const int tiles_per_wg = tiles_per_wg_;
    int it_parity = 0;
    for (int k = 0; k < tiles_per_wg; ++k, it_parity ^= 1) {
      const int tile = blocked_ ? g * tiles_per_wg + k : g + k * nwg;
      if (tile >= n_tiles)
        break; // work-group uniform
      const int c0 = tile * C_TILE;
      const int cnt = std::min(C_TILE, C_ - c0);
      const int lanes = cnt * HW_ / VEC;
      // A row segment narrower than the work-group packs several rows per
      // step; a wider one (only with C_TILE == 1, so a single bucket) is
      // walked in work-group-wide column chunks.
      const bool packed = lanes <= wg;
      const int rows_per_it = packed ? wg / lanes : 1;
      const int row0 = packed ? t / lanes : 0;
      const int col0 = packed ? t - row0 * lanes : t;
      const int col_step = packed ? lanes : wg;
      const bool active = row0 < rows_per_it;
      const int tile_base = c0 * HW_;
      // Double-buffered SLM: tile parity selects the slm_/stats_ half.
      const int buf = it_parity;
      const int slm_off = buf * n_sg * C_TILE * 2;
      const int st_off = buf * C_TILE * 2;

      int bk[VEC];
      accscalar_t mean[VEC];
#pragma unroll
      for (int e = 0; e < VEC; ++e) {
        bk[e] = packed ? (col0 * VEC + e) / HW_ : 0;
        mean[e] = active ? save_mean_[c0 + bk[e]] : accscalar_t(0);
      }

      // Pass 1: per-element sum(dy) and sum(dy * (x - mean)).
      accscalar_t s_dy[VEC], s_dxm[VEC];
#pragma unroll
      for (int e = 0; e < VEC; ++e) {
        s_dy[e] = 0;
        s_dxm[e] = 0;
      }
      auto accumulate = [&](const vec_t& gv_, const vec_t& xv_) {
#pragma unroll
        for (int e = 0; e < VEC; ++e) {
          const accscalar_t gv = static_cast<accscalar_t>(gv_[e]);
          s_dy[e] += gv;
          s_dxm[e] += gv * (static_cast<accscalar_t>(xv_[e]) - mean[e]);
        }
      };
      if (active && packed) {
        // One column per work-item; issue kUnroll rows' loads before use.
        const int base = tile_base + col0 * VEC;
        int n = row0;
        for (; n + (kUnroll - 1) * rows_per_it < N_;
             n += kUnroll * rows_per_it) {
          vec_t gu[kUnroll], xu[kUnroll];
#pragma unroll
          for (int u = 0; u < kUnroll; ++u) {
            const int idx = (n + u * rows_per_it) * row_stride + base;
            gu[u] = *reinterpret_cast<const vec_t*>(grad_output_ + idx);
            xu[u] = *reinterpret_cast<const vec_t*>(input_ + idx);
          }
#pragma unroll
          for (int u = 0; u < kUnroll; ++u)
            accumulate(gu[u], xu[u]);
        }
        for (; n < N_; n += rows_per_it) {
          const int idx = n * row_stride + base;
          accumulate(
              *reinterpret_cast<const vec_t*>(grad_output_ + idx),
              *reinterpret_cast<const vec_t*>(input_ + idx));
        }
      } else if (active) {
        for (int n = 0; n < N_; ++n) {
          for (int col = col0; col < lanes; col += col_step) {
            const int idx = n * row_stride + tile_base + col * VEC;
            accumulate(
                *reinterpret_cast<const vec_t*>(grad_output_ + idx),
                *reinterpret_cast<const vec_t*>(input_ + idx));
          }
        }
      }

      // Segmented reduction by bucket: subgroup reduce, then across subgroups.
#pragma unroll
      for (int k = 0; k < C_TILE; ++k) {
        accscalar_t v0 = 0, v1 = 0;
#pragma unroll
        for (int e = 0; e < VEC; ++e) {
          if (active && bk[e] == k) {
            v0 += s_dy[e];
            v1 += s_dxm[e];
          }
        }
        v0 = sycl::reduce_over_group(sg, v0, sycl::plus<accscalar_t>());
        v1 = sycl::reduce_over_group(sg, v1, sycl::plus<accscalar_t>());
        if (lane == 0) {
          slm_[slm_off + (sg_id * C_TILE + k) * 2 + 0] = v0;
          slm_[slm_off + (sg_id * C_TILE + k) * 2 + 1] = v1;
        }
      }
      sycl::group_barrier(item.get_group());
      if (t < 2 * C_TILE) {
        const int k = t >> 1, comp = t & 1;
        accscalar_t acc = 0;
        for (int s = 0; s < n_sg; ++s)
          acc += slm_[slm_off + (s * C_TILE + k) * 2 + comp];
        stats_[st_off + t] = acc;
      }
      sycl::group_barrier(item.get_group());

      // Pass 2: elementwise grad_input.
      if (active) {
        accscalar_t grad_mean[VEC], proj_scale[VEC], grad_scale[VEC];
#pragma unroll
        for (int e = 0; e < VEC; ++e) {
          const int c = c0 + bk[e];
          const accscalar_t invstd = save_invstd_[c];
          const accscalar_t w = has_weight_
              ? static_cast<accscalar_t>(weight_[c])
              : accscalar_t(1);
          grad_mean[e] = stats_[st_off + bk[e] * 2 + 0] * norm;
          proj_scale[e] =
              stats_[st_off + bk[e] * 2 + 1] * norm * invstd * invstd;
          grad_scale[e] = invstd * w;
        }
        auto transform = [&](const vec_t& gv_, const vec_t& xv_) {
          vec_t out;
#pragma unroll
          for (int e = 0; e < VEC; ++e) {
            out[e] = static_cast<input_scalar_t>(
                (static_cast<accscalar_t>(gv_[e]) -
                 (static_cast<accscalar_t>(xv_[e]) - mean[e]) * proj_scale[e] -
                 grad_mean[e]) *
                grad_scale[e]);
          }
          return out;
        };
        if (packed) {
          const int base = tile_base + col0 * VEC;
          int n = row0;
          for (; n + (kUnroll - 1) * rows_per_it < N_;
               n += kUnroll * rows_per_it) {
            vec_t gu[kUnroll], xu[kUnroll];
#pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
              const int idx = (n + u * rows_per_it) * row_stride + base;
              gu[u] = *reinterpret_cast<const vec_t*>(grad_output_ + idx);
              xu[u] = *reinterpret_cast<const vec_t*>(input_ + idx);
            }
#pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
              const int idx = (n + u * rows_per_it) * row_stride + base;
              *reinterpret_cast<vec_t*>(grad_input_ + idx) =
                  transform(gu[u], xu[u]);
            }
          }
          for (; n < N_; n += rows_per_it) {
            const int idx = n * row_stride + base;
            *reinterpret_cast<vec_t*>(grad_input_ + idx) = transform(
                *reinterpret_cast<const vec_t*>(grad_output_ + idx),
                *reinterpret_cast<const vec_t*>(input_ + idx));
          }
        } else {
          for (int n = 0; n < N_; ++n) {
            for (int col = col0; col < lanes; col += col_step) {
              const int idx = n * row_stride + tile_base + col * VEC;
              *reinterpret_cast<vec_t*>(grad_input_ + idx) = transform(
                  *reinterpret_cast<const vec_t*>(grad_output_ + idx),
                  *reinterpret_cast<const vec_t*>(input_ + idx));
            }
          }
        }
      }
      if (t < cnt) {
        if (grad_weight_ != nullptr) {
          grad_weight_[c0 + t] = static_cast<stat_scalar_t>(
              stats_[st_off + t * 2 + 1] * save_invstd_[c0 + t]);
        }
        if (grad_bias_ != nullptr) {
          grad_bias_[c0 + t] =
              static_cast<stat_scalar_t>(stats_[st_off + t * 2 + 0]);
        }
      }
      // No end-of-tile barrier. Tile j (local iteration index) uses half
      // b = j & 1 of slm_ and stats_; tile j+1 uses the other half, so it
      // never touches what tile j's threads may still be reading. Half b is
      // rewritten only in tile j+2: slm_[b] by the sub-group partial writes
      // (before barrier A of j+2) and stats_[b] after barrier A of j+2. Any
      // thread doing those writes has already passed barrier A (and B) of
      // tile j+1, which every thread of the work-group reaches only after
      // finishing all of its tile-j work in program order: the slm_[b] reads
      // (between A_j and B_j) and every stats_[b] read (pass-2 grad_mean /
      // proj_scale and the grad_weight / grad_bias epilogue, after B_j).
      // The tile loop is work-group uniform, so all threads hit every
      // barrier. Hence 2 barriers per tile suffice.
    }
  }

  void sycl_ker_config_convention(sycl::handler& cgh) {
    slm_ = sycl_local_acc_t<accscalar_t>(
        sycl::range<1>{static_cast<size_t>(2 * (wg_size_ / SIMD) * C_TILE * 2)},
        cgh);
    stats_ = sycl_local_acc_t<accscalar_t>(
        sycl::range<1>{static_cast<size_t>(2 * C_TILE * 2)}, cgh);
  }

  BatchNormBackwardChannelTileKernelFunctor(
      const input_scalar_t* input,
      const input_scalar_t* grad_output,
      input_scalar_t* grad_input,
      stat_scalar_t* grad_weight,
      stat_scalar_t* grad_bias,
      const stat_scalar_t* weight,
      const accscalar_t* save_mean,
      const accscalar_t* save_invstd,
      bool has_weight,
      int N,
      int C,
      int HW,
      int wg_size,
      int tiles_per_wg,
      bool blocked)
      : input_(input),
        grad_output_(grad_output),
        grad_input_(grad_input),
        grad_weight_(grad_weight),
        grad_bias_(grad_bias),
        weight_(weight),
        save_mean_(save_mean),
        save_invstd_(save_invstd),
        has_weight_(has_weight),
        N_(N),
        C_(C),
        HW_(HW),
        wg_size_(wg_size),
        tiles_per_wg_(tiles_per_wg),
        blocked_(blocked) {}

 private:
  const input_scalar_t* input_;
  const input_scalar_t* grad_output_;
  input_scalar_t* grad_input_;
  stat_scalar_t* grad_weight_;
  stat_scalar_t* grad_bias_;
  const stat_scalar_t* weight_;
  const accscalar_t* save_mean_;
  const accscalar_t* save_invstd_;
  bool has_weight_;
  int N_;
  int C_;
  int HW_;
  int wg_size_;
  int tiles_per_wg_;
  bool blocked_;
  sycl_local_acc_t<accscalar_t> slm_;
  sycl_local_acc_t<accscalar_t> stats_;
};

// A vector of `vec` elements is legal for C_TILE `ct` when every row segment
// (full tiles and the tail tile) starts on a vector boundary and has a length
// divisible by `vec`.
inline bool channel_tile_vec_ok(int C, int HW, int ct, int vec) {
  if (vec == 1)
    return true;
  const int64_t tail = C % ct;
  return (int64_t(C) * HW) % vec == 0 && (int64_t(ct) * HW) % vec == 0 &&
      (tail * HW) % vec == 0;
}

// Thread layout for a tile (the C_TILE-aware counterpart of get_num_threads).
// A tile row is one contiguous segment of ct * HW elements (ct * HW / vec
// lanes). The cost of a layout is the critical path of one work-group in row
// steps: ceil(tiles / nwg) tiles per work-group times the row steps per tile,
//   lanes <= wg: ceil(N / (wg / lanes)) steps (wg / lanes rows per step),
//   lanes >  wg: N * ceil(lanes / wg) steps (C_TILE == 1, column chunks).
// It counts idle lanes in a step, the idle tail of the last row step, and
// idle work-groups when there are fewer tiles than resident work-groups.
// A regular HW reaches the minimum with C_TILE == 1; an irregular HW pads its
// rows with adjacent channels. Ties keep the smallest C_TILE.
inline int64_t channel_tile_cost(
    int64_t N,
    int C,
    int ct,
    int64_t lanes,
    int wg,
    int64_t cap_wgs) {
  const int64_t tiles = (C + ct - 1) / ct;
  const int64_t nwg = std::max<int64_t>(1, std::min<int64_t>(cap_wgs, tiles));
  const int64_t rounds = (tiles + nwg - 1) / nwg;
  const int64_t steps = lanes <= wg ? (N + wg / lanes - 1) / (wg / lanes)
                                    : N * ((lanes + wg - 1) / wg);
  return rounds * steps;
}

inline int choose_channel_tile(
    int64_t N,
    int C,
    int HW,
    int wg,
    int vec,
    int64_t cap_wgs) {
  int best = 0;
  int64_t best_cost = 0;
  for (int ct : {1, 2, 4, 8}) {
    if (!channel_tile_vec_ok(C, HW, ct, vec))
      continue;
    const int64_t lanes = int64_t(ct) * HW / vec;
    if (ct > 1 && lanes > wg)
      break;
    const int64_t cost = channel_tile_cost(N, C, ct, lanes, wg, cap_wgs);
    if (best == 0 || cost < best_cost) {
      best = ct;
      best_cost = cost;
    }
  }
  return best;
}

template <
    int C_TILE,
    int VEC,
    int UNROLL,
    typename input_scalar_t,
    typename stat_scalar_t>
bool launch_channel_tile(
    const Tensor& input,
    const Tensor& grad_out,
    const Tensor& weight,
    const Tensor& save_mean,
    const Tensor& save_invstd,
    Tensor& grad_input,
    Tensor& grad_weight,
    Tensor& grad_bias,
    int wg,
    int64_t cap_wgs) {
  using accscalar_t = acc_type_device<stat_scalar_t, kXPU>;
  constexpr int SIMD = SIMD32;
  const int N = input.size(0);
  const int C = input.size(1);
  const int HW = input.numel() / (int64_t(N) * C);
  const int tiles = (C + C_TILE - 1) / C_TILE;
  // Launch only as many work-groups as needed to cover the tiles with
  // tiles_per_wg tiles each, so the blocked order leaves no work-group empty.
  const int64_t max_wgs = std::min<int64_t>(cap_wgs, tiles);
  const int tiles_per_wg = (tiles + max_wgs - 1) / max_wgs;
  const int nwg = (tiles + tiles_per_wg - 1) / tiles_per_wg;
  const bool has_weight = weight.defined() && weight.numel() > 0;
  using K = BatchNormBackwardChannelTileKernelFunctor<
      SIMD,
      C_TILE,
      VEC,
      UNROLL,
      input_scalar_t,
      stat_scalar_t,
      accscalar_t>;
  if (at::xpu::getKernelMaxWorkGroupSize<K>() < wg)
    return false;
  auto kfn =
      K(input.const_data_ptr<input_scalar_t>(),
        grad_out.const_data_ptr<input_scalar_t>(),
        grad_input.mutable_data_ptr<input_scalar_t>(),
        grad_weight.defined() && grad_weight.numel() > 0
            ? grad_weight.mutable_data_ptr<stat_scalar_t>()
            : nullptr,
        grad_bias.defined() && grad_bias.numel() > 0
            ? grad_bias.mutable_data_ptr<stat_scalar_t>()
            : nullptr,
        has_weight ? weight.const_data_ptr<stat_scalar_t>() : nullptr,
        save_mean.const_data_ptr<accscalar_t>(),
        save_invstd.const_data_ptr<accscalar_t>(),
        has_weight,
        N,
        C,
        HW,
        wg,
        tiles_per_wg,
        // 256 B aligned tile rows share no line or DRAM block with the
        // neighbouring tile: spread the concurrent tiles (blocked order).
        (int64_t(C_TILE) * HW * sizeof(input_scalar_t)) % 256 == 0);
  sycl_kernel_submit(
      sycl::range<1>(size_t(nwg) * wg),
      sycl::range<1>(wg),
      getCurrentXPUStream(),
      kfn);
  return true;
}

template <int C_TILE, int VEC, typename input_scalar_t, typename stat_scalar_t>
bool launch_channel_tile_unroll(
    const Tensor& input,
    const Tensor& grad_out,
    const Tensor& weight,
    const Tensor& save_mean,
    const Tensor& save_invstd,
    Tensor& gi,
    Tensor& gw,
    Tensor& gb,
    int wg,
    int64_t cap_wgs) {
  // With fewer tiles than resident work-groups the device is not filled and
  // one load step per thread keeps too few bytes in flight: issue 4 rows'
  // loads before use. A filled device already has enough in flight.
  const int64_t tiles = (input.size(1) + C_TILE - 1) / C_TILE;
  if (tiles < cap_wgs)
    return launch_channel_tile<C_TILE, VEC, 4, input_scalar_t, stat_scalar_t>(
        input,
        grad_out,
        weight,
        save_mean,
        save_invstd,
        gi,
        gw,
        gb,
        wg,
        cap_wgs);
  else
    return launch_channel_tile<C_TILE, VEC, 1, input_scalar_t, stat_scalar_t>(
        input,
        grad_out,
        weight,
        save_mean,
        save_invstd,
        gi,
        gw,
        gb,
        wg,
        cap_wgs);
}

template <int VEC, typename input_scalar_t, typename stat_scalar_t>
bool launch_channel_tile_ct(
    int ct,
    const Tensor& input,
    const Tensor& grad_out,
    const Tensor& weight,
    const Tensor& save_mean,
    const Tensor& save_invstd,
    Tensor& gi,
    Tensor& gw,
    Tensor& gb,
    int wg,
    int64_t cap_wgs) {
  switch (ct) {
    case 1:
      return launch_channel_tile_unroll<1, VEC, input_scalar_t, stat_scalar_t>(
          input,
          grad_out,
          weight,
          save_mean,
          save_invstd,
          gi,
          gw,
          gb,
          wg,
          cap_wgs);
    case 2:
      return launch_channel_tile_unroll<2, VEC, input_scalar_t, stat_scalar_t>(
          input,
          grad_out,
          weight,
          save_mean,
          save_invstd,
          gi,
          gw,
          gb,
          wg,
          cap_wgs);
    case 4:
      return launch_channel_tile_unroll<4, VEC, input_scalar_t, stat_scalar_t>(
          input,
          grad_out,
          weight,
          save_mean,
          save_invstd,
          gi,
          gw,
          gb,
          wg,
          cap_wgs);
    default:
      return launch_channel_tile_unroll<8, VEC, input_scalar_t, stat_scalar_t>(
          input,
          grad_out,
          weight,
          save_mean,
          save_invstd,
          gi,
          gw,
          gb,
          wg,
          cap_wgs);
  }
}

// Work-group size for the channel-tile kernel. One channel row holds
// N * HW / vec vectors; with a fixed 1024-item work-group, small N * HW
// (N == 1 or a few images) leaves most work-items idle and only a few
// work-groups resident, so few channels are in flight. Size the work-group
// for about four vectors per work-item, between 128 and 1024 items; a
// smaller work-group also raises the number of resident work-groups.
inline int channel_tile_wg_size(int64_t N, int64_t HW, int vec) {
  constexpr int kMinWG = 128;
  constexpr int kMaxWG = SIMD32 * SIMD32;
  constexpr int64_t kVecsPerItem = 4;
  const int64_t target = N * HW / (int64_t(vec) * kVecsPerItem);
  int wg = kMinWG;
  while (wg < kMaxWG && int64_t(wg) * 2 <= target)
    wg *= 2;
  return wg;
}

// Contiguous NCHW training backward: one kernel that walks channel tiles in
// physical address order (see BatchNormBackwardChannelTileKernelFunctor).
template <typename input_scalar_t, typename stat_scalar_t>
bool batch_norm_backward_channel_tile(
    const Tensor& input,
    const Tensor& grad_out,
    const Tensor& weight,
    const Tensor& save_mean,
    const Tensor& save_invstd,
    Tensor& grad_input,
    Tensor& grad_weight,
    Tensor& grad_bias) {
  // 16-bit inputs use vec2 to avoid partial-word read-modify-write on
  // stores; float32 uses scalar accesses.
  constexpr int VEC = sizeof(input_scalar_t) == 2 ? 2 : 1;
  const int64_t N = input.size(0);
  const int64_t C = input.size(1);
  const int64_t HW = input.numel() / (N * C);
  // The kernel indexes with int. Its row and column loop counters can step
  // past the end by up to 4 * 1024 rows or one work-group of vectors before
  // the bound check, so keep that much headroom below INT_MAX.
  constexpr int64_t kIndexHeadroom = int64_t(4) * SIMD32 * SIMD32 * VEC;
  if (input.numel() > std::numeric_limits<int>::max() - kIndexHeadroom)
    return false;

  if constexpr (VEC > 1) {
    const bool aligned = memory::can_vectorize_up_to<input_scalar_t>(
                             (char*)input.const_data_ptr()) >= VEC &&
        memory::can_vectorize_up_to<input_scalar_t>(
            (char*)grad_out.const_data_ptr()) >= VEC &&
        memory::can_vectorize_up_to<input_scalar_t>(
            (char*)grad_input.mutable_data_ptr()) >= VEC;
    if (aligned) {
      const int wg = channel_tile_wg_size(N, HW, VEC);
      const int64_t cap_wgs =
          std::max<int64_t>(1, at::xpu::getDeviceMaxWorkItems() / wg);
      const int ct = choose_channel_tile(N, C, HW, wg, VEC, cap_wgs);
      if (ct != 0) {
        return launch_channel_tile_ct<VEC, input_scalar_t, stat_scalar_t>(
            ct,
            input,
            grad_out,
            weight,
            save_mean,
            save_invstd,
            grad_input,
            grad_weight,
            grad_bias,
            wg,
            cap_wgs);
      }
    }
  }
  // C_TILE == 1 is always legal for vec1.
  const int wg = channel_tile_wg_size(N, HW, 1);
  const int64_t cap_wgs =
      std::max<int64_t>(1, at::xpu::getDeviceMaxWorkItems() / wg);
  const int ct = choose_channel_tile(N, C, HW, wg, 1, cap_wgs);
  return launch_channel_tile_ct<1, input_scalar_t, stat_scalar_t>(
      ct,
      input,
      grad_out,
      weight,
      save_mean,
      save_invstd,
      grad_input,
      grad_weight,
      grad_bias,
      wg,
      cap_wgs);
}

template <typename input_scalar_t, typename stat_scalar_t, typename index_t>
std::tuple<Tensor, Tensor, Tensor> batch_norm_backward_template(
    const Tensor& grad_out_,
    const Tensor& input_,
    const Tensor& weight_,
    const Tensor& running_mean_,
    const Tensor& running_var_,
    const Tensor& save_mean_,
    const Tensor& save_invstd_,
    bool train,
    double epsilon,
    std::array<bool, 3> grad_input_mask) {
  using accscalar_t = acc_type_device<stat_scalar_t, kXPU>;
  Tensor grad_input_;
  Tensor grad_input_reshaped;
  Tensor grad_weight_;
  Tensor grad_bias_;
  auto input_reshaped = input_.reshape({input_.size(0), input_.size(1), -1});
  auto grad_output_reshaped = grad_out_.reshape(input_reshaped.sizes());

  if (grad_input_mask[0]) {
    grad_input_ = at::empty_like(input_, LEGACY_CONTIGUOUS_MEMORY_FORMAT);
    grad_input_reshaped = grad_input_.view(input_reshaped.sizes());
  }
  if (grad_input_mask[1]) {
    grad_weight_ = at::empty_like(weight_, LEGACY_CONTIGUOUS_MEMORY_FORMAT);
  }
  if (grad_input_mask[2]) {
    grad_bias_ = at::empty_like(weight_, LEGACY_CONTIGUOUS_MEMORY_FORMAT);
  }

  auto input =
      get_packed_accessor<const input_scalar_t, 3, DefaultPtrTraits, index_t>(
          input_reshaped, "input");
  auto grad_output =
      get_packed_accessor<const input_scalar_t, 3, DefaultPtrTraits, index_t>(
          grad_output_reshaped, "grad_output");
  auto grad_input =
      packed_accessor_or_dummy<input_scalar_t, 3, DefaultPtrTraits, index_t>(
          grad_input_reshaped, "grad_input");
  auto weight = packed_accessor_or_dummy<
      const stat_scalar_t,
      1,
      DefaultPtrTraits,
      index_t>(weight_, "weight");
  auto grad_weight =
      packed_accessor_or_dummy<stat_scalar_t, 1, DefaultPtrTraits, index_t>(
          grad_weight_, "grad_weight");
  auto grad_bias =
      packed_accessor_or_dummy<stat_scalar_t, 1, DefaultPtrTraits, index_t>(
          grad_bias_, "grad_bias");
  auto running_mean = packed_accessor_or_dummy<
      const stat_scalar_t,
      1,
      DefaultPtrTraits,
      index_t>(running_mean_, "running_mean");
  auto running_var = packed_accessor_or_dummy<
      const stat_scalar_t,
      1,
      DefaultPtrTraits,
      index_t>(running_var_, "running_var");
  auto save_mean =
      packed_accessor_or_dummy<const accscalar_t, 1, DefaultPtrTraits, index_t>(
          save_mean_, "save_mean");
  auto save_invstd =
      packed_accessor_or_dummy<const accscalar_t, 1, DefaultPtrTraits, index_t>(
          save_invstd_, "save_invstd");

  const auto& subgroup_sizes =
      at::xpu::getDeviceProperties(at::xpu::current_device())->sub_group_sizes;
  const bool supports_simd32 =
      std::find(subgroup_sizes.begin(), subgroup_sizes.end(), SIMD32) !=
      subgroup_sizes.end();
  if (supports_simd32 &&
      at::xpu::getDeviceMaxWorkGroupSize() >= SIMD32 * SIMD32 && train &&
      grad_input_reshaped.defined() && input_reshaped.numel() > 0 &&
      input_reshaped.is_contiguous() && grad_output_reshaped.is_contiguous() &&
      (!weight_.defined() || weight_.is_contiguous()) &&
      save_mean_.is_contiguous() && save_invstd_.is_contiguous()) {
    if (batch_norm_backward_channel_tile<input_scalar_t, stat_scalar_t>(
            input_reshaped,
            grad_output_reshaped,
            weight_,
            save_mean_,
            save_invstd_,
            grad_input_reshaped,
            grad_weight_,
            grad_bias_)) {
      return std::make_tuple(grad_input_, grad_weight_, grad_bias_);
    }
  }

  // Use SIMD16 on devices without SIMD32 support.
  auto launch_fused = [&](auto simd_tag) {
    constexpr int SIMD_W = decltype(simd_tag)::value;
    int feature_size = input.size(2);
    int C = input.size(1);
    int64_t tile_capacity = at::xpu::getDeviceMaxWorkItems();

    using KernelClass = BatchNormBackwardKernelFunctor<
        SIMD_W,
        input_scalar_t,
        stat_scalar_t,
        accscalar_t,
        index_t>;
    int max_group_size = get_max_group_size<KernelClass>(SIMD_W);

    int feature_size_padded = std::max(feature_size, SIMD_W);
    int tf = get_num_threads<KernelClass>(feature_size_padded, SIMD_W);
    int wg_sz_y = std::max<int>(1, max_group_size / tf);
    int wg_thr = wg_sz_y * tf;
    int target_nwg = std::min<int>(tile_capacity / wg_thr, C);
    if (target_nwg < 1)
      target_nwg = 1;
    sycl::range<2> local_range(wg_sz_y, tf);
    sycl::range<2> global_range(wg_sz_y, target_nwg * tf);

    auto input_ptr = (char*)input_reshaped.const_data_ptr();
    auto grad_input_ptr = (char*)grad_input_reshaped.mutable_data_ptr();
    auto grad_output_ptr = (char*)grad_output_reshaped.const_data_ptr();
    bool can_use_vec_kernel =
        (input_reshaped.is_contiguous() &&
         grad_input_reshaped.is_contiguous() &&
         grad_output_reshaped.is_contiguous() &&
         memory::can_vectorize_up_to<input_scalar_t>(input_ptr) >=
             PREFERRED_VEC_SIZE &&
         memory::can_vectorize_up_to<input_scalar_t>(grad_input_ptr) >=
             PREFERRED_VEC_SIZE &&
         memory::can_vectorize_up_to<input_scalar_t>(grad_output_ptr) >=
             PREFERRED_VEC_SIZE &&
         feature_size % PREFERRED_VEC_SIZE == 0 && sizeof(input_scalar_t) <= 2);

    if (can_use_vec_kernel) {
      using VecKernelClass = BatchNormBackwardVectorizedKernelFunctor<
          SIMD_W,
          PREFERRED_VEC_SIZE,
          input_scalar_t,
          stat_scalar_t,
          accscalar_t,
          index_t>;
      int vec_max_group_size = get_max_group_size<VecKernelClass>(SIMD_W);
      int vec_tf = get_num_threads<VecKernelClass>(feature_size_padded, SIMD_W);
      int vec_wg_sz_y = std::max<int>(1, vec_max_group_size / vec_tf);
      int vec_wg_thr = vec_wg_sz_y * vec_tf;
      int vec_target_nwg = std::min<int>(tile_capacity / vec_wg_thr, C);
      if (vec_target_nwg < 1)
        vec_target_nwg = 1;
      sycl::range<2> vec_local_range(vec_wg_sz_y, vec_tf);
      sycl::range<2> vec_global_range(vec_wg_sz_y, vec_target_nwg * vec_tf);
      auto kfn = VecKernelClass(
          input,
          grad_output,
          grad_input,
          grad_weight,
          grad_bias,
          weight,
          running_mean,
          running_var,
          save_mean,
          save_invstd,
          train,
          epsilon,
          vec_wg_thr);
      sycl_kernel_submit(
          vec_global_range, vec_local_range, getCurrentXPUStream(), kfn);
    } else {
      auto kfn = KernelClass(
          input,
          grad_output,
          grad_input,
          grad_weight,
          grad_bias,
          weight,
          running_mean,
          running_var,
          save_mean,
          save_invstd,
          train,
          epsilon,
          wg_thr);
      sycl_kernel_submit(global_range, local_range, getCurrentXPUStream(), kfn);
    }
    return std::make_tuple(grad_input_, grad_weight_, grad_bias_);
  };
  if (supports_simd32) {
    return launch_fused(std::integral_constant<int, SIMD32>{});
  }
  return launch_fused(std::integral_constant<int, SIMD16>{});
}

template <typename scalar_t, typename accscalar_t>
struct BatchNormElementwiseBackwardTrainFunctor {
  scalar_t operator()(
      scalar_t gO,
      scalar_t input,
      accscalar_t weight,
      accscalar_t mean,
      accscalar_t invstd,
      accscalar_t xmu,
      accscalar_t dy) const {
    auto factor_1_c = invstd * invstd * xmu * norm_fct_;
    auto factor_2_c = weight * invstd;
    auto m_dy_c = dy * norm_fct_;
    volatile accscalar_t res =
        ((accscalar_t)gO - m_dy_c - ((accscalar_t)input - mean) * factor_1_c) *
        factor_2_c;
    return res;
  }

  BatchNormElementwiseBackwardTrainFunctor(accscalar_t norm_fct)
      : norm_fct_(norm_fct) {}

 private:
  accscalar_t norm_fct_;
};

Tensor batch_norm_elementwise_backward_train(
    const Tensor& grad_out,
    const Tensor& input,
    const Tensor& mean,
    const Tensor& invstd,
    const Tensor& weight,
    const Tensor& sum_dy,
    const Tensor& sum_dy_xmu) {
  switch (batch_norm_choose_impl(input, grad_out)) {
    case Impl::Contiguous: {
      return AT_DISPATCH_FLOATING_TYPES_AND2(
          kHalf,
          kBFloat16,
          input.scalar_type(),
          "batch_norm_backward_elemt_xpu",
          [&] {
            using accscalar_t = at::acc_type_device<scalar_t, kXPU>;
            const bool mixed_type = is_mixed_type(input, weight);
            if (mixed_type) {
              return batch_norm_backward_elemt_template<
                  scalar_t,
                  accscalar_t,
                  int32_t>(
                  grad_out, input, mean, invstd, weight, sum_dy, sum_dy_xmu);
            } else {
              return batch_norm_backward_elemt_template<
                  scalar_t,
                  scalar_t,
                  int32_t>(
                  grad_out, input, mean, invstd, weight, sum_dy, sum_dy_xmu);
            }
          });
    }
    case Impl::ChannelsLast: {
      if ((!weight.defined() || weight.is_contiguous()) &&
          mean.is_contiguous() && invstd.is_contiguous()) {
        return batch_norm_backward_elemt_channels_last_template(
            grad_out, input, mean, invstd, weight, sum_dy, sum_dy_xmu);
      }
      [[fallthrough]];
    }
    case Impl::General: {
      const auto ndim = input.dim();
      DimVector sizes(ndim, 1), strides(ndim, 0);
      auto as_nd = [&](const Tensor& t) {
        TORCH_INTERNAL_ASSERT(t.defined() && t.dim() == 1);
        sizes[1] = t.sizes()[0];
        strides[1] = t.strides()[0];
        return t.as_strided(sizes, strides);
      };
      auto invstd_nd = as_nd(invstd);
      auto mean_nd = as_nd(mean);
      auto sum_dy_nd = as_nd(sum_dy);
      auto sum_dy_xmu_nd = as_nd(sum_dy_xmu);
      auto weight_nd = weight.defined()
          ? as_nd(weight)
          : at::scalar_tensor(1.0, input.options().dtype(mean.scalar_type()));

      Tensor grad_input = at::empty(
          input.sizes(),
          grad_out.options().memory_format(input.suggest_memory_format()));
      auto iter = TensorIteratorConfig()
                      .add_output(grad_input)
                      .add_input(grad_out)
                      .add_input(input)
                      .add_input(weight_nd)
                      .add_input(mean_nd)
                      .add_input(invstd_nd)
                      .add_input(sum_dy_xmu_nd)
                      .add_input(sum_dy_nd)
                      .check_all_same_dtype(false)
                      .promote_inputs_to_common_dtype(false)
                      .build();

      AT_DISPATCH_FLOATING_TYPES_AND2(
          kHalf,
          kBFloat16,
          grad_out.scalar_type(),
          "batch_norm_eval_backward_xpu",
          [&] {
            using accscalar_t = at::acc_type_device<scalar_t, kXPU>;
            auto norm_fct =
                static_cast<accscalar_t>(1.0 / (input.numel() / input.size(1)));
            BatchNormElementwiseBackwardTrainFunctor<scalar_t, accscalar_t> f(
                norm_fct);
            gpu_kernel(iter, f);
          });
      return grad_input;
    }
  }
  TORCH_INTERNAL_ASSERT(false);
}

template <typename scalar_t, typename accscalar_t>
struct BatchNormElementwiseBackwardEvalWithWeightfunctor {
  scalar_t operator()(scalar_t gO, accscalar_t invstd, accscalar_t weight)
      const {
    volatile accscalar_t res = (accscalar_t)gO * weight * invstd;
    return res;
  }
};

template <typename scalar_t, typename accscalar_t>
struct BatchNormElementwiseBackwardEvalfunctor {
  scalar_t operator()(scalar_t gO, accscalar_t invstd) const {
    volatile accscalar_t res = (accscalar_t)gO * invstd;
    return res;
  }
};

Tensor batch_norm_elementwise_backward_eval(
    const Tensor& grad_out,
    const Tensor& input,
    const Tensor& invstd,
    const Tensor& weight) {
  const auto ndim = input.dim();
  DimVector shape(ndim, 1), strides(ndim, 0);
  shape[1] = invstd.sizes()[0];
  strides[1] = invstd.strides()[0];
  auto invstd_nd = invstd.as_strided(shape, strides);
  Tensor grad_input = at::empty(input.sizes(), grad_out.options());

  if (weight.defined()) {
    strides[1] = weight.strides()[0];
    auto weight_nd = weight.as_strided(shape, strides);
    auto iter = TensorIteratorConfig()
                    .add_output(grad_input)
                    .add_const_input(grad_out)
                    .add_const_input(invstd_nd)
                    .add_const_input(weight_nd)
                    .check_all_same_dtype(false)
                    .promote_inputs_to_common_dtype(false)
                    .build();

    AT_DISPATCH_FLOATING_TYPES_AND2(
        kHalf,
        kBFloat16,
        grad_out.scalar_type(),
        "batch_norm_eval_backward_xpu",
        [&] {
          using accscalar_t = at::acc_type_device<scalar_t, kXPU>;
          BatchNormElementwiseBackwardEvalWithWeightfunctor<
              scalar_t,
              accscalar_t>
              f;
          gpu_kernel(iter, f);
        });
  } else {
    auto iter = TensorIteratorConfig()
                    .add_output(grad_input)
                    .add_const_input(grad_out)
                    .add_const_input(invstd_nd)
                    .check_all_same_dtype(false)
                    .promote_inputs_to_common_dtype(false)
                    .build();

    AT_DISPATCH_FLOATING_TYPES_AND2(
        kHalf,
        kBFloat16,
        grad_out.scalar_type(),
        "batch_norm_eval_backward_xpu",
        [&] {
          using accscalar_t = at::acc_type_device<scalar_t, kXPU>;
          BatchNormElementwiseBackwardEvalfunctor<scalar_t, accscalar_t> f;
          gpu_kernel(iter, f);
        });
  }
  return grad_input;
}

std::tuple<Tensor, Tensor, Tensor> batch_norm_backward_kernel(
    const Tensor& grad_out,
    const Tensor& input,
    const std::optional<Tensor>& weight_opt,
    const std::optional<Tensor>& running_mean_opt,
    const std::optional<Tensor>& running_var_opt,
    const std::optional<Tensor>& save_mean_opt,
    const std::optional<Tensor>& save_invstd_opt,
    bool train,
    double epsilon,
    std::array<bool, 3> grad_input_mask) {
  // See [Note: hacky wrapper removal for optional tensor]
  c10::MaybeOwned<Tensor> weight = at::borrow_from_optional_tensor(weight_opt);
  c10::MaybeOwned<Tensor> save_mean =
      at::borrow_from_optional_tensor(save_mean_opt);
  c10::MaybeOwned<Tensor> save_invstd =
      at::borrow_from_optional_tensor(save_invstd_opt);
  c10::MaybeOwned<Tensor> running_mean =
      at::borrow_from_optional_tensor(running_mean_opt);
  c10::MaybeOwned<Tensor> running_var =
      at::borrow_from_optional_tensor(running_var_opt);

  const bool needs_reduction =
      train || grad_input_mask[1] || grad_input_mask[2];

  // Fused reduction & elementwise kernel
  if (needs_reduction && grad_input_mask[0] &&
      !batch_norm_use_channels_last_kernels(input) &&
      canUse32BitIndexMath(input) && canUse32BitIndexMath(grad_out)) {
    return AT_DISPATCH_FLOATING_TYPES_AND2(
        kHalf, kBFloat16, input.scalar_type(), "batch_norm_backward_xpu", [&] {
          using accscalar_t = at::acc_type_device<scalar_t, kXPU>;
          const bool mixed_type =
              is_mixed_type(input, *weight, *running_mean, *running_var);
          if (mixed_type) {
            return batch_norm_backward_template<scalar_t, accscalar_t, int32_t>(
                grad_out,
                input,
                *weight,
                *running_mean,
                *running_var,
                *save_mean,
                *save_invstd,
                train,
                epsilon,
                grad_input_mask);
          } else {
            return batch_norm_backward_template<scalar_t, scalar_t, int32_t>(
                grad_out,
                input,
                *weight,
                *running_mean,
                *running_var,
                *save_mean,
                *save_invstd,
                train,
                epsilon,
                grad_input_mask);
          }
        });
  }

  const auto acc_type = at::toAccumulateType(input.scalar_type(), kXPU);
  Tensor mean;
  TORCH_INTERNAL_ASSERT(
      save_mean->defined(), "save_mean should always be defined\n");
  if (save_mean->numel() != 0) {
    mean = *save_mean;
  } else if (needs_reduction) {
    TORCH_CHECK(!train && running_mean->defined());
    mean = (running_mean->scalar_type() == acc_type)
        ? *running_mean
        : running_mean->to(acc_type);
  }

  Tensor invstd;
  TORCH_INTERNAL_ASSERT(
      save_invstd->defined(), "save_invstd should always be defined\n");
  if (save_invstd->numel() != 0) {
    invstd = *save_invstd;
  } else {
    TORCH_CHECK(!train && running_var->defined());
    auto n_channels = input.sizes()[1];
    invstd = at::empty({n_channels}, input.options().dtype(acc_type));
    batch_norm_calc_invstd(invstd, *running_var, epsilon);
  }

  Tensor sum_dy, sum_dy_xmu, grad_weight, grad_bias;
  if (needs_reduction) {
    std::tie(sum_dy, sum_dy_xmu, grad_weight, grad_bias) =
        batch_norm_backward_reduce_kernel(
            grad_out,
            input,
            mean,
            invstd,
            *weight,
            grad_input_mask[0],
            grad_input_mask[1],
            grad_input_mask[2]);
  }

  Tensor grad_input;
  if (grad_input_mask[0]) {
    if (train) {
      // NOTE: sum_dy and sum_dy_xmy are defined, as train implies
      // needs_reduction
      grad_input = batch_norm_elementwise_backward_train(
          grad_out, input, mean, invstd, *weight, sum_dy, sum_dy_xmu);
    } else {
      grad_input = batch_norm_elementwise_backward_eval(
          grad_out, input, invstd, *weight);
    }
  }

  return std::make_tuple(grad_input, grad_weight, grad_bias);
}

template <typename scalar_t, typename accscalar_t, typename index_t>
struct BatchNormReduceStatisticsKernelFunctor {
  void operator()(sycl::nd_item<1> item) const {
    int feature_size = vec_mean_.size(1);
    int world_size = vec_mean_.size(0);

    int bid = item.get_group(0);
    int tid = item.get_local_id(0);
    int group_size_x = item.get_local_range(0);

    auto mean = mean_;
    auto invstd = invstd_;
    auto running_mean = running_mean_;
    auto running_var = running_var_;

    // first the reductions each thread does separately
    for (int i = bid * group_size_x + tid; i < feature_size;
         i += item.get_group_range(0) * group_size_x) {
      accscalar_t avg = 0;
      accscalar_t var_n = 0;
      index_t n = 0;
      for (int j = 0; j < world_size; j++) {
        scalar_t count = counts_[j];
        accscalar_t m = vec_mean_[j][i];
        accscalar_t v = accscalar_t(1.0) / (vec_invstd_[j][i]);
        v = (v * v - epsilon_) * count;
        accscalar_t factor = 1.0 / (n + count);
        var_n += v + (avg - m) * (avg - m) * n * count * factor;
        avg = n * factor * avg + count * factor * m;
        n += count;
      }
      mean[i] = avg;
      invstd[i] = sycl::rsqrt(var_n / n + epsilon_);
      if (running_mean.data() != NULL) {
        running_mean[i] = static_cast<scalar_t>(
            (1 - momentum_) * running_mean[i] + momentum_ * avg);
      }
      accscalar_t unbiasedVar = var_n / (n - 1);
      if (running_var.data() != NULL) {
        running_var[i] = static_cast<scalar_t>(
            (1 - momentum_) * running_var[i] + momentum_ * unbiasedVar);
      }
    }
  }
  BatchNormReduceStatisticsKernelFunctor(
      const GenericPackedTensorAccessor<
          accscalar_t,
          2,
          RestrictPtrTraits,
          index_t> vec_mean,
      const GenericPackedTensorAccessor<
          accscalar_t,
          2,
          RestrictPtrTraits,
          index_t> vec_invstd,
      GenericPackedTensorAccessor<accscalar_t, 1, RestrictPtrTraits, index_t>
          mean,
      GenericPackedTensorAccessor<accscalar_t, 1, RestrictPtrTraits, index_t>
          invstd,
      GenericPackedTensorAccessor<scalar_t, 1, RestrictPtrTraits, index_t>
          running_mean,
      GenericPackedTensorAccessor<scalar_t, 1, RestrictPtrTraits, index_t>
          running_var,
      const accscalar_t epsilon,
      const accscalar_t momentum,
      const GenericPackedTensorAccessor<scalar_t, 1, RestrictPtrTraits, index_t>
          counts)
      : vec_mean_(vec_mean),
        vec_invstd_(vec_invstd),
        mean_(mean),
        invstd_(invstd),
        running_mean_(running_mean),
        running_var_(running_var),
        epsilon_(epsilon),
        momentum_(momentum),
        counts_(counts) {}

 private:
  const GenericPackedTensorAccessor<accscalar_t, 2, RestrictPtrTraits, index_t>
      vec_mean_;
  const GenericPackedTensorAccessor<accscalar_t, 2, RestrictPtrTraits, index_t>
      vec_invstd_;
  GenericPackedTensorAccessor<accscalar_t, 1, RestrictPtrTraits, index_t> mean_;
  GenericPackedTensorAccessor<accscalar_t, 1, RestrictPtrTraits, index_t>
      invstd_;
  GenericPackedTensorAccessor<scalar_t, 1, RestrictPtrTraits, index_t>
      running_mean_;
  GenericPackedTensorAccessor<scalar_t, 1, RestrictPtrTraits, index_t>
      running_var_;
  const accscalar_t epsilon_;
  const accscalar_t momentum_;
  const GenericPackedTensorAccessor<scalar_t, 1, RestrictPtrTraits, index_t>
      counts_;
};

template <typename scalar_t, typename accscalar_t, typename index_t>
std::tuple<Tensor, Tensor> batch_norm_gather_stats_kernel_template(
    const Tensor& mean_,
    const Tensor& invstd_,
    const Tensor& running_mean_,
    const Tensor& running_var_,
    double momentum,
    double epsilon,
    const Tensor& counts_) {
  auto features = mean_.size(1);
  auto input_options = mean_.options();
  if (mean_.scalar_type() == at::ScalarType::Half ||
      mean_.scalar_type() == at::ScalarType::BFloat16) {
    input_options = input_options.dtype(ScalarType::Float);
  }
  Tensor save_mean_ = at::empty({features}, input_options);
  Tensor save_invstd_ = at::empty({features}, input_options);

  auto mean =
      packed_accessor_or_dummy<accscalar_t, 2, RestrictPtrTraits, index_t>(
          mean_, "mean");
  auto invstd =
      packed_accessor_or_dummy<accscalar_t, 2, RestrictPtrTraits, index_t>(
          invstd_, "invstd");
  auto running_mean =
      packed_accessor_or_dummy<scalar_t, 1, RestrictPtrTraits, index_t>(
          running_mean_, "running_mean");
  auto running_var =
      packed_accessor_or_dummy<scalar_t, 1, RestrictPtrTraits, index_t>(
          running_var_, "running_mean");
  auto counts =
      packed_accessor_or_dummy<scalar_t, 1, RestrictPtrTraits, index_t>(
          counts_, "counts");

  auto save_mean =
      get_packed_accessor<accscalar_t, 1, RestrictPtrTraits, index_t>(
          save_mean_, "save_mean");
  auto save_invstd =
      get_packed_accessor<accscalar_t, 1, RestrictPtrTraits, index_t>(
          save_invstd_, "save_invstd");

  using KernelClass =
      BatchNormReduceStatisticsKernelFunctor<scalar_t, accscalar_t, index_t>;

  int group_size_x = get_num_threads<KernelClass>(features);
  sycl::range<1> local_range(group_size_x);
  sycl::range<1> global_range(
      group_size_x * std::max<int>(1, features / group_size_x));

  auto caller = KernelClass(
      mean,
      invstd,
      save_mean,
      save_invstd,
      running_mean,
      running_var,
      epsilon,
      momentum,
      counts);
  sycl_kernel_submit(global_range, local_range, getCurrentXPUStream(), caller);

  return std::make_tuple(save_mean_, save_invstd_);
}

std::tuple<Tensor, Tensor> batch_norm_gather_stats_with_counts_kernel(
    const Tensor& self,
    const Tensor& mean,
    const Tensor& invstd,
    const std::optional<Tensor>& running_mean_opt /* optional */,
    const std::optional<Tensor>& running_var_opt /* optional */,
    double momentum,
    double epsilon,
    const Tensor& counts) {
  // See [Note: hacky wrapper removal for optional tensor]
  c10::MaybeOwned<Tensor> running_mean_maybe_owned =
      at::borrow_from_optional_tensor(running_mean_opt);
  const Tensor& running_mean = *running_mean_maybe_owned;
  const Tensor& running_var = running_var_opt.value_or(Tensor());

  // BatchNormReduceStatisticsKernelFunctor derives both of its loop bounds
  // from mean alone, then indexes invstd and counts with them, so any
  // disagreement is an out-of-bounds read.
  TORCH_CHECK(
      mean.dim() == 2,
      "batch_norm_gather_stats_with_counts: expected mean to be 2-dimensional (world_size, num_features), but got mean of sizes ",
      mean.sizes());
  TORCH_CHECK(
      invstd.sizes() == mean.sizes(),
      "batch_norm_gather_stats_with_counts: expected invstd to have the same shape as mean (",
      mean.sizes(),
      "), but got invstd of sizes ",
      invstd.sizes());
  TORCH_CHECK(
      counts.numel() >= mean.size(0),
      "batch_norm_gather_stats_with_counts: expected counts to have at least one element per entry in mean's first dimension (",
      mean.size(0),
      "), but got ",
      counts.numel(),
      " elements");

  auto scalar_type =
      running_mean.defined() ? running_mean.scalar_type() : self.scalar_type();
  return AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      scalar_type,
      "batch_norm_update_stats_kernel",
      [&] {
        using accscalar_t = acc_type_device<scalar_t, kXPU>;
        if (canUse32BitIndexMath(self)) {
          return batch_norm_gather_stats_kernel_template<
              scalar_t,
              accscalar_t,
              int32_t>(
              mean,
              invstd,
              running_mean,
              running_var,
              momentum,
              epsilon,
              counts);
        } else {
          return batch_norm_gather_stats_kernel_template<
              scalar_t,
              accscalar_t,
              int64_t>(
              mean,
              invstd,
              running_mean,
              running_var,
              momentum,
              epsilon,
              counts);
        }
      });
}

// accepting input(self) here to determine template data types, since
// running_mean/running_var are optional
std::tuple<Tensor, Tensor> batch_norm_gather_stats_kernel(
    const Tensor& self,
    const Tensor& mean,
    const Tensor& invstd,
    const std::optional<Tensor>& running_mean_opt,
    const std::optional<Tensor>& running_var_opt,
    double momentum,
    double epsilon,
    int64_t count) {
  // See [Note: hacky wrapper removal for optional tensor]
  c10::MaybeOwned<Tensor> running_mean_maybe_owned =
      at::borrow_from_optional_tensor(running_mean_opt);
  const Tensor& running_mean = *running_mean_maybe_owned;
  const Tensor& running_var = running_var_opt.value_or(Tensor());

  TORCH_CHECK(
      mean.dim() == 2,
      "batch_norm_gather_stats: expected mean to be 2-dimensional (world_size, num_features), but got mean of sizes ",
      mean.sizes());

  std::vector<int64_t> counts(mean.size(0), count);
  Tensor counts_ = at::from_blob(
      (void*)counts.data(),
      {(int64_t)counts.size()},
      self.options().dtype(at::kLong).device(at::kCPU));
  counts_ =
      counts_.to(self.device())
          .to(running_mean.defined() ? running_mean.dtype() : self.dtype());
  return batch_norm_gather_stats_with_counts_kernel(
      self,
      mean,
      invstd,
      running_mean,
      running_var,
      momentum,
      epsilon,
      counts_);
}

} // namespace xpu
} // namespace native
} // namespace at
