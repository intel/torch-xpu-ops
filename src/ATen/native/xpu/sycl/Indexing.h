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

#include <ATen/native/xpu/sycl/BatchKernel.h>
#include <ATen/native/xpu/sycl/Loops.h>
#include <ATen/native/xpu/sycl/MemoryAccess.h>
#include <ATen/native/xpu/sycl/comm/IndexKernelUtils.h>
#include <ATen/xpu/XPUContext.h>
#include <comm/Macros.h>
#include <comm/TensorInfo.h>

using namespace at::xpu::detail;
using namespace at::xpu;

namespace at::native::xpu {

template <int N>
struct alignas(N) OpaqueType {
  char data[N];
};

// Pretend that the scalar tensor is in fact a one-element vector.
template <typename T, typename IndexType>
TensorInfo<T, IndexType> tensorInfoIfScalar(TensorInfo<T, IndexType> ti) {
  if (ti.dims == 0) {
    ti.dims = 1;
    ti.sizes[0] = 1;
    ti.strides[0] = 1;
  }
  return ti;
}

template <class SrcInfo, class DstInfo, class IdxInfo, class FuncType>
class IndexKernelConfig : public BatchKernelConfig {
 public:
  using ValType = typename DstInfo::scalar_t;
  using IdxType = typename IdxInfo::scalar_t;

  IndexKernelConfig() = delete;
  IndexKernelConfig(
      SrcInfo& sinfo,
      DstInfo& dinfo,
      IdxInfo& iinfo,
      ValType alpha,
      int64_t index_num,
      int64_t indexing_dimension_size,
      bool indexing_dst,
      bool problem_inner,
      FuncType func,
      int64_t batch,
      int64_t problem,
      int64_t stride,
      int64_t problem_batch,
      bool problem_along_x)
      : BatchKernelConfig(
            batch,
            problem,
            stride,
            problem_batch,
            problem_along_x,
            Policy::pSegment,
            at::xpu::getDeviceMaxSubGroupSize() *
                at::xpu::getDeviceEUCountPerXeCore()),
        sinfo_(sinfo),
        dinfo_(dinfo),
        iinfo_(iinfo),
        alpha_(alpha),
        index_num_(index_num),
        indexing_dimension_size_(indexing_dimension_size),
        indexing_dst_(indexing_dst),
        problem_inner_(problem_inner),
        func_(func) {}

  template <class TarInfo>
  static inline void indexing_problem_mapping(
      TarInfo& tinfo,
      IdxInfo& iinfo,
      int dim,
      int64_t index_num,
      int64_t indexing_dimension_size,
      int64_t& batch,
      int64_t& problem,
      int64_t& stride,
      int64_t& problem_batch,
      bool& problem_along_x,
      bool& problem_inner) {
    int64_t outer = tinfo.outerSize(dim);
    int64_t inner = tinfo.innerSize(dim);

    if (inner == 1) {
      problem = outer;
      stride = indexing_dimension_size;
      batch = 1;
      problem_batch = index_num;
      problem_along_x = tinfo.strides[dim] == 1 ? false : true;
      problem_inner = false;
    } else if (outer == 1) {
      problem = inner;
      stride = 1;
      batch = indexing_dimension_size;
      problem_batch = index_num;
      problem_along_x = tinfo.strides[tinfo.dims - 1] == 1 ? true : false;
      problem_inner = true;
    } else {
      problem = inner;
      stride = 1;
      batch = outer * indexing_dimension_size;
      problem_batch = outer * index_num;
      problem_along_x = tinfo.strides[tinfo.dims - 1] == 1 ? true : false;
      problem_inner = true;
    }
    return;
  }

  static IndexKernelConfig<SrcInfo, DstInfo, IdxInfo, FuncType> make_config_impl(
      SrcInfo& src_info,
      DstInfo& dst_info,
      IdxInfo& index_info,
      ValType alpha,
      int64_t dim,
      bool indexing_dst,
      FuncType func) {
    int64_t index_num = index_info.sizes[0];
    int64_t indexing_dimension_size;

    bool problem_along_x, problem_inner;
    int64_t batch, problem, stride, problem_batch;

    TORCH_CHECK(
        indexing_dst || src_info.data != nullptr,
        "Indexing kernel backbone does not support null src ...");

    if (indexing_dst) {
      indexing_dimension_size = dst_info.sizes[dim];
      indexing_problem_mapping(
          dst_info,
          index_info,
          dim,
          index_num,
          indexing_dimension_size,
          batch,
          problem,
          stride,
          problem_batch,
          problem_along_x,
          problem_inner);
    } else {
      indexing_dimension_size = src_info.sizes[dim];
      indexing_problem_mapping(
          src_info,
          index_info,
          dim,
          index_num,
          indexing_dimension_size,
          batch,
          problem,
          stride,
          problem_batch,
          problem_along_x,
          problem_inner);
    }

    return {
        src_info,
        dst_info,
        index_info,
        alpha,
        index_num,
        indexing_dimension_size,
        indexing_dst,
        problem_inner,
        func,
        batch,
        problem,
        stride,
        problem_batch,
        problem_along_x};
  }

  template <class KernelClass>
  static IndexKernelConfig<SrcInfo, DstInfo, IdxInfo, FuncType> make_config(
      SrcInfo& src_info,
      DstInfo& dst_info,
      IdxInfo& index_info,
      ValType alpha,
      int64_t dim,
      bool indexing_dst,
      FuncType func) {
    auto cfg = make_config_impl(
        src_info, dst_info, index_info, alpha, dim, indexing_dst, func);
    cfg.template build<KernelClass>();
    return cfg;
  }

  template <auto* kptr>
  static IndexKernelConfig<SrcInfo, DstInfo, IdxInfo, FuncType> make_config(
      SrcInfo& src_info,
      DstInfo& dst_info,
      IdxInfo& index_info,
      ValType alpha,
      int64_t dim,
      bool indexing_dst,
      FuncType func) {
    auto cfg = make_config_impl(
        src_info, dst_info, index_info, alpha, dim, indexing_dst, func);
    cfg.template build<kptr>();
    return cfg;
  }

 public:
  SrcInfo sinfo_; // sinfo_.data could be nullptr, while indexing along dst.
  DstInfo dinfo_;
  IdxInfo iinfo_;
  ValType alpha_;
  int64_t index_num_;
  int64_t indexing_dimension_size_;
  bool indexing_dst_;
  bool problem_inner_;
  FuncType func_;
};

template <
    class IdxConfig,
    bool TrivialOffCal = false,
    bool KnownProblemInner = false>
class IndexKernel {
 public:
  using ValType = typename IdxConfig::ValType;
  using IdxType = typename IdxConfig::IdxType;

  IndexKernel() = delete;
  IndexKernel(IdxConfig& cfg) : cfg_(cfg) {}

  void init_global_batch_info(
      BatchKernelConfig::ItemDesc& id,
      int64_t& idx_logical_off,
      int64_t& glb_batch_group,
      int64_t& glb_batch_group_loc_off) const {
    idx_logical_off = id.glb_batch % cfg_.index_num_;
    int64_t idx_off;
    if constexpr (TrivialOffCal) {
      idx_off = idx_logical_off;
    } else {
      idx_off = IndexToOffset<IdxType, int64_t, -1>::get(
          idx_logical_off, cfg_.iinfo_);
    }
    glb_batch_group = id.glb_batch / cfg_.index_num_;
    glb_batch_group_loc_off = cfg_.iinfo_.data[idx_off];
    glb_batch_group_loc_off = glb_batch_group_loc_off >= 0
        ? glb_batch_group_loc_off
        : cfg_.indexing_dimension_size_ + glb_batch_group_loc_off;
  }

  int64_t inline indexing_logical_off(
      BatchKernelConfig::ItemDesc& id,
      int64_t glb_batch_group,
      int64_t glb_batch_group_loc_off) const {
    int64_t si, pi, bi;
    int64_t glb_batch_group_glb_off =
        glb_batch_group * cfg_.indexing_dimension_size_ +
        glb_batch_group_loc_off;
    auto stride = cfg_.stride_;
    if constexpr (KnownProblemInner) {
      si = 0;
      pi = id.glb_problem;
      bi = glb_batch_group_glb_off;
      return (pi + bi * cfg_.problem_) * stride;
    } else {
      if (cfg_.problem_inner_) {
        si = 0;
        pi = id.glb_problem;
        bi = glb_batch_group_glb_off;
        return (pi + bi * cfg_.problem_) * stride;
      } else {
        si = glb_batch_group_glb_off;
        pi = id.glb_problem;
        bi = 0;
        return si + pi * stride;
      }
    }
  }

  int64_t inline fixing_logical_off(
      BatchKernelConfig::ItemDesc& id,
      int64_t glb_batch_group,
      int64_t idx_logical_off) const {
    int64_t si, pi, bi, stride;
    int64_t glb_batch_group_glb_off =
        glb_batch_group * cfg_.index_num_ + idx_logical_off;
    if constexpr (KnownProblemInner) {
      si = 0;
      stride = 1;
      pi = id.glb_problem;
      bi = glb_batch_group_glb_off;
      return pi + bi * cfg_.problem_;
    } else {
      if (cfg_.problem_inner_) {
        si = 0;
        stride = 1;
        pi = id.glb_problem;
        bi = glb_batch_group_glb_off;
        return pi + bi * cfg_.problem_;
      } else {
        bi = 0;
        si = glb_batch_group_glb_off;
        pi = id.glb_problem;
        stride = cfg_.index_num_;
        return si + pi * stride;
      }
    }
  }

  void run() const {
    auto item = syclext::this_work_item::get_nd_item<2>();
    auto id = cfg_.get_item_desc(item);

    if (id.glb_problem >= cfg_.problem_ ||
        id.glb_batch >= cfg_.problem_batch_) {
      return;
    }

    // Indexing kernels have three operands,
    // 1. index operand
    // 2. operand indexing on
    // 3. operand has fixing size as index (optional)
    int64_t idx_logical_off, glb_batch_group, glb_batch_group_loc_off;
    int64_t glb_indexing_logical_off, glb_fixing_logical_off;
    int64_t dst_off, src_off;

    init_global_batch_info(
        id, idx_logical_off, glb_batch_group, glb_batch_group_loc_off);

    glb_indexing_logical_off =
        indexing_logical_off(id, glb_batch_group, glb_batch_group_loc_off);

    if (cfg_.sinfo_.data != nullptr && cfg_.dinfo_.data != nullptr) {
      glb_fixing_logical_off =
          fixing_logical_off(id, glb_batch_group, idx_logical_off);
    }

    if constexpr (TrivialOffCal) {
      if (cfg_.indexing_dst_) {
        dst_off = glb_indexing_logical_off;
        if (cfg_.sinfo_.data != nullptr) {
          src_off = glb_fixing_logical_off;
        }
      } else {
        src_off = glb_indexing_logical_off;
        dst_off = glb_fixing_logical_off;
      }
    } else {
      if (cfg_.indexing_dst_) {
        // index_copy, index_add, index_fill
        dst_off = IndexToOffset<ValType, int64_t, -1>::get(
            glb_indexing_logical_off, cfg_.dinfo_);
        if (cfg_.sinfo_.data != nullptr) {
          src_off = IndexToOffset<const ValType, int64_t, -1>::get(
              glb_fixing_logical_off, cfg_.sinfo_);
        }
      } else {
        // index_select
        src_off = IndexToOffset<const ValType, int64_t, -1>::get(
            glb_indexing_logical_off, cfg_.sinfo_);
        dst_off = IndexToOffset<ValType, int64_t, -1>::get(
            glb_fixing_logical_off, cfg_.dinfo_);
      }
    }
    cfg_.func_(
        cfg_.dinfo_.data,
        cfg_.sinfo_.data,
        dst_off,
        src_off,
        glb_batch_group_loc_off,
        cfg_.alpha_);
  }

 private:
  IdxConfig cfg_;
};

template <class IdxConfig, bool TrivialOffCal>
void init_global_batch_info(
    const IdxConfig& cfg,
    BatchKernelConfig::ItemDesc& id,
    int64_t& idx_logical_off,
    int64_t& glb_batch_group,
    int64_t& glb_batch_group_loc_off) {
  using IdxType = typename IdxConfig::IdxType;
  idx_logical_off = id.glb_batch % cfg.index_num_;
  int64_t idx_off;
  if constexpr (TrivialOffCal) {
    idx_off = idx_logical_off;
  } else {
    idx_off =
        IndexToOffset<IdxType, int64_t, -1>::get(idx_logical_off, cfg.iinfo_);
  }
  glb_batch_group = id.glb_batch / cfg.index_num_;
  glb_batch_group_loc_off = cfg.iinfo_.data[idx_off];
  glb_batch_group_loc_off = glb_batch_group_loc_off >= 0
      ? glb_batch_group_loc_off
      : cfg.indexing_dimension_size_ + glb_batch_group_loc_off;
}

template <class IdxConfig, bool KnownProblemInner>
int64_t inline indexing_logical_off(
    const IdxConfig& cfg,
    BatchKernelConfig::ItemDesc& id,
    int64_t glb_batch_group,
    int64_t glb_batch_group_loc_off) {
  int64_t si, pi, bi;
  int64_t glb_batch_group_glb_off =
      glb_batch_group * cfg.indexing_dimension_size_ + glb_batch_group_loc_off;
  auto stride = cfg.stride_;
  if constexpr (KnownProblemInner) {
    si = 0;
    pi = id.glb_problem;
    bi = glb_batch_group_glb_off;
    return (pi + bi * cfg.problem_) * stride;
  } else {
    if (cfg.problem_inner_) {
      si = 0;
      pi = id.glb_problem;
      bi = glb_batch_group_glb_off;
      return (pi + bi * cfg.problem_) * stride;
    } else {
      si = glb_batch_group_glb_off;
      pi = id.glb_problem;
      bi = 0;
      return si + pi * stride;
    }
  }
}

template <class IdxConfig, bool KnownProblemInner>
int64_t inline fixing_logical_off(
    const IdxConfig& cfg,
    BatchKernelConfig::ItemDesc& id,
    int64_t glb_batch_group,
    int64_t idx_logical_off) {
  int64_t si, pi, bi, stride;
  int64_t glb_batch_group_glb_off =
      glb_batch_group * cfg.index_num_ + idx_logical_off;
  if constexpr (KnownProblemInner) {
    si = 0;
    stride = 1;
    pi = id.glb_problem;
    bi = glb_batch_group_glb_off;
    return pi + bi * cfg.problem_;
  } else {
    if (cfg.problem_inner_) {
      si = 0;
      stride = 1;
      pi = id.glb_problem;
      bi = glb_batch_group_glb_off;
      return pi + bi * cfg.problem_;
    } else {
      bi = 0;
      si = glb_batch_group_glb_off;
      pi = id.glb_problem;
      stride = cfg.index_num_;
      return si + pi * stride;
    }
  }
}

template <
    class IdxConfig,
    bool TrivialOffCal = false,
    bool KnownProblemInner = false>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<2>))
void index_kernel_impl(IdxConfig cfg) {
  using ValType = typename IdxConfig::ValType;
  auto item = syclext::this_work_item::get_nd_item<2>();
  auto id = cfg.get_item_desc(item);

  if (id.glb_problem >= cfg.problem_ || id.glb_batch >= cfg.problem_batch_) {
    return;
  }

  // Indexing kernels have three operands,
  // 1. index operand
  // 2. operand indexing on
  // 3. operand has fixing size as index (optional)
  int64_t idx_logical_off, glb_batch_group, glb_batch_group_loc_off;
  int64_t glb_indexing_logical_off, glb_fixing_logical_off;
  int64_t dst_off, src_off;

  init_global_batch_info<IdxConfig, TrivialOffCal>(
      cfg, id, idx_logical_off, glb_batch_group, glb_batch_group_loc_off);

  glb_indexing_logical_off = indexing_logical_off<IdxConfig, KnownProblemInner>(
      cfg, id, glb_batch_group, glb_batch_group_loc_off);

  if (cfg.sinfo_.data != nullptr && cfg.dinfo_.data != nullptr) {
    glb_fixing_logical_off = fixing_logical_off<IdxConfig, KnownProblemInner>(
        cfg, id, glb_batch_group, idx_logical_off);
  }

  if constexpr (TrivialOffCal) {
    if (cfg.indexing_dst_) {
      dst_off = glb_indexing_logical_off;
      if (cfg.sinfo_.data != nullptr) {
        src_off = glb_fixing_logical_off;
      }
    } else {
      src_off = glb_indexing_logical_off;
      dst_off = glb_fixing_logical_off;
    }
  } else {
    if (cfg.indexing_dst_) {
      // index_copy, index_add, index_fill
      dst_off = IndexToOffset<ValType, int64_t, -1>::get(
          glb_indexing_logical_off, cfg.dinfo_);
      if (cfg.sinfo_.data != nullptr) {
        src_off = IndexToOffset<const ValType, int64_t, -1>::get(
            glb_fixing_logical_off, cfg.sinfo_);
      }
    } else {
      // index_select
      src_off = IndexToOffset<const ValType, int64_t, -1>::get(
          glb_indexing_logical_off, cfg.sinfo_);
      dst_off = IndexToOffset<ValType, int64_t, -1>::get(
          glb_fixing_logical_off, cfg.dinfo_);
    }
  }
  cfg.func_(
      cfg.dinfo_.data,
      cfg.sinfo_.data,
      dst_off,
      src_off,
      glb_batch_group_loc_off,
      cfg.alpha_);
}

template <
    class IdxConfig,
    bool TrivialOffCal = false,
    bool KnownProblemInner = false>
static inline void launch_index_kernel(IdxConfig& cfg) {
  auto& queue = getCurrentSYCLQueue();
  sycl_kernel_submit<
      index_kernel_impl<IdxConfig, TrivialOffCal, KnownProblemInner>>(
      cfg.global_size(), cfg.group_size(), queue, 0, cfg);
}

template <typename func_t, typename index_buf_type>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void small_index_kernel_impl(
    const func_t f,
    int64_t indices_size,
    int64_t group_num_tail,
    int64_t group_num,
    int64_t group_numel,
    int64_t group_numel_tail,
    int64_t wgroup_size,
    size_t num_non_indices,
    at::detail::Array<int64_t, XPU_MAX_TENSORINFO_DIMS> src_sizes,
    at::detail::Array<int64_t, XPU_MAX_TENSORINFO_DIMS> src_strides,
    int64_t src_strides0,
    size_t num_indices,
    at::detail::Array<int64_t, XPU_MAX_TENSORINFO_DIMS> sizes,
    at::detail::Array<int64_t, XPU_MAX_TENSORINFO_DIMS> strides,
    int64_t element_size_bytes,
    int64_t indice_size_bytes,
    char* out_data,
    char* in_data,
    at::detail::Array<index_buf_type, XPU_MAX_TENSORINFO_DIMS> index_ptrs) {
  auto item_id = syclext::this_work_item::get_nd_item<1>();
  auto local_id = item_id.get_local_id(0);
  auto group_id = item_id.get_group(0);
  int64_t* local_offset_ = (int64_t*)syclexp::get_work_group_scratch_memory();

  // construct a indices_size table on SLM
  for (int64_t local_index = local_id; local_index < indices_size;
       local_index += wgroup_size) {
    int64_t offset = 0;
    for (size_t i = 0; i < num_indices; i++) {
      // handle int32 index tensor according to the indice_size_bytes.
      // we didn't use template parametor to avoid too many kernels' creation
      // with numbers of input datatypes.
      if (indice_size_bytes == 4) {
        int32_t index =
            *(int32_t*)(index_ptrs[i] + local_index * indice_size_bytes);
        XPU_KERNEL_ASSERT_WORKAROUND(
            index >= -sizes[i] && index < sizes[i], "index out of bounds");
        if (index < 0) {
          index += sizes[i];
        }
        offset += index * strides[i];
      } else {
        int64_t index =
            *(int64_t*)(index_ptrs[i] + local_index * indice_size_bytes);
        XPU_KERNEL_ASSERT_WORKAROUND(
            index >= -sizes[i] && index < sizes[i], "index out of bounds");
        if (index < 0) {
          index += sizes[i];
        }
        offset += index * strides[i];
      }
    }
    local_offset_[local_index] = offset;
  }

  // calculate the number of workloads on each group
  auto group_linear_id = group_id * group_numel;
  auto group_numel_range = group_numel;
  if (group_num_tail && group_id >= group_num) {
    group_linear_id =
        group_num * group_numel + (group_id - group_num) * group_numel_tail;
    group_numel_range = group_numel_tail;
  }
  auto out_ptr = out_data;
  auto in_ptr = in_data;
  sycl::group_barrier(item_id.get_group());

  // compute the in/out/indices offsets and perform memory copy
  for (int64_t local_index = local_id; local_index < group_numel_range;
       local_index += wgroup_size) {
    auto linear_id = group_linear_id + local_index;
    auto out_offset = linear_id * element_size_bytes;
    auto src_linear_id = linear_id / indices_size;
    int64_t in_offset = 0;
    for (int i = num_non_indices - 1; i > 0; --i) {
      in_offset += (src_linear_id % src_sizes[i]) * src_strides[i];
      src_linear_id /= src_sizes[i];
    }
    in_offset += src_linear_id * src_strides0;

    auto offset = local_offset_[local_index % indices_size];
    f(out_ptr + out_offset, in_ptr + in_offset, offset);
  }
}

// SYCL suggests: it’s possible (and even desirable) to oversubscribe tasks to
// device;
constexpr int OVER_SUBSCRIBE_XECORE_FACTOR = 16;

template <typename func_t>
void small_index_kernel(
    TensorIteratorBase& iter,
    IntArrayRef index_size,
    IntArrayRef index_stride,
    IntArrayRef non_index_size,
    IntArrayRef non_index_stride,
    const func_t f) {
  using index_buf_type = char*;

  auto numel = iter.numel();
  auto indices_size = iter.tensor(2).size(-1);
  auto& queue = getCurrentSYCLQueue();
  int64_t max_group_num =
      at::xpu::getDeviceXeCoreCount() * OVER_SUBSCRIBE_XECORE_FACTOR;

  auto total_index_iter = numel / indices_size;
  max_group_num = std::min(int64_t(total_index_iter / 2), max_group_num);

  // process the tail
  auto group_index_iter =
      (total_index_iter + max_group_num - 1) / max_group_num;
  auto group_num_tail = group_index_iter * max_group_num - total_index_iter;
  auto group_num = max_group_num - group_num_tail;
  auto group_numel = group_index_iter * indices_size;
  auto group_numel_tail = (group_index_iter - 1) * indices_size;

  int64_t wgroup_size = at::xpu::getKernelMaxWorkGroupSize<
      small_index_kernel_impl<func_t, index_buf_type>>();
  wgroup_size = std::min(decltype(wgroup_size)(group_numel), wgroup_size);
  auto global_size = max_group_num * wgroup_size;

  size_t num_non_indices = non_index_size.size();
  at::detail::Array<int64_t, XPU_MAX_TENSORINFO_DIMS> src_sizes(0);
  at::detail::Array<int64_t, XPU_MAX_TENSORINFO_DIMS> src_strides(0);
  for (size_t i = 0; i < num_non_indices; ++i) {
    src_sizes[i] = non_index_size[i];
    src_strides[i] = non_index_stride[i];
  }
  auto src_strides0 = non_index_stride[0];

  size_t num_indices = index_size.size();
  at::detail::Array<int64_t, XPU_MAX_TENSORINFO_DIMS> sizes(0);
  at::detail::Array<int64_t, XPU_MAX_TENSORINFO_DIMS> strides(0);
  for (size_t i = 0; i < num_indices; i++) {
    sizes[i] = index_size[i];
    strides[i] = index_stride[i];
  }

  int64_t element_size_bytes = iter.tensor(1).element_size();
  int64_t indice_size_bytes = iter.tensor(2).element_size();

  auto out_data = (char*)iter.data_ptr(0);
  auto in_data = (char*)iter.data_ptr(1);
  at::detail::Array<index_buf_type, XPU_MAX_TENSORINFO_DIMS> index_ptrs;
  for (size_t i = 0; i < num_indices; i++) {
    index_ptrs[i] = (char*)iter.data_ptr(i + 2);
  }

  sycl_kernel_submit<small_index_kernel_impl<func_t, index_buf_type>, 1>(
      sycl::range<1>(global_size),
      sycl::range<1>(wgroup_size),
      queue,
      indices_size * sizeof(int64_t),
      f,
      indices_size,
      group_num_tail,
      group_num,
      group_numel,
      group_numel_tail,
      wgroup_size,
      num_non_indices,
      src_sizes,
      src_strides,
      src_strides0,
      num_indices,
      sizes,
      strides,
      element_size_bytes,
      indice_size_bytes,
      out_data,
      in_data,
      index_ptrs);
}

template <
    typename func_t,
    typename index_buf_type,
    typename OffsetCalculatorType>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void index_functor_kernel_impl(
    const func_t f,
    OffsetCalculatorType offset_calc,
    int64_t indice_size_bytes,
    char* out_data,
    char* in_data,
    size_t num_indices,
    at::detail::Array<index_buf_type, XPU_MAX_TENSORINFO_DIMS> index_ptrs,
    at::detail::Array<int64_t, XPU_MAX_TENSORINFO_DIMS> sizes,
    at::detail::Array<int64_t, XPU_MAX_TENSORINFO_DIMS> strides,
    int64_t numel) {
  auto item_id = syclext::this_work_item::get_nd_item<1>();
  auto linear_idx = item_id.get_global_linear_id();
  if (linear_idx >= static_cast<size_t>(numel)) {
    return;
  }
  auto offsets = offset_calc.get(linear_idx);
  auto out_ptr = out_data + offsets[0];
  auto in_ptr = in_data + offsets[1];
  int64_t offset = 0;
  // #pragma unroll
  for (size_t i = 0; i < num_indices; i++) {
    // handle int32 index tensor according to the indice_size_bytes.
    // we didn't use template parametor to avoid too many kernels' creation
    // with numbers of input datatypes.
    if (indice_size_bytes == 4) {
      int32_t index = *(int32_t*)(index_ptrs[i] + offsets[2]);
      XPU_KERNEL_ASSERT_WORKAROUND(
          index >= -sizes[i] && index < sizes[i], "index out of bounds");
      if (index < 0) {
        index += sizes[i];
      }
      offset += index * strides[i];
    } else {
      int64_t index = *(int64_t*)(index_ptrs[i] + offsets[2]);
      XPU_KERNEL_ASSERT_WORKAROUND(
          index >= -sizes[i] && index < sizes[i], "index out of bounds");
      if (index < 0) {
        index += sizes[i];
      }
      offset += index * strides[i];
    }
  }
  f(out_ptr, in_ptr, offset);
}

template <typename func_t>
void index_functor_kernel(
    TensorIteratorBase& iter,
    IntArrayRef index_size,
    IntArrayRef index_stride,
    const func_t f) {
  size_t num_indices = index_size.size();
  auto numel = iter.numel();
  at::detail::Array<int64_t, XPU_MAX_TENSORINFO_DIMS> sizes(0);
  at::detail::Array<int64_t, XPU_MAX_TENSORINFO_DIMS> strides(0);
  for (size_t i = 0; i < num_indices; i++) {
    sizes[i] = index_size[i];
    strides[i] = index_stride[i];
  }

  int64_t indice_size_bytes = iter.tensor(2).element_size();

  auto& queue = getCurrentSYCLQueue();
  auto out_data = (char*)iter.data_ptr(0);
  auto in_data = (char*)iter.data_ptr(1);
  using index_buf_type = decltype((char*)iter.data_ptr(0));
  at::detail::Array<index_buf_type, XPU_MAX_TENSORINFO_DIMS> index_ptrs;
  for (size_t i = 0; i < num_indices; i++) {
    index_ptrs[i] = (char*)iter.data_ptr(i + 2);
  }

  auto offset_calc = make_offset_calculator<3>(iter);
  using offset_calc_type = decltype(offset_calc);
  int64_t wgroup_size = at::xpu::getKernelMaxWorkGroupSize<
      index_functor_kernel_impl<func_t, index_buf_type, offset_calc_type>>();
  int64_t global_size = ((numel + wgroup_size - 1) / wgroup_size) * wgroup_size;
  sycl_kernel_submit<
      index_functor_kernel_impl<func_t, index_buf_type, offset_calc_type>,
      1>(
      sycl::range<1>(global_size),
      sycl::range<1>(wgroup_size),
      queue,
      0,
      f,
      offset_calc,
      indice_size_bytes,
      out_data,
      in_data,
      num_indices,
      index_ptrs,
      sizes,
      strides,
      numel);
}

template <typename func_t>
void _index_kernel(
    TensorIteratorBase& iter,
    IntArrayRef index_size,
    IntArrayRef index_stride,
    IntArrayRef non_index_size,
    IntArrayRef non_index_stride,
    const func_t f,
    const bool is_gather_like) {
  auto numel = iter.numel();

  if (numel == 0) {
    return;
  }

  size_t num_indices = index_size.size();
  TORCH_INTERNAL_ASSERT(num_indices == index_stride.size());
  TORCH_INTERNAL_ASSERT(
      num_indices == static_cast<size_t>(iter.ntensors()) - 2);
  TORCH_INTERNAL_ASSERT(num_indices <= XPU_MAX_TENSORINFO_DIMS);

  // the small_index_kernel is applied for last several
  // successive dims indexing of an input tensor Taking 3-dims tensor input
  // (input.shape=[x,y,z]) for example: input[:,:,idx] or input[:,idx1,idx2]
  // when input tensor satisfies the following conditions, the
  // small_index_kernel path will be selected: 1.there are common indices
  // such as input[:,:,idx] and input[:,idx1,idx2] instead of
  //   input[idx0,idx1,idx2], input[idx0,idx1,:], input[idx0,:,idx2],
  //   input[idx0,:,:], input[:,idx1,:]
  // 2.the common indices numel should larger than 2 times of the
  // getDeviceXeCoreCount (then we can get memory access benifit) 3.the
  // workloads in each group should larger than the maximum number of
  // workitem (ensure all the workitem activate) 4.the indices_table size
  // should satisfied the SLM limit condition

  // check whether the current case satisfying the condition 1
  // for 3-dims input:
  // Taking input[idx0,:,idx2] for example, the indices_sizes=[sz,1,sz]
  // While the satified case is input[:,idx1,idx2], indices_sizes=[1,sz,sz]
  bool small_index = !non_index_size.empty() && iter.tensor(1).dim() == 3 &&
      non_index_size.size() + index_size.size() == 3;
  auto indices_sizes = iter.tensor(2).sizes();
  for (size_t i = 1; i < iter.tensor(2).dim(); ++i) {
    if (indices_sizes[i - 1] > indices_sizes[i]) {
      small_index = false;
      break;
    }
  }
  if (small_index) {
    using index_buf_type = char*;

    int64_t max_group_num = at::xpu::getDeviceXeCoreCount();
    int64_t wgroup_size = at::xpu::getKernelMaxWorkGroupSize<
        small_index_kernel_impl<func_t, index_buf_type>>();
    auto indices_size = iter.tensor(2).size(-1);
    auto total_index_iter = numel / indices_size;
    auto local_index = numel / max_group_num;

    // the max_local_mem_size = 65536B (64KB)
    // TODO: Is this right?
    int64_t max_local_mem_size = at::xpu::getDeviceLocalMemSize();
    auto indice_table_size = indices_size * sizeof(int64_t);

    // check whether the current case satisfying conditions 2,3,4
    small_index =
        (total_index_iter > 2 * max_group_num && local_index > wgroup_size &&
         indice_table_size < max_local_mem_size * 0.5);
    if (small_index) {
      small_index_kernel<func_t>(
          iter, index_size, index_stride, non_index_size, non_index_stride, f);
      return;
    }
  }

  if (!iter.can_use_32bit_indexing()) {
    for (auto& sub_iter : iter.with_32bit_indexing()) {
      _index_kernel(
          sub_iter,
          index_size,
          index_stride,
          IntArrayRef{},
          IntArrayRef{},
          f,
          is_gather_like);
    }
    return;
  }
  char* const out_ptr = static_cast<char*>(iter.data_ptr(0));
  char* const in_ptr = static_cast<char*>(iter.data_ptr(1));

  if (is_gather_like && num_indices == 1) {
    const size_t element_size = iter.element_size(0);
    constexpr size_t alignment = 16;
    if (at::native::xpu::fast_gather_kernel_eligible<alignment>(
            iter, out_ptr, in_ptr, index_stride[0], element_size)) {
      auto slice_size = iter.shape()[0] * element_size;
      auto num_ind = iter.shape()[1];
      auto ind_dim_size = index_size[0];
      auto inp_stride_bytes = index_stride[0];
      auto out_stride_bytes = iter.strides(0)[1];
      if (iter.numel() == 0)
        return;
      at::native::xpu::vectorized_gather_kernel_launch<alignment, int64_t>(
          out_ptr,
          in_ptr,
          (int64_t*)iter.data_ptr(2),
          num_ind,
          slice_size,
          ind_dim_size,
          inp_stride_bytes,
          out_stride_bytes,
          /*allow_neg_indices*/ true);
      return;
    }
  }
  index_functor_kernel<func_t>(iter, index_size, index_stride, f);
}

template <typename scalar_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<2>))
void index_put_deterministic_kernel_impl(
    int64_t* sorted_indices,
    int64_t* indices,
    const scalar_t* value,
    scalar_t* self,
    int64_t stride,
    int64_t stride_before,
    int64_t v_stride_before,
    BatchKernelConfig cfg) {
  auto item = syclext::this_work_item::get_nd_item<2>();
  auto id = cfg.get_item_desc(item);

  if (id.glb_batch >= cfg.problem_batch_ || id.glb_problem >= cfg.problem_)
    return;

  int64_t idx = sorted_indices[id.glb_batch];
  if (id.glb_batch != cfg.problem_batch_ - 1 &&
      idx == sorted_indices[id.glb_batch + 1])
    return;

  int64_t pi_ = id.glb_problem;
  int64_t si_ = pi_ % stride;
  int64_t bi_ = pi_ / stride;
  int64_t s_gid = si_ + idx * stride + bi_ * stride_before;
  int64_t v_stride = si_ + bi_ * v_stride_before;
  // For non-accumulate just write the last value to ensure deterministic
  // output.
  self[s_gid] = c10::load(&value[indices[id.glb_batch] * stride + v_stride]);
}

template <typename scalar_t, typename accscalar_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<2>))
void index_put_deterministic_accumulate_kernel_impl(
    int64_t* sorted_indices,
    int64_t* indices,
    const scalar_t* value,
    scalar_t* self,
    int64_t stride,
    int64_t stride_before,
    int64_t v_stride_before,
    BatchKernelConfig cfg) {
  auto item = syclext::this_work_item::get_nd_item<2>();
  auto id = cfg.get_item_desc(item);

  if (id.glb_batch >= cfg.problem_batch_ || id.glb_problem >= cfg.problem_)
    return;

  int64_t idx = sorted_indices[id.glb_batch];
  if (id.glb_batch != 0 && idx == sorted_indices[id.glb_batch - 1])
    return;

  int64_t pi_ = id.glb_problem;
  int64_t si_ = pi_ % stride;
  int64_t bi_ = pi_ / stride;
  int64_t s_gid = si_ + idx * stride + bi_ * stride_before;
  int64_t v_stride = si_ + bi_ * v_stride_before;

  accscalar_t acc;
  acc = c10::load(&self[s_gid]);

  for (int64_t inner_idx = id.glb_batch;
       inner_idx < cfg.problem_batch_ && sorted_indices[inner_idx] == idx;
       inner_idx++) {
    int64_t idx_orig = indices[inner_idx];
    int64_t v_gid = idx_orig * stride + v_stride;
    acc += (accscalar_t)c10::load(&value[v_gid]);
  }

  self[s_gid] = acc;
}

template <typename scalar_t, typename accscalar_t>
void launch_index_put_deterministic_kernel(
    int64_t* sorted_indices,
    int64_t* indices,
    const scalar_t* value,
    scalar_t* self,
    int64_t numel,
    int64_t stride,
    int64_t stride_before,
    int64_t outer_dim,
    bool accumulate) {
  if (outer_dim * stride == 0 || numel == 0) {
    return;
  }
  int64_t v_stride_before = numel * stride;
  if (accumulate) {
    auto cfg = BatchKernelConfig::make_config<
        index_put_deterministic_accumulate_kernel_impl<scalar_t, accscalar_t>>(
        /* num of indices */ numel,
        /* num of elements to put per indices */ outer_dim * stride,
        1,
        numel,
        true,
        {BatchKernelConfig::Policy::pSegment,
         BatchKernelConfig::Policy::pAggressiveSplit});

    sycl_kernel_submit<
        index_put_deterministic_accumulate_kernel_impl<scalar_t, accscalar_t>>(
        cfg.global_size(),
        cfg.group_size(),
        getCurrentSYCLQueue(),
        0,
        sorted_indices,
        indices,
        value,
        self,
        stride,
        stride_before,
        v_stride_before,
        cfg);
  } else {
    auto cfg = BatchKernelConfig::make_config<
        index_put_deterministic_kernel_impl<scalar_t>>(
        /* num of indices */ numel,
        /* num of elements to put per indices */ outer_dim * stride,
        1,
        numel,
        true,
        {BatchKernelConfig::Policy::pSegment,
         BatchKernelConfig::Policy::pAggressiveSplit});

    sycl_kernel_submit<index_put_deterministic_kernel_impl<scalar_t>>(
        cfg.global_size(),
        cfg.group_size(),
        getCurrentSYCLQueue(),
        0,
        sorted_indices,
        indices,
        value,
        self,
        stride,
        stride_before,
        v_stride_before,
        cfg);
  }
}

template <int vt, typename func_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void index_elementwise_kernel_impl(const int64_t N, const func_t f) {
  auto item = syclext::this_work_item::get_nd_item<1>();
  int wg_sz = item.get_local_range(0);
  auto tid = item.get_local_id(0);
  auto nv = wg_sz * vt;
  auto idx = nv * item.get_group(0) + tid;
#pragma unroll
  for (int i = 0; i < vt; i++) {
    if (idx < N) {
      f(idx);
      idx += wg_sz;
    }
  }
}

template <int vt, typename func_t>
static void launch_index_group_stride_kernel(const int64_t N, const func_t& f) {
  TORCH_INTERNAL_ASSERT(N >= 0 && N <= std::numeric_limits<int32_t>::max());
  if (N == 0) {
    return;
  }
  int wg_sz = at::xpu::getDeviceMaxSubGroupSize() *
      at::xpu::getDeviceEUCountPerXeCore();
  int num_wg = (N + wg_sz * vt - 1) / (wg_sz * vt);
  sycl_kernel_submit<index_elementwise_kernel_impl<vt, func_t>, 1>(
      wg_sz * num_wg, wg_sz, getCurrentSYCLQueue(), 0, N, f);
}

#define TAKE_PUT_UNROLL_SZIE 4

template <int vt, typename func_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void take_put_kernel_impl(const int64_t N, const func_t f) {
  auto item = syclext::this_work_item::get_nd_item<1>();
  const auto tid = item.get_local_id(0);
  const auto nt = item.get_local_range(0);
  const auto nv = nt * vt;
  auto idx = nv * item.get_group(0) + tid;
#pragma unroll
  for (int i = 0; i < vt; i++) {
    if (idx < N) {
      f(idx);
      idx += nt;
    }
  }
}
} // namespace at::native::xpu
