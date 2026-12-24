#pragma once

#include <ATen/core/Tensor.h>
#include <ATen/native/xpu/sycl/IntegerDivider.h>
#include <ATen/native/xpu/sycl/MemoryAccessUtils.h>
#include <ATen/xpu/XPUContext.h>
#include <comm/SYCLContext.h>
#include <sycl/ext/oneapi/weak_object.hpp>

#include <algorithm>
#include <mutex>
#include <vector>

namespace at::native::xpu::avg_pool_backward {

#ifdef __SYCL_DEVICE_ONLY__
using BlockCoord = int __attribute__((ext_vector_type(2)));
using BlockU16 = uint16_t __attribute__((ext_vector_type(16)));
using BlockU32 = uint32_t __attribute__((ext_vector_type(8)));
extern "C" SYCL_EXTERNAL BlockU16
__builtin_IB_subgroup_block_read_flat_u16_m16k16v1(
    intptr_t,
    int,
    int,
    int,
    BlockCoord);
extern "C" SYCL_EXTERNAL BlockU32
__builtin_IB_subgroup_block_read_flat_transform_u16_k16(
    intptr_t,
    int,
    int,
    int,
    BlockCoord);
#endif

template <bool Transform, typename scalar_t>
inline auto load_mixed_tile(
    const scalar_t* base,
    int channels,
    int pixels,
    int channel,
    int pixel) {
  using Result = memory::aligned_vector<
      std::conditional_t<Transform, uint32_t, scalar_t>,
      Transform ? 8 : 16>;
#ifdef __SYCL_DEVICE_ONLY__
  const auto address = reinterpret_cast<intptr_t>(base);
  const int width = channels * sizeof(scalar_t) - 1;
  const BlockCoord coord{channel, pixel};
  if constexpr (Transform) {
    return sycl::bit_cast<Result>(
        __builtin_IB_subgroup_block_read_flat_transform_u16_k16(
            address, width, pixels - 1, width, coord));
  } else {
    return sycl::bit_cast<Result>(
        __builtin_IB_subgroup_block_read_flat_u16_m16k16v1(
            address, width, pixels - 1, width, coord));
  }
#else
  return Result{};
#endif
}

template <auto* Kernel, size_t WorkGroupSize, size_t LocalBytes>
static bool can_launch_block(const sycl::queue& queue) {
  struct Entry {
    syclext::weak_object<sycl::context> context;
    sycl::device device;
    bool supported;
  };
  static std::mutex mutex;
  static std::vector<Entry> cache;
  const auto context = queue.get_context();
  const auto device = queue.get_device();
  const std::lock_guard lock(mutex);
  for (const auto& entry : cache) {
    if (entry.device == device && entry.context.try_lock() == context) {
      return entry.supported;
    }
  }
  std::erase_if(
      cache, [](const Entry& entry) { return entry.context.expired(); });
  const auto* props = at::xpu::getDeviceProperties(at::xpu::current_device());
  const auto& sizes = props->sub_group_sizes;
  const auto id = syclexp::get_kernel_id<Kernel>();
  constexpr auto state = sycl::bundle_state::executable;
  bool supported = LocalBytes <= props->local_mem_size &&
      std::find(sizes.begin(), sizes.end(), 16) != sizes.end() &&
      sycl::has_kernel_bundle<state>(context, {device}, {id});
  if (supported) {
    supported = syclexp::get_kernel_info<
                    Kernel,
                    sycl::info::kernel_device_specific::work_group_size>(
                    context, device) >= WorkGroupSize;
  }
  cache.push_back({context, device, supported});
  return supported;
}

template <typename scalar_t, int W, int S, int Rows = 4, int Channels = 64>
struct AvgPoolMixedBlockTile {
  const scalar_t* src;
  scalar_t* dst;
  int C;
  at::detail::IntDivider<uint32_t> dc, dy;
  uint32_t* tile;
  static constexpr int OH = W / S;
  static constexpr int InputRows = Rows / S + (S == 1 ? 2 : 1);
  static constexpr int InputSize = (InputRows * OH + 15) / 16 * 16;
  static constexpr int Plane = Rows * W / 2 + 1;
  void operator()(sycl::nd_item<1> it) const {
    const int lid = it.get_local_linear_id(), g = it.get_group_linear_id();
    const int row = dc.div(g), cb = (g - row * dc.divisor) * Channels;
    const int n = dy.div(row), y0 = (row - n * dy.divisor) * Rows;
    const int sy0 = y0 / S - (S == 1 ? 1 : 0);
    using Term = std::conditional_t<S == 1, scalar_t, uint32_t>;
    Term normalized[S == 1 ? InputSize : InputSize / 2];
#pragma unroll
    for (int b = 0; b < InputSize / 16; ++b) {
      const auto input = load_mixed_tile<S == 2>(
          src + n * OH * OH * C,
          C,
          OH * OH,
          cb + lid / 16 * 16,
          sy0 * OH + b * 16);
      if constexpr (S == 1) {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          const int sy = sy0 + (b * 16 + j) / OH, sx = (b * 16 + j) % OH;
          const int d = (sy == 0 || sy == OH - 1 ? 2 : 3) *
              (sx == 0 || sx == OH - 1 ? 2 : 3);
          const float inv = d == 4 ? .25f : d == 6 ? 1.f / 6.f : 1.f / 9.f;
          normalized[b * 16 + j] = sy >= 0 && sy < OH
              ? scalar_t(float(input[j]) * inv)
              : scalar_t(0);
        }
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          auto pair =
              sycl::bit_cast<memory::aligned_vector<scalar_t, 2>>(input[j]);
#pragma unroll
          for (int q = 0; q < 2; ++q)
            pair[q] = sy0 * OH + b * 16 + j * 2 + q < OH * OH
                ? scalar_t(float(pair[q]) * (1.f / 9.f))
                : scalar_t(0);
          normalized[b * 8 + j] = sycl::bit_cast<uint32_t>(pair);
        }
      }
    }
    auto value = [&](int index) {
      if constexpr (S == 1)
        return float(normalized[index]);
      else
        return float(sycl::bit_cast<memory::aligned_vector<scalar_t, 2>>(
            normalized[index / 2])[index % 2]);
    };
#pragma unroll
    for (int y = 0; y < Rows; ++y) {
#pragma unroll
      for (int x = 0; x < W; x += 2) {
        memory::aligned_vector<scalar_t, 2> result;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          float sum = 0;
          if constexpr (S == 1) {
#pragma unroll
            for (int dy = 0; dy < 3; ++dy) {
              const int center = (y + dy) * W + x + j;
              if (x + j > 0)
                sum += value(center - 1);
              sum += value(center);
              if (x + j + 1 < W)
                sum += value(center + 1);
            }
          } else {
            const int sy = y / 2, sx = (x + j) / 2;
            sum = value(sy * OH + sx);
            if (j && sx + 1 < OH)
              sum += value(sy * OH + sx + 1);
            if (y % 2) {
              sum += value((sy + 1) * OH + sx);
              if (j && sx + 1 < OH)
                sum += value((sy + 1) * OH + sx + 1);
            }
          }
          result[j] = scalar_t(sum);
        }
        tile[lid * Plane + (y * W + x) / 2] = sycl::bit_cast<uint32_t>(result);
      }
    }
    if constexpr (S == 1)
      sycl::group_barrier(it.get_group());
    else
      sycl::group_barrier(it.get_sub_group());
    constexpr int StoreThreads = S == 1 ? Channels : 16;
    const int lane = S == 1 ? lid : lid % 16;
    const int channel_base = S == 1 ? 0 : lid / 16 * 16;
    if constexpr (Rows == W) {
      for (int i = lane; i < StoreThreads * W * W / 8; i += StoreThreads) {
        const int pos = i * 4;
        memory::aligned_vector<uint32_t, 4> packed;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          packed[j] = tile
              [(channel_base + (pos + j) / (W * W / 2)) * Plane +
               (pos + j) % (W * W / 2)];
        *reinterpret_cast<decltype(packed)*>(
            dst + (n * C + cb + channel_base) * W * W + pos * 2) = packed;
      }
      return;
    }
    constexpr int Pack = Rows * W % 8 == 0 ? 4 : 2;
    constexpr int Vectors = Rows * W / (2 * Pack);
    for (int i = lane; i < StoreThreads * Vectors; i += StoreThreads) {
      const int ch = channel_base + i / Vectors, pos = i % Vectors * (2 * Pack);
      if (cb + ch < C && y0 * W + pos < W * W) {
        memory::aligned_vector<uint32_t, Pack> packed;
#pragma unroll
        for (int j = 0; j < Pack; ++j)
          packed[j] = tile[ch * Plane + pos / 2 + j];
        *reinterpret_cast<decltype(packed)*>(
            dst + (n * C + cb + ch) * W * W + y0 * W + pos) = packed;
      }
    }
  }
};

template <typename scalar_t, int W, int S, int Rows, int Channels>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::sub_group_size<16>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void avg_pool_mixed_block_kernel(
    const scalar_t* src,
    scalar_t* dst,
    int channels,
    at::detail::IntDivider<uint32_t> channel_tiles,
    at::detail::IntDivider<uint32_t> row_tiles) {
  auto* tile = static_cast<uint32_t*>(syclexp::get_work_group_scratch_memory());
  AvgPoolMixedBlockTile<scalar_t, W, S, Rows, Channels>{
      src, dst, channels, channel_tiles, row_tiles, tile}(
      syclext::this_work_item::get_nd_item<1>());
}

template <typename scalar_t, int W, int S>
static bool mixed_block_launch(const Tensor& go, const Tensor& out) {
  constexpr int strip_elements = S == 1 ? 128 : 224;
  constexpr int Rows = W * W < 256 ? W : (W * 4 <= strip_elements ? 4 : 2);
  constexpr int Channels = S == 1 || Rows == W ? 32 : 64;
  using Kernel = AvgPoolMixedBlockTile<scalar_t, W, S, Rows, Channels>;
  constexpr auto kptr =
      avg_pool_mixed_block_kernel<scalar_t, W, S, Rows, Channels>;
  auto& queue = at::xpu::getCurrentXPUStream().queue();
  constexpr size_t local_bytes = Channels * Kernel::Plane * sizeof(uint32_t);
  if (!can_launch_block<kptr, Channels, local_bytes>(queue)) {
    return false;
  }
  const int C = out.size(1), ct = (C + Channels - 1) / Channels,
            yt = (W + Rows - 1) / Rows;
  const int groups = out.size(0) * ct * yt;
  sycl_kernel_submit<kptr>(
      groups * Channels,
      Channels,
      queue,
      local_bytes,
      static_cast<const scalar_t*>(go.const_data_ptr()),
      static_cast<scalar_t*>(out.mutable_data_ptr()),
      C,
      at::detail::IntDivider<uint32_t>(ct),
      at::detail::IntDivider<uint32_t>(yt));
  return true;
}

template <typename scalar_t>
struct AvgPoolPlanarTile7 {
  const scalar_t* src;
  scalar_t* dst;
  int pairs;
  uint32_t* tile;
  template <int Part>
  void compute(sycl::nd_item<1> it) const {
    const int lane = it.get_local_linear_id() % 16;
    const int row = it.get_group_linear_id() * 16 + lane;
    using Words = memory::aligned_vector<uint32_t, 4>;
    constexpr int first = Part * 49 / 4 * 4;
    uint32_t words[52];
#pragma unroll
    for (int offset = 0; offset < 52; offset += 4) {
      Words loaded{};
      if (row < pairs / 4) {
        loaded = *reinterpret_cast<const Words*>(
            reinterpret_cast<const uint32_t*>(src) + row * 196 + first +
            offset);
      }
#pragma unroll
      for (int component = 0; component < 4; ++component)
        words[offset + component] = loaded[component];
    }
    scalar_t normalized[98];
#pragma unroll
    for (int p = 0; p < 49; ++p) {
      auto input = sycl::bit_cast<memory::aligned_vector<scalar_t, 2>>(
          words[p + Part * 49 % 4]);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int pos = (p * 2 + j) % 49, y = pos / 7, x = pos % 7;
        const int d = (y == 0 || y == 6 ? 2 : 3) * (x == 0 || x == 6 ? 2 : 3);
        normalized[p * 2 + j] = scalar_t(
            float(input[j]) *
            (d == 4       ? .25f
                 : d == 6 ? 1.f / 6.f
                          : 1.f / 9.f));
      }
    }
#pragma unroll
    for (int p = 0; p < 49; ++p) {
      memory::aligned_vector<scalar_t, 2> result;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int index = p * 2 + j, pos = index % 49, y = pos / 7, x = pos % 7;
        float sum = 0.f;
#pragma unroll
        for (int dy = -1; dy <= 1; ++dy) {
          if (y + dy >= 0 && y + dy < 7) {
            const int center = index + dy * 7;
            if (x > 0)
              sum += float(normalized[center - 1]);
            sum += float(normalized[center]);
            if (x < 6)
              sum += float(normalized[center + 1]);
          }
        }
        result[j] = scalar_t(sum);
      }
      tile[(lane * 4 + Part) * 51 + p] = sycl::bit_cast<uint32_t>(result);
    }
  }
  void operator()(sycl::nd_item<1> it) const {
    const int lid = it.get_local_linear_id(),
              base = it.get_group_linear_id() * 64;
    switch (lid / 16) {
      case 0:
        compute<0>(it);
        break;
      case 1:
        compute<1>(it);
        break;
      case 2:
        compute<2>(it);
        break;
      case 3:
        compute<3>(it);
        break;
    }
    sycl::group_barrier(it.get_group());
    for (int i = lid; i < 64 * 49 / 4; i += 64) {
      const int pos = i * 4;
      if (base * 49 + pos < pairs * 49) {
        memory::aligned_vector<uint32_t, 4> out;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          out[j] = tile[(pos + j) / 49 * 51 + (pos + j) % 49];
        *reinterpret_cast<decltype(out)*>(
            reinterpret_cast<uint32_t*>(dst) + base * 49 + pos) = out;
      }
    }
  }
};

template <typename scalar_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::sub_group_size<16>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void avg_pool_planar_tile7_kernel(
    const scalar_t* src,
    scalar_t* dst,
    int pairs) {
  auto* tile = static_cast<uint32_t*>(syclexp::get_work_group_scratch_memory());
  AvgPoolPlanarTile7<scalar_t>{
      src, dst, pairs, tile}(syclext::this_work_item::get_nd_item<1>());
}

template <typename scalar_t>
static bool planar_tile7_launch(const Tensor& go, const Tensor& out) {
  constexpr auto kptr = avg_pool_planar_tile7_kernel<scalar_t>;
  auto& queue = at::xpu::getCurrentXPUStream().queue();
  constexpr size_t local_bytes = 64 * 51 * sizeof(uint32_t);
  if (!can_launch_block<kptr, 64, local_bytes>(queue)) {
    return false;
  }
  const int pairs = out.numel() / 98;
  sycl_kernel_submit<kptr>(
      (pairs + 63) / 64 * 64,
      64,
      queue,
      local_bytes,
      static_cast<const scalar_t*>(go.const_data_ptr()),
      static_cast<scalar_t*>(out.mutable_data_ptr()),
      pairs);
  return true;
}

static bool try_planar_tile7(const Tensor& go, const Tensor& out) {
  if (out.size(2) != 7 || out.size(3) != 7 || (out.size(0) * out.size(1)) % 8) {
    return false;
  }
  return go.scalar_type() == kHalf
      ? planar_tile7_launch<sycl::half>(go, out)
      : planar_tile7_launch<c10::BFloat16>(go, out);
}

template <typename scalar_t>
static bool dispatch_mixed_block(
    const Tensor& go,
    const Tensor& out,
    int stride) {
  switch (out.size(3)) {
    case 14:
      return stride == 1 ? mixed_block_launch<scalar_t, 14, 1>(go, out)
                         : mixed_block_launch<scalar_t, 14, 2>(go, out);
    case 16:
      return stride == 2 && mixed_block_launch<scalar_t, 16, 2>(go, out);
    case 28:
      return stride == 1 ? mixed_block_launch<scalar_t, 28, 1>(go, out)
                         : mixed_block_launch<scalar_t, 28, 2>(go, out);
    case 32:
      return stride == 2 && mixed_block_launch<scalar_t, 32, 2>(go, out);
    case 56:
      return stride == 1 ? mixed_block_launch<scalar_t, 56, 1>(go, out)
                         : mixed_block_launch<scalar_t, 56, 2>(go, out);
    case 64:
      return stride == 2 && mixed_block_launch<scalar_t, 64, 2>(go, out);
    default:
      return false;
  }
}

static constexpr bool mixed_block_pitch_supported(int64_t pitch_bytes) {
  return pitch_bytes < (int64_t{1} << 24);
}

static_assert(mixed_block_pitch_supported((1 << 24) - 64));
static_assert(!mixed_block_pitch_supported(1 << 24));
static_assert(!mixed_block_pitch_supported((1 << 24) + 64));

static bool try_mixed_block(const Tensor& go, const Tensor& out, int stride) {
  if (!mixed_block_pitch_supported(go.size(1) * go.element_size()) ||
      out.size(2) != out.size(3) ||
      reinterpret_cast<uintptr_t>(go.const_data_ptr()) % 64 ||
      !at::xpu::getDeviceProperties(go.get_device())
           ->has_subgroup_2d_block_io) {
    return false;
  }
  return go.scalar_type() == kHalf
      ? dispatch_mixed_block<sycl::half>(go, out, stride)
      : dispatch_mixed_block<c10::BFloat16>(go, out, stride);
}

} // namespace at::native::xpu::avg_pool_backward