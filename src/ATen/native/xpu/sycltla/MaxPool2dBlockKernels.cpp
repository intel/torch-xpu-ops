#include <ATen/native/xpu/sycl/MaxPool2dForwardTile.h>
#include <ATen/native/xpu/sycltla/MaxPool2dBlockKernels.h>
#include <ATen/ops/empty.h>
#include <sycl/ext/oneapi/weak_object.hpp>
#include <algorithm>
#include <optional>

#define CUTLASS_SYCL_BUILTIN_ENABLE
// Keep dependency-header diagnostics separate from kernel diagnostics.
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-local-typedef"
#endif
#include <cute/tensor.hpp>

#include <cute/algorithm/reorder.hpp>
#include <cute/atom/copy_traits_xe_2d.hpp>
#ifdef __clang__
#pragma clang diagnostic pop
#endif

namespace at::native::xpu::max_pool_optimized {

static constexpr bool block_surface(
    int64_t bytes,
    int64_t rows,
    int64_t pitch) {
  constexpr int64_t limit = 1 << 24;
  return bytes >= 64 && bytes <= pitch && pitch <= limit && pitch % 16 == 0 &&
      rows > 0 && rows <= limit;
}

static constexpr bool gradient_surfaces(
    int64_t channels,
    int64_t width,
    int64_t pixels,
    int64_t pitch,
    int64_t batches) {
  return channels % 32 == 0 && width >= 2 &&
      block_surface(channels * 2, pixels, pitch) &&
      (batches == 1 || pixels * pitch % 64 == 0) &&
      block_surface(channels * 2, (width + 1) / 2, channels * 4);
}

static bool aligned_base(const Tensor& tensor) {
  return reinterpret_cast<uintptr_t>(tensor.const_data_ptr()) % 64 == 0;
}

template <typename Kernel, int GroupSize, int SubgroupSize = 16>
static bool has_block_image(const sycl::queue& queue) {
  struct Entry {
    sycl::ext::oneapi::weak_object<sycl::context> context;
    sycl::device device;
    bool supported;
  };
  static thread_local std::optional<Entry> last;
  auto context = queue.get_context();
  auto device = queue.get_device();
  if (last && last->device == device && last->context.try_lock() == context)
    return last->supported;
  auto sizes = device.get_info<sycl::info::device::sub_group_sizes>();
  constexpr auto state = sycl::bundle_state::executable;
  auto id = sycl::get_kernel_id<Kernel>();
  bool supported =
      std::find(sizes.begin(), sizes.end(), SubgroupSize) != sizes.end() &&
      sycl::has_kernel_bundle<state>(context, {device}, {id});
  if (supported) {
    auto kernel =
        sycl::get_kernel_bundle<state>(context, {device}, {id}).get_kernel(id);
    supported = kernel.template get_info<
                    sycl::info::kernel_device_specific::work_group_size>(
                    device) >= GroupSize;
  }
  last.emplace(Entry{context, device, supported});
  return supported;
}

struct BlockRowLoad {
  template <int Columns>
  static void load(
      const uint32_t* row,
      int channels,
      int width,
      int channel,
      int column,
      memory::aligned_vector<uint32_t, Columns>& raw) {
    using Copy = std::conditional_t<
        Columns == 4,
        cute::XE_2D_U32x4x16_LD_N,
        cute::XE_2D_U32x8x16_LD_N>;
    Copy::copy(
        row,
        channels * 2,
        width,
        channels * 2,
        cute::intel::coord_t{channel / 2, column},
        raw.val);
  }
};

template <int K, int S, int P>
static bool launch_block_forward(
    const Tensor& x,
    const Tensor& v,
    const Tensor& idx) {
  if (!has_block_image<ForwardTile<K, S, P, BlockRowLoad>, 128>(
          at::xpu::getCurrentSYCLQueue()))
    return false;
  forward_tile_launch<K, S, P, BlockRowLoad>(x, v, idx);
  return true;
}

bool try_block_forward(
    const Tensor& x,
    const Tensor& v,
    const Tensor& idx,
    int kernel,
    int stride,
    int padding) {
  const int64_t channels = x.size(1), width = x.size(3);
  if (!at::xpu::getDeviceProperties(x.get_device())->has_subgroup_2d_block_io ||
      !aligned_base(x) || channels % 32 ||
      !block_surface(channels * 2, width, channels * 2))
    return false;
  if (stride == 1)
    return launch_block_forward<3, 1, 1>(x, v, idx);
  if (kernel == 2)
    return launch_block_forward<2, 2, 0>(x, v, idx);
  if (padding == 0)
    return launch_block_forward<3, 2, 0>(x, v, idx);
  return launch_block_forward<3, 2, 1>(x, v, idx);
}

template <typename scalar_t>
struct BackwardNonoverlap {
  const uint64_t* idx;
  const uint32_t* go;
  uint32_t* gi;
  int H, W, OH, OW, C, CS, CT, XT, count;
  at::detail::IntDivider<uint32_t> dc, dx, dy;
  [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
    const int id = it.get_group_linear_id();
    const int q = dc.div(id), cb = (id - q * CT) * 32;
    const int r = dx.div(q), px = (q - r * XT) * 4;
    const int n = dy.div(r), ph = r - n * OH, HW = OH * OW,
              pbase = ph * OW + px;
    uint32_t indices[4][2];
#pragma unroll
    for (int parity = 0; parity < 2; ++parity) {
      memory::aligned_vector<uint32_t, 8> raw;
      cute::XE_2D_U32x16x8_LD_T::copy(
          idx + int64_t(n) * C * HW,
          HW * 16,
          C / 2,
          HW * 16,
          cute::intel::coord_t{(pbase + parity * HW) * 2, cb / 2},
          raw.val);
#pragma unroll
      for (int j = 0; j < 4; ++j)
        indices[j][parity] = raw[2 * j + 1] == 0 ? raw[2 * j] : UINT_MAX;
    }
    memory::aligned_vector<uint32_t, 4> values;
    cute::XE_2D_U32x4x16_LD_N::copy(
        go + int64_t(n) * HW * (CS / 2),
        C * 2,
        HW,
        CS * 2,
        cute::intel::coord_t{cb / 2, pbase},
        values.val);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      auto v = sycl::bit_cast<memory::aligned_vector<scalar_t, 2>>(values[j]);
#pragma unroll
      for (int c = 0; c < 2; ++c)
        v[c] = scalar_t(float(v[c]) + 0.f);
      values[j] = sycl::bit_cast<uint32_t>(v);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int w = 0; w < 2; ++w) {
        memory::aligned_vector<uint32_t, 4> packed;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int target = (ph * 2 + h) * W + (px + j) * 2 + w;
          const uint32_t mask = (indices[j][0] == target ? 0xffffu : 0u) |
              (indices[j][1] == target ? 0xffff0000u : 0u);
          packed[j] = values[j] & mask;
        }
        cute::XE_2D_U32x4x16_ST_N::copy(
            gi + ((n * H + ph * 2 + h) * W + w) * (C / 2),
            C * 2,
            OW,
            C * 4,
            cute::intel::coord_t{cb / 2, px},
            packed.val);
      }
    }
  }
};
template <typename scalar_t>
void nonoverlap_launch(
    const Tensor& x,
    const Tensor& v,
    const Tensor& idx,
    const Tensor& out) {
  const int C = x.size(1), CT = (C + 31) / 32, XT = (v.size(3) + 3) / 4,
            count = x.size(0) * v.size(2) * CT * XT;
  c10::xpu::getCurrentXPUStream()
      .queue()
      .parallel_for<BackwardNonoverlap<scalar_t>>(
          sycl::nd_range<1>(int64_t(count) * 16, 16),
          BackwardNonoverlap<scalar_t>{
              reinterpret_cast<const uint64_t*>(idx.data_ptr()),
              reinterpret_cast<const uint32_t*>(v.data_ptr()),
              reinterpret_cast<uint32_t*>(out.data_ptr()),
              int(x.size(2)),
              int(x.size(3)),
              int(v.size(2)),
              int(v.size(3)),
              C,
              int(v.stride(3)),
              CT,
              XT,
              count,
              at::detail::IntDivider<uint32_t>(CT),
              at::detail::IntDivider<uint32_t>(XT),
              at::detail::IntDivider<uint32_t>(v.size(2))});
}
template <typename scalar_t, int K, int P, bool WholeRow = false>
struct BackwardTile {
  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<16>};
  }
  static constexpr int tiles = WholeRow ? 9 : 7;
  static_assert(!WholeRow || (K == 3 && P == 0));
  const uint64_t* idx;
  const uint32_t* go;
  uint32_t* gi;
  int H, W, OH, OW, C, CS, CT, XT;
  at::detail::IntDivider<uint32_t> dc;
  void operator()(sycl::nd_item<3> it) const {
    const int id =
        it.get_group(2) * 8 + it.get_sub_group().get_group_linear_id();
    if (id >= CT * XT)
      return;
    const int q = WholeRow ? 0 : dc.div(id);
    const int cb = (id - q * CT) * 32, px = q * tiles;
    const int width = WholeRow ? 17 : W;
    const int pooled_width = WholeRow ? 8 : OW;
    const int n = it.get_group(0), yb = it.get_group(1);
    const int HW = OH * pooled_width;
    constexpr int D = K == 3 && P == 0 ? -1 : 0;
    using IndexCopy = cute::XE_LOAD_2D_TRANSPOSE<32, WholeRow ? 32 : 16, 8>;
    auto index_source = cute::make_tensor(
        cute::make_gmem_ptr(
            reinterpret_cast<const uint32_t*>(idx + int64_t(n) * C * HW)),
        cute::make_layout(
            cute::make_shape(HW * (WholeRow ? 2 : 4), C / (WholeRow ? 1 : 2)),
            cute::make_stride(cute::_1{}, HW * (WholeRow ? 2 : 4))));
    cute::Copy_Traits<
        IndexCopy,
        cute::_0,
        cute::_1,
        uint32_t,
        cute::Stride<cute::_0, cute::_0>>
        index_copy(index_source);
    // Explicit initialization avoids copying zero arrays from constant memory.
    float overlap[tiles][2];
    scalar_t partial[4][tiles][2];
#pragma unroll
    for (int pp = 0; pp < tiles; ++pp) {
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        overlap[pp][c] = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k)
          partial[k][pp][c] = scalar_t(0);
      }
    }
#pragma unroll
    for (int hh = 0; hh < (K == 2 ? 1 : 2); ++hh) {
      const int ph = yb + D + hh;
      if (ph >= 0 && ph < OH) {
        const int pw = px + D, pbase = ph * pooled_width + pw;
        uint16_t indices[tiles + 1][2];
        uint32_t values[tiles + 1];
        if constexpr (WholeRow) {
          // One source row supplies nine input pairs with an invalid halo.
          values[0] = values[9] = 0;
#pragma unroll
          for (int c = 0; c < 2; ++c)
            indices[0][c] = indices[9][c] = 65535;
        }
#pragma unroll
        for (int block = 0; block < 2; ++block) {
          if constexpr (WholeRow) {
            memory::aligned_vector<uint32_t, 16> raw, paired;
            index_copy.template update_payload<32>(cute::make_coord(
                (pbase + (WholeRow ? 1 : 0) + block * 4) * 2, cb));
            IndexCopy::copy(index_copy.payload, raw.val);
            auto input = cute::make_tensor(
                cute::make_rmem_ptr(raw.val),
                cute::make_layout(cute::Int<16>{}));
            auto output = cute::make_tensor(
                cute::make_rmem_ptr(paired.val),
                cute::make_layout(cute::Int<16>{}));
            using TVShape =
                cute::Shape<cute::_16, cute::Shape<cute::_2, cute::_8>>;
            cute::reorder(
                input,
                output,
                cute::Layout<
                    TVShape,
                    cute::
                        Stride<cute::_1, cute::Stride<cute::_16, cute::_32>>>{},
                cute::Layout<
                    TVShape,
                    cute::
                        Stride<cute::_2, cute::Stride<cute::_1, cute::_32>>>{});
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
              for (int c = 0; c < 2; ++c)
                indices[block * 4 + j + (WholeRow ? 1 : 0)][c] =
                    paired[j * 4 + c + 2] == 0 && paired[j * 4 + c] < 65535
                    ? uint16_t(paired[j * 4 + c])
                    : uint16_t(65535);
            }
          } else {
#pragma unroll
            for (int parity = 0; parity < 2; ++parity) {
              memory::aligned_vector<uint32_t, 8> raw;
              index_copy.template update_payload<32>(cute::make_coord(
                  (pbase + block * 4 + parity * HW) * 2, cb / 2));
              IndexCopy::copy(index_copy.payload, raw.val);
#pragma unroll
              for (int j = 0; j < 4; ++j)
                indices[block * 4 + j][parity] =
                    raw[j * 2 + 1] == 0 && raw[j * 2] < 65535
                    ? uint16_t(raw[j * 2])
                    : uint16_t(65535);
            }
          }
        }
        memory::aligned_vector<uint32_t, 8> loaded_values;
        cute::XE_2D_U32x8x16_LD_N::copy(
            go + int64_t(n) * HW * (CS / 2),
            C * 2,
            HW,
            CS * 2,
            cute::intel::coord_t{cb / 2, pbase + (WholeRow ? 1 : 0)},
            loaded_values.val);
#pragma unroll
        for (int j = 0; j < 8; ++j)
          values[j + (WholeRow ? 1 : 0)] = loaded_values[j];
#pragma unroll
        for (int ww = 0; ww < (K == 2 ? 1 : 2); ++ww) {
#pragma unroll
          for (int pp = 0; pp < tiles; ++pp) {
            auto v = sycl::bit_cast<memory::aligned_vector<scalar_t, 2>>(
                values[pp + ww]);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
#pragma unroll
              for (int w = 0; w < 2; ++w) {
                if (K == 2 ||
                    ((P == 1 ? (hh == 0 || h == 1) : (hh == 1 || h == 0)) &&
                     (P == 1 ? (ww == 0 || w == 1) : (ww == 1 || w == 0)))) {
                  const uint16_t target =
                      (yb * 2 + h) * width + (px + pp) * 2 + w;
#pragma unroll
                  for (int c = 0; c < 2; ++c) {
                    const scalar_t add = pw + pp + ww >= 0 &&
                            pw + pp + ww < pooled_width &&
                            indices[pp + ww][c] == target
                        ? v[c]
                        : scalar_t(0);
                    if (K == 3 && h * 2 + w == (P == 1 ? 3 : 0))
                      overlap[pp][c] += float(add);
                    else
                      partial[h * 2 + w][pp][c] += add;
                  }
                }
              }
            }
          }
        }
      }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (yb * 2 + h < H) {
#pragma unroll
        for (int w = 0; w < 2; ++w) {
          memory::aligned_vector<uint32_t, 8> packed;
          packed[7] = 0;
#pragma unroll
          for (int pp = 0; pp < (tiles < 8 ? tiles : 8); ++pp) {
            memory::aligned_vector<scalar_t, 2> v;
#pragma unroll
            for (int c = 0; c < 2; ++c)
              v[c] = K == 3 && h * 2 + w == (P == 1 ? 3 : 0)
                  ? scalar_t(overlap[pp][c])
                  : partial[h * 2 + w][pp][c];
            packed[pp] = sycl::bit_cast<uint32_t>(v);
          }
          cute::XE_2D_U32x8x16_ST_N::copy(
              gi + ((n * H + yb * 2 + h) * width + w) * (C / 2),
              C * 2,
              sycl::min((width + 1 - w) / 2, px + tiles),
              C * 4,
              cute::intel::coord_t{cb / 2, px},
              packed.val);
          if constexpr (WholeRow) {
            if (w == 0) {
              memory::aligned_vector<scalar_t, 2> v;
#pragma unroll
              for (int c = 0; c < 2; ++c)
                v[c] = h == 0 ? scalar_t(overlap[8][c]) : partial[2][8][c];
              uint32_t tail = sycl::bit_cast<uint32_t>(v);
              cute::XE_2D_U32x1x16_ST_N::copy(
                  gi + ((n * H + yb * 2 + h) * width) * (C / 2),
                  C * 2,
                  9,
                  C * 4,
                  cute::intel::coord_t{cb / 2, 8},
                  &tail);
            }
          }
        }
      }
    }
  }
};
template <typename scalar_t, int K, int P, bool WholeRow = false>
bool backward_tile_impl(
    const Tensor& x,
    const Tensor& v,
    const Tensor& idx,
    const Tensor& out) {
  const int C = x.size(1), CT = (C + 31) / 32,
            XT = WholeRow ? 1 : (x.size(3) + 13) / 14, YT = (x.size(2) + 1) / 2;
  using Kernel = BackwardTile<scalar_t, K, P, WholeRow>;
  auto& queue = at::xpu::getCurrentSYCLQueue();
  if (!has_block_image<Kernel, 128>(queue))
    return false;
  queue.parallel_for<Kernel>(
      sycl::nd_range<3>(
          sycl::range<3>(x.size(0), YT, ((int64_t(CT) * XT + 7) / 8) * 128),
          sycl::range<3>(1, 1, 128)),
      BackwardTile<scalar_t, K, P, WholeRow>{
          reinterpret_cast<const uint64_t*>(idx.data_ptr()),
          reinterpret_cast<const uint32_t*>(v.data_ptr()),
          reinterpret_cast<uint32_t*>(out.data_ptr()),
          int(x.size(2)),
          int(x.size(3)),
          int(v.size(2)),
          int(v.size(3)),
          C,
          int(v.stride(3)),
          CT,
          XT,
          at::detail::IntDivider<uint32_t>(CT)});
  return true;
}

template <int H>
struct CompactIndex {
  const uint64_t* src;
  uint16_t* dst;
  int count, C, CP;
  at::detail::IntDivider<uint32_t> channel_tiles;
  [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
    const int id =
        it.get_group_linear_id() * 8 + it.get_sub_group().get_group_linear_id();
    if (id >= count)
      return;
    constexpr int HW = H * H, Tiles = (HW + 3) / 4;
    const int t = channel_tiles.div(id),
              cb = (id - t * channel_tiles.divisor) * 32;
    const int n = t / Tiles, p0 = t % Tiles * 4;
    if (cb + 32 > C || p0 + 4 > HW) {
      const int channel = cb + int(it.get_local_linear_id() % 16) * 2;
      if (channel < C) {
#pragma unroll
        for (int pixel = p0; pixel < sycl::min(p0 + 4, HW); ++pixel) {
          memory::aligned_vector<uint8_t, 2> codes;
#pragma unroll
          for (int lane = 0; lane < 2; ++lane) {
            const auto index =
                src[(int64_t(n) * C + channel + lane) * HW + pixel];
            const auto delta = index - pixel + H + 1;
            codes[lane] = index < HW && delta <= 2 * H + 2 ? uint8_t(delta)
                                                           : uint8_t(255);
          }
          dst[(n * HW + pixel) * (CP / 2) + channel / 2] =
              sycl::bit_cast<uint16_t>(codes);
        }
      }
      return;
    }
    memory::aligned_vector<uint8_t, 2> codes[4];
#pragma unroll
    for (int parity = 0; parity < 2; ++parity) {
      memory::aligned_vector<uint32_t, 8> raw;
      cute::XE_2D_U32x16x8_LD_T::copy(
          src + int64_t(n) * C * HW,
          HW * 16,
          C / 2,
          HW * 16,
          cute::intel::coord_t{(p0 + parity * HW) * 2, cb / 2},
          raw.val);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t delta = raw[j * 2] - (p0 + j) + H + 1;
        codes[j][parity] = raw[j * 2 + 1] == 0 && delta <= 2 * H + 2
            ? uint8_t(delta)
            : uint8_t(255);
      }
    }
    memory::aligned_vector<uint16_t, 4> packed;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      packed[j] = sycl::bit_cast<uint16_t>(codes[j]);
    cute::XE_2D_U16x4x16_ST_N::copy(
        dst + n * HW * (CP / 2),
        CP,
        HW,
        CP,
        cute::intel::coord_t{cb / 2, p0},
        packed.val);
  }
};
template <typename scalar_t, int H>
struct CompactBackward {
  const memory::aligned_vector<scalar_t, 8>* go;
  const memory::aligned_vector<uint8_t, 8>* idx;
  memory::aligned_vector<scalar_t, 8>* gi;
  int CS, CP, count;
  at::detail::IntDivider<uint32_t> channel_vectors;
  [[sycl::reqd_sub_group_size(H == 42 ? 32 : 16)]] void operator()(
      sycl::nd_item<1> it) const {
    constexpr int T = (H + 1) / 2;
    for (int i = it.get_global_linear_id(); i < count;
         i += it.get_global_range(0)) {
      const int tile = channel_vectors.div(i),
                c = i - tile * channel_vectors.divisor, x = tile % T * 2,
                y = tile / T % T * 2, n = tile / (T * T);
      memory::aligned_vector<float, 8> acc[4]{};
#pragma unroll
      for (int h = 0; h < 4; ++h) {
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          const int py = y + h - 1, px = x + w - 1;
          if (py >= 0 && py < H && px >= 0 && px < H) {
            const int pix = (n * H + py) * H + px;
            const auto ids = idx[pix * (CP / 8) + c];
            const auto val = go[pix * CS + c];
#pragma unroll
            for (int dy = 0; dy < 2; ++dy) {
#pragma unroll
              for (int dx = 0; dx < 2; ++dx) {
                if (h >= dy && h <= dy + 2 && w >= dx && w <= dx + 2) {
#pragma unroll
                  for (int j = 0; j < 8; ++j)
                    if (ids[j] == (dy + 2 - h) * H + dx + 2 - w)
                      acc[dy * 2 + dx][j] += float(val[j]);
                }
              }
            }
          }
        }
      }
#pragma unroll
      for (int dy = 0; dy < 2; ++dy) {
#pragma unroll
        for (int dx = 0; dx < 2; ++dx)
          if (y + dy < H && x + dx < H)
            gi[((n * H + y + dy) * H + x + dx) * channel_vectors.divisor + c] =
                vector_cast<scalar_t>(acc[dy * 2 + dx]);
      }
    }
  }
};
template <typename scalar_t, int H>
bool compact_backward_launch(
    const Tensor& x,
    const Tensor& v,
    const Tensor& idx,
    const Tensor& out) {
  const int C = x.size(1), CP = (C + 63) / 64 * 64;
  auto& q = at::xpu::getCurrentSYCLQueue();
  if (!block_surface(H * H * 16, C / 2, H * H * 16) ||
          !block_surface(CP, H * H, CP) || x.size(0) * H * H * CP > INT_MAX ||
          !has_block_image<CompactIndex<H>, 128>(q) ||
          !has_block_image < CompactBackward<scalar_t, H>,
      256,
      H == 42 ? 32 : 16 > (q))
    return false;
  const int count = x.size(0) * ((H * H + 3) / 4) * ((C + 31) / 32);
  auto tmp = at::empty({x.size(0) * H * H * CP}, v.options().dtype(at::kByte));
  if (!aligned_base(tmp))
    return false;
  q.parallel_for<CompactIndex<H>>(
      sycl::nd_range<1>((int64_t(count) + 7) / 8 * 128, 128),
      CompactIndex<H>{
          reinterpret_cast<const uint64_t*>(idx.data_ptr()),
          reinterpret_cast<uint16_t*>(tmp.data_ptr()),
          count,
          C,
          CP,
          at::detail::IntDivider<uint32_t>((C + 31) / 32)});
  const int total = x.size(0) * ((H + 1) / 2) * ((H + 1) / 2) * (C / 8);
  q.parallel_for<CompactBackward<scalar_t, H>>(
      sycl::nd_range<1>(std::min((total + 255) / 256, 1280) * 256, 256),
      CompactBackward<scalar_t, H>{
          reinterpret_cast<const memory::aligned_vector<scalar_t, 8>*>(
              v.data_ptr()),
          reinterpret_cast<const memory::aligned_vector<uint8_t, 8>*>(
              tmp.data_ptr()),
          reinterpret_cast<memory::aligned_vector<scalar_t, 8>*>(
              out.data_ptr()),
          int(v.stride(3) / 8),
          CP,
          total,
          at::detail::IntDivider<uint32_t>(C / 8)});
  return true;
}

template <typename scalar_t>
static bool launch_block_backward(
    const Tensor& x,
    const Tensor& v,
    const Tensor& idx,
    const Tensor& out,
    int kernel,
    int stride,
    int padding) {
  const auto channels = x.size(1), height = x.size(2), width = x.size(3);
  const auto pixels = v.size(2) * v.size(3), pitch = v.stride(3) * 2;
  if (stride == 1) {
    if (channels % 8 || v.stride(3) % 8 || height != width ||
        x.sizes() != v.sizes())
      return false;
    if (height == 11)
      return compact_backward_launch<scalar_t, 11>(x, v, idx, out);
    if (height == 21)
      return compact_backward_launch<scalar_t, 21>(x, v, idx, out);
    if (height == 42)
      return compact_backward_launch<scalar_t, 42>(x, v, idx, out);
    return false;
  }
  if (!gradient_surfaces(channels, width, pixels, pitch, x.size(0)))
    return false;
  if (kernel == 3 && padding == 0 && width == 17 && v.size(3) == 8 &&
      channels >= 128 && block_surface(pixels * 8, channels, pixels * 8))
    return backward_tile_impl<scalar_t, 3, 0, true>(x, v, idx, out);
  if (!block_surface(pixels * 16, channels / 2, pixels * 16))
    return false;
  if (kernel == 2) {
    if (height % 2 == 0 && width % 2 == 0 &&
        has_block_image<BackwardNonoverlap<scalar_t>, 16>(
            at::xpu::getCurrentSYCLQueue())) {
      nonoverlap_launch<scalar_t>(x, v, idx, out);
      return true;
    }
    return backward_tile_impl<scalar_t, 2, 0>(x, v, idx, out);
  }
  if (padding == 0)
    return backward_tile_impl<scalar_t, 3, 0>(x, v, idx, out);
  return backward_tile_impl<scalar_t, 3, 1>(x, v, idx, out);
}

bool try_block_backward(
    const Tensor& x,
    const Tensor& v,
    const Tensor& idx,
    const Tensor& out,
    int kernel,
    int stride,
    int padding) {
  if (!at::xpu::getDeviceProperties(x.get_device())->has_subgroup_2d_block_io ||
      !aligned_base(idx) || !aligned_base(v) || !aligned_base(out))
    return false;
  if (x.scalar_type() == kHalf)
    return launch_block_backward<sycl::half>(
        x, v, idx, out, kernel, stride, padding);
  return launch_block_backward<c10::BFloat16>(
      x, v, idx, out, kernel, stride, padding);
}

} // namespace at::native::xpu::max_pool_optimized
