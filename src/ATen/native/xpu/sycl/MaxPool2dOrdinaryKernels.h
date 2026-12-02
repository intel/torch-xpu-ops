#pragma once

#include <ATen/native/xpu/sycl/MaxPool2dForwardTile.h>
#include <algorithm>

namespace at::native::xpu::max_pool_optimized {
// Check launch requirements independently of the device architecture.
inline bool can_launch(
    size_t work_group_size,
    int subgroup_size = 0,
    size_t local_bytes = 0) {
  const auto* properties =
      at::xpu::getDeviceProperties(at::xpu::current_device());
  const auto& subgroup_sizes = properties->sub_group_sizes;
  return properties->max_work_group_size >= work_group_size &&
      properties->local_mem_size >= local_bytes &&
      (subgroup_size == 0 ||
       std::find(subgroup_sizes.begin(), subgroup_sizes.end(), subgroup_size) !=
           subgroup_sizes.end());
}

template <typename scalar_t = sycl::half>
inline auto unpack_pair(uint32_t word) {
  return vector_cast<float>(
      sycl::bit_cast<memory::aligned_vector<scalar_t, 2>>(word));
}
template <typename scalar_t = sycl::half>
inline uint32_t pack_pair(memory::aligned_vector<float, 2> v) {
  return sycl::bit_cast<uint32_t>(vector_cast<scalar_t>(v));
}
inline int compact_index(int64_t value) {
  return value >= 0 && value <= INT_MAX ? int(value) : -1;
}

template <bool ChannelsLast>
struct PackedForward {
  const sycl::half* input;
  uint32_t* output;
  memory::aligned_vector<int64_t, 2>* indices;
  int height, width;
  uint32_t count;
  at::detail::IntDivider<uint32_t> pairs, columns, rows;

  void operator()(sycl::nd_item<1> item) const {
    for (uint32_t pair = item.get_global_linear_id(); pair < count;
         pair += item.get_global_range(0)) {
      if constexpr (ChannelsLast) {
        const auto pixel = pairs.divmod(pair);
        const auto row = columns.divmod(pixel.div);
        const auto batch = rows.divmod(row.div);
        const int spatial = row.mod * 2 + batch.mod * 2 * width;
        const int offset =
            (batch.div * height * width + spatial) * pairs.divisor + pixel.mod;
        output[pair] = reinterpret_cast<const uint32_t*>(input)[offset];
        indices[pair] = {{spatial, spatial}};
      } else {
        const auto plane = rows.divmod(pair / 4);
        const int first_col = int(pair % 4) * 4 - 1;
        const int first_row = int(plane.mod) * 2 - 1;
        const auto* base = input + plane.div * height * 16;
        auto best = filled<float, 2>(-INFINITY);
        memory::aligned_vector<int64_t, 2> index;
#pragma unroll
        for (int lane = 0; lane < 2; ++lane)
          index[lane] =
              sycl::max(first_row, 0) * 16 + sycl::max(first_col + lane * 2, 0);
#pragma unroll
        for (int dy = 0; dy < 3; ++dy) {
          const int row = first_row + dy;
          if (row < 0 || row >= height)
            continue;
#pragma unroll
          for (int dx = 0; dx < 3; ++dx) {
#pragma unroll
            for (int lane = 0; lane < 2; ++lane) {
              const int col = first_col + lane * 2 + dx;
              if (col >= 0 && col < 16) {
                const float value = base[row * 16 + col];
                if (value > best[lane] || sycl::isnan(value)) {
                  best[lane] = value;
                  index[lane] = row * 16 + col;
                }
              }
            }
          }
        }
        output[pair] = pack_pair(best);
        indices[pair] = index;
      }
    }
  }
};

template <bool ChannelsLast>
void packed_forward(const Tensor& x, const Tensor& v, const Tensor& idx) {
  const int count = v.numel() / 2;
  const int groups = std::min((count + 255) / 256, 1280);
  at::xpu::getCurrentSYCLQueue().parallel_for(
      sycl::nd_range<1>(groups * 256, 256),
      PackedForward<ChannelsLast>{
          reinterpret_cast<const sycl::half*>(x.const_data_ptr<Half>()),
          reinterpret_cast<uint32_t*>(v.mutable_data_ptr<Half>()),
          reinterpret_cast<memory::aligned_vector<int64_t, 2>*>(
              idx.mutable_data_ptr<int64_t>()),
          int(x.size(-2)),
          int(x.size(-1)),
          uint32_t(count),
          at::detail::IntDivider<uint32_t>(ChannelsLast ? x.size(-3) / 2 : 1),
          at::detail::IntDivider<uint32_t>(v.size(-1)),
          at::detail::IntDivider<uint32_t>(v.size(-2))});
}

struct LargeForwardConfig {
  // One group processes a 12x16 image for a contiguous 64-byte channel tile.
  // The image dimensions are algorithm limits, not device limits.
  static constexpr int kInputHeight = 12;
  static constexpr int kInputWidth = 16;
  static constexpr int kChannelTileBytes = 64;
  static constexpr int kValuesPerWord = sizeof(uint32_t) / sizeof(Half);
  static constexpr int kChannelWords = kChannelTileBytes / sizeof(uint32_t);
  static constexpr int kChannelsPerTile = kChannelWords * kValuesPerWord;
  static constexpr int kWorkGroupSize = kInputWidth * kChannelWords;
  static constexpr int kTileWords = kInputHeight * kInputWidth * kChannelWords;
  static constexpr int kLocalWords = 2 * kTileWords; // Values, then indices.
  static constexpr int kIndexBits = 8; // Each horizontal index fits in a byte.
  static constexpr uint32_t kIndexMask = (1u << kIndexBits) - 1;
  static_assert(kInputWidth <= (1 << kIndexBits));
};

template <int K>
struct LargeForward : LargeForwardConfig {
  static_assert(K == 5 || K == 9 || K == 13);
  static constexpr int kRadius = K / 2;

  using ValuePair = memory::aligned_vector<float, kValuesPerWord>;
  using IndexPair = memory::aligned_vector<int, kValuesPerWord>;
  using OutputIndexPair = memory::aligned_vector<int64_t, kValuesPerWord>;

  const uint32_t* input;
  uint32_t* output;
  int64_t* indices;
  int channel_words;
  sycl::local_accessor<uint32_t, 1> local_buffer;
  void operator()(sycl::nd_item<1> item) const {
    int channel_tile = item.get_group(0) % (channel_words / kChannelWords),
        batch = item.get_group(0) / (channel_words / kChannelWords),
        output_column = item.get_local_id(0) / kChannelWords,
        channel_word = item.get_local_id(0) % kChannelWords;
    int row = output_column;
    // Horizontal prefix/suffix maxima share overlapping windows. Local memory
    // then exposes each column to one work item for the vertical reduction.
    if (row < kInputHeight) {
      uint32_t input_row[kInputWidth], prefix_values[kInputWidth],
          prefix_indices[kInputWidth];
      auto best_values = filled<float, kValuesPerWord>(-INFINITY);
      auto best_indices = filled<int, kValuesPerWord>(0);
#pragma unroll
      for (int column = 0; column < kInputWidth; ++column)
        input_row[column] = input
            [((batch * kInputHeight + row) * kInputWidth + column) *
                 channel_words +
             channel_tile * kChannelWords + channel_word];
#pragma unroll
      for (int column = 0; column < kInputWidth; ++column) {
        auto v = unpack_pair(input_row[column]);
#pragma unroll
        for (int j = 0; j < kValuesPerWord; ++j)
          if (column % K == 0 || v[j] > best_values[j] || sycl::isnan(v[j])) {
            best_values[j] = v[j];
            best_indices[j] = column;
          }
        prefix_values[column] = pack_pair(best_values);
        prefix_indices[column] =
            best_indices[0] | (best_indices[1] << kIndexBits);
        if (column >= kRadius && column < K) {
          int dest = (row * kInputWidth + column - kRadius) * kChannelWords +
              channel_word;
          local_buffer[dest] = prefix_values[column];
          local_buffer[kTileWords + dest] = prefix_indices[column];
        }
      }
      // Reverse scans prefer earlier equal maxima, but preserve the last NaN.
      best_values = filled<float, kValuesPerWord>(-INFINITY);
      best_indices = filled<int, kValuesPerWord>(kInputWidth - 1);
#pragma unroll
      for (int column = kInputWidth - 1; column >= 0; --column) {
        auto v = unpack_pair(input_row[column]);
#pragma unroll
        for (int j = 0; j < kValuesPerWord; ++j)
          if (column == kInputWidth - 1 || column % K == K - 1 ||
              (!sycl::isnan(best_values[j]) &&
               (v[j] >= best_values[j] || sycl::isnan(v[j])))) {
            best_values[j] = v[j];
            best_indices[j] = column;
          }
        if (column > 0 && column + kRadius < kInputWidth) {
          int window_end = sycl::min(kInputWidth - 1, column + K - 1);
          auto window_values = best_values;
          auto window_indices = best_indices;
          if (column / K != window_end / K) {
            auto prefix_max = unpack_pair(prefix_values[window_end]);
            auto prefix_argmax = IndexPair{
                {int(prefix_indices[window_end] & kIndexMask),
                 int(prefix_indices[window_end] >> kIndexBits)}};
#pragma unroll
            for (int j = 0; j < kValuesPerWord; ++j)
              if (prefix_max[j] > window_values[j] ||
                  sycl::isnan(prefix_max[j])) {
                window_values[j] = prefix_max[j];
                window_indices[j] = prefix_argmax[j];
              }
          }
          int dest = (row * kInputWidth + column + kRadius) * kChannelWords +
              channel_word;
          local_buffer[dest] = pack_pair(window_values);
          local_buffer[kTileWords + dest] =
              window_indices[0] | (window_indices[1] << kIndexBits);
        }
      }
    }
    sycl::group_barrier(item.get_group());
    ValuePair row_values[kInputHeight];
    IndexPair row_indices[kInputHeight];
#pragma unroll
    for (int h = 0; h < kInputHeight; ++h) {
      int a = (h * kInputWidth + output_column) * kChannelWords + channel_word;
      row_values[h] = unpack_pair(local_buffer[a]);
      uint32_t q = local_buffer[kTileWords + a];
      row_indices[h] = IndexPair{
          {h * kInputWidth + int(q & kIndexMask),
           h * kInputWidth + int(q >> kIndexBits)}};
    }
    // For this window the top/bottom windows are prefixes/suffixes; two
    // central outputs cover the entire column.
    if constexpr (K == kInputHeight + 1) {
      auto best_values = filled<float, kValuesPerWord>(-INFINITY);
      IndexPair best_indices = row_indices[0];
#pragma unroll
      for (int input_row_index = 0; input_row_index < kInputHeight;
           ++input_row_index) {
#pragma unroll
        for (int j = 0; j < kValuesPerWord; ++j)
          if (row_values[input_row_index][j] > best_values[j] ||
              sycl::isnan(row_values[input_row_index][j])) {
            best_values[j] = row_values[input_row_index][j];
            best_indices[j] = row_indices[input_row_index][j];
          }
        if (input_row_index >= kRadius) {
          int dest = ((batch * kInputHeight + input_row_index - kRadius) *
                          kInputWidth +
                      output_column) *
                  channel_words +
              channel_tile * kChannelWords + channel_word;
          output[dest] = pack_pair(best_values);
          *reinterpret_cast<OutputIndexPair*>(
              indices + int64_t(dest) * kValuesPerWord) =
              vector_cast<int64_t>(best_indices);
        }
      }
      {
        int dest =
            ((batch * kInputHeight + kRadius) * kInputWidth + output_column) *
                channel_words +
            channel_tile * kChannelWords + channel_word;
        output[dest] = pack_pair(best_values);
        *reinterpret_cast<OutputIndexPair*>(
            indices + int64_t(dest) * kValuesPerWord) =
            vector_cast<int64_t>(best_indices);
      }
      best_values = row_values[kInputHeight - 1];
      best_indices = row_indices[kInputHeight - 1];
#pragma unroll
      for (int input_row_index = kInputHeight - 2; input_row_index >= 1;
           --input_row_index) {
#pragma unroll
        for (int j = 0; j < kValuesPerWord; ++j)
          if (!sycl::isnan(best_values[j]) &&
              (row_values[input_row_index][j] >= best_values[j] ||
               sycl::isnan(row_values[input_row_index][j]))) {
            best_values[j] = row_values[input_row_index][j];
            best_indices[j] = row_indices[input_row_index][j];
          }
        if (input_row_index < kInputHeight - kRadius) {
          int dest = ((batch * kInputHeight + input_row_index + kRadius) *
                          kInputWidth +
                      output_column) *
                  channel_words +
              channel_tile * kChannelWords + channel_word;
          output[dest] = pack_pair(best_values);
          *reinterpret_cast<OutputIndexPair*>(
              indices + int64_t(dest) * kValuesPerWord) =
              vector_cast<int64_t>(best_indices);
        }
      }
    } else {
#pragma unroll
      for (int h = 0; h < kInputHeight; ++h) {
        auto best_values = filled<float, kValuesPerWord>(-INFINITY);
        IndexPair index = row_indices[sycl::max(0, h - kRadius)];
#pragma unroll
        for (int input_row_index = 0; input_row_index < kInputHeight;
             ++input_row_index) {
          if (input_row_index >= h - kRadius &&
              input_row_index <= h + kRadius) {
#pragma unroll
            for (int j = 0; j < kValuesPerWord; ++j)
              if (row_values[input_row_index][j] > best_values[j] ||
                  sycl::isnan(row_values[input_row_index][j])) {
                best_values[j] = row_values[input_row_index][j];
                index[j] = row_indices[input_row_index][j];
              }
          }
        }
        int dest = ((batch * kInputHeight + h) * kInputWidth + output_column) *
                channel_words +
            channel_tile * kChannelWords + channel_word;
        output[dest] = pack_pair(best_values);
        *reinterpret_cast<OutputIndexPair*>(indices + dest * kValuesPerWord) =
            vector_cast<int64_t>(index);
      }
    }
  }
};
template <int K>
void large_launch(
    const at::Tensor& input,
    const at::Tensor& output,
    const at::Tensor& indices) {
  using Kernel = LargeForward<K>;
  auto& queue = c10::xpu::getCurrentXPUStream().queue();
  const int64_t groups =
      input.size(0) * input.size(1) / Kernel::kChannelsPerTile;
  queue.submit([&](sycl::handler& handler) {
    sycl::local_accessor<uint32_t, 1> local_buffer(
        Kernel::kLocalWords, handler);
    handler.parallel_for(
        sycl::nd_range<1>(
            groups * Kernel::kWorkGroupSize, Kernel::kWorkGroupSize),
        Kernel{
            {},
            reinterpret_cast<const uint32_t*>(input.const_data_ptr<Half>()),
            reinterpret_cast<uint32_t*>(output.mutable_data_ptr<Half>()),
            indices.mutable_data_ptr<int64_t>(),
            int(input.size(1) / Kernel::kValuesPerWord),
            local_buffer});
  });
}

template <typename scalar_t, int K, int P, int CB, int XB>
struct BlockBackward {
  const uint32_t* go;
  const int64_t* idx;
  uint32_t* gi;
  int H, W, OH, OW, C, CS, XT, YT, CT;
  at::detail::IntDivider<uint32_t> dct, dxt, dyt;
  sycl::local_accessor<int, 1> li;
  void operator()(sycl::nd_item<1> it) const {
    uint32_t g = it.get_group(0), tmp = dct.div(g);
    int cb = (g - tmp * CT) * CB;
    g = tmp;
    tmp = dxt.div(g);
    int xb = (g - tmp * XT) * XB;
    g = tmp;
    tmp = dyt.div(g);
    int yb = g - tmp * YT, n = tmp;
    constexpr int NH = K == 2 ? 1 : 2, NW = K == 2 ? XB : XB + 1,
                  DELTA = (K == 3 && P == 0) ? -1 : 0;
    for (int j = it.get_local_id(0); j < XB * CB; j += 256) {
      int c = j / XB, xx = j % XB, pw = xb + DELTA + xx;
#pragma unroll
      for (int h = 0; h < NH; ++h) {
        int ph = yb + DELTA + h;
        li[(h * NW + xx) * (CB + 1) + c] =
            (cb + c < C * 2 && ph >= 0 && ph < OH && pw >= 0 && pw < OW)
            ? compact_index(idx[((n * C * 2 + cb + c) * OH + ph) * OW + pw])
            : -1;
      }
    }
    if constexpr (K == 3) {
      int c = it.get_local_id(0);
      if (c < CB) {
        int pw = xb + DELTA + XB;
#pragma unroll
        for (int h = 0; h < NH; ++h) {
          int ph = yb + DELTA + h;
          li[(h * NW + XB) * (CB + 1) + c] =
              (cb + c < C * 2 && ph >= 0 && ph < OH && pw >= 0 && pw < OW)
              ? compact_index(idx[((n * C * 2 + cb + c) * OH + ph) * OW + pw])
              : -1;
        }
      }
    }
    sycl::group_barrier(it.get_group());
    for (int j = it.get_local_id(0); j < XB * CB / 2; j += 256) {
      int c = j % (CB / 2) * 2, xx = j / (CB / 2), pwbase = xb + xx,
          iy = yb * 2, ix = pwbase * 2;
      if (cb + c < C * 2 && ix < W) {
        memory::aligned_vector<float, 2> acc[4] = {
            filled<float, 2>(0),
            filled<float, 2>(0),
            filled<float, 2>(0),
            filled<float, 2>(0)};
#pragma unroll
        for (int hh = 0; hh < NH; ++hh) {
#pragma unroll
          for (int ww = 0; ww < NH; ++ww) {
            int ph = yb + DELTA + hh, pw = pwbase + DELTA + ww;
            if (ph >= 0 && ph < OH && pw >= 0 && pw < OW) {
              auto val = unpack_pair<scalar_t>(
                  go[((n * OH + ph) * OW + pw) * CS + (cb + c) / 2]);
              int a = (hh * NW + xx + ww) * (CB + 1) + c;
              int i0 = li[a], i1 = li[a + 1];
#pragma unroll
              for (int dy = 0; dy < 2; ++dy) {
#pragma unroll
                for (int dx = 0; dx < 2; ++dx) {
                  if (K == 2 ||
                      ((P == 1 ? (hh == 0 || dy == 1) : (hh == 1 || dy == 0)) &&
                       (P == 1 ? (ww == 0 || dx == 1)
                               : (ww == 1 || dx == 0)))) {
                    int target = (iy + dy) * W + ix + dx;
                    if (i0 == target)
                      acc[dy * 2 + dx][0] += val[0];
                    if (i1 == target)
                      acc[dy * 2 + dx][1] += val[1];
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
            if (iy + dy < H && ix + dx < W)
              gi[((n * H + iy + dy) * W + ix + dx) * C + (cb + c) / 2] =
                  pack_pair<scalar_t>(acc[dy * 2 + dx]);
        }
      }
    }
  }
};
template <typename scalar_t, int K, int P, int CB, int XB>
void block_launch_impl(
    const at::Tensor& x,
    const at::Tensor& v,
    const at::Tensor& idx,
    const at::Tensor& out) {
  int H = x.size(2), W = x.size(3), C = x.size(1) / 2, OH = v.size(2),
      OW = v.size(3), XT = (W + 2 * XB - 1) / (2 * XB), YT = (H + 1) / 2,
      CT = (C * 2 + CB - 1) / CB;
  auto& q = c10::xpu::getCurrentXPUStream().queue();
  q.submit([&](sycl::handler& h) {
    sycl::local_accessor<int, 1> li((K == 2 ? XB : 2 * (XB + 1)) * (CB + 1), h);
    h.parallel_for(
        sycl::nd_range<1>(x.size(0) * XT * YT * CT * 256, 256),
        BlockBackward<scalar_t, K, P, CB, XB>{
            (const uint32_t*)v.data_ptr(),
            idx.data_ptr<int64_t>(),
            (uint32_t*)out.data_ptr(),
            H,
            W,
            OH,
            OW,
            C,
            int(v.stride(3) / 2),
            XT,
            YT,
            CT,
            at::detail::IntDivider<uint32_t>(CT),
            at::detail::IntDivider<uint32_t>(XT),
            at::detail::IntDivider<uint32_t>(YT),
            li});
  });
}
template <typename scalar_t, int K, int P>
bool block_launch(
    const at::Tensor& x,
    const at::Tensor& v,
    const at::Tensor& idx,
    const at::Tensor& out) {
  constexpr int channel_tile = 64;
  const int column_tile = x.size(3) <= 16 ? 8 : (x.size(3) <= 32 ? 16 : 32);
  const size_t local_bytes = (K == 2 ? column_tile : 2 * (column_tile + 1)) *
      (channel_tile + 1) * sizeof(int);
  if (!can_launch(256, 0, local_bytes))
    return false;
  if (x.size(3) <= 16)
    block_launch_impl<scalar_t, K, P, channel_tile, 8>(x, v, idx, out);
  else if (x.size(3) <= 32)
    block_launch_impl<scalar_t, K, P, channel_tile, 16>(x, v, idx, out);
  else
    block_launch_impl<scalar_t, K, P, channel_tile, 32>(x, v, idx, out);
  return true;
}

} // namespace at::native::xpu::max_pool_optimized
