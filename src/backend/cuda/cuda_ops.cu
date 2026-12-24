// CUDA backend: hand-written kernels, CHW layout, same graph as the CPU backend.
//
// FP32 (the default) follows src/backend/cpu/cpu_ops.cpp. The file is compiled with --fmad=false; only the
// convolutions fuse, by calling fmaf (mac()). Results differ from the CPU backend in the last bits: fused
// convolutions, Winograd for the wide 3x3 ones, and the exp() implementation (SELU, sigmoid, soft-argmax).
//
// Precision: every kernel that touches a feature map is a template on its storage type R, float or
// __half. In FP16 mode feature maps and the weights of the dense network are stored as __half and
// converted to float when read; arithmetic is float32 in both modes, except in the tensor-core (mma.sync)
// convolutions of FP16 mode. The score map (the output of the sigmoid convolution) stays float so that scores
// do not tie, and so do keypoint selection and the descriptor head's own weights and buffers.
//
// Speed (PLAN.md phase 3):
// - Convolutions compute T output channels per thread, with weights stored tap-major so that the T
//   weights of a tap are adjacent. Each output accumulates in the same order as before.
// - The 128-channel full-resolution tensor of ALIKED (upsample_concat, then l2_normalize_crop) is a lazy
//   "pyramid": the 1x1 convolution of the score head and the descriptor head compute its values from
//   the four small maps where they need them. It is stored only if something else asks for its values
//   (Tensor::read in the tests, any other operation). Stored or not, FP32 results are the same.
// - Small convolutions at full resolution are deferred (Deferred): two 3x3 layers in a row, with their
//   residual, run as one kernel, and the pyramid's first part is computed by its readers.
// - Wide 3x3 convolutions in FP32 use Winograd F(2x2, 3x3) (k_conv3x3_wino). On a pyramid, the parts
//   upsampled 8 times or more are convolved at their own resolution.
//
// Keypoint selection (threshold, top-k, compaction, ordering) runs on the device; only the selected
// keypoints and their descriptors are copied back to the host.
//
// RaCo (normalize, pad_reflect, detect_raco) is ported from the CPU backend as on Metal (R5);
// detect_raco reuses the device-side top-k selection of detect (Selection).
//
// XFeat (resize, gray_instance_norm, conv2d_stride2, space_to_depth, detect_xfeat) is ported from the CPU
// backend as on Metal (X5). The instance-norm statistics are summed in double, as on the CPU, and in FP16
// the 65 keypoint logits stay float like the score map, so that the heatmap does not tie.
//
// Profiling: with JKP_CUDA_PROFILE=1 in the environment every kernel launch is followed by a device
// synchronization and its time is recorded under the operation that issued it; the table goes to stderr
// when the backend is destroyed. Total times are meaningless in that mode, times per launch are not.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <climits>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/half.h"
#include "core/ops.h"

namespace jkp {
namespace {

// ---------------------------------------------------------------------------------------------
// Device helpers shared by the kernels
// ---------------------------------------------------------------------------------------------

enum : int { kActNone = 0, kActSelu = 1, kActSigmoid = 2, kActLeakyRelu = 3, kActRelu = 4 };
enum : int { kGreater = 0, kEqual = 1 };
constexpr int kRadius = 2;        // NMS and soft-argmax window radius
constexpr int kScanBlock = 256;   // elements handled by one thread in the compaction kernels
constexpr int kMaxPyramidC = 128; // channels the descriptor kernels on a pyramid can hold per thread

// Storage type <-> float.
__device__ __forceinline__ float ld(float v) { return v; }
__device__ __forceinline__ float ld(__half v) { return __half2float(v); }
__device__ __forceinline__ void st(float* p, float v) { *p = v; }
__device__ __forceinline__ void st(__half* p, float v) { *p = __float2half(v); }

// acc + w * v with one rounding, as the CPU, Metal and WebGPU backends and PyTorch compute it. The file is
// compiled with --fmad=false, so everything that is not a mac() keeps the operation order as written.
template <typename R>
__device__ __forceinline__ float mac(float acc, float w, float v) {
  return fmaf(w, v, acc);
}

// T weights that are adjacent in shared memory, four per load instruction (p is 16-byte aligned).
template <int T>
__device__ __forceinline__ void load_weights(const float* p, float (&w)[T]) {
  if constexpr (T % 4 == 0) {
    #pragma unroll
    for (int t = 0; t < T; t += 4) {
      const float4 v = *reinterpret_cast<const float4*>(p + t);
      w[t] = v.x, w[t + 1] = v.y, w[t + 2] = v.z, w[t + 3] = v.w;
    }
  } else {
    #pragma unroll
    for (int t = 0; t < T; ++t) w[t] = p[t];
  }
}

__device__ __forceinline__ float selu(float x) {
  const float alpha = 1.6732632423543772848170429916717f, scale = 1.0507009873554804934193349852946f;
  return x > 0 ? scale * x : scale * (alpha * (expf(x) - 1.0f));
}

__device__ __forceinline__ float activate(float v, int act) {
  if (act == kActSelu) return selu(v);
  if (act == kActSigmoid) return 1.0f / (1.0f + expf(-v));
  if (act == kActLeakyRelu) return v > 0 ? v : 0.01f * v;
  if (act == kActRelu) return v > 0 ? v : 0.0f;
  return v;
}

__device__ __forceinline__ float clampf(float v, float lo, float hi) { return v < lo ? lo : (hi < v ? hi : v); }

// Bilinear sample with zeros outside the map (PyTorch grid_sample, padding_mode = zeros).
__device__ __forceinline__ void bilinear_setup(float x, float y, int w, int h, int idx[4], float wt[4]) {
  float x0f = floorf(x), y0f = floorf(y);
  int x0 = static_cast<int>(x0f), y0 = static_cast<int>(y0f), x1 = x0 + 1, y1 = y0 + 1;
  float wx1 = x - x0f, wy1 = y - y0f, wx0 = (x0f + 1.0f) - x, wy0 = (y0f + 1.0f) - y;
  const int xs[4] = {x0, x1, x0, x1}, ys[4] = {y0, y0, y1, y1};
  const float ws[4] = {wx0 * wy0, wx1 * wy0, wx0 * wy1, wx1 * wy1};
  for (int i = 0; i < 4; ++i) {
    bool inside = xs[i] >= 0 && xs[i] < w && ys[i] >= 0 && ys[i] < h;
    idx[i] = inside ? ys[i] * w + xs[i] : 0;
    wt[i] = inside ? ws[i] : 0.0f;
  }
}
template <typename P>
__device__ __forceinline__ float bilinear_apply(const P* plane, const int idx[4], const float wt[4]) {
  return wt[0] * ld(plane[idx[0]]) + wt[1] * ld(plane[idx[1]]) + wt[2] * ld(plane[idx[2]]) + wt[3] * ld(plane[idx[3]]);
}

__device__ __forceinline__ int thread_index() { return static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); }

// ---------------------------------------------------------------------------------------------
// Dense kernels. One thread per output element unless noted.
// ---------------------------------------------------------------------------------------------

template <typename R>
__global__ void k_image(const uint8_t* __restrict__ src, int stride, int channels, int w, int h, R* __restrict__ dst) {
  const int pix = thread_index(), hw = h * w;
  if (pix >= hw) return;
  const int y = pix / w, x = pix - y * w;
  const uint8_t* p = src + static_cast<size_t>(y) * stride + x * channels;
  if (channels == 1) {
    const float v = static_cast<float>(p[0]) / 255.0f;
    st(dst + pix, v);
    st(dst + hw + pix, v);
    st(dst + 2 * hw + pix, v);
  } else {
    st(dst + pix, static_cast<float>(p[0]) / 255.0f);
    st(dst + hw + pix, static_cast<float>(p[1]) / 255.0f);
    st(dst + 2 * hw + pix, static_cast<float>(p[2]) / 255.0f);
  }
}

template <typename R>
__global__ void k_pad_replicate(const R* src, int c, int h, int w, int left, int top, int oh, int ow, R* dst) {
  int i = thread_index(), ohw = oh * ow;
  if (i >= c * ohw) return;
  int ch = i / ohw, y = (i % ohw) / ow, x = i % ow;
  int sy = min(max(y - top, 0), h - 1), sx = min(max(x - left, 0), w - 1);
  dst[i] = src[(ch * h + sy) * w + sx];
}

// P: any element type (feature maps, and the float score map in FP16 mode).
template <typename P>
__global__ void k_crop(const P* src, int c, int h, int w, int left, int top, int oh, int ow, P* dst) {
  int i = thread_index(), ohw = oh * ow;
  if (i >= c * ohw) return;
  int ch = i / ohw, y = (i % ohw) / ow, x = i % ow;
  dst[i] = src[(ch * h + y + top) * w + x + left];
}

// Mirror padding helper (needed by conv2d_reflect and pad_reflect).
__device__ __forceinline__ int mirror(int i, int n) { return i < 0 ? -i : (i >= n ? 2 * (n - 1) - i : i); }

// 2D shared-memory tiled 3x3 convolution (zero-pad or reflect-pad):
// Block: (32, 4) = 128 threads; spatial tile: 64x8 (4 pixels/thread: (tx, tx+32) x (2*ty, 2*ty+1)).
// Preserves exact (ic, ky, kx) accumulation order.
template <typename R, typename O, int T, bool Reflect>
__global__ void k_conv3x3_smem(const R* __restrict__ x, const R* __restrict__ weight, const R* __restrict__ bias,
                               int cin, int cout, int h, int w, int act, O* __restrict__ out) {
  constexpr int kTileW = 64, kTileH = 8, kIcTile = 4;
  __shared__ float s_in[kIcTile][kTileH + 2][kTileW + 2];
  __shared__ __align__(16) float s_w[kIcTile][9][T];

  const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 32 + tx;
  const int ob = blockIdx.z, oc0 = ob * T;
  const int blocks_oc = (cout + T - 1) / T;
  const int bx0 = blockIdx.x * kTileW, by0 = blockIdx.y * kTileH;
  const size_t hw = static_cast<size_t>(h) * w;

  float acc00[T], acc01[T], acc10[T], acc11[T];
  #pragma unroll
  for (int t = 0; t < T; ++t) {
    const float bv = (bias && oc0 + t < cout) ? ld(bias[oc0 + t]) : 0.0f;
    acc00[t] = bv;
    acc01[t] = bv;
    acc10[t] = bv;
    acc11[t] = bv;
  }

  for (int ic0 = 0; ic0 < cin; ic0 += kIcTile) {
    const int ic_cnt = min(kIcTile, cin - ic0);
    for (int k = 0; k < 6; ++k) {
      const int idx = tid + k * 128;
      if (idx < (kTileH + 2) * (kTileW + 2)) {
        const int ly = idx / (kTileW + 2), lx = idx - ly * (kTileW + 2);
        const int ry = by0 + ly - 1, rx = bx0 + lx - 1;
        if constexpr (Reflect) {
          const size_t off = static_cast<size_t>(mirror(ry, h)) * w + mirror(rx, w);
          for (int ic = 0; ic < ic_cnt; ++ic)
            s_in[ic][ly][lx] = ld(x[static_cast<size_t>(ic0 + ic) * hw + off]);
        } else {
          const bool ok = ry >= 0 && ry < h && rx >= 0 && rx < w;
          const size_t off = ok ? (static_cast<size_t>(ry) * w + rx) : 0;
          for (int ic = 0; ic < ic_cnt; ++ic)
            s_in[ic][ly][lx] = ok ? ld(x[static_cast<size_t>(ic0 + ic) * hw + off]) : 0.0f;
        }
      }
    }
    const int total_w = ic_cnt * 9 * T;
    for (int idx = tid; idx < total_w; idx += 128) {
      const int t = idx % T, tmp = idx / T, tap = tmp % 9, ic = tmp / 9;
      s_w[ic][tap][t] = ld(weight[(static_cast<size_t>((ic0 + ic) * 9 + tap) * blocks_oc + ob) * T + t]);
    }
    __syncthreads();

    for (int ic = 0; ic < ic_cnt; ++ic) {
      #pragma unroll
      for (int ky = 0; ky < 3; ++ky) {
        #pragma unroll
        for (int kx = 0; kx < 3; ++kx) {
          const float u0 = s_in[ic][2 * ty + ky][tx + kx];
          const float v0 = s_in[ic][2 * ty + ky][tx + 32 + kx];
          const float u1 = s_in[ic][2 * ty + 1 + ky][tx + kx];
          const float v1 = s_in[ic][2 * ty + 1 + ky][tx + 32 + kx];
          float wv[T];
          load_weights<T>(s_w[ic][ky * 3 + kx], wv);
          #pragma unroll
          for (int t = 0; t < T; ++t) {
            const float wt = wv[t];
            acc00[t] = mac<R>(acc00[t], wt, u0);
            acc01[t] = mac<R>(acc01[t], wt, v0);
            acc10[t] = mac<R>(acc10[t], wt, u1);
            acc11[t] = mac<R>(acc11[t], wt, v1);
          }
        }
      }
    }
    __syncthreads();
  }

  const int x0 = bx0 + tx, x1 = x0 + 32;
  const int y0 = by0 + 2 * ty, y1 = y0 + 1;
  if (y0 < h) {
    if (x0 < w) {
      const size_t pix = static_cast<size_t>(y0) * w + x0;
      #pragma unroll
      for (int t = 0; t < T; ++t)
        if (oc0 + t < cout) st(out + static_cast<size_t>(oc0 + t) * hw + pix, activate(acc00[t], act));
    }
    if (x1 < w) {
      const size_t pix = static_cast<size_t>(y0) * w + x1;
      #pragma unroll
      for (int t = 0; t < T; ++t)
        if (oc0 + t < cout) st(out + static_cast<size_t>(oc0 + t) * hw + pix, activate(acc01[t], act));
    }
  }
  if (y1 < h) {
    if (x0 < w) {
      const size_t pix = static_cast<size_t>(y1) * w + x0;
      #pragma unroll
      for (int t = 0; t < T; ++t)
        if (oc0 + t < cout) st(out + static_cast<size_t>(oc0 + t) * hw + pix, activate(acc10[t], act));
    }
    if (x1 < w) {
      const size_t pix = static_cast<size_t>(y1) * w + x1;
      #pragma unroll
      for (int t = 0; t < T; ++t)
        if (oc0 + t < cout) st(out + static_cast<size_t>(oc0 + t) * hw + pix, activate(acc11[t], act));
    }
  }
}

// 2-group (256 threads) shared-input 3x3 convolution: 32 output channels per block sharing s_in (halves DRAM reads of x).
// Block: (32, 4, 2) = 256 threads; spatial tile: 64x8 (4 pixels/thread, 16 channels/thread).
template <typename R, typename O, bool Reflect>
__global__ void __launch_bounds__(256, 2)
k_conv3x3_smem_m32(const R* __restrict__ x, const R* __restrict__ weight, const R* __restrict__ bias,
                   int cin, int cout, int h, int w, int act, O* __restrict__ out) {
  constexpr int kTileW = 64, kTileH = 8, kIcTile = 4, T = 16;
  __shared__ float s_in[kIcTile][kTileH + 2][kTileW + 2];
  __shared__ __align__(16) float s_w[kIcTile][9][32];

  const int tx = threadIdx.x, ty = threadIdx.y, oz = threadIdx.z;
  const int tid = (oz * 4 + ty) * 32 + tx;
  const int ob32 = blockIdx.z;
  const int ob16 = ob32 * 2 + oz;
  const int oc0 = ob16 * T;
  const int blocks16 = (cout + T - 1) / T;
  const int bx0 = blockIdx.x * kTileW, by0 = blockIdx.y * kTileH;
  const size_t hw = static_cast<size_t>(h) * w;

  float acc00[T], acc01[T], acc10[T], acc11[T];
  #pragma unroll
  for (int t = 0; t < T; ++t) {
    const float bv = (bias && oc0 + t < cout) ? ld(bias[oc0 + t]) : 0.0f;
    acc00[t] = bv;
    acc01[t] = bv;
    acc10[t] = bv;
    acc11[t] = bv;
  }

  for (int ic0 = 0; ic0 < cin; ic0 += kIcTile) {
    const int ic_cnt = min(kIcTile, cin - ic0);
    for (int idx = tid; idx < (kTileH + 2) * (kTileW + 2); idx += 256) {
      const int ly = idx / (kTileW + 2), lx = idx - ly * (kTileW + 2);
      const int ry = by0 + ly - 1, rx = bx0 + lx - 1;
      if constexpr (Reflect) {
        const size_t off = static_cast<size_t>(mirror(ry, h)) * w + mirror(rx, w);
        for (int ic = 0; ic < ic_cnt; ++ic)
          s_in[ic][ly][lx] = ld(x[static_cast<size_t>(ic0 + ic) * hw + off]);
      } else {
        const bool ok = ry >= 0 && ry < h && rx >= 0 && rx < w;
        const size_t off = ok ? (static_cast<size_t>(ry) * w + rx) : 0;
        for (int ic = 0; ic < ic_cnt; ++ic)
          s_in[ic][ly][lx] = ok ? ld(x[static_cast<size_t>(ic0 + ic) * hw + off]) : 0.0f;
      }
    }
    const int total_w = ic_cnt * 9 * 32;
    for (int idx = tid; idx < total_w; idx += 256) {
      const int m = idx & 31, tmp = idx >> 5, tap = tmp % 9, ic = tmp / 9;
      const int g16 = ob32 * 2 + (m >> 4), loc = m & 15;
      s_w[ic][tap][m] =
          (g16 < blocks16) ? ld(weight[(static_cast<size_t>((ic0 + ic) * 9 + tap) * blocks16 + g16) * 16 + loc]) : 0.0f;
    }
    __syncthreads();

    for (int ic = 0; ic < ic_cnt; ++ic) {
      #pragma unroll
      for (int ky = 0; ky < 3; ++ky) {
        #pragma unroll
        for (int kx = 0; kx < 3; ++kx) {
          const float u0 = s_in[ic][2 * ty + ky][tx + kx];
          const float v0 = s_in[ic][2 * ty + ky][tx + 32 + kx];
          const float u1 = s_in[ic][2 * ty + 1 + ky][tx + kx];
          const float v1 = s_in[ic][2 * ty + 1 + ky][tx + 32 + kx];
          float wv[T];
          load_weights<T>(&s_w[ic][ky * 3 + kx][oz * 16], wv);
          #pragma unroll
          for (int t = 0; t < T; ++t) {
            const float wt = wv[t];
            acc00[t] = mac<R>(acc00[t], wt, u0);
            acc01[t] = mac<R>(acc01[t], wt, v0);
            acc10[t] = mac<R>(acc10[t], wt, u1);
            acc11[t] = mac<R>(acc11[t], wt, v1);
          }
        }
      }
    }
    __syncthreads();
  }

  const int x0 = bx0 + tx, x1 = x0 + 32;
  const int y0 = by0 + 2 * ty, y1 = y0 + 1;
  if (y0 < h) {
    if (x0 < w) {
      const size_t pix = static_cast<size_t>(y0) * w + x0;
      #pragma unroll
      for (int t = 0; t < T; ++t)
        if (oc0 + t < cout) st(out + static_cast<size_t>(oc0 + t) * hw + pix, activate(acc00[t], act));
    }
    if (x1 < w) {
      const size_t pix = static_cast<size_t>(y0) * w + x1;
      #pragma unroll
      for (int t = 0; t < T; ++t)
        if (oc0 + t < cout) st(out + static_cast<size_t>(oc0 + t) * hw + pix, activate(acc01[t], act));
    }
  }
  if (y1 < h) {
    if (x0 < w) {
      const size_t pix = static_cast<size_t>(y1) * w + x0;
      #pragma unroll
      for (int t = 0; t < T; ++t)
        if (oc0 + t < cout) st(out + static_cast<size_t>(oc0 + t) * hw + pix, activate(acc10[t], act));
    }
    if (x1 < w) {
      const size_t pix = static_cast<size_t>(y1) * w + x1;
      #pragma unroll
      for (int t = 0; t < T; ++t)
        if (oc0 + t < cout) st(out + static_cast<size_t>(oc0 + t) * hw + pix, activate(acc11[t], act));
    }
  }
}

// Compact 2D shared-memory 3x3 conv for small spatial maps (e.g. 20x15, 60x34, 80x60) where 64x8 tiles underfill SMs.
// Block: (TileW, TileH) = TileW * TileH threads (1 pixel/thread); exact (ic, ky, kx) accumulation order.
template <typename R, typename O, int TileW, int TileH, int T, bool Reflect>
__global__ void k_conv3x3_small(const R* __restrict__ x, const R* __restrict__ weight, const R* __restrict__ bias,
                                int cin, int cout, int h, int w, int act, O* __restrict__ out) {
  constexpr int kIcTile = 4, kThreads = TileW * TileH;
  __shared__ float s_in[kIcTile][TileH + 2][TileW + 2];
  __shared__ __align__(16) float s_w[kIcTile][9][T];

  const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * TileW + tx;
  const int ob = blockIdx.z, oc0 = ob * T;
  const int blocks_oc = (cout + T - 1) / T;
  const int bx0 = blockIdx.x * TileW, by0 = blockIdx.y * TileH;
  const size_t hw = static_cast<size_t>(h) * w;

  float acc[T];
  #pragma unroll
  for (int t = 0; t < T; ++t) acc[t] = (bias && oc0 + t < cout) ? ld(bias[oc0 + t]) : 0.0f;

  for (int ic0 = 0; ic0 < cin; ic0 += kIcTile) {
    const int ic_cnt = min(kIcTile, cin - ic0);
    for (int idx = tid; idx < (TileH + 2) * (TileW + 2); idx += kThreads) {
      const int ly = idx / (TileW + 2), lx = idx - ly * (TileW + 2);
      const int ry = by0 + ly - 1, rx = bx0 + lx - 1;
      if constexpr (Reflect) {
        const size_t off = static_cast<size_t>(mirror(ry, h)) * w + mirror(rx, w);
        for (int ic = 0; ic < ic_cnt; ++ic)
          s_in[ic][ly][lx] = ld(x[static_cast<size_t>(ic0 + ic) * hw + off]);
      } else {
        const bool ok = ry >= 0 && ry < h && rx >= 0 && rx < w;
        const size_t off = ok ? (static_cast<size_t>(ry) * w + rx) : 0;
        for (int ic = 0; ic < ic_cnt; ++ic)
          s_in[ic][ly][lx] = ok ? ld(x[static_cast<size_t>(ic0 + ic) * hw + off]) : 0.0f;
      }
    }
    const int total_w = ic_cnt * 9 * T;
    for (int idx = tid; idx < total_w; idx += kThreads) {
      const int t = idx % T, tmp = idx / T, tap = tmp % 9, ic = tmp / 9;
      s_w[ic][tap][t] = ld(weight[(static_cast<size_t>((ic0 + ic) * 9 + tap) * blocks_oc + ob) * T + t]);
    }
    __syncthreads();

    for (int ic = 0; ic < ic_cnt; ++ic) {
      #pragma unroll
      for (int ky = 0; ky < 3; ++ky) {
        #pragma unroll
        for (int kx = 0; kx < 3; ++kx) {
          const float v = s_in[ic][ty + ky][tx + kx];
          float wv[T];
          load_weights<T>(s_w[ic][ky * 3 + kx], wv);
          #pragma unroll
          for (int t = 0; t < T; ++t) acc[t] = mac<R>(acc[t], wv[t], v);
        }
      }
    }
    __syncthreads();
  }

  const int xo = bx0 + tx, yo = by0 + ty;
  if (yo < h && xo < w) {
    const size_t pix = static_cast<size_t>(yo) * w + xo;
    #pragma unroll
    for (int t = 0; t < T; ++t)
      if (oc0 + t < cout) st(out + static_cast<size_t>(oc0 + t) * hw + pix, activate(acc[t], act));
  }
}

// Two 3x3 convolutions in one pass, act(conv2(act1(conv1(x))) [+ 1x1 skip of x]), for layers of at most T channels.
// The maps between the two stay in shared memory: at full resolution these narrow layers are limited by memory
// traffic, and only x is read and only the result is written. Each value accumulates in the order of the separate
// kernels, so FP32 results are the same; in FP16 the maps in between are not rounded to half.
// Block: 32 x 4 x G threads, each with 4 rows and T of the C = G * T channels; output tile 30 x 14, middle tile
// 32 x 16, input tile 34 x 18.
template <typename R, int G, int T, bool Skip>
__global__ void k_conv3x3_pair(const R* __restrict__ x, const R* __restrict__ w1, const R* __restrict__ b1,
                               const R* __restrict__ w2, const R* __restrict__ b2, const R* __restrict__ wd,
                               const R* __restrict__ bd, int cin, int cmid, int cout, int h, int w, int act1, int act,
                               R* __restrict__ out) {
  constexpr int kOutW = 30, kOutH = 14, kMidW = 32, kMidH = 16, kInW = 34, kInH = 18, kIcTile = 4, kRows = 4;
  constexpr int C = G * T, kThreads = 128 * G;
  __shared__ float s_in[kIcTile][kInH][kInW];
  __shared__ float s_mid[C][kMidH][kMidW];
  __shared__ __align__(16) float s_w[kIcTile][9][C];
  __shared__ __align__(16) float s_d[Skip ? kIcTile : 1][C];

  const int tx = threadIdx.x, ty = threadIdx.y, tid = (threadIdx.z * 4 + ty) * 32 + tx;
  const int c0 = threadIdx.z * T;  // this thread's channels
  const int bx0 = blockIdx.x * kOutW, by0 = blockIdx.y * kOutH;
  const size_t hw = static_cast<size_t>(h) * w;

  float acc[kRows][T], skip[Skip ? kRows : 1][T];
  #pragma unroll
  for (int t = 0; t < T; ++t) {
    const float bv = (b1 && c0 + t < cmid) ? ld(b1[c0 + t]) : 0.0f;
    #pragma unroll
    for (int r = 0; r < kRows; ++r) acc[r][t] = bv;
    if constexpr (Skip) {
      const float dv = (bd && c0 + t < cout) ? ld(bd[c0 + t]) : 0.0f;
      #pragma unroll
      for (int r = 0; r < kRows; ++r) skip[r][t] = dv;
    }
  }

  for (int ic0 = 0; ic0 < cin; ic0 += kIcTile) {
    const int ic_cnt = min(kIcTile, cin - ic0);
    for (int idx = tid; idx < kInH * kInW; idx += kThreads) {
      const int ly = idx / kInW, lx = idx - ly * kInW;
      const int ry = by0 + ly - 2, rx = bx0 + lx - 2;
      const bool ok = ry >= 0 && ry < h && rx >= 0 && rx < w;
      const size_t off = ok ? (static_cast<size_t>(ry) * w + rx) : 0;
      for (int ic = 0; ic < ic_cnt; ++ic)
        s_in[ic][ly][lx] = ok ? ld(x[static_cast<size_t>(ic0 + ic) * hw + off]) : 0.0f;
    }
    for (int idx = tid; idx < ic_cnt * 9 * C; idx += kThreads) {
      const int t = idx % C, tmp = idx / C, tap = tmp % 9, ic = tmp / 9;
      s_w[ic][tap][t] = ld(w1[static_cast<size_t>((ic0 + ic) * 9 + tap) * C + t]);
    }
    if constexpr (Skip) {
      if (tid < ic_cnt * C) s_d[tid / C][tid % C] = ld(wd[static_cast<size_t>(ic0) * C + tid]);
    }
    __syncthreads();

    for (int ic = 0; ic < ic_cnt; ++ic) {
      float v[kRows + 2][3];
      #pragma unroll
      for (int j = 0; j < kRows + 2; ++j)
        #pragma unroll
        for (int kx = 0; kx < 3; ++kx) v[j][kx] = s_in[ic][kRows * ty + j][tx + kx];
      #pragma unroll
      for (int tap = 0; tap < 9; ++tap) {
        float wv[T];
        load_weights<T>(&s_w[ic][tap][c0], wv);
        #pragma unroll
        for (int t = 0; t < T; ++t)
          #pragma unroll
          for (int r = 0; r < kRows; ++r) acc[r][t] = mac<R>(acc[r][t], wv[t], v[r + tap / 3][tap % 3]);
      }
      if constexpr (Skip) {  // the output pixel (row, tx) is (row + 2, tx + 2) of the input tile
        float wv[T];
        load_weights<T>(&s_d[ic][c0], wv);
        #pragma unroll
        for (int r = 0; r < kRows; ++r) {
          const float v0 = s_in[ic][kRows * ty + r + 2][tx + 2];
          #pragma unroll
          for (int t = 0; t < T; ++t) skip[r][t] = mac<R>(skip[r][t], wv[t], v0);
        }
      }
    }
    __syncthreads();
  }

  // The middle maps, zero outside the image as the padding of the second convolution.
  #pragma unroll
  for (int r = 0; r < kRows; ++r) {
    const int ly = kRows * ty + r, my = by0 + ly - 1, mx = bx0 + tx - 1;
    const bool ok = my >= 0 && my < h && mx >= 0 && mx < w;
    #pragma unroll
    for (int t = 0; t < T; ++t) s_mid[c0 + t][ly][tx] = ok ? activate(acc[r][t], act1) : 0.0f;
  }
  #pragma unroll
  for (int t = 0; t < T; ++t) {
    const float bv = (b2 && c0 + t < cout) ? ld(b2[c0 + t]) : 0.0f;
    #pragma unroll
    for (int r = 0; r < kRows; ++r) acc[r][t] = bv;
  }

  // Threads past the output tile (columns 30, 31, rows 14, 15) compute values nobody stores, from clamped positions.
  for (int ic0 = 0; ic0 < cmid; ic0 += kIcTile) {
    const int ic_cnt = min(kIcTile, cmid - ic0);
    for (int idx = tid; idx < ic_cnt * 9 * C; idx += kThreads) {
      const int t = idx % C, tmp = idx / C, tap = tmp % 9, ic = tmp / 9;
      s_w[ic][tap][t] = ld(w2[static_cast<size_t>((ic0 + ic) * 9 + tap) * C + t]);
    }
    __syncthreads();
    for (int ic = 0; ic < ic_cnt; ++ic) {
      float v[kRows + 2][3];
      #pragma unroll
      for (int j = 0; j < kRows + 2; ++j)
        #pragma unroll
        for (int kx = 0; kx < 3; ++kx)
          v[j][kx] = s_mid[ic0 + ic][min(kRows * ty + j, kMidH - 1)][min(tx + kx, kMidW - 1)];
      #pragma unroll
      for (int tap = 0; tap < 9; ++tap) {
        float wv[T];
        load_weights<T>(&s_w[ic][tap][c0], wv);
        #pragma unroll
        for (int t = 0; t < T; ++t)
          #pragma unroll
          for (int r = 0; r < kRows; ++r) acc[r][t] = mac<R>(acc[r][t], wv[t], v[r + tap / 3][tap % 3]);
      }
    }
    __syncthreads();
  }

  const int xo = bx0 + tx;
  if (tx >= kOutW || xo >= w) return;
  #pragma unroll
  for (int r = 0; r < kRows; ++r) {
    const int ly = kRows * ty + r, yo = by0 + ly;
    if (ly >= kOutH || yo >= h) continue;
    const size_t pix = static_cast<size_t>(yo) * w + xo;
    #pragma unroll
    for (int t = 0; t < T; ++t)
      if (c0 + t < cout) {
        const float v = Skip ? acc[r][t] + skip[Skip ? r : 0][t] : acc[r][t];
        st(out + static_cast<size_t>(c0 + t) * hw + pix, activate(v, act));
      }
  }
}

// 2D shared-memory tiled 5x5 convolution (zero-pad or reflect-pad), e.g. RaCo's 12->1 ranker head.
// Block: (32, 4) = 128 threads; spatial tile: 64x8 (4 pixels/thread).
template <typename R, typename O, int T, bool Reflect>
__global__ void k_conv5x5_smem(const R* __restrict__ x, const R* __restrict__ weight, const R* __restrict__ bias,
                               int cin, int cout, int h, int w, int act, O* __restrict__ out) {
  constexpr int kTileW = 64, kTileH = 8, kIcTile = 4;
  __shared__ float s_in[kIcTile][kTileH + 4][kTileW + 4];
  __shared__ __align__(16) float s_w[kIcTile][25][T];

  const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 32 + tx;
  const int ob = blockIdx.z, oc0 = ob * T;
  const int blocks_oc = (cout + T - 1) / T;
  const int bx0 = blockIdx.x * kTileW, by0 = blockIdx.y * kTileH;
  const size_t hw = static_cast<size_t>(h) * w;

  float acc00[T], acc01[T], acc10[T], acc11[T];
  #pragma unroll
  for (int t = 0; t < T; ++t) {
    const float bv = (bias && oc0 + t < cout) ? ld(bias[oc0 + t]) : 0.0f;
    acc00[t] = bv;
    acc01[t] = bv;
    acc10[t] = bv;
    acc11[t] = bv;
  }

  for (int ic0 = 0; ic0 < cin; ic0 += kIcTile) {
    const int ic_cnt = min(kIcTile, cin - ic0);
    for (int idx = tid; idx < (kTileH + 4) * (kTileW + 4); idx += 128) {
      const int ly = idx / (kTileW + 4), lx = idx - ly * (kTileW + 4);
      const int ry = by0 + ly - 2, rx = bx0 + lx - 2;
      if constexpr (Reflect) {
        const size_t off = static_cast<size_t>(mirror(ry, h)) * w + mirror(rx, w);
        for (int ic = 0; ic < ic_cnt; ++ic)
          s_in[ic][ly][lx] = ld(x[static_cast<size_t>(ic0 + ic) * hw + off]);
      } else {
        const bool ok = ry >= 0 && ry < h && rx >= 0 && rx < w;
        const size_t off = ok ? (static_cast<size_t>(ry) * w + rx) : 0;
        for (int ic = 0; ic < ic_cnt; ++ic)
          s_in[ic][ly][lx] = ok ? ld(x[static_cast<size_t>(ic0 + ic) * hw + off]) : 0.0f;
      }
    }
    const int total_w = ic_cnt * 25 * T;
    for (int idx = tid; idx < total_w; idx += 128) {
      const int t = idx % T, tmp = idx / T, tap = tmp % 25, ic = tmp / 25;
      s_w[ic][tap][t] = ld(weight[(static_cast<size_t>((ic0 + ic) * 25 + tap) * blocks_oc + ob) * T + t]);
    }
    __syncthreads();

    for (int ic = 0; ic < ic_cnt; ++ic) {
      for (int ky = 0; ky < 5; ++ky) {
        #pragma unroll
        for (int kx = 0; kx < 5; ++kx) {
          const float u0 = s_in[ic][2 * ty + ky][tx + kx];
          const float v0 = s_in[ic][2 * ty + ky][tx + 32 + kx];
          const float u1 = s_in[ic][2 * ty + 1 + ky][tx + kx];
          const float v1 = s_in[ic][2 * ty + 1 + ky][tx + 32 + kx];
          float wv[T];
          load_weights<T>(s_w[ic][ky * 5 + kx], wv);
          #pragma unroll
          for (int t = 0; t < T; ++t) {
            const float wt = wv[t];
            acc00[t] = mac<R>(acc00[t], wt, u0);
            acc01[t] = mac<R>(acc01[t], wt, v0);
            acc10[t] = mac<R>(acc10[t], wt, u1);
            acc11[t] = mac<R>(acc11[t], wt, v1);
          }
        }
      }
    }
    __syncthreads();
  }

  const int x0 = bx0 + tx, x1 = x0 + 32;
  const int y0 = by0 + 2 * ty, y1 = y0 + 1;
  if (y0 < h) {
    if (x0 < w) {
      const size_t pix = static_cast<size_t>(y0) * w + x0;
      #pragma unroll
      for (int t = 0; t < T; ++t)
        if (oc0 + t < cout) st(out + static_cast<size_t>(oc0 + t) * hw + pix, activate(acc00[t], act));
    }
    if (x1 < w) {
      const size_t pix = static_cast<size_t>(y0) * w + x1;
      #pragma unroll
      for (int t = 0; t < T; ++t)
        if (oc0 + t < cout) st(out + static_cast<size_t>(oc0 + t) * hw + pix, activate(acc01[t], act));
    }
  }
  if (y1 < h) {
    if (x0 < w) {
      const size_t pix = static_cast<size_t>(y1) * w + x0;
      #pragma unroll
      for (int t = 0; t < T; ++t)
        if (oc0 + t < cout) st(out + static_cast<size_t>(oc0 + t) * hw + pix, activate(acc10[t], act));
    }
    if (x1 < w) {
      const size_t pix = static_cast<size_t>(y1) * w + x1;
      #pragma unroll
      for (int t = 0; t < T; ++t)
        if (oc0 + t < cout) st(out + static_cast<size_t>(oc0 + t) * hw + pix, activate(acc11[t], act));
    }
  }
}

// 2D shared-weight + 2-pixel register-tiled 1x1 convolution / deform sum, with optional residual add.
// Block: 256 threads; tile: 512 pixels, T output channels per thread.
template <typename R, typename O, int T>
__global__ void k_conv1x1_smem(const R* __restrict__ x, const R* __restrict__ weight, const R* __restrict__ bias,
                               const R* __restrict__ res, int taps, int cout, int hw, int act, O* __restrict__ out) {
  constexpr int kKTile = 32;
  __shared__ __align__(16) float s_w[kKTile][T];

  const int tid = threadIdx.x;
  const int ob = blockIdx.y, oc0 = ob * T;
  const int blocks_oc = (cout + T - 1) / T;
  const int pix0 = blockIdx.x * 512 + tid;
  const int pix1 = pix0 + 256;
  const bool v0_ok = pix0 < hw, v1_ok = pix1 < hw;

  float acc0[T], acc1[T];
  #pragma unroll
  for (int t = 0; t < T; ++t) {
    float bv = (bias && oc0 + t < cout) ? ld(bias[oc0 + t]) : 0.0f;
    acc0[t] = bv;
    acc1[t] = bv;
  }

  for (int k0 = 0; k0 < taps; k0 += kKTile) {
    const int k_cnt = min(kKTile, taps - k0);
    const int total_w = k_cnt * T;
    for (int idx = tid; idx < total_w; idx += 256) {
      const int t = idx % T, k = idx / T;
      s_w[k][t] = ld(weight[(static_cast<size_t>(k0 + k) * blocks_oc + ob) * T + t]);
    }
    __syncthreads();

    for (int k = 0; k < k_cnt; ++k) {
      const R* plane = x + static_cast<size_t>(k0 + k) * hw;
      const float v0 = v0_ok ? ld(plane[pix0]) : 0.0f;
      const float v1 = v1_ok ? ld(plane[pix1]) : 0.0f;
      float wv[T];
      load_weights<T>(s_w[k], wv);
      #pragma unroll
      for (int t = 0; t < T; ++t) {
        const float wt = wv[t];
        acc0[t] = mac<R>(acc0[t], wt, v0);
        acc1[t] = mac<R>(acc1[t], wt, v1);
      }
    }
    __syncthreads();
  }

  if (v0_ok) {
    #pragma unroll
    for (int t = 0; t < T; ++t)
      if (oc0 + t < cout) {
        const size_t oi = static_cast<size_t>(oc0 + t) * hw + pix0;
        const float v = res ? (ld(res[oi]) + acc0[t]) : acc0[t];
        st(out + oi, activate(v, act));
      }
  }
  if (v1_ok) {
    #pragma unroll
    for (int t = 0; t < T; ++t)
      if (oc0 + t < cout) {
        const size_t oi = static_cast<size_t>(oc0 + t) * hw + pix1;
        const float v = res ? (ld(res[oi]) + acc1[t]) : acc1[t];
        st(out + oi, activate(v, act));
      }
  }
}

// Compact shared-weight 1x1 conv / deform_sum for small spatial maps (hw <= 4096) where 512-pix tiles underfill SMs.
// Block: BN threads (32 or 64), 1 pixel/thread, T output channels/thread; optional residual add.
template <typename R, typename O, int T, int BN>
__global__ void k_conv1x1_small(const R* __restrict__ x, const R* __restrict__ weight, const R* __restrict__ bias,
                                const R* __restrict__ res, int taps, int cout, int hw, int act, O* __restrict__ out) {
  constexpr int kKTile = 32;
  __shared__ __align__(16) float s_w[kKTile][T];

  const int tid = threadIdx.x;
  const int ob = blockIdx.y, oc0 = ob * T;
  const int blocks_oc = (cout + T - 1) / T;
  const int pix = blockIdx.x * BN + tid;
  const bool ok = pix < hw;

  float acc[T];
  #pragma unroll
  for (int t = 0; t < T; ++t) acc[t] = (bias && oc0 + t < cout) ? ld(bias[oc0 + t]) : 0.0f;

  for (int k0 = 0; k0 < taps; k0 += kKTile) {
    const int k_cnt = min(kKTile, taps - k0);
    const int total_w = k_cnt * T;
    for (int idx = tid; idx < total_w; idx += BN) {
      const int t = idx % T, k = idx / T;
      s_w[k][t] = ld(weight[(static_cast<size_t>(k0 + k) * blocks_oc + ob) * T + t]);
    }
    if constexpr (BN > 32) __syncthreads();
    else __syncwarp();

    for (int k = 0; k < k_cnt; ++k) {
      const float v = ok ? ld(x[static_cast<size_t>(k0 + k) * hw + pix]) : 0.0f;
      float wv[T];
      load_weights<T>(s_w[k], wv);
      #pragma unroll
      for (int t = 0; t < T; ++t) acc[t] = mac<R>(acc[t], wv[t], v);
    }
    if constexpr (BN > 32) __syncthreads();
    else __syncwarp();
  }

  if (ok) {
    #pragma unroll
    for (int t = 0; t < T; ++t)
      if (oc0 + t < cout) {
        const size_t oi = static_cast<size_t>(oc0 + t) * hw + pix;
        const float v = res ? (ld(res[oi]) + acc[t]) : acc[t];
        st(out + oi, activate(v, act));
      }
  }
}

__device__ __forceinline__ uint32_t pack_h2(__half a, __half b) {
  return static_cast<uint32_t>(__half_as_ushort(a)) | (static_cast<uint32_t>(__half_as_ushort(b)) << 16);
}

// Unified Tensor Core MMA: D[16x8] += A[16x16] * B[16x8] (FP16 inputs -> FP32 accumulators).
// Uses m16n8k16 on Ampere/Ada/Hopper/Blackwell (sm_80+) and 2x m16n8k8 on Turing (sm_75) with identical
// per-thread register layout: d0=(g,2t), d1=(g,2t+1), d2=(g+8,2t), d3=(g+8,2t+1) for g=lane>>2, t=lane&3.
__device__ __forceinline__ void mma_m16n8k16(float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1,
                                             uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(b0));
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a2), "r"(a3), "r"(b1));
#endif
}

// Turing+ (sm_75+) PTX Tensor Core FP16->FP32 3x3 convolution (zero-pad or reflect-pad).
// Zero s_b copy, zero s_w SMEM (weights packed for coalesced L1 loads), 1 barrier per 16 cin,
// and coalesced SMEM-staged global output writes (reusing s_in storage via union).
template <int BM, int TileW, int TileH, bool Reflect>
__global__ void k_conv3x3_mma(const __half* __restrict__ x, const uint32_t* __restrict__ w_mma,
                              const __half* __restrict__ bias, int cin, int cout, int h, int w, int act,
                              __half* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  constexpr int kWarpsM = BM / 16;
  constexpr int kWarpsH = TileH / 2;  // 2 output rows per warp
  constexpr int kNTiles = TileW / 8;  // 2 or 4 n=8 tiles per row
  constexpr int kThreads = kWarpsM * kWarpsH * 32;
  constexpr int kHaloW = TileW + 2, kHaloH = TileH + 2, kHaloN = kHaloW * kHaloH;

  // Layout s_in[k_hi][ly][lx][k_lo]: stride along lx is 4 banks -> 0-way bank conflicts for all 32 lanes!
  union Smem {
    uint32_t s_in[2][kHaloH][kHaloW][4];
    __half s_out[BM][TileH][TileW];
  };
  __shared__ Smem sm;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5, lane = tid & 31;
  const int groupID = lane >> 2, tid_g = lane & 3;
  const int wm = warp_id / kWarpsH, wh = warp_id % kWarpsH;
  const int bx0 = blockIdx.x * TileW, by0 = blockIdx.y * TileH;
  const int ob16 = blockIdx.z * kWarpsM + wm;
  const int oc_base = ob16 * 16;
  const int oc_blocks = (cout + 15) / 16;
  const size_t hw = static_cast<size_t>(h) * w;

  float acc[2][kNTiles][4];
  #pragma unroll
  for (int r = 0; r < 2; ++r)
    #pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt)
      #pragma unroll
      for (int q = 0; q < 4; ++q) acc[r][nt][q] = 0.0f;

  const __half zero_h = __float2half(0.0f);
  const int ic_blocks = (cin + 15) / 16;
  for (int ib = 0; ib < ic_blocks; ++ib) {
    const int ic0 = ib * 16;
    for (int idx = tid; idx < kHaloN; idx += kThreads) {
      const int ly = idx / kHaloW, lx = idx - ly * kHaloW;
      int sy = by0 + ly - 1, sx = bx0 + lx - 1;
      bool ok = true;
      if constexpr (Reflect) {
        sy = mirror(sy, h);
        sx = mirror(sx, w);
      } else {
        ok = (sy >= 0 && sy < h && sx >= 0 && sx < w);
      }
      if (!ok) {
        #pragma unroll
        for (int p = 0; p < 8; ++p) sm.s_in[p >> 2][ly][lx][p & 3] = 0u;
      } else {
        const size_t off = static_cast<size_t>(sy) * w + sx;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
          const int c0 = ic0 + 2 * p, c1 = c0 + 1;
          const __half v0 = (c0 < cin) ? x[static_cast<size_t>(c0) * hw + off] : zero_h;
          const __half v1 = (c1 < cin) ? x[static_cast<size_t>(c1) * hw + off] : zero_h;
          sm.s_in[p >> 2][ly][lx][p & 3] = pack_h2(v0, v1);
        }
      }
    }
    __syncthreads();

    if (ob16 < oc_blocks) {
      const int row_in0 = wh * 2;
      #pragma unroll
      for (int ky = 0; ky < 3; ++ky) {
        #pragma unroll
        for (int kx = 0; kx < 3; ++kx) {
          const int tap = ky * 3 + kx;
          const uint32_t* wp = w_mma + (static_cast<size_t>((ib * 9 + tap) * oc_blocks + ob16) * 128);
          const uint32_t a0 = wp[groupID * 4 + tid_g];
          const uint32_t a1 = wp[(groupID + 8) * 4 + tid_g];
          const uint32_t a2 = wp[64 + groupID * 4 + tid_g];
          const uint32_t a3 = wp[64 + (groupID + 8) * 4 + tid_g];
          #pragma unroll
          for (int r = 0; r < 2; ++r) {
            const int ly = row_in0 + r + ky;
            #pragma unroll
            for (int nt = 0; nt < kNTiles; ++nt) {
              const int lx = nt * 8 + groupID + kx;
              const uint32_t b0 = sm.s_in[0][ly][lx][tid_g];
              const uint32_t b1 = sm.s_in[1][ly][lx][tid_g];
              mma_m16n8k16(acc[r][nt][0], acc[r][nt][1], acc[r][nt][2], acc[r][nt][3], a0, a1, a2, a3, b0, b1);
            }
          }
        }
      }
    }
    __syncthreads();
  }

  // Stage activated outputs into sm.s_out so global stores are 100% coalesced (64B full sectors along x).
  if (ob16 < oc_blocks) {
    const int lm0 = wm * 16 + groupID, lm1 = lm0 + 8;
    const int m0 = oc_base + groupID, m1 = m0 + 8;
    const float b0 = (bias && m0 < cout) ? ld(bias[m0]) : 0.0f;
    const float b1 = (bias && m1 < cout) ? ld(bias[m1]) : 0.0f;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int ly = wh * 2 + r;
      #pragma unroll
      for (int nt = 0; nt < kNTiles; ++nt) {
        const int lx0 = nt * 8 + tid_g * 2;
        sm.s_out[lm0][ly][lx0] = __float2half(activate(acc[r][nt][0] + b0, act));
        sm.s_out[lm0][ly][lx0 + 1] = __float2half(activate(acc[r][nt][1] + b0, act));
        sm.s_out[lm1][ly][lx0] = __float2half(activate(acc[r][nt][2] + b1, act));
        sm.s_out[lm1][ly][lx0 + 1] = __float2half(activate(acc[r][nt][3] + b1, act));
      }
    }
  }
  __syncthreads();

  constexpr int kTotalOut = BM * TileH * TileW;
  for (int idx = tid; idx < kTotalOut; idx += kThreads) {
    const int lx = idx & (TileW - 1);
    const int tmp = idx / TileW;
    const int ly = tmp & (TileH - 1);
    const int m = tmp / TileH;
    const int oc = blockIdx.z * BM + m;
    const int y = by0 + ly, xo = bx0 + lx;
    if (oc < cout && y < h && xo < w)
      out[static_cast<size_t>(oc) * hw + static_cast<size_t>(y) * w + xo] = sm.s_out[m][ly][lx];
  }
#endif
}

// Turing+ (sm_75+) PTX Tensor Core FP16->FP32 stride-2 3x3 convolution (for XFeat).
// Output tile: 16x4 (2 warps on H, 2 rows/warp x 2 n=8 tiles); input halo split by even/odd x for 0 bank conflicts!
template <int BM>
__global__ void k_conv3x3_s2_mma(const __half* __restrict__ x, const uint32_t* __restrict__ w_mma,
                                 const __half* __restrict__ bias, int cin, int cout, int h, int w, int oh, int ow,
                                 int act, __half* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  constexpr int kOutW = 16, kOutH = 4, kInW = 2 * kOutW + 1, kInH = 2 * kOutH + 1;
  constexpr int kWarpsM = BM / 16, kWarpsH = kOutH / 2;  // 2
  constexpr int kThreads = kWarpsM * kWarpsH * 32;       // 64 or 128

  // Split even/odd lx so stride-2 reads s_in[eo][k_hi][ly][lx>>1][k_lo] have stride 4 banks -> 0 bank conflicts!
  union Smem {
    uint32_t s_in[2][2][kInH][kOutW + 1][4];
    __half s_out[BM][kOutH][kOutW];
  };
  __shared__ Smem sm;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5, lane = tid & 31;
  const int groupID = lane >> 2, tid_g = lane & 3;
  const int wm = warp_id / kWarpsH, wh = warp_id % kWarpsH;
  const int bx0 = blockIdx.x * kOutW, by0 = blockIdx.y * kOutH;
  const int ob16 = blockIdx.z * kWarpsM + wm;
  const int oc_base = ob16 * 16;
  const int oc_blocks = (cout + 15) / 16;
  const size_t in_hw = static_cast<size_t>(h) * w, out_hw = static_cast<size_t>(oh) * ow;

  float acc[2][2][4];
  #pragma unroll
  for (int r = 0; r < 2; ++r)
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt)
      #pragma unroll
      for (int q = 0; q < 4; ++q) acc[r][nt][q] = 0.0f;

  const __half zero_h = __float2half(0.0f);
  const int ic_blocks = (cin + 15) / 16;
  for (int ib = 0; ib < ic_blocks; ++ib) {
    const int ic0 = ib * 16;
    for (int idx = tid; idx < kInH * kInW; idx += kThreads) {
      const int ly = idx / kInW, lx = idx - ly * kInW;
      const int sy = 2 * by0 + ly - 1, sx = 2 * bx0 + lx - 1;
      const int eo = lx & 1, hx = lx >> 1;
      if (sy >= 0 && sy < h && sx >= 0 && sx < w) {
        const size_t off = static_cast<size_t>(sy) * w + sx;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
          const int c0 = ic0 + 2 * p, c1 = c0 + 1;
          const __half v0 = (c0 < cin) ? x[static_cast<size_t>(c0) * in_hw + off] : zero_h;
          const __half v1 = (c1 < cin) ? x[static_cast<size_t>(c1) * in_hw + off] : zero_h;
          sm.s_in[eo][p >> 2][ly][hx][p & 3] = pack_h2(v0, v1);
        }
      } else {
        #pragma unroll
        for (int p = 0; p < 8; ++p) sm.s_in[eo][p >> 2][ly][hx][p & 3] = 0u;
      }
    }
    __syncthreads();

    if (ob16 < oc_blocks) {
      #pragma unroll
      for (int ky = 0; ky < 3; ++ky) {
        #pragma unroll
        for (int kx = 0; kx < 3; ++kx) {
          const int tap = ky * 3 + kx;
          const uint32_t* wp = w_mma + (static_cast<size_t>((ib * 9 + tap) * oc_blocks + ob16) * 128);
          const uint32_t a0 = wp[groupID * 4 + tid_g];
          const uint32_t a1 = wp[(groupID + 8) * 4 + tid_g];
          const uint32_t a2 = wp[64 + groupID * 4 + tid_g];
          const uint32_t a3 = wp[64 + (groupID + 8) * 4 + tid_g];
          const int eo = kx & 1, hx_off = kx >> 1;
          #pragma unroll
          for (int r = 0; r < 2; ++r) {
            const int ly = 2 * (wh * 2 + r) + ky;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
              const int hx = nt * 8 + groupID + hx_off;
              const uint32_t b0 = sm.s_in[eo][0][ly][hx][tid_g];
              const uint32_t b1 = sm.s_in[eo][1][ly][hx][tid_g];
              mma_m16n8k16(acc[r][nt][0], acc[r][nt][1], acc[r][nt][2], acc[r][nt][3], a0, a1, a2, a3, b0, b1);
            }
          }
        }
      }
    }
    __syncthreads();
  }

  if (ob16 < oc_blocks) {
    const int lm0 = wm * 16 + groupID, lm1 = lm0 + 8;
    const int m0 = oc_base + groupID, m1 = m0 + 8;
    const float b0 = (bias && m0 < cout) ? ld(bias[m0]) : 0.0f;
    const float b1 = (bias && m1 < cout) ? ld(bias[m1]) : 0.0f;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int ly = wh * 2 + r;
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int lx0 = nt * 8 + tid_g * 2;
        sm.s_out[lm0][ly][lx0] = __float2half(activate(acc[r][nt][0] + b0, act));
        sm.s_out[lm0][ly][lx0 + 1] = __float2half(activate(acc[r][nt][1] + b0, act));
        sm.s_out[lm1][ly][lx0] = __float2half(activate(acc[r][nt][2] + b1, act));
        sm.s_out[lm1][ly][lx0 + 1] = __float2half(activate(acc[r][nt][3] + b1, act));
      }
    }
  }
  __syncthreads();

  constexpr int kTotalOut = BM * kOutH * kOutW;
  for (int idx = tid; idx < kTotalOut; idx += kThreads) {
    const int lx = idx & (kOutW - 1);
    const int tmp = idx / kOutW;
    const int ly = tmp & (kOutH - 1);
    const int m = tmp / kOutH;
    const int oc = blockIdx.z * BM + m;
    const int y = by0 + ly, xo = bx0 + lx;
    if (oc < cout && y < oh && xo < ow)
      out[static_cast<size_t>(oc) * out_hw + static_cast<size_t>(y) * ow + xo] = sm.s_out[m][ly][lx];
  }
#endif
}

// Turing+ (sm_75+) PTX Tensor Core FP16->FP32 1x1 conv / deform_sum, with optional residual add and
// half or float output (e.g. XFeat's 64->65 float logits). Full-thread coalesced input load, 0 bank conflicts,
// and coalesced SMEM-staged global output writes!
template <int BM, int BN, typename O>
__global__ void k_conv1x1_mma(const __half* __restrict__ x, const uint32_t* __restrict__ w_mma,
                              const __half* __restrict__ bias, const __half* __restrict__ res, int taps, int cout,
                              int hw, int act, O* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  constexpr int kWarpsM = BM / 16, kWarpsN = BN / 32;
  constexpr int kThreads = kWarpsM * kWarpsN * 32;
  union Smem {
    uint32_t s_x[2][BN][4];
    O s_out[BM][BN];
  };
  __shared__ Smem sm;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5, lane = tid & 31;
  const int groupID = lane >> 2, tid_g = lane & 3;
  const int wm = warp_id / kWarpsN, wn = warp_id % kWarpsN;
  const int pix0 = blockIdx.x * BN;
  const int ob16 = blockIdx.y * kWarpsM + wm;
  const int oc_base = ob16 * 16;
  const int oc_blocks = (cout + 15) / 16;

  float acc[4][4];
  #pragma unroll
  for (int nt = 0; nt < 4; ++nt)
    #pragma unroll
    for (int q = 0; q < 4; ++q) acc[nt][q] = 0.0f;

  const __half zero_h = __float2half(0.0f);
  const int k_blocks = (taps + 15) / 16;
  for (int kb = 0; kb < k_blocks; ++kb) {
    const int k0 = kb * 16;
    if constexpr (kThreads == 2 * BN) {
      // All threads active: first BN threads load k_hi=0 (channels 0..7), second BN threads load k_hi=1 (8..15).
      const int k_hi = tid >= BN ? 1 : 0;
      const int n = k_hi ? (tid - BN) : tid;
      const int pix = pix0 + n;
      if (pix < hw) {
        const int cbase = k0 + k_hi * 8;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const int c0 = cbase + 2 * p, c1 = c0 + 1;
          const __half v0 = (c0 < taps) ? x[static_cast<size_t>(c0) * hw + pix] : zero_h;
          const __half v1 = (c1 < taps) ? x[static_cast<size_t>(c1) * hw + pix] : zero_h;
          sm.s_x[k_hi][n][p] = pack_h2(v0, v1);
        }
      } else {
        #pragma unroll
        for (int p = 0; p < 4; ++p) sm.s_x[k_hi][n][p] = 0u;
      }
    } else {
      for (int n = tid; n < BN; n += kThreads) {
        const int pix = pix0 + n;
        if (pix < hw) {
          #pragma unroll
          for (int p = 0; p < 8; ++p) {
            const int c0 = k0 + 2 * p, c1 = c0 + 1;
            const __half v0 = (c0 < taps) ? x[static_cast<size_t>(c0) * hw + pix] : zero_h;
            const __half v1 = (c1 < taps) ? x[static_cast<size_t>(c1) * hw + pix] : zero_h;
            sm.s_x[p >> 2][n][p & 3] = pack_h2(v0, v1);
          }
        } else {
          #pragma unroll
          for (int p = 0; p < 8; ++p) sm.s_x[p >> 2][n][p & 3] = 0u;
        }
      }
    }
    if constexpr (kThreads > 32) __syncthreads();
    else __syncwarp();

    if (ob16 < oc_blocks) {
      const uint32_t* wp = w_mma + (static_cast<size_t>(kb * oc_blocks + ob16) * 128);
      const uint32_t a0 = wp[groupID * 4 + tid_g];
      const uint32_t a1 = wp[(groupID + 8) * 4 + tid_g];
      const uint32_t a2 = wp[64 + groupID * 4 + tid_g];
      const uint32_t a3 = wp[64 + (groupID + 8) * 4 + tid_g];
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int ln = wn * 32 + nt * 8 + groupID;
        const uint32_t b0 = sm.s_x[0][ln][tid_g];
        const uint32_t b1 = sm.s_x[1][ln][tid_g];
        mma_m16n8k16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], a0, a1, a2, a3, b0, b1);
      }
    }
    if constexpr (kThreads > 32) __syncthreads();
    else __syncwarp();
  }

  // Stage outputs into sm.s_out so global writes are 100% coalesced along pixels (64B full sectors).
  if (ob16 < oc_blocks) {
    const int lm0 = wm * 16 + groupID, lm1 = lm0 + 8;
    const int m0 = oc_base + groupID, m1 = m0 + 8;
    const float b0 = (bias && m0 < cout) ? ld(bias[m0]) : 0.0f;
    const float b1 = (bias && m1 < cout) ? ld(bias[m1]) : 0.0f;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int ln0 = wn * 32 + nt * 8 + tid_g * 2;
      const int p0 = pix0 + ln0, p1 = p0 + 1;
      float v0 = acc[nt][0] + b0, v1 = acc[nt][1] + b0;
      float v2 = acc[nt][2] + b1, v3 = acc[nt][3] + b1;
      if (res) {
        if (m0 < cout) {
          const size_t base = static_cast<size_t>(m0) * hw;
          if (p0 < hw) v0 = ld(res[base + p0]) + v0;
          if (p1 < hw) v1 = ld(res[base + p1]) + v1;
        }
        if (m1 < cout) {
          const size_t base = static_cast<size_t>(m1) * hw;
          if (p0 < hw) v2 = ld(res[base + p0]) + v2;
          if (p1 < hw) v3 = ld(res[base + p1]) + v3;
        }
      }
      st(&sm.s_out[lm0][ln0], activate(v0, act));
      st(&sm.s_out[lm0][ln0 + 1], activate(v1, act));
      st(&sm.s_out[lm1][ln0], activate(v2, act));
      st(&sm.s_out[lm1][ln0 + 1], activate(v3, act));
    }
  }
  if constexpr (kThreads > 32) __syncthreads();
  else __syncwarp();

  constexpr int kTotalOut = BM * BN;
  for (int idx = tid; idx < kTotalOut; idx += kThreads) {
    const int n = idx & (BN - 1), m = idx / BN;
    const int oc = blockIdx.y * BM + m, pix = pix0 + n;
    if (oc < cout && pix < hw) out[static_cast<size_t>(oc) * hw + pix] = sm.s_out[m][n];
  }
#endif
}

// General convolution, one thread per output value; weights [cout][cin][k][k]. Used for kernel sizes
// without a tiled kernel.
template <typename R>
__global__ void k_conv2d(const R* x, const R* weight, const R* bias, int cin, int cout, int h, int w, int k, int act,
                         R* out) {
  int i = thread_index(), hw = h * w;
  if (i >= cout * hw) return;
  int oc = i / hw, y = (i % hw) / w, xo = i % w, pad = k / 2;
  float acc = bias ? ld(bias[oc]) : 0.0f;
  const R* wk = weight + static_cast<size_t>(oc) * cin * k * k;
  for (int ic = 0; ic < cin; ++ic, wk += k * k) {
    const R* in = x + static_cast<size_t>(ic) * hw;
    for (int ky = 0; ky < k; ++ky) {
      int sy = y + ky - pad;
      if (sy < 0 || sy >= h) continue;
      for (int kx = 0; kx < k; ++kx) {
        int sx = xo + kx - pad;
        if (sx < 0 || sx >= w) continue;
        acc = mac<R>(acc, ld(wk[ky * k + kx]), ld(in[sy * w + sx]));
      }
    }
  }
  st(out + i, activate(acc, act));
}

// Weights of the tiled kernels are stored tap-major: w[tap * cpad + oc], tap = (ic * K + ky) * K + kx,
// cpad = cout rounded up to the tile size T (zeros in the padding), so the T weights one thread needs
// for a tap are adjacent.
//
// Convolution, T output channels per thread for one pixel, KxK kernel known at compile time. Each input
// value is read once for all T outputs, and each output accumulates in the order of k_conv2d, so the
// results are identical. Grid: ceil(cout / T) * h * w, pixel fastest.
// O is the output storage type: R, or float for the score map in FP16 mode.
template <typename R, typename O, int T, int K>
__global__ void k_conv2d_tile(const R* x, const R* weight, const R* bias, int cin, int cout, int h, int w, int act,
                              O* out) {
  const int hw = h * w, blocks = (cout + T - 1) / T;
  const int i = thread_index();
  if (i >= blocks * hw) return;
  const int ob = i / hw, pix = i % hw, y = pix / w, xo = pix % w, pad = K / 2, oc0 = ob * T;
  float acc[T];
  #pragma unroll
  for (int t = 0; t < T; ++t) acc[t] = bias && oc0 + t < cout ? ld(bias[oc0 + t]) : 0.0f;
  for (int ic = 0; ic < cin; ++ic) {
    const R* in = x + static_cast<size_t>(ic) * hw;
    const int wic = ic * K * K;
    for (int ky = 0; ky < K; ++ky) {
      const int sy = y + ky - pad;
      if (sy < 0 || sy >= h) continue;
      for (int kx = 0; kx < K; ++kx) {
        const int sx = xo + kx - pad;
        if (sx < 0 || sx >= w) continue;
        const float v = ld(in[sy * w + sx]);
        const R* wp = weight + (static_cast<size_t>(wic + ky * K + kx) * blocks + ob) * T;
        #pragma unroll
        for (int t = 0; t < T; ++t) acc[t] = mac<R>(acc[t], ld(wp[t]), v);
      }
    }
  }
  #pragma unroll
  for (int t = 0; t < T; ++t)
    if (oc0 + t < cout) st(out + static_cast<size_t>(oc0 + t) * hw + pix, activate(acc[t], act));
}

// Deformable convolution, step 1. One thread per (kernel tap, pixel): samples every input channel at
// the offset position. col[(ic * 9 + tap) * hw + pixel].
template <typename R>
__global__ void k_deform_sample(const R* x, const R* off, int cin, int h, int w, float max_offset, R* col) {
  int i = thread_index(), hw = h * w;
  if (i >= 9 * hw) return;
  int k = i / hw, pix = i % hw, y = pix / w, xo = pix % w;
  float off_y = ld(off[static_cast<size_t>(2 * k) * hw + pix]), off_x = ld(off[static_cast<size_t>(2 * k + 1) * hw + pix]);
  float py = static_cast<float>(y - 1 + k / 3) + clampf(off_y, -max_offset, max_offset);
  float px = static_cast<float>(xo - 1 + k % 3) + clampf(off_x, -max_offset, max_offset);
  int idx[4] = {0, 0, 0, 0};
  float wt[4] = {0, 0, 0, 0};
  if (py > -1 && py < h && px > -1 && px < w) bilinear_setup(px, py, w, h, idx, wt);
  for (int ic = 0; ic < cin; ++ic)
    st(col + (static_cast<size_t>(ic) * 9 + k) * hw + pix, bilinear_apply(x + static_cast<size_t>(ic) * hw, idx, wt));
}

// Deformable convolution, step 2: weighted sum over the sampled columns, T output channels per thread.
// Weights are tap-major, tap = ic * 9 + kernel tap. Grid: ceil(cout / T) * hw.
template <typename R, int T>
__global__ void k_deform_sum_tile(const R* col, const R* weight, const R* bias, int taps, int cout, int hw, int act,
                                  R* out) {
  const int blocks = (cout + T - 1) / T;
  const int i = thread_index();
  if (i >= blocks * hw) return;
  const int ob = i / hw, pix = i % hw, oc0 = ob * T;
  float acc[T];
  #pragma unroll
  for (int t = 0; t < T; ++t) acc[t] = oc0 + t < cout ? ld(bias[oc0 + t]) : 0.0f;
  for (int j = 0; j < taps; ++j) {
    const float v = ld(col[static_cast<size_t>(j) * hw + pix]);
    const R* wp = weight + (static_cast<size_t>(j) * blocks + ob) * T;
    #pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = mac<R>(acc[t], ld(wp[t]), v);
  }
  #pragma unroll
  for (int t = 0; t < T; ++t)
    if (oc0 + t < cout) st(out + static_cast<size_t>(oc0 + t) * hw + pix, activate(acc[t], act));
}

template <typename R>
__global__ void k_add(const R* __restrict__ a, const R* __restrict__ b, int n, int act, R* __restrict__ out) {
  const int base = thread_index() * 4;
  if (base + 3 < n) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) st(out + base + k, activate(ld(a[base + k]) + ld(b[base + k]), act));
  } else {
    for (int i = base; i < n; ++i) st(out + i, activate(ld(a[i]) + ld(b[i]), act));
  }
}

template <typename R>
__global__ void k_avg_pool(const R* __restrict__ x, int c, int w, int oh, int ow, int k, R* __restrict__ out) {
  const int xo = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  const int ch = static_cast<int>(blockIdx.z);
  if (xo >= ow || y >= oh || ch >= c) return;
  const R* in = x + static_cast<size_t>(ch) * (oh * k) * w;
  float sum = 0.0f;
  if (k == 2) {
    const R* r0 = in + static_cast<size_t>(2 * y) * w + 2 * xo;
    const R* r1 = r0 + w;
    if constexpr (sizeof(R) == sizeof(__half)) {
      const float2 a = __half22float2(*reinterpret_cast<const __half2*>(r0));
      const float2 b = __half22float2(*reinterpret_cast<const __half2*>(r1));
      sum = ((a.x + a.y) + b.x) + b.y;
    } else {
      const float2 a = *reinterpret_cast<const float2*>(r0);
      const float2 b = *reinterpret_cast<const float2*>(r1);
      sum = ((a.x + a.y) + b.x) + b.y;
    }
    st(out + (static_cast<size_t>(ch) * oh + y) * ow + xo, sum * 0.25f);
  } else if (k == 4) {
    const R* row = in + static_cast<size_t>(4 * y) * w + 4 * xo;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      if constexpr (sizeof(R) == sizeof(__half)) {
        const __half2 h0 = *reinterpret_cast<const __half2*>(row);
        const __half2 h1 = *reinterpret_cast<const __half2*>(row + 2);
        const float2 a = __half22float2(h0), b = __half22float2(h1);
        sum = (((sum + a.x) + a.y) + b.x) + b.y;
      } else {
        const float4 a = *reinterpret_cast<const float4*>(row);
        sum = (((sum + a.x) + a.y) + a.z) + a.w;
      }
      row += w;
    }
    st(out + (static_cast<size_t>(ch) * oh + y) * ow + xo, sum * 0.0625f);
  } else {
    for (int j = 0; j < k; ++j)
      for (int q = 0; q < k; ++q) sum += ld(in[(y * k + j) * w + xo * k + q]);
    st(out + (static_cast<size_t>(ch) * oh + y) * ow + xo, sum / static_cast<float>(k * k));
  }
}

// Bilinear, align_corners = true: source position = dst * (in - 1) / (out - 1); sx, sy are those ratios.
template <typename R>
__global__ void k_upsample(const R* x, int c, int h, int w, int oh, int ow, float sx, float sy, R* out) {
  int i = thread_index(), ohw = oh * ow;
  if (i >= c * ohw) return;
  int ch = i / ohw, y = (i % ohw) / ow, xo = i % ow;
  float src_x = sx * static_cast<float>(xo), src_y = sy * static_cast<float>(y);
  int x0 = min(static_cast<int>(src_x), w - 1), y0 = min(static_cast<int>(src_y), h - 1);
  int x1 = x0 + (x0 < w - 1 ? 1 : 0), y1 = y0 + (y0 < h - 1 ? 1 : 0);
  float w1 = src_x - static_cast<float>(x0), w0 = 1.0f - w1;
  float h1 = src_y - static_cast<float>(y0), h0 = 1.0f - h1;
  const R* r0 = x + (static_cast<size_t>(ch) * h + y0) * w;
  const R* r1 = x + (static_cast<size_t>(ch) * h + y1) * w;
  st(out + i, h0 * (w0 * ld(r0[x0]) + w1 * ld(r0[x1])) + h1 * (w0 * ld(r1[x0]) + w1 * ld(r1[x1])));
}

// L2 normalization across channels of the cropped region of x (c x h x w) at (left, top); out is
// c x oh x ow. One thread per output pixel.
template <typename R>
__global__ void k_l2_normalize_crop(const R* x, int c, int h, int w, int left, int top, int oh, int ow, R* out) {
  const int i = thread_index(), ohw = oh * ow;
  if (i >= ohw) return;
  const int hw = h * w, src = (i / ow + top) * w + i % ow + left;
  float norm = 0;
  for (int ch = 0; ch < c; ++ch) {
    float v = ld(x[static_cast<size_t>(ch) * hw + src]);
    norm += v * v;
  }
  norm = fmaxf(sqrtf(norm), 1e-12f);
  for (int ch = 0; ch < c; ++ch)
    st(out + static_cast<size_t>(ch) * ohw + i, ld(x[static_cast<size_t>(ch) * hw + src]) / norm);
}

// ---------------------------------------------------------------------------------------------
// Pyramid: the concatenation of up to four maps, each upsampled to the full resolution (k_upsample's
// arithmetic, or as is for scale 1). The kernels below compute its values where they are needed
// instead of storing it. In FP32 they give exactly what the stored tensor would hold.
// ---------------------------------------------------------------------------------------------

struct PyramidArgs {
  int c[4] = {0, 0, 0, 0}, h[4] = {1, 1, 1, 1}, w[4] = {1, 1, 1, 1}, scale[4] = {1, 1, 1, 1};  // c = 0: unused part
  float sx[4] = {0, 0, 0, 0}, sy[4] = {0, 0, 0, 0};                                            // k_upsample's ratios
  int H = 0, W = 0;       // full resolution
  int left = 0, top = 0;  // origin of the cropped map inside the pyramid (descriptor kernels)
};

// Part 0 of a pyramid that was not stored: 32 channels, activate(1x1 convolution of x). Its readers compute the
// values they need, in the accumulation order of k_conv1x1_smem. x = null: the part is stored.
constexpr int kInnerC = 32;
template <typename R>
struct InnerConv {
  const R* x = nullptr;
  const R* w = nullptr;  // tap-major, [c][32]
  const R* b = nullptr;
  int c = 0, act = 0;
};

// Where one part is read for a full-resolution pixel.
struct Taps {
  int i00, i01, i10, i11;
  float w0, w1, h0, h1;
  bool direct;
};

__device__ __forceinline__ Taps part_taps(const PyramidArgs& a, int p, int X, int Y) {
  Taps t;
  const int w = a.w[p], h = a.h[p];
  t.direct = a.scale[p] == 1;
  if (t.direct) {
    t.i00 = t.i01 = t.i10 = t.i11 = Y * w + X;
    t.w0 = t.h0 = 1.0f, t.w1 = t.h1 = 0.0f;
    return t;
  }
  float src_x = a.sx[p] * static_cast<float>(X), src_y = a.sy[p] * static_cast<float>(Y);
  int x0 = min(static_cast<int>(src_x), w - 1), y0 = min(static_cast<int>(src_y), h - 1);
  int x1 = x0 + (x0 < w - 1 ? 1 : 0), y1 = y0 + (y0 < h - 1 ? 1 : 0);
  t.w1 = src_x - static_cast<float>(x0), t.w0 = 1.0f - t.w1;
  t.h1 = src_y - static_cast<float>(y0), t.h0 = 1.0f - t.h1;
  t.i00 = y0 * w + x0, t.i01 = y0 * w + x1, t.i10 = y1 * w + x0, t.i11 = y1 * w + x1;
  return t;
}

// Channel `ch` of part p (stored at m) at those taps.
template <typename R>
__device__ __forceinline__ float part_value(const R* m, const PyramidArgs& a, int p, int ch, const Taps& t) {
  const R* plane = m + static_cast<size_t>(ch) * (a.h[p] * a.w[p]);
  if (t.direct) return ld(plane[t.i00]);
  return t.h0 * (t.w0 * ld(plane[t.i00]) + t.w1 * ld(plane[t.i01])) +
         t.h1 * (t.w0 * ld(plane[t.i10]) + t.w1 * ld(plane[t.i11]));
}

template <typename R, int T>
__device__ __forceinline__ void pyramid_accum_part(const R* __restrict__ mp, const PyramidArgs& a, int p, int base,
                                                   int X0, int X1, int Y, bool ok0, bool ok1,
                                                   const float* __restrict__ s_w, float acc0[T], float acc1[T]) {
  const int cp = a.c[p];
  if (cp == 0) return;
  const size_t pplane = static_cast<size_t>(a.h[p]) * a.w[p];
  if (a.scale[p] == 1) {
    const int idx0 = ok0 ? Y * a.w[p] + X0 : 0;
    const int idx1 = ok1 ? Y * a.w[p] + X1 : 0;
    for (int ch = 0; ch < cp; ++ch) {
      const R* pl = mp + static_cast<size_t>(ch) * pplane;
      const float v0 = ok0 ? ld(pl[idx0]) : 0.0f;
      const float v1 = ok1 ? ld(pl[idx1]) : 0.0f;
      float wv[T];
      load_weights<T>(s_w + (base + ch) * T, wv);
      #pragma unroll
      for (int t = 0; t < T; ++t) {
        const float wt = wv[t];
        acc0[t] = mac<R>(acc0[t], wt, v0);
        acc1[t] = mac<R>(acc1[t], wt, v1);
      }
    }
    return;
  }
  const Taps t0 = ok0 ? part_taps(a, p, X0, Y) : Taps{};
  const Taps t1 = ok1 ? part_taps(a, p, X1, Y) : Taps{};
  for (int ch = 0; ch < cp; ++ch) {
    const R* pl = mp + static_cast<size_t>(ch) * pplane;
    const float v0 = ok0 ? (t0.h0 * (t0.w0 * ld(pl[t0.i00]) + t0.w1 * ld(pl[t0.i01])) +
                            t0.h1 * (t0.w0 * ld(pl[t0.i10]) + t0.w1 * ld(pl[t0.i11])))
                         : 0.0f;
    const float v1 = ok1 ? (t1.h0 * (t1.w0 * ld(pl[t1.i00]) + t1.w1 * ld(pl[t1.i01])) +
                            t1.h1 * (t1.w0 * ld(pl[t1.i10]) + t1.w1 * ld(pl[t1.i11])))
                         : 0.0f;
    float wv[T];
    load_weights<T>(s_w + (base + ch) * T, wv);
    #pragma unroll
    for (int t = 0; t < T; ++t) {
      const float wt = wv[t];
      acc0[t] = mac<R>(acc0[t], wt, v0);
      acc1[t] = mac<R>(acc1[t], wt, v1);
    }
  }
}

// Factored lazy-pyramid 1x1 fusion: computes bias + W0 * p0 (scale 1), then adds bilinearly upsampled
// pre-projected coarse maps q0 (part 1), q1 (part 2), q2 (part 3) — each already projected to `cout` channels.
// Block: 32 x 8 = 256 threads; tile: 64 x 8 pixels, ob = blockIdx.z.
// Inner: part 0 is not stored and is computed here from `in` (p0 is not used).
template <typename R, int T, bool Inner>
__global__ void k_conv1x1_pyramid_fuse(const R* __restrict__ p0, InnerConv<R> in, const R* __restrict__ q0,
                                       const R* __restrict__ q1, const R* __restrict__ q2, PyramidArgs a,
                                       const R* __restrict__ weight, const R* __restrict__ bias, int cout, int act,
                                       R* __restrict__ out) {
  __shared__ __align__(16) float s_w[64 * T];
  __shared__ float s_in[Inner ? 16 * kInnerC : 1];
  const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 32 + tx;
  const int ob = blockIdx.z, oc0 = ob * T;
  const int blocks_oc = (cout + T - 1) / T;
  const int c0 = a.c[0];

  for (int idx = tid; idx < c0 * T; idx += 256) {
    const int t = idx % T, ch = idx / T;
    s_w[idx] = ld(weight[(static_cast<size_t>(ch) * blocks_oc + ob) * T + t]);
  }
  if constexpr (Inner) {
    for (int idx = tid; idx < in.c * kInnerC; idx += 256) s_in[idx] = ld(in.w[idx]);
  }
  __syncthreads();

  const int Y = blockIdx.y * 8 + ty;
  if (Y >= a.H) return;
  const int X0 = blockIdx.x * 64 + 2 * tx, X1 = X0 + 1;
  const bool ok0 = X0 < a.W, ok1 = X1 < a.W;
  if (!ok0) return;

  float acc0[T], acc1[T];
  #pragma unroll
  for (int t = 0; t < T; ++t) {
    const float bv = (bias && oc0 + t < cout) ? ld(bias[oc0 + t]) : 0.0f;
    acc0[t] = bv;
    acc1[t] = bv;
  }

  // Part 0 (scale 1): direct 1x1 conv with vectorized adjacent-pixel loads when row width is even.
  const size_t plane0 = static_cast<size_t>(a.h[0]) * a.w[0];
  const int idx0 = Y * a.w[0] + X0;
  const bool vec_in = ((a.w[0] & 1) == 0) && ok1;
  auto load2 = [&](const R* pl, float& v0, float& v1) {
    if (vec_in) {
      if constexpr (sizeof(R) == sizeof(__half)) {
        const float2 vf = __half22float2(*reinterpret_cast<const __half2*>(pl + idx0));
        v0 = vf.x;
        v1 = vf.y;
      } else {
        const float2 vf = *reinterpret_cast<const float2*>(pl + idx0);
        v0 = vf.x;
        v1 = vf.y;
      }
    } else {
      v0 = ld(pl[idx0]);
      v1 = ok1 ? ld(pl[idx0 + 1]) : 0.0f;
    }
  };
  if constexpr (Inner) {
    float u0[kInnerC], u1[kInnerC];
    #pragma unroll
    for (int ch = 0; ch < kInnerC; ++ch) u0[ch] = u1[ch] = in.b ? ld(in.b[ch]) : 0.0f;
    for (int ic = 0; ic < in.c; ++ic) {
      float v0, v1;
      load2(in.x + static_cast<size_t>(ic) * plane0, v0, v1);
      const float* wp = s_in + ic * kInnerC;
      #pragma unroll
      for (int ch = 0; ch < kInnerC; ++ch) {
        const float wt = wp[ch];
        u0[ch] = mac<R>(u0[ch], wt, v0);
        u1[ch] = mac<R>(u1[ch], wt, v1);
      }
    }
    #pragma unroll
    for (int ch = 0; ch < kInnerC; ++ch) {
      const float v0 = activate(u0[ch], in.act), v1 = activate(u1[ch], in.act);
      #pragma unroll
      for (int t = 0; t < T; ++t) {
        const float wt = s_w[ch * T + t];
        acc0[t] = mac<R>(acc0[t], wt, v0);
        acc1[t] = mac<R>(acc1[t], wt, v1);
      }
    }
  } else {
    for (int ch = 0; ch < c0; ++ch) {
      float v0, v1;
      load2(p0 + static_cast<size_t>(ch) * plane0, v0, v1);
      float wv[T];
      load_weights<T>(s_w + ch * T, wv);
      #pragma unroll
      for (int t = 0; t < T; ++t) {
        const float wt = wv[t];
        acc0[t] = mac<R>(acc0[t], wt, v0);
        acc1[t] = mac<R>(acc1[t], wt, v1);
      }
    }
  }

  // Coarse parts 1..3: bilinearly upsample their pre-projected `cout`-channel maps.
  const R* qs[3] = {q0, q1, q2};
  #pragma unroll
  for (int p = 1; p < 4; ++p) {
    if (a.c[p] == 0) continue;
    const size_t pplane = static_cast<size_t>(a.h[p]) * a.w[p];
    const R* qp = qs[p - 1];
    const Taps t0 = part_taps(a, p, X0, Y);
    const Taps t1 = ok1 ? part_taps(a, p, X1, Y) : Taps{};
    #pragma unroll
    for (int t = 0; t < T; ++t) {
      if (oc0 + t >= cout) continue;
      const R* pl = qp + static_cast<size_t>(oc0 + t) * pplane;
      {
        const float v = t0.direct ? ld(pl[t0.i00])
                                  : (t0.h0 * (t0.w0 * ld(pl[t0.i00]) + t0.w1 * ld(pl[t0.i01])) +
                                     t0.h1 * (t0.w0 * ld(pl[t0.i10]) + t0.w1 * ld(pl[t0.i11])));
        acc0[t] += v;
      }
      if (ok1) {
        const float v = t1.direct ? ld(pl[t1.i00])
                                  : (t1.h0 * (t1.w0 * ld(pl[t1.i00]) + t1.w1 * ld(pl[t1.i01])) +
                                     t1.h1 * (t1.w0 * ld(pl[t1.i10]) + t1.w1 * ld(pl[t1.i11])));
        acc1[t] += v;
      }
    }
  }

  const size_t hw = static_cast<size_t>(a.H) * a.W;
  const size_t pix0 = static_cast<size_t>(Y) * a.W + X0;
  const bool vec_out = ((a.W & 1) == 0) && ok1;
  if (vec_out) {
    #pragma unroll
    for (int t = 0; t < T; ++t) {
      if (oc0 + t < cout) {
        const float o0 = activate(acc0[t], act), o1 = activate(acc1[t], act);
        R* dst = out + static_cast<size_t>(oc0 + t) * hw + pix0;
        if constexpr (sizeof(R) == sizeof(__half)) {
          *reinterpret_cast<__half2*>(dst) = __floats2half2_rn(o0, o1);
        } else {
          *reinterpret_cast<float2*>(dst) = make_float2(o0, o1);
        }
      }
    }
  } else {
    #pragma unroll
    for (int t = 0; t < T; ++t) {
      if (oc0 + t < cout) {
        st(out + static_cast<size_t>(oc0 + t) * hw + pix0, activate(acc0[t], act));
        if (ok1) st(out + static_cast<size_t>(oc0 + t) * hw + pix0 + 1, activate(acc1[t], act));
      }
    }
  }
}

// Direct 3x3 (zero or reflect) convolution on a lazy pyramid without materializing the full-res tensor!
// Block: (32, 4, 2) = 256 threads; spatial tile: 64x8 (4 pixels/thread), 32 output channels per block (2x16).
// Used by RaCo's conv3x3_r 128->64 on x1234: eliminates the 1.07 GB materialization and cuts DRAM reads ~8x.
template <typename R, typename O, bool Reflect>
__global__ void __launch_bounds__(256, 2)
k_conv3x3_pyramid_smem_m32(const R* __restrict__ p0, const R* __restrict__ p1, const R* __restrict__ p2,
                           const R* __restrict__ p3, PyramidArgs a, const R* __restrict__ weight,
                           const R* __restrict__ bias, int cout, int act, O* __restrict__ out) {
  constexpr int kTileW = 64, kTileH = 8, kIcTile = 4, T = 16;
  __shared__ float s_in[kIcTile][kTileH + 2][kTileW + 2];
  __shared__ __align__(16) float s_w[kIcTile][9][32];

  const int tx = threadIdx.x, ty = threadIdx.y, oz = threadIdx.z;
  const int tid = (oz * 4 + ty) * 32 + tx;
  const int ob32 = blockIdx.z;
  const int ob16 = ob32 * 2 + oz;
  const int oc0 = ob16 * T;
  const int blocks16 = (cout + T - 1) / T;
  const int bx0 = blockIdx.x * kTileW, by0 = blockIdx.y * kTileH;
  const int H = a.H, W = a.W;
  const size_t hw = static_cast<size_t>(H) * W;

  float acc00[T], acc01[T], acc10[T], acc11[T];
  #pragma unroll
  for (int t = 0; t < T; ++t) {
    const float bv = (bias && oc0 + t < cout) ? ld(bias[oc0 + t]) : 0.0f;
    acc00[t] = bv;
    acc01[t] = bv;
    acc10[t] = bv;
    acc11[t] = bv;
  }

  int base_ic = 0;
  for (int p = 0; p < 4; ++p) {
    const int cp = (p == 0) ? a.c[0] : (p == 1 ? a.c[1] : (p == 2 ? a.c[2] : a.c[3]));
    if (cp == 0) continue;
    const R* mp = (p == 0) ? p0 : (p == 1 ? p1 : (p == 2 ? p2 : p3));
    const int hp = (p == 0) ? a.h[0] : (p == 1 ? a.h[1] : (p == 2 ? a.h[2] : a.h[3]));
    const int wp_dim = (p == 0) ? a.w[0] : (p == 1 ? a.w[1] : (p == 2 ? a.w[2] : a.w[3]));
    const int sc = (p == 0) ? a.scale[0] : (p == 1 ? a.scale[1] : (p == 2 ? a.scale[2] : a.scale[3]));
    const float sxp = (p == 0) ? a.sx[0] : (p == 1 ? a.sx[1] : (p == 2 ? a.sx[2] : a.sx[3]));
    const float syp = (p == 0) ? a.sy[0] : (p == 1 ? a.sy[1] : (p == 2 ? a.sy[2] : a.sy[3]));
    const size_t pplane = static_cast<size_t>(hp) * wp_dim;
    const bool direct = (sc == 1);
    for (int ic0 = 0; ic0 < cp; ic0 += kIcTile) {
      const int ic_cnt = min(kIcTile, cp - ic0);
      for (int idx = tid; idx < (kTileH + 2) * (kTileW + 2); idx += 256) {
        const int ly = idx / (kTileW + 2), lx = idx - ly * (kTileW + 2);
        const int ry = by0 + ly - 1, rx = bx0 + lx - 1;
        bool ok = true;
        int Y, X;
        if constexpr (Reflect) {
          Y = mirror(ry, H);
          X = mirror(rx, W);
        } else {
          ok = (ry >= 0 && ry < H && rx >= 0 && rx < W);
          Y = ok ? ry : 0;
          X = ok ? rx : 0;
        }
        if (!ok) {
          for (int ic = 0; ic < ic_cnt; ++ic) s_in[ic][ly][lx] = 0.0f;
        } else if (direct) {
          const size_t off = static_cast<size_t>(Y) * wp_dim + X;
          for (int ic = 0; ic < ic_cnt; ++ic)
            s_in[ic][ly][lx] = ld(mp[static_cast<size_t>(ic0 + ic) * pplane + off]);
        } else {
          const float sx = sxp * static_cast<float>(X), sy = syp * static_cast<float>(Y);
          const int x0 = min(static_cast<int>(sx), wp_dim - 1), y0 = min(static_cast<int>(sy), hp - 1);
          const int x1 = x0 + (x0 < wp_dim - 1 ? 1 : 0), y1 = y0 + (y0 < hp - 1 ? 1 : 0);
          const float w1 = sx - static_cast<float>(x0), w0 = 1.0f - w1;
          const float h1 = sy - static_cast<float>(y0), h0 = 1.0f - h1;
          const int i00 = y0 * wp_dim + x0, i01 = y0 * wp_dim + x1, i10 = y1 * wp_dim + x0, i11 = y1 * wp_dim + x1;
          for (int ic = 0; ic < ic_cnt; ++ic) {
            const R* pl = mp + static_cast<size_t>(ic0 + ic) * pplane;
            s_in[ic][ly][lx] =
                h0 * (w0 * ld(pl[i00]) + w1 * ld(pl[i01])) + h1 * (w0 * ld(pl[i10]) + w1 * ld(pl[i11]));
          }
        }
      }
      const int total_w = ic_cnt * 9 * 32;
      for (int idx = tid; idx < total_w; idx += 256) {
        const int m = idx & 31, tmp = idx >> 5, tap = tmp % 9, ic = tmp / 9;
        const int g16 = ob32 * 2 + (m >> 4), loc = m & 15;
        s_w[ic][tap][m] =
            (g16 < blocks16)
                ? ld(weight[(static_cast<size_t>((base_ic + ic0 + ic) * 9 + tap) * blocks16 + g16) * 16 + loc])
                : 0.0f;
      }
      __syncthreads();

      for (int ic = 0; ic < ic_cnt; ++ic) {
        #pragma unroll
        for (int ky = 0; ky < 3; ++ky) {
          #pragma unroll
          for (int kx = 0; kx < 3; ++kx) {
            const float u0 = s_in[ic][2 * ty + ky][tx + kx];
            const float v0 = s_in[ic][2 * ty + ky][tx + 32 + kx];
            const float u1 = s_in[ic][2 * ty + 1 + ky][tx + kx];
            const float v1 = s_in[ic][2 * ty + 1 + ky][tx + 32 + kx];
            float wv[T];
            load_weights<T>(&s_w[ic][ky * 3 + kx][oz * 16], wv);
            #pragma unroll
            for (int t = 0; t < T; ++t) {
              const float wt = wv[t];
              acc00[t] = mac<R>(acc00[t], wt, u0);
              acc01[t] = mac<R>(acc01[t], wt, v0);
              acc10[t] = mac<R>(acc10[t], wt, u1);
              acc11[t] = mac<R>(acc11[t], wt, v1);
            }
          }
        }
      }
      __syncthreads();
    }
    base_ic += cp;
  }

  const int x0 = bx0 + tx, x1 = x0 + 32;
  const int y0 = by0 + 2 * ty, y1 = y0 + 1;
  if (y0 < H) {
    if (x0 < W) {
      const size_t pix = static_cast<size_t>(y0) * W + x0;
      #pragma unroll
      for (int t = 0; t < T; ++t)
        if (oc0 + t < cout) st(out + static_cast<size_t>(oc0 + t) * hw + pix, activate(acc00[t], act));
    }
    if (x1 < W) {
      const size_t pix = static_cast<size_t>(y0) * W + x1;
      #pragma unroll
      for (int t = 0; t < T; ++t)
        if (oc0 + t < cout) st(out + static_cast<size_t>(oc0 + t) * hw + pix, activate(acc01[t], act));
    }
  }
  if (y1 < H) {
    if (x0 < W) {
      const size_t pix = static_cast<size_t>(y1) * W + x0;
      #pragma unroll
      for (int t = 0; t < T; ++t)
        if (oc0 + t < cout) st(out + static_cast<size_t>(oc0 + t) * hw + pix, activate(acc10[t], act));
    }
    if (x1 < W) {
      const size_t pix = static_cast<size_t>(y1) * W + x1;
      #pragma unroll
      for (int t = 0; t < T; ++t)
        if (oc0 + t < cout) st(out + static_cast<size_t>(oc0 + t) * hw + pix, activate(acc11[t], act));
    }
  }
}

// Winograd F(2x2, 3x3) convolution for wide FP32 layers: each 4x4 input window of a 2x2 output tile is transformed
// to 16 values, the channels are mixed per value, and the 16 sums are transformed back: 4 multiply-adds per output
// value and input channel instead of 9. The transforms only add; the weights are transformed on the host
// (param_wino). Zero or reflect padding.
//
// Pyramid: the input is a pyramid. Parts upsampled by less than kCoarseScale are convolved as above, from p0 and p1.
// For a part upsampled by more, the convolution and the upsampling are exchanged: the convolution is a sum over its
// 9 taps, so it equals the sum of the 9 upsampled maps (tap * part), each read at its tap's position. Those maps, 9
// per output channel, are computed at the part's own resolution (project_coarse) and passed as q[2] and q[3].
//
// Block: 256 threads, output tile 32 x 4 (32 Winograd tiles), 32 output channels. In the channel loop, a thread has
// one of the 16 transformed values, 8 output channels and 8 tiles.
constexpr int kCoarseScale = 8;
constexpr int kWinoMinPixels = 1024;  // smaller maps have too few tiles to fill the GPU

template <bool Reflect, bool Pyramid>
__global__ void __launch_bounds__(256, 2)
k_conv3x3_wino(const float* __restrict__ p0, const float* __restrict__ p1, const float* __restrict__ q2,
               const float* __restrict__ q3, PyramidArgs a, const float* __restrict__ weight,
               const float* __restrict__ bias, int cin, int cout, int h, int w, int act, float* __restrict__ out) {
  constexpr int kTileW = 32, kTileH = 4, kInW = kTileW + 2, kInH = kTileH + 2, kIcTile = 8, kOc = 32;
  constexpr int kPitch = 36;                    // keeps the reads of one warp in different banks
  constexpr int kSumC = 33, kSumF = 289;        // same, for the sums: [16 values][8 channels][32 tiles]
  constexpr int kCols = 8;                      // columns of a coarse part under one tile (at most 34 / 8 + 2)
  union Smem {
    struct {
      float in[kIcTile][kInH][kInW];
      float v[kIcTile][16][kPitch];
      float w[kIcTile][16][kPitch];
    } s;
    float sum[16 * kSumF];
    float rows[8][3][kTileH][kCols];
  };
  __shared__ __align__(16) Smem sm;

  const int tid = threadIdx.x, bx0 = blockIdx.x * kTileW, by0 = blockIdx.y * kTileH, oc0 = blockIdx.z * kOc;
  const int cpad = (cout + kOc - 1) / kOc * kOc;
  const int f = tid >> 4, og = (tid >> 2) & 3, tg = tid & 3;  // value, group of 8 channels, group of 8 tiles
  const size_t hw = static_cast<size_t>(h) * w;

  float acc[8][8];
  #pragma unroll
  for (int j = 0; j < 8; ++j)
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[j][i] = 0.0f;

  int base = 0;  // first input channel of the part
  for (int p = 0; p < (Pyramid ? 2 : 1); ++p) {
    const float* x = p == 0 ? p0 : p1;
    const int cp = Pyramid ? (p == 0 ? a.c[0] : a.c[1]) : cin;
    const bool direct = !Pyramid || (p == 0 ? a.scale[0] : a.scale[1]) == 1;
    const size_t plane = Pyramid ? static_cast<size_t>(p == 0 ? a.h[0] : a.h[1]) * (p == 0 ? a.w[0] : a.w[1]) : hw;
    for (int ic0 = 0; ic0 < cp; ic0 += kIcTile) {
      const int ic_cnt = min(kIcTile, cp - ic0);
      if (tid < kInH * kInW) {
        const int ly = tid / kInW, lx = tid - ly * kInW;
        int sy = by0 + ly - 1, sx = bx0 + lx - 1;
        bool ok = true;
        if constexpr (Reflect) {
          // Tiles can reach past the last row and column by more than the padding; nobody stores those values.
          sy = min(max(mirror(sy, h), 0), h - 1), sx = min(max(mirror(sx, w), 0), w - 1);
        } else {
          ok = sy >= 0 && sy < h && sx >= 0 && sx < w;
        }
        if (!ok) {
          for (int ic = 0; ic < ic_cnt; ++ic) sm.s.in[ic][ly][lx] = 0.0f;
        } else if (direct) {
          const size_t off = static_cast<size_t>(sy) * w + sx;
          for (int ic = 0; ic < ic_cnt; ++ic) sm.s.in[ic][ly][lx] = x[static_cast<size_t>(ic0 + ic) * plane + off];
        } else {
          const Taps t = p == 0 ? part_taps(a, 0, sx, sy) : part_taps(a, 1, sx, sy);
          for (int ic = 0; ic < ic_cnt; ++ic) {
            const float* pl = x + static_cast<size_t>(ic0 + ic) * plane;
            sm.s.in[ic][ly][lx] =
                t.h0 * (t.w0 * pl[t.i00] + t.w1 * pl[t.i01]) + t.h1 * (t.w0 * pl[t.i10] + t.w1 * pl[t.i11]);
          }
        }
      }
      // The weights, in the same step: waiting for global memory twice per batch costs more than the arithmetic.
      for (int idx = tid; idx < ic_cnt * 16 * (kOc / 4); idx += 256) {
        const int ic = idx >> 7, g = (idx >> 3) & 15, j = (idx & 7) * 4;
        *reinterpret_cast<float4*>(&sm.s.w[ic][g][j]) = *reinterpret_cast<const float4*>(
            &weight[static_cast<size_t>((base + ic0 + ic) * 16 + g) * cpad + oc0 + j]);
      }
      __syncthreads();

      {  // the input transform, one (channel, tile) per thread
        const int ic = tid >> 5, tile = tid & 31;
        if (ic < ic_cnt) {
          const int y = (tile >> 4) * 2, xt = (tile & 15) * 2;
          float d[4][4];
          #pragma unroll
          for (int r = 0; r < 4; ++r) {
            const float d0 = sm.s.in[ic][y + r][xt], d1 = sm.s.in[ic][y + r][xt + 1];
            const float d2 = sm.s.in[ic][y + r][xt + 2], d3 = sm.s.in[ic][y + r][xt + 3];
            d[r][0] = d0 - d2, d[r][1] = d1 + d2, d[r][2] = d2 - d1, d[r][3] = d3 - d1;
          }
          #pragma unroll
          for (int c = 0; c < 4; ++c) {
            sm.s.v[ic][c][tile] = d[0][c] - d[2][c];
            sm.s.v[ic][4 + c][tile] = d[1][c] + d[2][c];
            sm.s.v[ic][8 + c][tile] = d[2][c] - d[1][c];
            sm.s.v[ic][12 + c][tile] = d[3][c] - d[1][c];
          }
        }
      }
      __syncthreads();

      for (int ic = 0; ic < ic_cnt; ++ic) {
        float vv[8], wv[8];
        load_weights<8>(&sm.s.v[ic][f][tg * 8], vv);
        load_weights<8>(&sm.s.w[ic][f][og * 8], wv);
        #pragma unroll
        for (int j = 0; j < 8; ++j)
          #pragma unroll
          for (int i = 0; i < 8; ++i) acc[j][i] = fmaf(wv[j], vv[i], acc[j][i]);
      }
      __syncthreads();
    }
    base += cp;
  }

  // Back to pixels, 8 of the 32 channels per round: two of each thread's 8.
  const int tile = tid & 31, m = tid >> 5;
  const int yo = by0 + (tile >> 4) * 2, xo = bx0 + (tile & 15) * 2;
  #pragma unroll 1
  for (int round = 0; round < 4; ++round) {
    #pragma unroll
    for (int j = 0; j < 8; ++j)
      if (j >> 1 == round) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) sm.sum[f * kSumF + (og * 2 + (j & 1)) * kSumC + tg * 8 + i] = acc[j][i];
      }
    __syncthreads();
    float e[2][4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      const float* col = &sm.sum[c * kSumF + m * kSumC + tile];
      const float m0 = col[0], m1 = col[4 * kSumF], m2 = col[8 * kSumF], m3 = col[12 * kSumF];
      e[0][c] = m0 + m1 + m2, e[1][c] = m1 - m2 + m3;
    }
    const int oc = oc0 + (m >> 1) * 8 + round * 2 + (m & 1);
    const float bv = bias && oc < cout ? bias[oc] : 0.0f;
    float y[2][2];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      y[r][0] = bv + (e[r][0] + e[r][1] + e[r][2]);
      y[r][1] = bv + (e[r][1] - e[r][2] + e[r][3]);
    }
    __syncthreads();

    if constexpr (Pyramid) {
      #pragma unroll
      for (int p = 2; p < 4; ++p) {
        if (a.c[p] == 0) continue;
        const float* q = p == 2 ? q2 : q3;
        const int hp = a.h[p], wp = a.w[p];
        const float rx = a.sx[p], ry = a.sy[p];
        const size_t pp = static_cast<size_t>(hp) * wp;
        const int x_first = min(static_cast<int>(rx * static_cast<float>(max(bx0 - 1, 0))), wp - 1);
        // rows[channel][kx][row][column]: the three taps of a column of the kernel, interpolated along y.
        for (int idx = tid; idx < 8 * 3 * kTileH * kCols; idx += 256) {
          const int j = idx & (kCols - 1), r = (idx >> 3) & 3, kx = (idx >> 5) % 3, mo = idx / 96;
          const int c = oc0 + (mo >> 1) * 8 + round * 2 + (mo & 1), xs = min(x_first + j, wp - 1);
          float sum = 0.0f;
          if (c < cout) {
            #pragma unroll
            for (int ky = 0; ky < 3; ++ky) {
              const int Y = min(max(mirror(by0 + r + ky - 1, h), 0), h - 1);
              const float src = ry * static_cast<float>(Y);
              const int y0 = min(static_cast<int>(src), hp - 1), y1 = min(y0 + 1, hp - 1);
              const float h1 = src - static_cast<float>(y0), h0 = 1.0f - h1;
              const float* pl = q + static_cast<size_t>(c * 9 + ky * 3 + kx) * pp;
              sum += h0 * pl[y0 * wp + xs] + h1 * pl[y1 * wp + xs];
            }
          }
          sm.rows[mo][kx][r][j] = sum;
        }
        __syncthreads();
        #pragma unroll
        for (int dx = 0; dx < 2; ++dx)
          #pragma unroll
          for (int kx = 0; kx < 3; ++kx) {
            const int X = min(max(mirror(xo + dx + kx - 1, w), 0), w - 1);
            const float src = rx * static_cast<float>(X);
            const int x0 = min(static_cast<int>(src), wp - 1), x1 = min(x0 + 1, wp - 1);
            const float w1 = src - static_cast<float>(x0), w0 = 1.0f - w1;
            const int j0 = min(max(x0 - x_first, 0), kCols - 1), j1 = min(max(x1 - x_first, 0), kCols - 1);
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
              const float* row = sm.rows[m][kx][yo - by0 + r];
              y[r][dx] += w0 * row[j0] + w1 * row[j1];
            }
          }
        __syncthreads();
      }
    }

    if (oc < cout && xo < w) {
      #pragma unroll
      for (int r = 0; r < 2; ++r) {
        if (yo + r >= h) continue;
        float* dst = out + static_cast<size_t>(oc) * hw + static_cast<size_t>(yo + r) * w + xo;
        const float o0 = activate(y[r][0], act), o1 = activate(y[r][1], act);
        if ((w & 1) == 0) {
          *reinterpret_cast<float2*>(dst) = make_float2(o0, o1);
        } else {
          dst[0] = o0;
          if (xo + 1 < w) dst[1] = o1;
        }
      }
    }
  }
}

// 1x1 convolution on a pyramid with shared-memory weights and 2 horizontal pixels per thread.
// Block: 32 x 8 = 256 threads; tile: 64 x 8 pixels, ob = blockIdx.z.
template <typename R, typename O, int T>
__global__ void k_conv1x1_pyramid_smem(const R* __restrict__ p0, const R* __restrict__ p1, const R* __restrict__ p2,
                                       const R* __restrict__ p3, PyramidArgs a, const R* __restrict__ weight,
                                       const R* __restrict__ bias, int cout, int act, O* __restrict__ out) {
  __shared__ __align__(16) float s_w[kMaxPyramidC * T];
  const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 32 + tx;
  const int ob = blockIdx.z, oc0 = ob * T;
  const int blocks_oc = (cout + T - 1) / T;
  const int total_c = a.c[0] + a.c[1] + a.c[2] + a.c[3];

  for (int idx = tid; idx < total_c * T; idx += 256) {
    const int t = idx % T, ch = idx / T;
    s_w[idx] = ld(weight[(static_cast<size_t>(ch) * blocks_oc + ob) * T + t]);
  }
  __syncthreads();

  const int Y = blockIdx.y * 8 + ty;
  if (Y >= a.H) return;
  const int X0 = blockIdx.x * 64 + tx, X1 = X0 + 32;
  const bool ok0 = X0 < a.W, ok1 = X1 < a.W;
  if (!ok0 && !ok1) return;

  float acc0[T], acc1[T];
  #pragma unroll
  for (int t = 0; t < T; ++t) {
    float bv = (bias && oc0 + t < cout) ? ld(bias[oc0 + t]) : 0.0f;
    acc0[t] = bv;
    acc1[t] = bv;
  }
  int base = 0;
  pyramid_accum_part<R, T>(p0, a, 0, base, X0, X1, Y, ok0, ok1, s_w, acc0, acc1);
  base += a.c[0];
  pyramid_accum_part<R, T>(p1, a, 1, base, X0, X1, Y, ok0, ok1, s_w, acc0, acc1);
  base += a.c[1];
  pyramid_accum_part<R, T>(p2, a, 2, base, X0, X1, Y, ok0, ok1, s_w, acc0, acc1);
  base += a.c[2];
  pyramid_accum_part<R, T>(p3, a, 3, base, X0, X1, Y, ok0, ok1, s_w, acc0, acc1);

  const size_t hw = static_cast<size_t>(a.H) * a.W;
  if (ok0) {
    const size_t pix = static_cast<size_t>(Y) * a.W + X0;
    #pragma unroll
    for (int t = 0; t < T; ++t)
      if (oc0 + t < cout) st(out + static_cast<size_t>(oc0 + t) * hw + pix, activate(acc0[t], act));
  }
  if (ok1) {
    const size_t pix = static_cast<size_t>(Y) * a.W + X1;
    #pragma unroll
    for (int t = 0; t < T; ++t)
      if (oc0 + t < cout) st(out + static_cast<size_t>(oc0 + t) * hw + pix, activate(acc1[t], act));
  }
}

// 1x1 convolution on a pyramid, T output channels per thread; same accumulation order as
// k_conv2d_tile<T, 1> on the stored pyramid, tap-major weights. Grid: ceil(cout / T) * H * W.
template <typename R, typename O, int T>
__global__ void k_conv1x1_pyramid(const R* p0, const R* p1, const R* p2, const R* p3, PyramidArgs a, const R* weight,
                                  const R* bias, int cout, int act, O* out) {
  const int hw = a.H * a.W, blocks = (cout + T - 1) / T;
  const int i = thread_index();
  if (i >= blocks * hw) return;
  const int ob = i / hw, pix = i % hw, Y = pix / a.W, X = pix % a.W, oc0 = ob * T;
  float acc[T];
  #pragma unroll
  for (int t = 0; t < T; ++t) acc[t] = bias && oc0 + t < cout ? ld(bias[oc0 + t]) : 0.0f;
  const R* parts[4] = {p0, p1, p2, p3};
  int base = 0;
  for (int p = 0; p < 4; ++p) {
    if (a.c[p] == 0) continue;
    const Taps taps = part_taps(a, p, X, Y);
    for (int ch = 0; ch < a.c[p]; ++ch) {
      const float v = part_value(parts[p], a, p, ch, taps);
      const R* wp = weight + (static_cast<size_t>(base + ch) * blocks + ob) * T;
      #pragma unroll
      for (int t = 0; t < T; ++t) acc[t] = mac<R>(acc[t], ld(wp[t]), v);
    }
    base += a.c[p];
  }
  #pragma unroll
  for (int t = 0; t < T; ++t)
    if (oc0 + t < cout) st(out + static_cast<size_t>(oc0 + t) * hw + pix, activate(acc[t], act));
}

// All channels of the pyramid at pixel (X, Y) into vals (at most kMaxPyramidC), and their L2 norm as
// k_l2_normalize_crop computes it.
template <typename R>
__device__ __forceinline__ float pyramid_pixel(const R* const parts[4], const PyramidArgs& a, int X, int Y,
                                               float* vals) {
  float norm = 0;
  int pos = 0;
  for (int p = 0; p < 4; ++p) {
    if (a.c[p] == 0) continue;
    const Taps taps = part_taps(a, p, X, Y);
    for (int ch = 0; ch < a.c[p]; ++ch) {
      const float v = part_value(parts[p], a, p, ch, taps);
      vals[pos++] = v;
      norm += v * v;
    }
  }
  return fmaxf(sqrtf(norm), 1e-12f);
}

// ---------------------------------------------------------------------------------------------
// Detection kernels (float in both modes)
// ---------------------------------------------------------------------------------------------

// Separable (2r+1) max filter, window clipped at the borders. dir 0 = along x, 1 = along y.
__global__ void k_max_filter(const float* src, int w, int h, int r, int dir, float* dst) {
  int i = thread_index();
  if (i >= w * h) return;
  int y = i / w, x = i % w;
  float m = src[i];
  if (dir == 0) {
    for (int k = max(0, x - r); k <= min(w - 1, x + r); ++k) m = fmaxf(m, src[y * w + k]);
  } else {
    for (int k = max(0, y - r); k <= min(h - 1, y + r); ++k) m = fmaxf(m, src[k * w + x]);
  }
  dst[i] = m;
}

// Single-pass 2D shared-memory (2r+1)x(2r+1) max filter (r <= 4), 32x8 output tile.
__global__ void k_max_filter_2d(const float* __restrict__ src, int w, int h, int r, float* __restrict__ dst) {
  __shared__ float s_tile[16 * 40];
  __shared__ float s_row[16 * 32];
  const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 32 + tx;
  const int x0 = blockIdx.x * 32, y0 = blockIdx.y * 8;
  const int tw = 32 + 2 * r, th = 8 + 2 * r, total = tw * th;
  for (int idx = tid; idx < total; idx += 256) {
    const int ly = idx / tw, lx = idx - ly * tw;
    const int sy = min(max(y0 + ly - r, 0), h - 1);
    const int sx = min(max(x0 + lx - r, 0), w - 1);
    s_tile[idx] = src[sy * w + sx];
  }
  __syncthreads();
  const int win = 2 * r + 1;
  for (int ly = ty; ly < th; ly += 8) {
    const int base = ly * tw + tx;
    float m = s_tile[base];
    for (int dx = 1; dx < win; ++dx) m = fmaxf(m, s_tile[base + dx]);
    s_row[ly * 32 + tx] = m;
  }
  __syncthreads();
  const int y = y0 + ty, x = x0 + tx;
  if (y < h && x < w) {
    float m = s_row[ty * 32 + tx];
    for (int dy = 1; dy < win; ++dy) m = fmaxf(m, s_row[(ty + dy) * 32 + tx]);
    dst[y * w + x] = m;
  }
}

// Fused 2D 5x5 NMS passes (kRadius = 2), 32x8 output tile (block 32x8 = 256 threads).
__device__ __forceinline__ float nms_max5x5_2d(const float* __restrict__ src, int w, int h, int x0, int y0, int tx,
                                               int ty, float* s_tile, float* s_row) {
  constexpr int tw = 32 + 2 * kRadius, th = 8 + 2 * kRadius, total = tw * th;
  const int tid = ty * 32 + tx;
  for (int idx = tid; idx < total; idx += 256) {
    const int ly = idx / tw, lx = idx - ly * tw;
    const int sy = min(max(y0 + ly - kRadius, 0), h - 1);
    const int sx = min(max(x0 + lx - kRadius, 0), w - 1);
    s_tile[idx] = src[sy * w + sx];
  }
  __syncthreads();
  for (int ly = ty; ly < th; ly += 8) {
    const int base = ly * tw + tx;
    float m = fmaxf(fmaxf(s_tile[base], s_tile[base + 1]), fmaxf(s_tile[base + 2], s_tile[base + 3]));
    s_row[ly * 32 + tx] = fmaxf(m, s_tile[base + 4]);
  }
  __syncthreads();
  float m = fmaxf(fmaxf(s_row[ty * 32 + tx], s_row[(ty + 1) * 32 + tx]),
                  fmaxf(s_row[(ty + 2) * 32 + tx], s_row[(ty + 3) * 32 + tx]));
  return fmaxf(m, s_row[(ty + 4) * 32 + tx]);
}

__global__ void k_nms_init_2d(const float* __restrict__ s, int w, int h, float* __restrict__ mask) {
  __shared__ float s_tile[12 * 36];
  __shared__ float s_row[12 * 32];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int x0 = blockIdx.x * 32, y0 = blockIdx.y * 8;
  const float m = nms_max5x5_2d(s, w, h, x0, y0, tx, ty, s_tile, s_row);
  const int y = y0 + ty, x = x0 + tx;
  if (y < h && x < w) {
    const int idx = y * w + x;
    mask[idx] = (s[idx] == m) ? 1.0f : 0.0f;
  }
}

__global__ void k_nms_suppress_2d(const float* __restrict__ s, const float* __restrict__ mask, int w, int h,
                                  float* __restrict__ pooled_mask, float* __restrict__ supp) {
  __shared__ float s_tile[12 * 36];
  __shared__ float s_row[12 * 32];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int x0 = blockIdx.x * 32, y0 = blockIdx.y * 8;
  const float pm = nms_max5x5_2d(mask, w, h, x0, y0, tx, ty, s_tile, s_row);
  const int y = y0 + ty, x = x0 + tx;
  if (y < h && x < w) {
    const int idx = y * w + x;
    pooled_mask[idx] = pm;
    supp[idx] = pm > 0.0f ? 0.0f : s[idx];
  }
}

template <bool Final>
__global__ void k_nms_update_2d(const float* __restrict__ supp, const float* __restrict__ pooled_mask,
                                const float* __restrict__ s, int w, int h, float* __restrict__ mask,
                                float* __restrict__ nms) {
  __shared__ float s_tile[12 * 36];
  __shared__ float s_row[12 * 32];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int x0 = blockIdx.x * 32, y0 = blockIdx.y * 8;
  const float ps = nms_max5x5_2d(supp, w, h, x0, y0, tx, ty, s_tile, s_row);
  const int y = y0 + ty, x = x0 + tx;
  if (y < h && x < w) {
    const int idx = y * w + x;
    const bool add_max = (supp[idx] == ps && pooled_mask[idx] <= 0.0f);
    if constexpr (Final) {
      const bool keep = (mask[idx] > 0.0f) || add_max;
      const bool border = x < kRadius || y < kRadius || x >= w - kRadius || y >= h - kRadius;
      nms[idx] = (keep && !border) ? s[idx] : 0.0f;
    } else {
      if (add_max) mask[idx] = 1.0f;
    }
  }
}

// Sequential float32 sum in one thread: the mean-score fallback threshold must not depend on the
// summation order. Only runs when no score passes the configured threshold.
__global__ void k_sum_sequential(const float* v, int n, float* out) {
  if (thread_index() != 0) return;
  float sum = 0;
  for (int i = 0; i < n; ++i) sum += v[i];
  *out = sum;
}

__device__ __forceinline__ bool selected(float v, int mode, float th) { return mode == kGreater ? v > th : v == th; }

// Coalesced block-parallel count & write for ordered compaction (1 block of 256 threads per kScanBlock elements).
__global__ void k_select_count_blk(const float* __restrict__ v, int n, int mode, float th, unsigned* __restrict__ counts) {
  const int b = blockIdx.x, tid = threadIdx.x;
  const int idx = b * kScanBlock + tid;
  unsigned hit = (idx < n && selected(v[idx], mode, th)) ? 1u : 0u;
  // Warp reduce
  for (int s = 16; s > 0; s >>= 1) hit += __shfl_down_sync(0xffffffffu, hit, s);
  __shared__ unsigned warp_sums[8];
  if ((tid & 31) == 0) warp_sums[tid >> 5] = hit;
  __syncthreads();
  if (tid == 0) {
    unsigned total = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) total += warp_sums[w];
    counts[b] = total;
  }
}

__global__ void k_select_write_blk(const float* __restrict__ v, int n, int mode, float th,
                                   const unsigned* __restrict__ offsets, unsigned limit, int* __restrict__ out) {
  const int b = blockIdx.x, tid = threadIdx.x;
  const int idx = b * kScanBlock + tid;
  const unsigned base = offsets[b];
  if (base >= limit) return;
  const unsigned hit = (idx < n && selected(v[idx], mode, th)) ? 1u : 0u;
  const unsigned mask = __ballot_sync(0xffffffffu, hit != 0u);
  const unsigned lane = tid & 31;
  const unsigned warp_rank = __popc(mask & ((1u << lane) - 1u));
  __shared__ unsigned warp_totals[8];
  if (lane == 0) warp_totals[tid >> 5] = __popc(mask);
  __syncthreads();
  unsigned warp_off = 0;
  for (int w = 0; w < (tid >> 5); ++w) warp_off += warp_totals[w];
  if (hit) {
    unsigned pos = base + warp_off + warp_rank;
    if (pos < limit) out[pos] = idx;
  }
}

// Ordered compaction: parallel exclusive prefix sum over block counts in one 256-thread block.
__global__ void k_select_scan_blk(unsigned* __restrict__ counts, int blocks) {
  __shared__ unsigned s_tot[256];
  const int tid = threadIdx.x;
  const int chunk = (blocks + 255) / 256;
  const int start = tid * chunk, end = min(blocks, start + chunk);
  unsigned local_sum = 0;
  for (int b = start; b < end; ++b) local_sum += counts[b];
  s_tot[tid] = local_sum;
  __syncthreads();
  for (int off = 1; off < 256; off <<= 1) {
    unsigned prev = tid >= off ? s_tot[tid - off] : 0u;
    __syncthreads();
    s_tot[tid] += prev;
    __syncthreads();
  }
  unsigned run_sum = s_tot[tid] - local_sum;
  for (int b = start; b < end; ++b) {
    unsigned c = counts[b];
    counts[b] = run_sum;
    run_sum += c;
  }
  if (tid == 255) counts[blocks] = s_tot[255];
}

// Device-driven radix select: state[0]=prefix, state[1]=mask, state[2]=remaining, state[3]=above, state[4]=best_eff.
__global__ void k_radix_init(unsigned* __restrict__ state, unsigned max_best, const unsigned* __restrict__ total_pos,
                             int clamp_positive) {
  if (threadIdx.x == 0) {
    const unsigned best = clamp_positive ? min(max_best, *total_pos) : max_best;
    state[0] = 0u;
    state[1] = 0u;
    state[2] = best;
    state[3] = 0u;
    state[4] = best;
  }
}

__global__ void k_histogram_dev(const float* __restrict__ v, int n, int shift, const unsigned* __restrict__ state,
                                unsigned* __restrict__ hist) {
  if (state[4] == 0u) return;
  __shared__ unsigned s_zero;
  if (threadIdx.x == 0) s_zero = 0u;
  __syncthreads();
  const unsigned prefix = state[0], mask = state[1];
  const int base = blockIdx.x * 1024 + threadIdx.x;
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = base + k * 256;
    if (i < n) {
      unsigned bits = __float_as_uint(v[i]);
      if ((bits & mask) == prefix) {
        unsigned bin = (bits >> shift) & 65535u;
        if (bin == 0u) atomicAdd(&s_zero, 1u);
        else atomicAdd(&hist[bin], 1u);
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0 && s_zero > 0u) atomicAdd(&hist[0], s_zero);
}

// Coalesced warp-striped 65536-bin radix step (8 warps = 256 threads).
__global__ void k_radix_step(const unsigned* __restrict__ hist, unsigned* __restrict__ state, int shift) {
  if (state[4] == 0u) return;
  __shared__ unsigned s_blk[256];
  __shared__ unsigned s_bins[256];
  __shared__ unsigned s_tgrp;
  __shared__ unsigned s_rem;
  const unsigned tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31u;
  for (unsigned g = warp_id; g < 256u; g += 8u) {
    const unsigned base = g * 256u;
    unsigned sum = 0u;
    #pragma unroll
    for (unsigned k = 0u; k < 256u; k += 32u) sum += hist[base + k + lane];
    for (int s = 16; s > 0; s >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, s);
    if (lane == 0u) s_blk[255u - g] = sum;
  }
  __syncthreads();
  if (tid == 0u) {
    unsigned rem = state[2];
    unsigned g = 0u;
    while (g < 255u && s_blk[g] < rem) {
      rem -= s_blk[g];
      ++g;
    }
    s_tgrp = 255u - g;
    s_rem = rem;
  }
  __syncthreads();
  const unsigned lo = s_tgrp * 256u;
  s_bins[tid] = hist[lo + tid];
  __syncthreads();
  if (tid == 0u) {
    unsigned rem = s_rem;
    unsigned b = 255u;
    while (b > 0u && s_bins[b] < rem) {
      rem -= s_bins[b];
      --b;
    }
    const unsigned bin = lo + b;
    state[0] |= (bin << shift);
    state[1] |= (65535u << shift);
    state[2] = rem;
    state[3] = state[4] - rem;
  }
}

__global__ void k_select_count_blk_dev(const float* __restrict__ v, int n, int mode, const unsigned* __restrict__ state,
                                       unsigned* __restrict__ counts) {
  const int b = blockIdx.x, tid = threadIdx.x;
  if (state[4] == 0u) {
    if (tid == 0) counts[b] = 0u;
    return;
  }
  const int idx = b * kScanBlock + tid;
  const float th = __uint_as_float(state[0]);
  unsigned hit = (idx < n && selected(v[idx], mode, th)) ? 1u : 0u;
  for (int s = 16; s > 0; s >>= 1) hit += __shfl_down_sync(0xffffffffu, hit, s);
  __shared__ unsigned warp_sums[8];
  if ((tid & 31) == 0) warp_sums[tid >> 5] = hit;
  __syncthreads();
  if (tid == 0) {
    unsigned total = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) total += warp_sums[w];
    counts[b] = total;
  }
}

__global__ void k_select_write_blk_dev(const float* __restrict__ v, int n, int mode,
                                       const unsigned* __restrict__ offsets, const unsigned* __restrict__ state,
                                       int* __restrict__ out) {
  if (state[4] == 0u) return;
  const int b = blockIdx.x, tid = threadIdx.x;
  const int idx = b * kScanBlock + tid;
  const float th = __uint_as_float(state[0]);
  const unsigned limit = mode == kGreater ? state[3] : state[2];
  const int out_off = mode == kGreater ? 0 : static_cast<int>(state[3]);
  const unsigned base = offsets[b];
  if (base >= limit) return;
  const unsigned hit = (idx < n && selected(v[idx], mode, th)) ? 1u : 0u;
  const unsigned mask = __ballot_sync(0xffffffffu, hit != 0u);
  const unsigned lane = tid & 31;
  const unsigned warp_rank = __popc(mask & ((1u << lane) - 1u));
  __shared__ unsigned warp_totals[8];
  if (lane == 0) warp_totals[tid >> 5] = __popc(mask);
  __syncthreads();
  unsigned warp_off = 0;
  for (int w = 0; w < (tid >> 5); ++w) warp_off += warp_totals[w];
  if (hit) {
    unsigned pos = base + warp_off + warp_rank;
    if (pos < limit) out[out_off + static_cast<int>(pos)] = idx;
  }
}

// Shared-memory tiled rank sort of k = state[4] indices by (value descending, index ascending).
// Block: 256 threads; loads 256-element tiles into SMEM so global reads of v[idx[j]] happen once per block.
__global__ void k_rank_sort_dev(const float* __restrict__ v, const int* __restrict__ idx,
                                const unsigned* __restrict__ state, int* __restrict__ sorted) {
  const int k = static_cast<int>(state[4]);
  if (k <= 0) return;
  __shared__ float s_v[256];
  __shared__ int s_id[256];
  const int tid = threadIdx.x;
  const int i = blockIdx.x * 256 + tid;
  const bool valid = i < k;
  const int id = valid ? idx[i] : 0;
  const float vi = valid ? v[id] : 0.0f;
  int rank = 0;
  for (int j0 = 0; j0 < k; j0 += 256) {
    const int cnt = min(256, k - j0);
    if (tid < cnt) {
      const int jd = idx[j0 + tid];
      s_id[tid] = jd;
      s_v[tid] = v[jd];
    }
    __syncthreads();
    if (valid) {
      for (int q = 0; q < cnt; ++q) {
        const float vj = s_v[q];
        rank += (vj > vi || (vj == vi && s_id[q] < id)) ? 1 : 0;
      }
    }
    __syncthreads();
  }
  if (valid) sorted[rank] = id;
}

// Soft-argmax refinement in a 5x5 window (temperature 0.1); outside the map counts as score 0.
// One thread per keypoint.
__global__ void k_refine(const float* s, int w, int h, const int* idx, int n, float* xy_norm, float* score) {
  int i = thread_index();
  if (i >= n) return;
  const float temperature = 0.1f;
  const float wh[2] = {static_cast<float>(w - 1), static_cast<float>(h - 1)};
  const int x = idx[i] % w, y = idx[i] / w;
  float patch[25], max_v = -INFINITY;
  for (int dy = -kRadius; dy <= kRadius; ++dy)
    for (int dx = -kRadius; dx <= kRadius; ++dx) {
      int px = x + dx, py = y + dy;
      float v = (px >= 0 && px < w && py >= 0 && py < h) ? s[py * w + px] : 0.0f;
      patch[(dy + kRadius) * 5 + dx + kRadius] = v;
      max_v = fmaxf(max_v, v);
    }
  float sum = 0, sx = 0, sy = 0;
  for (int j = 0; j < 25; ++j) {
    float e = expf((patch[j] - max_v) / temperature);
    sum += e;
    sx += e * static_cast<float>(j % 5 - kRadius);
    sy += e * static_cast<float>(j / 5 - kRadius);
  }
  // Normalized to [-1, 1]; the descriptor head truncates the pixel position recovered from this value,
  // so the float32 operation order here and in the descriptor kernels follows the original exactly.
  const float xy[2] = {static_cast<float>(x) + sx / sum, static_cast<float>(y) + sy / sum};
  float kn[2];
  for (int a = 0; a < 2; ++a) kn[a] = xy[a] / wh[a] * 2.0f - 1.0f;
  xy_norm[2 * i] = kn[0];
  xy_norm[2 * i + 1] = kn[1];

  // Score: bilinear sample of the score map at the refined position.
  float gx = ((kn[0] + 1.0f) / 2.0f) * wh[0], gy = ((kn[1] + 1.0f) / 2.0f) * wh[1];
  int bi[4];
  float bw[4];
  bilinear_setup(gx, gy, w, h, bi, bw);
  score[i] = bilinear_apply(s, bi, bw);
}

// ---------------------------------------------------------------------------------------------
// Descriptor head (SDDH) kernels. n keypoints, C channels, KxK patch, M sample positions.
// Only the feature map is in the storage type R; the head's weights and buffers are float.
// ---------------------------------------------------------------------------------------------

// Offsets, first layer: KxK convolution on the patch centred on the truncated keypoint (zeros outside
// the map), then SELU. One thread per (keypoint, output channel); o0[n][2M].
template <typename R>
__global__ void k_sddh_offset0(const R* f, int c, int h, int w, const float* xy_norm, int n, int K,
                               const float* weight, const float* bias, int m2, float* o0) {
  int t = thread_index();
  if (t >= n * m2) return;
  int i = t / m2, j = t % m2, hw = h * w, lo = (K - 1) / 2;
  const float kx = (xy_norm[2 * i] / 2.0f + 0.5f) * static_cast<float>(w - 1);
  const float ky = (xy_norm[2 * i + 1] / 2.0f + 0.5f) * static_cast<float>(h - 1);
  const int ix = static_cast<int>(kx), iy = static_cast<int>(ky);  // truncation
  const float* wk = weight + static_cast<size_t>(j) * c * K * K;
  float acc = 0;
  for (int ch = 0; ch < c; ++ch) {
    const R* plane = f + static_cast<size_t>(ch) * hw;
    for (int a = 0; a < K; ++a)
      for (int b = 0; b < K; ++b) {
        int py = iy - lo + a, px = ix - lo + b;
        if (px >= 0 && px < w && py >= 0 && py < h) acc += wk[(ch * K + a) * K + b] * ld(plane[py * w + px]);
      }
  }
  o0[t] = selu(acc + bias[j]);
}

// Offsets, second layer: 1x1 convolution, clamped. o1[n][2M] (x offsets first, then y).
__global__ void k_sddh_offset1(const float* o0, int n, int m2, const float* weight, const float* bias,
                               float max_offset, float* o1) {
  int t = thread_index();
  if (t >= n * m2) return;
  int i = t / m2, j = t % m2;
  const float* wk = weight + static_cast<size_t>(j) * m2;
  const float* in = o0 + static_cast<size_t>(i) * m2;
  float acc = 0;
  for (int q = 0; q < m2; ++q) acc += wk[q] * in[q];
  o1[t] = clampf(acc + bias[j], -max_offset, max_offset);
}

// Bilinear samples of the feature map at keypoint + offset. One thread per (keypoint, position);
// sampled[n][M][C].
template <typename R>
__global__ void k_sddh_sample(const R* f, int c, int h, int w, const float* xy_norm, const float* o1, int n, int M,
                              float* sampled) {
  int t = thread_index();
  if (t >= n * M) return;
  int i = t / M, m = t % M, hw = h * w;
  const float wh[2] = {static_cast<float>(w - 1), static_cast<float>(h - 1)};
  const float kx = (xy_norm[2 * i] / 2.0f + 0.5f) * wh[0];
  const float ky = (xy_norm[2 * i + 1] / 2.0f + 0.5f) * wh[1];
  const float* off = o1 + static_cast<size_t>(i) * 2 * M;
  float gx = 2.0f * (kx + off[m]) / wh[0] - 1.0f, gy = 2.0f * (ky + off[M + m]) / wh[1] - 1.0f;
  gx = ((gx + 1.0f) / 2.0f) * wh[0], gy = ((gy + 1.0f) / 2.0f) * wh[1];
  int bi[4];
  float bw[4];
  bilinear_setup(gx, gy, w, h, bi, bw);
  float* out = sampled + static_cast<size_t>(t) * c;
  for (int ch = 0; ch < c; ++ch) out[ch] = bilinear_apply(f + static_cast<size_t>(ch) * hw, bi, bw);
}

// 1x1 convolution + SELU on the samples, T output channels per thread; weights tap-major (input channel
// major). One thread per (keypoint, position, block of T output channels). R only selects mac().
template <typename R, int T>
__global__ void k_sddh_sf_tile(const float* sampled, int total, int c, const float* weight, float* feat) {
  const int blocks = (c + T - 1) / T, i = thread_index();
  if (i >= total / c * blocks) return;
  const int s = i / blocks, ob = i % blocks, oc0 = ob * T;
  const float* in = sampled + static_cast<size_t>(s) * c;
  float acc[T];
  #pragma unroll
  for (int t = 0; t < T; ++t) acc[t] = 0.0f;
  for (int ch = 0; ch < c; ++ch) {
    const float v = in[ch];
    float wv[T];
    load_weights<T>(weight + (static_cast<size_t>(ch) * blocks + ob) * T, wv);
    #pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = mac<R>(acc[t], wv[t], v);
  }
  #pragma unroll
  for (int t = 0; t < T; ++t)
    if (oc0 + t < c) feat[static_cast<size_t>(s) * c + oc0 + t] = selu(acc[t]);
}

// Aggregation with one CxD matrix per position, T descriptor elements per thread (the last block may be
// shorter). One thread per (keypoint, block of T elements); weight[M*C][dim].
template <typename R, int T>
__global__ void k_sddh_aggregate_tile(const float* feat, int n, int mc, int dim, const float* weight, float* desc) {
  const int blocks = (dim + T - 1) / T, t = thread_index();
  if (t >= n * blocks) return;
  const int i = t / blocks, j0 = (t % blocks) * T;
  const float* in = feat + static_cast<size_t>(i) * mc;
  float acc[T];
  #pragma unroll
  for (int q = 0; q < T; ++q) acc[q] = 0.0f;
  for (int k = 0; k < mc; ++k) {
    const float v = in[k];
    const float* wp = weight + static_cast<size_t>(k) * dim + j0;
    #pragma unroll
    for (int q = 0; q < T; ++q)
      if (j0 + q < dim) acc[q] = mac<R>(acc[q], v, wp[q]);
  }
  #pragma unroll
  for (int q = 0; q < T; ++q)
    if (j0 + q < dim) desc[static_cast<size_t>(i) * dim + j0 + q] = acc[q];
}

// Shared-memory register-tiled float32 GEMM: C[M][N] = A[M][K] * B[K][N] (+ bias), optional SELU.
// Block: 16 x 16 = 256 threads; tile: 64 x 64 outputs (4x4 per thread), BK = 16.
// Used for SDDH sf ([n*M, C] * [C, C]) and aggregate ([n, M*C] * [M*C, dim]).
template <typename R, bool Selu>
__global__ void k_sddh_gemm64(const float* __restrict__ A, const float* __restrict__ B, const float* __restrict__ bias,
                              int M, int N, int K, float* __restrict__ C) {
  __shared__ float sA[16][65];
  __shared__ float sB[16][65];

  const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
  const int row_base = blockIdx.y * 64, col_base = blockIdx.x * 64;
  float acc[4][4];
  #pragma unroll
  for (int r = 0; r < 4; ++r)
    #pragma unroll
    for (int c = 0; c < 4; ++c) acc[r][c] = 0.0f;

  for (int k0 = 0; k0 < K; k0 += 16) {
    // Load A[64][16] transposed into sA[16][65] (4 elements per thread).
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = tid + i * 256;
      const int lm = idx >> 4, lk = idx & 15;
      const int gm = row_base + lm, gk = k0 + lk;
      sA[lk][lm] = (gm < M && gk < K) ? A[static_cast<size_t>(gm) * K + gk] : 0.0f;
    }
    // Load B[16][64] into sB[16][65] (4 elements per thread).
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = tid + i * 256;
      const int lk = idx >> 6, ln = idx & 63;
      const int gk = k0 + lk, gn = col_base + ln;
      sB[lk][ln] = (gk < K && gn < N) ? B[static_cast<size_t>(gk) * N + gn] : 0.0f;
    }
    __syncthreads();

    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      float a[4], b[4];
      #pragma unroll
      for (int r = 0; r < 4; ++r) a[r] = sA[k][ty * 4 + r];
      #pragma unroll
      for (int c = 0; c < 4; ++c) b[c] = sB[k][tx * 4 + c];
      #pragma unroll
      for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int c = 0; c < 4; ++c) acc[r][c] = mac<R>(acc[r][c], a[r], b[c]);
    }
    __syncthreads();
  }

  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int gm = row_base + ty * 4 + r;
    if (gm >= M) continue;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int gn = col_base + tx * 4 + c;
      if (gn < N) {
        float v = bias ? (acc[r][c] + bias[gn]) : acc[r][c];
        if constexpr (Selu) v = selu(v);
        C[static_cast<size_t>(gm) * N + gn] = v;
      }
    }
  }
}

// Compact 32x32x16 GEMM (4x2 per thread, 8x16 = 128 threads, optional bias & SELU): ideal for SDDH offset0 (N = 32).
template <typename R, bool Selu>
__global__ void k_sddh_gemm32(const float* __restrict__ A, const float* __restrict__ B, const float* __restrict__ bias,
                              int M, int N, int K, float* __restrict__ C) {
  __shared__ float sA[16][33];
  __shared__ float sB[16][33];

  const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;  // 16 x 8 = 128 threads
  const int row_base = blockIdx.y * 32, col_base = blockIdx.x * 32;
  float acc[4][2];
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    acc[r][0] = 0.0f;
    acc[r][1] = 0.0f;
  }

  for (int k0 = 0; k0 < K; k0 += 16) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = tid + i * 128;
      const int lm = idx >> 4, lk = idx & 15;
      const int gm = row_base + lm, gk = k0 + lk;
      sA[lk][lm] = (gm < M && gk < K) ? A[static_cast<size_t>(gm) * K + gk] : 0.0f;
      const int bk = idx >> 5, bn = idx & 31;
      const int gbk = k0 + bk, gn = col_base + bn;
      sB[bk][bn] = (gbk < K && gn < N) ? B[static_cast<size_t>(gbk) * N + gn] : 0.0f;
    }
    __syncthreads();

    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      const float b0 = sB[k][tx * 2], b1 = sB[k][tx * 2 + 1];
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        const float ar = sA[k][ty * 4 + r];
        acc[r][0] = mac<R>(acc[r][0], ar, b0);
        acc[r][1] = mac<R>(acc[r][1], ar, b1);
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int gm = row_base + ty * 4 + r;
    if (gm >= M) continue;
    const int c0 = col_base + tx * 2, c1 = c0 + 1;
    if (c0 < N) {
      float v = bias ? (acc[r][0] + bias[c0]) : acc[r][0];
      if constexpr (Selu) v = selu(v);
      C[static_cast<size_t>(gm) * N + c0] = v;
    }
    if (c1 < N) {
      float v = bias ? (acc[r][1] + bias[c1]) : acc[r][1];
      if constexpr (Selu) v = selu(v);
      C[static_cast<size_t>(gm) * N + c1] = v;
    }
  }
}

// Direct CHW32 warp kernels for the 4x32=128ch ALIKED pyramid: ZERO full-image CHW->HWC transpose!
// Out-of-bounds patch pixels write 0.0f so offset0 runs directly as a pure GEMM [n, K*K*128] x [K*K*128, m2].
template <typename R>
__global__ void k_sddh_patch_pyramid_chw32(const R* __restrict__ p0, InnerConv<R> in, const R* __restrict__ p1,
                                           const R* __restrict__ p2, const R* __restrict__ p3, PyramidArgs a, int h,
                                           int w, const float* __restrict__ xy_norm, int n, int K,
                                           float* __restrict__ patch) {
  const int tid = thread_index();
  const int t = tid >> 5, lane = tid & 31;
  const int kk = K * K;
  if (t >= n * kk) return;
  const int i = t / kk, q = t % kk, lo = (K - 1) / 2;
  const float kx = (xy_norm[2 * i] / 2.0f + 0.5f) * static_cast<float>(w - 1);
  const float ky = (xy_norm[2 * i + 1] / 2.0f + 0.5f) * static_cast<float>(h - 1);
  const int px = static_cast<int>(kx) - lo + q % K, py = static_cast<int>(ky) - lo + q / K;
  float* out = patch + static_cast<size_t>(t) * 128;
  if (px < 0 || px >= w || py < 0 || py >= h) {
    out[lane] = 0.0f;
    out[32 + lane] = 0.0f;
    out[64 + lane] = 0.0f;
    out[96 + lane] = 0.0f;
    return;
  }

  const int X = px + a.left, Y = py + a.top;
  float v0;
  if (in.x) {
    const size_t plane = static_cast<size_t>(a.h[0]) * a.w[0], pix = static_cast<size_t>(Y) * a.w[0] + X;
    v0 = in.b ? ld(in.b[lane]) : 0.0f;
    for (int ic = 0; ic < in.c; ++ic) v0 = mac<R>(v0, ld(in.w[ic * kInnerC + lane]), ld(in.x[ic * plane + pix]));
    v0 = activate(v0, in.act);
  } else {
    v0 = part_value(p0, a, 0, lane, part_taps(a, 0, X, Y));
  }
  const float v1 = part_value(p1, a, 1, lane, part_taps(a, 1, X, Y));
  const float v2 = part_value(p2, a, 2, lane, part_taps(a, 2, X, Y));
  const float v3 = part_value(p3, a, 3, lane, part_taps(a, 3, X, Y));
  float my_norm = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
  for (int s = 16; s > 0; s >>= 1) my_norm += __shfl_xor_sync(0xffffffffu, my_norm, s);
  const float norm = fmaxf(sqrtf(my_norm), 1e-12f);

  out[lane] = v0 / norm;
  out[32 + lane] = v1 / norm;
  out[64 + lane] = v2 / norm;
  out[96 + lane] = v3 / norm;
}

// Coalesced 1-block-per-keypoint pyramid sampler for ALIKED-n16 (4x32=128ch, M=16):
// 256 threads = 8 warps: p = warp >> 1 (pyramid part 0..3), dy = warp & 1 (bilinear y-corner 0..1),
// m = lane >> 1 (sample 0..15), dx = lane & 1 (bilinear x-corner 0..1).
// All 32 lanes in a warp read the SAME channel `ch` of the SAME part `p`, turning 32x scattered
// 4MB-stride channel reads into spatially localized L1-cached reads with contiguous (x0, x0+1) pairs.
template <typename R>
__global__ void __launch_bounds__(256, 2)
k_sddh_sample_pyramid_m16(const R* __restrict__ p0, InnerConv<R> in, const R* __restrict__ p1,
                          const R* __restrict__ p2, const R* __restrict__ p3, PyramidArgs a, int h, int w,
                          const float* __restrict__ xy_norm, const float* __restrict__ o1, int n,
                          float* __restrict__ sampled) {
  const int i = blockIdx.x;
  if (i >= n) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int p = warp >> 1, dy = warp & 1;
  const int m = lane >> 1, dx = lane & 1;

  const float wh0 = static_cast<float>(w - 1), wh1 = static_cast<float>(h - 1);
  const float kx = (xy_norm[2 * i] / 2.0f + 0.5f) * wh0;
  const float ky = (xy_norm[2 * i + 1] / 2.0f + 0.5f) * wh1;
  const float* off = o1 + static_cast<size_t>(i) * 32;
  float gx = 2.0f * (kx + off[m]) / wh0 - 1.0f;
  float gy = 2.0f * (ky + off[16 + m]) / wh1 - 1.0f;
  gx = ((gx + 1.0f) / 2.0f) * wh0;
  gy = ((gy + 1.0f) / 2.0f) * wh1;

  const float x0f = floorf(gx), y0f = floorf(gy);
  const int cx = static_cast<int>(x0f) + dx, cy = static_cast<int>(y0f) + dy;
  const float wx = dx ? (gx - x0f) : ((x0f + 1.0f) - gx);
  const float wy = dy ? (gy - y0f) : ((y0f + 1.0f) - gy);
  const bool inside = (cx >= 0 && cx < w && cy >= 0 && cy < h);
  const float wk = inside ? (wx * wy) : 0.0f;

  float v[32];
  float my_sq = 0.0f;
  if (wk != 0.0f) {
    const int X = cx + a.left, Y = cy + a.top;
    const R* mp = (p == 0) ? p0 : (p == 1 ? p1 : (p == 2 ? p2 : p3));
    const int hp = (p == 0) ? a.h[0] : (p == 1 ? a.h[1] : (p == 2 ? a.h[2] : a.h[3]));
    const int wp = (p == 0) ? a.w[0] : (p == 1 ? a.w[1] : (p == 2 ? a.w[2] : a.w[3]));
    const int sc = (p == 0) ? a.scale[0] : (p == 1 ? a.scale[1] : (p == 2 ? a.scale[2] : a.scale[3]));
    const size_t pplane = static_cast<size_t>(hp) * wp;
    if (p == 0 && in.x) {
      const size_t off0 = static_cast<size_t>(Y) * wp + X;
      #pragma unroll
      for (int ch = 0; ch < 32; ++ch) v[ch] = in.b ? ld(in.b[ch]) : 0.0f;
      for (int ic = 0; ic < in.c; ++ic) {
        const float val = ld(in.x[static_cast<size_t>(ic) * pplane + off0]);
        #pragma unroll
        for (int ch = 0; ch < 32; ++ch) v[ch] = mac<R>(v[ch], ld(in.w[ic * kInnerC + ch]), val);
      }
      #pragma unroll
      for (int ch = 0; ch < 32; ++ch) {
        v[ch] = activate(v[ch], in.act);
        my_sq += v[ch] * v[ch];
      }
    } else if (sc == 1) {
      const size_t off0 = static_cast<size_t>(Y) * wp + X;
      #pragma unroll
      for (int ch = 0; ch < 32; ++ch) {
        const float val = ld(mp[static_cast<size_t>(ch) * pplane + off0]);
        v[ch] = val;
        my_sq += val * val;
      }
    } else {
      const float sxp = (p == 0) ? a.sx[0] : (p == 1 ? a.sx[1] : (p == 2 ? a.sx[2] : a.sx[3]));
      const float syp = (p == 0) ? a.sy[0] : (p == 1 ? a.sy[1] : (p == 2 ? a.sy[2] : a.sy[3]));
      const float sx = sxp * static_cast<float>(X), sy = syp * static_cast<float>(Y);
      const int x0 = min(static_cast<int>(sx), wp - 1), y0 = min(static_cast<int>(sy), hp - 1);
      const int x1 = x0 + (x0 < wp - 1 ? 1 : 0), y1 = y0 + (y0 < hp - 1 ? 1 : 0);
      const float w1 = sx - static_cast<float>(x0), w0 = 1.0f - w1;
      const float h1 = sy - static_cast<float>(y0), h0 = 1.0f - h1;
      const int i00 = y0 * wp + x0, i01 = y0 * wp + x1, i10 = y1 * wp + x0, i11 = y1 * wp + x1;
      #pragma unroll
      for (int ch = 0; ch < 32; ++ch) {
        const R* pl = mp + static_cast<size_t>(ch) * pplane;
        const float val = h0 * (w0 * ld(pl[i00]) + w1 * ld(pl[i01])) + h1 * (w0 * ld(pl[i10]) + w1 * ld(pl[i11]));
        v[ch] = val;
        my_sq += val * val;
      }
    }
  } else {
    #pragma unroll
    for (int ch = 0; ch < 32; ++ch) v[ch] = 0.0f;
  }

  __shared__ float s_sq[4][64];
  __shared__ float s_out[16][129];
  const int corner = (dy << 5) | lane;
  s_sq[p][corner] = my_sq;
  __syncthreads();

  const float total_sq = (s_sq[0][corner] + s_sq[1][corner]) + (s_sq[2][corner] + s_sq[3][corner]);
  const float norm = fmaxf(sqrtf(total_sq), 1e-12f);

  const int cbase = p * 32;
  #pragma unroll
  for (int ch = 0; ch < 32; ++ch) {
    const float term = (wk != 0.0f) ? (wk * (v[ch] / norm)) : 0.0f;
    const float pair = term + __shfl_xor_sync(0xffffffffu, term, 1);
    if (dy == 0 && dx == 0) s_out[m][cbase + ch] = pair;
    v[ch] = pair;
  }
  __syncthreads();
  if (dy == 1 && dx == 0) {
    #pragma unroll
    for (int ch = 0; ch < 32; ++ch) s_out[m][cbase + ch] += v[ch];
  }
  __syncthreads();

  float* dst = sampled + static_cast<size_t>(i) * 16 * 128;
  #pragma unroll
  for (int idx = tid; idx < 16 * 128; idx += 256) {
    const int mm = idx >> 7, cc = idx & 127;
    dst[idx] = s_out[mm][cc];
  }
}

template <typename R>
__global__ void k_sddh_sample_pyramid_chw32(const R* __restrict__ p0, const R* __restrict__ p1,
                                            const R* __restrict__ p2, const R* __restrict__ p3, PyramidArgs a, int h,
                                            int w, const float* __restrict__ xy_norm, const float* __restrict__ o1,
                                            int n, int M, float* __restrict__ sampled) {
  const int tid = thread_index();
  const int t = tid >> 5, lane = tid & 31;
  if (t >= n * M) return;
  const int i = t / M, m = t % M;
  const float wh[2] = {static_cast<float>(w - 1), static_cast<float>(h - 1)};
  const float kx = (xy_norm[2 * i] / 2.0f + 0.5f) * wh[0];
  const float ky = (xy_norm[2 * i + 1] / 2.0f + 0.5f) * wh[1];
  const float* off = o1 + static_cast<size_t>(i) * 2 * M;
  float gx = 2.0f * (kx + off[m]) / wh[0] - 1.0f, gy = 2.0f * (ky + off[M + m]) / wh[1] - 1.0f;
  gx = ((gx + 1.0f) / 2.0f) * wh[0], gy = ((gy + 1.0f) / 2.0f) * wh[1];
  int bi[4];
  float bw[4];
  bilinear_setup(gx, gy, w, h, bi, bw);

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float wk = bw[k];
    if (wk == 0.0f) continue;
    const int X = bi[k] % w + a.left, Y = bi[k] / w + a.top;
    const float v0 = part_value(p0, a, 0, lane, part_taps(a, 0, X, Y));
    const float v1 = part_value(p1, a, 1, lane, part_taps(a, 1, X, Y));
    const float v2 = part_value(p2, a, 2, lane, part_taps(a, 2, X, Y));
    const float v3 = part_value(p3, a, 3, lane, part_taps(a, 3, X, Y));
    float my_norm = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    for (int s = 16; s > 0; s >>= 1) my_norm += __shfl_xor_sync(0xffffffffu, my_norm, s);
    const float norm = fmaxf(sqrtf(my_norm), 1e-12f);
    a0 += wk * (v0 / norm);
    a1 += wk * (v1 / norm);
    a2 += wk * (v2 / norm);
    a3 += wk * (v3 / norm);
  }
  float* out = sampled + static_cast<size_t>(t) * 128;
  out[lane] = a0;
  out[32 + lane] = a1;
  out[64 + lane] = a2;
  out[96 + lane] = a3;
}

// General warp-parallel direct CHW normalized KxK patch on a pyramid (zero-pads out-of-bounds pixels).
template <typename R>
__global__ void k_sddh_patch_pyramid_chw(const R* __restrict__ p0, const R* __restrict__ p1,
                                         const R* __restrict__ p2, const R* __restrict__ p3, PyramidArgs a, int h,
                                         int w, const float* __restrict__ xy_norm, int n, int K,
                                         float* __restrict__ patch) {
  const int tid = thread_index();
  const int t = tid >> 5, lane = tid & 31;
  const int kk = K * K;
  if (t >= n * kk) return;
  const int i = t / kk, q = t % kk, lo = (K - 1) / 2;
  const float kx = (xy_norm[2 * i] / 2.0f + 0.5f) * static_cast<float>(w - 1);
  const float ky = (xy_norm[2 * i + 1] / 2.0f + 0.5f) * static_cast<float>(h - 1);
  const int px = static_cast<int>(kx) - lo + q % K, py = static_cast<int>(ky) - lo + q / K;
  const int c = a.c[0] + a.c[1] + a.c[2] + a.c[3];
  float* out = patch + static_cast<size_t>(t) * c;
  if (px < 0 || px >= w || py < 0 || py >= h) {
    for (int ch = lane; ch < c; ch += 32) out[ch] = 0.0f;
    return;
  }

  const R* parts[4] = {p0, p1, p2, p3};
  const int X = px + a.left, Y = py + a.top;
  Taps taps[4];
  int p_off[5] = {0, 0, 0, 0, 0};
  #pragma unroll
  for (int p = 0; p < 4; ++p) {
    p_off[p + 1] = p_off[p] + a.c[p];
    if (a.c[p] > 0) taps[p] = part_taps(a, p, X, Y);
  }

  float vals[4];
  float my_norm = 0.0f;
  int nv = 0;
  for (int ch = lane; ch < c; ch += 32) {
    int p = (ch >= p_off[2]) ? (ch >= p_off[3] ? 3 : 2) : (ch >= p_off[1] ? 1 : 0);
    const float v = part_value(parts[p], a, p, ch - p_off[p], taps[p]);
    vals[nv++] = v;
    my_norm += v * v;
  }
  for (int s = 16; s > 0; s >>= 1) my_norm += __shfl_xor_sync(0xffffffffu, my_norm, s);
  const float norm = fmaxf(sqrtf(my_norm), 1e-12f);

  nv = 0;
  for (int ch = lane; ch < c; ch += 32) out[ch] = vals[nv++] / norm;
}

// Warp-parallel L2 row normalization (1 warp per keypoint, coalesced loads/stores; optional device count in state[4]).
__global__ void k_normalize_rows_warp(float* __restrict__ desc, int max_n, const unsigned* __restrict__ state,
                                      int dim) {
  const int n = state ? static_cast<int>(state[4]) : max_n;
  const int tid = thread_index();
  const int i = tid >> 5, lane = tid & 31;
  if (i >= n) return;
  float* d = desc + static_cast<size_t>(i) * dim;
  float sum = 0.0f;
  for (int j = lane; j < dim; j += 32) {
    float v = d[j];
    sum += v * v;
  }
  for (int s = 16; s > 0; s >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, s);
  const float norm = fmaxf(sqrtf(sum), 1e-12f);
  for (int j = lane; j < dim; j += 32) d[j] /= norm;
}

// Warp-parallel normalized KxK patch on a pyramid: 1 warp (32 threads) per (keypoint, patch pixel).
// Zero local memory spills, coalesced writes to patch[n][K*K][C].
template <typename R>
__global__ void k_sddh_patch_pyramid_warp(const R* __restrict__ p0, const R* __restrict__ p1,
                                          const R* __restrict__ p2, const R* __restrict__ p3, PyramidArgs a, int h,
                                          int w, const float* __restrict__ xy_norm, int n, int K,
                                          float* __restrict__ patch) {
  const int tid = thread_index();
  const int t = tid >> 5, lane = tid & 31;
  const int kk = K * K;
  if (t >= n * kk) return;
  const int i = t / kk, q = t % kk, lo = (K - 1) / 2;
  const float kx = (xy_norm[2 * i] / 2.0f + 0.5f) * static_cast<float>(w - 1);
  const float ky = (xy_norm[2 * i + 1] / 2.0f + 0.5f) * static_cast<float>(h - 1);
  const int px = static_cast<int>(kx) - lo + q % K, py = static_cast<int>(ky) - lo + q / K;
  if (px < 0 || px >= w || py < 0 || py >= h) return;

  const R* parts[4] = {p0, p1, p2, p3};
  const int c = a.c[0] + a.c[1] + a.c[2] + a.c[3];
  const int X = px + a.left, Y = py + a.top;
  Taps taps[4];
  int p_off[5] = {0, 0, 0, 0, 0};
  #pragma unroll
  for (int p = 0; p < 4; ++p) {
    p_off[p + 1] = p_off[p] + a.c[p];
    if (a.c[p] > 0) taps[p] = part_taps(a, p, X, Y);
  }

  float vals[4];
  double my_norm = 0.0;
  int nv = 0;
  for (int ch = lane; ch < c; ch += 32) {
    int p = (ch >= p_off[2]) ? (ch >= p_off[3] ? 3 : 2) : (ch >= p_off[1] ? 1 : 0);
    const float v = part_value(parts[p], a, p, ch - p_off[p], taps[p]);
    vals[nv++] = v;
    my_norm += static_cast<double>(v) * static_cast<double>(v);
  }
  for (int s = 16; s > 0; s >>= 1) my_norm += __shfl_xor_sync(0xffffffffu, my_norm, s);
  const float norm = fmaxf(sqrtf(static_cast<float>(my_norm)), 1e-12f);

  float* out = patch + static_cast<size_t>(t) * c;
  nv = 0;
  for (int ch = lane; ch < c; ch += 32) out[ch] = vals[nv++] / norm;
}

// Warp-parallel bilinear sample on a normalized pyramid: 1 warp (32 threads) per (keypoint, m).
// Eliminates the 256-float per-thread local memory spill and uncoalesced stores!
template <typename R>
__global__ void k_sddh_sample_pyramid_warp(const R* __restrict__ p0, const R* __restrict__ p1,
                                           const R* __restrict__ p2, const R* __restrict__ p3, PyramidArgs a, int h,
                                           int w, const float* __restrict__ xy_norm, const float* __restrict__ o1,
                                           int n, int M, float* __restrict__ sampled) {
  const int tid = thread_index();
  const int t = tid >> 5, lane = tid & 31;
  if (t >= n * M) return;
  const int i = t / M, m = t % M;
  const float wh[2] = {static_cast<float>(w - 1), static_cast<float>(h - 1)};
  const float kx = (xy_norm[2 * i] / 2.0f + 0.5f) * wh[0];
  const float ky = (xy_norm[2 * i + 1] / 2.0f + 0.5f) * wh[1];
  const float* off = o1 + static_cast<size_t>(i) * 2 * M;
  float gx = 2.0f * (kx + off[m]) / wh[0] - 1.0f, gy = 2.0f * (ky + off[M + m]) / wh[1] - 1.0f;
  gx = ((gx + 1.0f) / 2.0f) * wh[0], gy = ((gy + 1.0f) / 2.0f) * wh[1];
  int bi[4];
  float bw[4];
  bilinear_setup(gx, gy, w, h, bi, bw);

  const R* parts[4] = {p0, p1, p2, p3};
  const int c = a.c[0] + a.c[1] + a.c[2] + a.c[3];
  int p_off[5] = {0, 0, 0, 0, 0};
  #pragma unroll
  for (int p = 0; p < 4; ++p) p_off[p + 1] = p_off[p] + a.c[p];

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int k = 0; k < 4; ++k) {
    if (bw[k] == 0.0f) continue;
    const int X = bi[k] % w + a.left, Y = bi[k] / w + a.top;
    Taps taps[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p)
      if (a.c[p] > 0) taps[p] = part_taps(a, p, X, Y);

    float vals[4];
    double my_norm = 0.0;
    int nv = 0;
    for (int ch = lane; ch < c; ch += 32) {
      int p = (ch >= p_off[2]) ? (ch >= p_off[3] ? 3 : 2) : (ch >= p_off[1] ? 1 : 0);
      const float v = part_value(parts[p], a, p, ch - p_off[p], taps[p]);
      vals[nv++] = v;
      my_norm += static_cast<double>(v) * static_cast<double>(v);
    }
    for (int s = 16; s > 0; s >>= 1) my_norm += __shfl_xor_sync(0xffffffffu, my_norm, s);
    const float norm = fmaxf(sqrtf(static_cast<float>(my_norm)), 1e-12f);
    const float wk = bw[k];
    nv = 0;
    for (int ch = lane; ch < c; ch += 32) {
      acc[nv] += wk * (vals[nv] / norm);
      ++nv;
    }
  }
  float* out = sampled + static_cast<size_t>(t) * c;
  int nv = 0;
  for (int ch = lane; ch < c; ch += 32) out[ch] = acc[nv++];
}

// Descriptor head on a pyramid: the feature map is the L2-normalized pyramid, cropped to w x h at
// (a.left, a.top). These kernels normalize only the pixels the keypoints touch; they replace
// k_sddh_offset0 and k_sddh_sample and give the same values as those do on the stored feature map.

// Normalized KxK patch around the truncated keypoint. One thread per (keypoint, patch pixel);
// patch[n][K*K][C], left untouched (and unused) for pixels outside the map.
template <typename R>
__global__ void k_sddh_patch_pyramid(const R* p0, const R* p1, const R* p2, const R* p3, PyramidArgs a, int h, int w,
                                     const float* xy_norm, int n, int K, float* patch) {
  const int t = thread_index(), kk = K * K;
  if (t >= n * kk) return;
  const int i = t / kk, q = t % kk, lo = (K - 1) / 2;
  const float kx = (xy_norm[2 * i] / 2.0f + 0.5f) * static_cast<float>(w - 1);
  const float ky = (xy_norm[2 * i + 1] / 2.0f + 0.5f) * static_cast<float>(h - 1);
  const int px = static_cast<int>(kx) - lo + q % K, py = static_cast<int>(ky) - lo + q / K;  // truncation
  if (px < 0 || px >= w || py < 0 || py >= h) return;
  const R* parts[4] = {p0, p1, p2, p3};
  const int c = a.c[0] + a.c[1] + a.c[2] + a.c[3];
  float vals[kMaxPyramidC];
  const float norm = pyramid_pixel(parts, a, px + a.left, py + a.top, vals);
  float* out = patch + static_cast<size_t>(t) * c;
  for (int ch = 0; ch < c; ++ch) out[ch] = vals[ch] / norm;
}

// k_sddh_sample on the pyramid: the four pixels around each sample position are normalized here.
// One thread per (keypoint, position); sampled[n][M][C], C <= kMaxPyramidC.
template <typename R>
__global__ void k_sddh_sample_pyramid(const R* p0, const R* p1, const R* p2, const R* p3, PyramidArgs a, int h, int w,
                                      const float* xy_norm, const float* o1, int n, int M, float* sampled) {
  int t = thread_index();
  if (t >= n * M) return;
  int i = t / M, m = t % M;
  const float wh[2] = {static_cast<float>(w - 1), static_cast<float>(h - 1)};
  const float kx = (xy_norm[2 * i] / 2.0f + 0.5f) * wh[0];
  const float ky = (xy_norm[2 * i + 1] / 2.0f + 0.5f) * wh[1];
  const float* off = o1 + static_cast<size_t>(i) * 2 * M;
  float gx = 2.0f * (kx + off[m]) / wh[0] - 1.0f, gy = 2.0f * (ky + off[M + m]) / wh[1] - 1.0f;
  gx = ((gx + 1.0f) / 2.0f) * wh[0], gy = ((gy + 1.0f) / 2.0f) * wh[1];
  int bi[4];
  float bw[4];
  bilinear_setup(gx, gy, w, h, bi, bw);
  const R* parts[4] = {p0, p1, p2, p3};
  const int c = a.c[0] + a.c[1] + a.c[2] + a.c[3];
  float vals[kMaxPyramidC], acc[kMaxPyramidC];
  // A corner outside the map has weight 0 and index 0, as in bilinear_apply: it adds 0 * (pixel 0).
  for (int k = 0; k < 4; ++k) {
    const float norm = pyramid_pixel(parts, a, bi[k] % w + a.left, bi[k] / w + a.top, vals);
    for (int ch = 0; ch < c; ++ch) {
      const float v = bw[k] * (vals[ch] / norm);
      acc[ch] = k == 0 ? v : acc[ch] + v;
    }
  }
  float* out = sampled + static_cast<size_t>(t) * c;
  for (int ch = 0; ch < c; ++ch) out[ch] = acc[ch];
}

// ---------------------------------------------------------------------------------------------
// RaCo kernels (normalize, pad_reflect, detect_raco). Same float32 steps as the CPU backend, except
// that the softmax sum is a double sum in blocks instead of a double sum in raster order.
// ---------------------------------------------------------------------------------------------

// (x - mean[c]) / std[c]; fast 3-channel by-value variant (zero device alloc / H2D copy).
template <typename R>
__global__ void k_normalize3(const R* __restrict__ x, int hw, float m0, float m1, float m2, float s0, float s1,
                             float s2, R* __restrict__ out) {
  const int pix = thread_index();
  if (pix >= hw) return;
  st(out + pix, (ld(x[pix]) - m0) / s0);
  st(out + hw + pix, (ld(x[hw + pix]) - m1) / s1);
  st(out + 2 * hw + pix, (ld(x[2 * hw + pix]) - m2) / s2);
}

// (x - mean[c]) / std[c]; ms holds the c means, then the c standard deviations.
template <typename R>
__global__ void k_normalize(const R* x, int c, int hw, const float* ms, R* out) {
  int i = thread_index();
  if (i >= c * hw) return;
  int ch = i / hw;
  st(out + i, (ld(x[i]) - ms[ch]) / ms[c + ch]);
}

// Mirror padding by p on every side, without repeating the border pixel (PyTorch "reflect").
template <typename R>
__global__ void k_pad_reflect(const R* src, int c, int h, int w, int p, R* dst) {
  const int oh = h + 2 * p, ow = w + 2 * p, ohw = oh * ow;
  int i = thread_index();
  if (i >= c * ohw) return;
  int ch = i / ohw, y = (i % ohw) / ow, x = i % ow;
  dst[i] = src[(static_cast<size_t>(ch) * h + mirror(y - p, h)) * w + mirror(x - p, w)];
}

// Coalesced block-parallel softmax reductions over the whole map (1 block of 256 threads per 1024 elements).
// Sums exp(l - max) in double to stay close to the CPU backend's raster-order double sum.
template <typename R>
__global__ void k_softmax_block_max_blk(const R* __restrict__ l, int n, float* __restrict__ partial) {
  const int b = blockIdx.x, tid = threadIdx.x;
  const int base = b * 1024 + tid;
  float m = -INFINITY;
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int idx = base + k * 256;
    if (idx < n) m = fmaxf(m, ld(l[idx]));
  }
  __shared__ float s_max[256];
  s_max[tid] = m;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) s_max[tid] = fmaxf(s_max[tid], s_max[tid + s]);
    __syncthreads();
  }
  if (tid == 0) partial[b] = s_max[0];
}
__global__ void k_softmax_max_blk(const float* __restrict__ partial, int blocks, float* __restrict__ stats) {
  const int tid = threadIdx.x;
  float m = -INFINITY;
  for (int b = tid; b < blocks; b += 256) m = fmaxf(m, partial[b]);
  __shared__ float s_max[256];
  s_max[tid] = m;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) s_max[tid] = fmaxf(s_max[tid], s_max[tid + s]);
    __syncthreads();
  }
  if (tid == 0) stats[0] = s_max[0];
}
template <typename R>
__global__ void k_softmax_block_sum_blk(const R* __restrict__ l, int n, const float* __restrict__ stats,
                                        double* __restrict__ partial) {
  const int b = blockIdx.x, tid = threadIdx.x;
  const int base = b * 1024 + tid;
  const float m = stats[0];
  double sum = 0.0;
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int idx = base + k * 256;
    if (idx < n) sum += static_cast<double>(expf(ld(l[idx]) - m));
  }
  __shared__ double s_sum[256];
  s_sum[tid] = sum;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) s_sum[tid] += s_sum[tid + s];
    __syncthreads();
  }
  if (tid == 0) partial[b] = s_sum[0];
}
__global__ void k_softmax_sum_blk(const double* __restrict__ partial, int blocks, float* __restrict__ stats) {
  const int tid = threadIdx.x;
  double sum = 0.0;
  for (int b = tid; b < blocks; b += 256) sum += partial[b];
  __shared__ double s_sum[256];
  s_sum[tid] = sum;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) s_sum[tid] += s_sum[tid + s];
    __syncthreads();
  }
  if (tid == 0) stats[1] = static_cast<float>(s_sum[0]);
}
template <typename R>
__global__ void k_softmax_prob(const R* __restrict__ l, int n, const float* __restrict__ stats,
                               float* __restrict__ prob) {
  const int i = thread_index();
  if (i >= n) return;
  prob[i] = expf(ld(l[i]) - stats[0]) / stats[1];
}

// nms = probability where it equals the maximum of its window, zero elsewhere (no border exclusion).
// Probabilities below FLT_MIN are not maxima, as on the CPU: GPUs may flush them to zero.
__global__ void k_raco_nms(const float* prob, const float* pooled, int n, float* nms) {
  int i = thread_index();
  if (i >= n) return;
  nms[i] = prob[i] == pooled[i] && prob[i] >= FLT_MIN ? prob[i] : 0.0f;
}

// log(1 + exp(x)); linear above 20 as in PyTorch.
__device__ __forceinline__ float softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

// Subpixel refinement and sampling, one thread per keypoint: softmax of logit / temperature in the k x k
// window (outside the map counts as logit 0), expected offset; then bilinear samples at the refined
// position, clamped to the map, of the probabilities, the ranker map and the Cholesky map (softplus on
// channels 0 and 2 at each of the four neighbours). ranker and chol may be null.
template <typename R>
__global__ void k_raco_refine(const R* __restrict__ logits, const float* __restrict__ prob,
                              const R* __restrict__ ranker, const R* __restrict__ chol, int w, int h,
                              const int* __restrict__ idx, const unsigned* __restrict__ state, int k, float temperature,
                              float* __restrict__ xy_out, float* __restrict__ score, float* __restrict__ rank,
                              float* __restrict__ chol_out) {
  const int n = static_cast<int>(state[4]);
  int i = thread_index();
  if (i >= n) return;
  const int r = k / 2, x = idx[i] % w, y = idx[i] / w;
  float patch[81], max_v = -INFINITY;
  for (int dy = -r; dy <= r; ++dy)
    for (int dx = -r; dx <= r; ++dx) {
      int px = x + dx, py = y + dy;
      float v = ((px >= 0 && px < w && py >= 0 && py < h) ? ld(logits[py * w + px]) : 0.0f) / temperature;
      patch[(dy + r) * k + dx + r] = v;
      max_v = fmaxf(max_v, v);
    }
  float psum = 0, sx = 0, sy = 0;
  for (int j = 0; j < k * k; ++j) {
    patch[j] = expf(patch[j] - max_v);
    psum += patch[j];
  }
  for (int j = 0; j < k * k; ++j) {
    const float p = patch[j] / psum;
    sx += p * static_cast<float>(j % k - r);
    sy += p * static_cast<float>(j / k - r);
  }
  const float xy[2] = {static_cast<float>(x) + sx, static_cast<float>(y) + sy};
  xy_out[2 * i] = xy[0];
  xy_out[2 * i + 1] = xy[1];

  // grid_sample, padding_mode = border, align_corners = true: normalize to [-1, 1], map back, clamp.
  const float wh[2] = {static_cast<float>(w - 1), static_cast<float>(h - 1)};
  float g[2];
  for (int a = 0; a < 2; ++a) {
    g[a] = wh[a] > 0 ? ((2.0f * xy[a] / wh[a] - 1.0f) + 1.0f) / 2.0f * wh[a] : 0.0f;
    g[a] = fminf(wh[a], fmaxf(g[a], 0.0f));
  }
  int bi[4];
  float bw[4];
  bilinear_setup(g[0], g[1], w, h, bi, bw);
  score[i] = bilinear_apply(prob, bi, bw);
  if (ranker) rank[i] = bilinear_apply(ranker, bi, bw);
  if (chol) {
    const int hw = w * h;
    for (int c = 0; c < 3; ++c) {
      const R* plane = chol + static_cast<size_t>(c) * hw;
      float v[4];
      for (int j = 0; j < 4; ++j) v[j] = c == 1 ? ld(plane[bi[j]]) : softplus(ld(plane[bi[j]]));
      chol_out[3 * i + c] = bw[0] * v[0] + bw[1] * v[1] + bw[2] * v[2] + bw[3] * v[3];
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------------------------
// XFeat (ported from the CPU backend; see tools/xfeat_folded.py)
// ---------------------------------------------------------------------------------------------

// Bilinear resize, align_corners = false: source = max((dst + 0.5) * scale - 0.5, 0), scale = in / out.
template <typename R>
__global__ void k_resize(const R* x, int c, int h, int w, int oh, int ow, float sx, float sy, R* out) {
  int i = thread_index(), ohw = oh * ow;
  if (i >= c * ohw) return;
  int ch = i / ohw, y = (i % ohw) / ow, xo = i % ow;
  float src_x = fmaxf(sx * (static_cast<float>(xo) + 0.5f) - 0.5f, 0.0f);
  float src_y = fmaxf(sy * (static_cast<float>(y) + 0.5f) - 0.5f, 0.0f);
  int x0 = min(static_cast<int>(src_x), w - 1), y0 = min(static_cast<int>(src_y), h - 1);
  int x1 = x0 + (x0 < w - 1 ? 1 : 0), y1 = y0 + (y0 < h - 1 ? 1 : 0);
  float w1 = clampf(src_x - static_cast<float>(x0), 0.0f, 1.0f), w0 = 1.0f - w1;
  float h1 = clampf(src_y - static_cast<float>(y0), 0.0f, 1.0f), h0 = 1.0f - h1;
  const R* r0 = x + (static_cast<size_t>(ch) * h + y0) * w;
  const R* r1 = x + (static_cast<size_t>(ch) * h + y1) * w;
  st(out + i, h0 * (w0 * ld(r0[x0]) + w1 * ld(r0[x1])) + h1 * (w0 * ld(r1[x0]) + w1 * ld(r1[x1])));
}

// Mean of the channels (sum, then times 1 / c), in float.
template <typename R>
__global__ void k_gray(const R* x, int c, int hw, float* g) {
  int i = thread_index();
  if (i >= hw) return;
  float sum = 0;
  for (int ch = 0; ch < c; ++ch) sum += ld(x[static_cast<size_t>(ch) * hw + i]);
  g[i] = sum * (1.0f / static_cast<float>(c));
}

// Coalesced block-parallel double reduction for gray_instance_norm (1 block of 256 threads per 1024 elements).
template <typename V>
__global__ void k_moments_block_blk(const V* __restrict__ v, int n, const double* __restrict__ stats, int total,
                                    int mode, double* __restrict__ partial) {
  const int b = blockIdx.x, tid = threadIdx.x;
  const int base = b * 1024 + tid;
  const double mean = mode ? stats[0] / static_cast<double>(total) : 0.0;
  double sum = 0.0;
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int idx = base + k * 256;
    if (idx < n) {
      const double val = static_cast<double>(v[idx]);
      const double d = val - mean;
      sum += mode ? d * d : val;
    }
  }
  __shared__ double s_sum[256];
  s_sum[tid] = sum;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) s_sum[tid] += s_sum[tid + s];
    __syncthreads();
  }
  if (tid == 0) partial[b] = s_sum[0];
}

// 2D shared-memory stride-2 3x3 convolution (for XFeat).
// Block: 16 x 16 = 256 threads; output tile: 16 x 16 -> input halo tile: 33 x 33 (padded to 36).
template <typename R, int T>
__global__ void k_conv3x3_s2_smem(const R* __restrict__ x, const R* __restrict__ weight, const R* __restrict__ bias,
                                  int cin, int cout, int h, int w, int oh, int ow, int act, R* __restrict__ out) {
  constexpr int kTile = 16, kInTile = 2 * kTile + 1, kSmemW = 36, kIcTile = 4;
  __shared__ float s_in[kIcTile][kInTile][kSmemW];
  __shared__ __align__(16) float s_w[kIcTile][9][T];

  const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
  const int ob = blockIdx.z, oc0 = ob * T;
  const int blocks_oc = (cout + T - 1) / T;
  const int bx0 = blockIdx.x * kTile, by0 = blockIdx.y * kTile;
  const int xo = bx0 + tx, y = by0 + ty;
  const size_t in_hw = static_cast<size_t>(h) * w, out_hw = static_cast<size_t>(oh) * ow;

  float acc[T];
  #pragma unroll
  for (int t = 0; t < T; ++t) acc[t] = (bias && oc0 + t < cout) ? ld(bias[oc0 + t]) : 0.0f;

  for (int ic0 = 0; ic0 < cin; ic0 += kIcTile) {
    const int ic_cnt = min(kIcTile, cin - ic0);
    const int total_in = ic_cnt * kInTile * kInTile;
    for (int idx = tid; idx < total_in; idx += 256) {
      const int rem = idx % (kInTile * kInTile);
      const int ic = idx / (kInTile * kInTile);
      const int ly = rem / kInTile, lx = rem % kInTile;
      const int sy = 2 * by0 + ly - 1, sx = 2 * bx0 + lx - 1;
      float val = 0.0f;
      if (sy >= 0 && sy < h && sx >= 0 && sx < w)
        val = ld(x[static_cast<size_t>(ic0 + ic) * in_hw + static_cast<size_t>(sy) * w + sx]);
      s_in[ic][ly][lx] = val;
    }
    const int total_w = ic_cnt * 9 * T;
    for (int idx = tid; idx < total_w; idx += 256) {
      const int t = idx % T, tmp = idx / T, tap = tmp % 9, ic = tmp / 9;
      s_w[ic][tap][t] = ld(weight[(static_cast<size_t>((ic0 + ic) * 9 + tap) * blocks_oc + ob) * T + t]);
    }
    __syncthreads();

    for (int ic = 0; ic < ic_cnt; ++ic) {
      #pragma unroll
      for (int ky = 0; ky < 3; ++ky) {
        #pragma unroll
        for (int kx = 0; kx < 3; ++kx) {
          const float v = s_in[ic][2 * ty + ky][2 * tx + kx];
          float wv[T];
          load_weights<T>(s_w[ic][ky * 3 + kx], wv);
          #pragma unroll
          for (int t = 0; t < T; ++t) acc[t] = mac<R>(acc[t], wv[t], v);
        }
      }
    }
    __syncthreads();
  }

  if (y < oh && xo < ow) {
    const size_t pix = static_cast<size_t>(y) * ow + xo;
    #pragma unroll
    for (int t = 0; t < T; ++t)
      if (oc0 + t < cout) st(out + static_cast<size_t>(oc0 + t) * out_hw + pix, activate(acc[t], act));
  }
}

// Parallel 256-thread double reduction of block moments; on slot == 1 computes float alpha/beta once!
__global__ void k_moments_total_blk(const double* __restrict__ partial, int blocks, int total, int slot,
                                    double* __restrict__ stats, float* __restrict__ ab) {
  const int tid = threadIdx.x;
  double sum = 0.0;
  for (int b = tid; b < blocks; b += 256) sum += partial[b];
  __shared__ double s_sum[256];
  s_sum[tid] = sum;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) s_sum[tid] += s_sum[tid + s];
    __syncthreads();
  }
  if (tid == 0) {
    stats[slot] = s_sum[0];
    if (slot == 1) {
      const double mean = stats[0] / static_cast<double>(total);
      const double invstd = 1.0 / sqrt(s_sum[0] / static_cast<double>(total) + 1e-5);
      ab[0] = static_cast<float>(invstd);
      ab[1] = static_cast<float>(-mean * invstd);
    }
  }
}
// g * alpha + beta with precomputed float alpha/beta (avoids 2M FP64 divisions!), 4 elements per thread.
template <typename R>
__global__ void k_instance_norm(const float* __restrict__ g, int n, const float* __restrict__ ab, R* __restrict__ out) {
  const float alpha = ab[0], beta = ab[1];
  const int base = thread_index() * 4;
  if (base + 3 < n) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) st(out + base + k, g[base + k] * alpha + beta);
  } else {
    for (int i = base; i < n; ++i) st(out + i, g[i] * alpha + beta);
  }
}

// Stride-2 convolution, T output channels per thread for one output pixel, zero padding K / 2, weights
// tap-major as k_conv2d_tile. Same order of accumulation as the CPU backend. Grid: ceil(cout / T) * oh * ow.
template <typename R, int T, int K>
__global__ void k_conv2d_s2_tile(const R* x, const R* weight, const R* bias, int cin, int cout, int h, int w, int oh,
                                 int ow, int act, R* out) {
  const int ohw = oh * ow, blocks = (cout + T - 1) / T;
  const int i = thread_index();
  if (i >= blocks * ohw) return;
  const int ob = i / ohw, pix = i % ohw, y = pix / ow, xo = pix % ow, pad = K / 2, oc0 = ob * T;
  float acc[T];
  #pragma unroll
  for (int t = 0; t < T; ++t) acc[t] = bias && oc0 + t < cout ? ld(bias[oc0 + t]) : 0.0f;
  for (int ic = 0; ic < cin; ++ic) {
    const R* in = x + static_cast<size_t>(ic) * h * w;
    const int wic = ic * K * K;
    for (int ky = 0; ky < K; ++ky) {
      const int sy = 2 * y + ky - pad;
      if (sy < 0 || sy >= h) continue;
      for (int kx = 0; kx < K; ++kx) {
        const int sx = 2 * xo + kx - pad;
        if (sx < 0 || sx >= w) continue;
        const float v = ld(in[sy * w + sx]);
        const R* wp = weight + (static_cast<size_t>(wic + ky * K + kx) * blocks + ob) * T;
        #pragma unroll
        for (int t = 0; t < T; ++t) acc[t] = mac<R>(acc[t], ld(wp[t]), v);
      }
    }
  }
  #pragma unroll
  for (int t = 0; t < T; ++t)
    if (oc0 + t < cout) st(out + static_cast<size_t>(oc0 + t) * ohw + pix, activate(acc[t], act));
}

// 1xHxW -> (b*b)x(H/b)x(W/b); channel ky * b + kx holds pixel (b y + ky, b x + kx).
template <typename R>
__global__ void k_space_to_depth(const R* x, int h, int w, int b, R* out) {
  int i = thread_index(), oh = h / b, ow = w / b, ohw = oh * ow;
  if (i >= h * w) return;
  int ch = i / ohw, y = (i % ohw) / ow, xo = i % ow, ky = ch / b, kx = ch % b;
  out[i] = x[static_cast<size_t>(y * b + ky) * w + xo * b + kx];
}

// Softmax over the 65 logits of each cell; the first 64 go to their pixels of the full-resolution heatmap.
__global__ void k_xfeat_heat(const float* logits, int h8, int w8, float* heat) {
  int i = thread_index(), plane = h8 * w8;
  if (i >= plane) return;
  int y = i / w8, x = i % w8, W = 8 * w8;
  float m = -INFINITY;
  for (int c = 0; c < 65; ++c) m = fmaxf(m, logits[static_cast<size_t>(c) * plane + i]);
  float e[65], sum = 0;
  for (int c = 0; c < 65; ++c) sum += e[c] = expf(logits[static_cast<size_t>(c) * plane + i] - m);
  for (int c = 0; c < 64; ++c) heat[static_cast<size_t>(8 * y + c / 8) * W + 8 * x + c % 8] = e[c] / sum;
}

// XFeat's sampling positions: pixel p of a `full`-wide image, normalized as 2 * (p / (full - 1)) - 1 and read
// with align_corners = false from a map `size` wide.
__device__ __forceinline__ float xfeat_source(int p, int full, int size) {
  const float g = 2.0f * (static_cast<float>(p) / static_cast<float>(full - 1)) - 1.0f;
  return ((g + 1.0f) * static_cast<float>(size) - 1.0f) / 2.0f;
}

// Score map: for each local maximum above the threshold, the nearest heatmap value (round half to even, 0
// outside) times the bilinear reliability; 0 elsewhere and at pixel (0, 0).
__global__ void k_xfeat_score(const float* heat, const float* pooled, const float* rel, int H, int W, float th,
                              float* score) {
  int i = thread_index();
  if (i >= H * W) return;
  int px = i % W, py = i / W, h8 = H / 8, w8 = W / 8;
  float s = 0;
  if (heat[i] == pooled[i] && heat[i] > th && (px != 0 || py != 0)) {
    int nx = static_cast<int>(rintf(xfeat_source(px, W, W))), ny = static_cast<int>(rintf(xfeat_source(py, H, H)));
    float hv = nx >= 0 && nx < W && ny >= 0 && ny < H ? heat[static_cast<size_t>(ny) * W + nx] : 0.0f;
    int bi[4];
    float bw[4];
    bilinear_setup(xfeat_source(px, W, w8), xfeat_source(py, H, h8), w8, h8, bi, bw);
    s = hv * bilinear_apply(rel, bi, bw);
  }
  score[i] = s;
}

__device__ __forceinline__ void cubic_coeffs(float t, float* c) {
  const float a = -0.75f;
  float x = t + 1.0f;
  c[0] = ((a * x - 5 * a) * x + 8 * a) * x - 4 * a;
  c[1] = ((a + 2) * t - (a + 3)) * t * t + 1;
  x = 1.0f - t;
  c[2] = ((a + 2) * x - (a + 3)) * x * x + 1;
  x = 2.0f - t;
  c[3] = ((a * x - 5 * a) * x + 8 * a) * x - 4 * a;
}

// Descriptors (before row normalization), scores and pixels of the selected keypoints. One thread per
// (keypoint, channel); bicubic sample of the normalized features, zeros outside.
template <typename R>
__global__ void k_xfeat_describe(const R* __restrict__ f, int dim, int h8, int w8, const float* __restrict__ score,
                                 const int* __restrict__ idx, const unsigned* __restrict__ state,
                                 float* __restrict__ desc, float* __restrict__ score_out, int* __restrict__ pix) {
  const int n = static_cast<int>(state[4]);
  int t = thread_index();
  if (t >= n * dim) return;
  int i = t / dim, ch = t % dim, H = 8 * h8, W = 8 * w8;
  int px = idx[i] % W, py = idx[i] / W;
  if (ch == 0) {
    score_out[i] = score[idx[i]];
    pix[2 * i] = px, pix[2 * i + 1] = py;
  }
  const float sx = xfeat_source(px, W, w8), sy = xfeat_source(py, H, h8);
  const float fx = floorf(sx), fy = floorf(sy);
  const int x0 = static_cast<int>(fx) - 1, y0 = static_cast<int>(fy) - 1;
  float cx[4], cy[4];
  cubic_coeffs(sx - fx, cx);
  cubic_coeffs(sy - fy, cy);
  const R* plane = f + static_cast<size_t>(ch) * h8 * w8;
  float v = 0;
  for (int a = 0; a < 4; ++a) {
    const int yy = y0 + a;
    float tap[4];
    for (int b = 0; b < 4; ++b) {
      const int xx = x0 + b;
      tap[b] = xx >= 0 && xx < w8 && yy >= 0 && yy < h8 ? ld(plane[yy * w8 + xx]) : 0.0f;
    }
    const float row = tap[0] * cx[0] + tap[1] * cx[1] + tap[2] * cx[2] + tap[3] * cx[3];
    v += row * cy[a];
  }
  desc[static_cast<size_t>(i) * dim + ch] = v;
}


// ---------------------------------------------------------------------------------------------

// Whether the NVIDIA driver is installed. On Windows without it, CUDA 13.4's static runtime crashes in its
// first call instead of returning an error (the release workflow's runners have no GPU; CUDA 12.9 returns
// cudaErrorInsufficientDriver), so the driver is looked for first.
bool driver_present() {
#ifdef _WIN32
  HMODULE h = LoadLibraryA("nvcuda.dll");
  if (!h) return false;
  FreeLibrary(h);
#endif
  return true;
}

// The text of a CUDA error. cudaGetErrorString can return null: CUDA 13.4's static runtime does for
// cudaErrorInsufficientDriver (a driver older than the runtime), so the name, then the code, stands in.
std::string error_text(cudaError_t e) {
  if (const char* s = cudaGetErrorString(e)) return s;
  if (const char* s = cudaGetErrorName(e)) return s;
  return "error " + std::to_string(static_cast<int>(e));
}

void check(cudaError_t status, const char* what) {
  if (status != cudaSuccess) throw std::runtime_error(std::string("cuda: ") + what + ": " + error_text(status));
}
#define JKP_CUDA_CHECK(call) check((call), #call)

constexpr int kBlock = 256;

// JKP_CUDA_PROFILE: time per operation label (see the top of the file).
struct Profiler {
  bool on = false;
  long frames = 0;
  std::string label;
  std::map<std::string, std::pair<double, long>> stats;  // label -> (ms, launches)

  Profiler() {
    const char* env = std::getenv("JKP_CUDA_PROFILE");
    on = env && *env && std::string(env) != "0";
  }
  void tag(const char* fmt, ...) {
    if (!on) return;
    char buf[160];
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    label = buf;
  }
  void report() {
    if (!on || stats.empty()) return;
    const double per = static_cast<double>(std::max(1L, frames));
    double total = 0;
    std::vector<std::pair<std::string, std::pair<double, long>>> rows(stats.begin(), stats.end());
    for (const auto& r : rows) total += r.second.first;
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.first > b.second.first; });
    std::fprintf(stderr, "\njkp cuda profile: %ld frames, kernel time %.2f ms/frame\n\n%-44s %10s %7s %6s\n", frames,
                 total / per, "operation", "ms/frame", "share", "calls");
    for (const auto& r : rows)
      std::fprintf(stderr, "%-44s %10.3f %6.1f%% %6.1f\n", r.first.c_str(), r.second.first / per,
                   100.0 * r.second.first / total, r.second.second / per);
    stats.clear();
  }
};
Profiler g_profile;

template <typename T>
struct Identity {
  using type = T;
};

// Launches `kernel` on `stream` with explicit 2D/3D grid and block dimensions.
template <typename... Args>
void launch_grid_s(cudaStream_t stream, void (*kernel)(Args...), dim3 grid, dim3 block,
                   typename Identity<Args>::type... args) {
  if (grid.x == 0 || grid.y == 0 || grid.z == 0) return;
  std::chrono::steady_clock::time_point t0;
  if (g_profile.on) {
    cudaStreamSynchronize(stream);
    t0 = std::chrono::steady_clock::now();
  }
  kernel<<<grid, block, 0, stream>>>(args...);
  check(cudaGetLastError(), "kernel launch");
  if (g_profile.on) {
    cudaStreamSynchronize(stream);
    auto& st = g_profile.stats[g_profile.label];
    st.first += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++st.second;
  }
}

// Launches `kernel` on `stream` with at least n threads.
template <typename... Args>
void launch_s(cudaStream_t stream, void (*kernel)(Args...), long long n, typename Identity<Args>::type... args) {
  if (n <= 0) return;
  if (n > static_cast<long long>(INT_MAX)) throw std::runtime_error("cuda: grid too large");
  launch_grid_s(stream, kernel, dim3((static_cast<unsigned>(n) + kBlock - 1) / kBlock), dim3(kBlock), args...);
}

// Element count as int; the kernels index with 32-bit integers.
int count(long long n) {
  if (n < 0 || n > INT_MAX) throw std::runtime_error("cuda: tensor too large");
  return static_cast<int>(n);
}

float upsample_ratio(int in, int out) { return out > 1 ? static_cast<float>(in - 1) / static_cast<float>(out - 1) : 0.0f; }

// Device memory with reuse, plus a dedicated non-blocking stream and a pinned host staging buffer for
// fast async image uploads without implicit host stalls.
class Pool {
 public:
  explicit Pool(int device) : device_(device) {
    JKP_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    JKP_CUDA_CHECK(cudaEventCreateWithFlags(&img_event_, cudaEventDisableTiming));
  }
  ~Pool() {
    if (cudaSetDevice(device_) == cudaSuccess) {
      cudaStreamSynchronize(stream_);
      trim();
      if (pinned_img_) cudaFreeHost(pinned_img_);
      cudaEventDestroy(img_event_);
      cudaStreamDestroy(stream_);
    }
  }
  int device() const { return device_; }
  cudaStream_t stream() const { return stream_; }
  void sync() const { JKP_CUDA_CHECK(cudaStreamSynchronize(stream_)); }

  void* pinned_image(size_t bytes) {
    if (img_event_recorded_) {
      JKP_CUDA_CHECK(cudaEventSynchronize(img_event_));
      img_event_recorded_ = false;
    }
    if (bytes > pinned_img_cap_) {
      if (pinned_img_) cudaFreeHost(pinned_img_);
      pinned_img_ = nullptr;
      pinned_img_cap_ = 0;
      JKP_CUDA_CHECK(cudaHostAlloc(&pinned_img_, bytes, cudaHostAllocDefault));
      pinned_img_cap_ = bytes;
    }
    return pinned_img_;
  }
  void mark_image_copied() {
    JKP_CUDA_CHECK(cudaEventRecord(img_event_, stream_));
    img_event_recorded_ = true;
  }

  void* alloc(size_t bytes) {
    bytes = std::max<size_t>(bytes, 1);
    auto it = free_.find(bytes);
    if (it != free_.end()) {
      void* p = it->second;
      free_.erase(it);
      return p;
    }
    void* p = nullptr;
    cudaError_t status = cudaMalloc(&p, bytes);
    if (status == cudaErrorMemoryAllocation) {  // give back what is cached and try once more
      cudaGetLastError();
      trim();
      status = cudaMalloc(&p, bytes);
    }
    check(status, "cudaMalloc");
    return p;
  }
  void release(void* p, size_t bytes) { free_.emplace(std::max<size_t>(bytes, 1), p); }
  void trim() {
    if (free_.empty()) return;
    cudaStreamSynchronize(stream_);
    for (auto& kv : free_) cudaFree(kv.second);
    free_.clear();
  }

 private:
  int device_;
  cudaStream_t stream_ = nullptr;
  cudaEvent_t img_event_ = nullptr;
  bool img_event_recorded_ = false;
  void* pinned_img_ = nullptr;
  size_t pinned_img_cap_ = 0;
  std::multimap<size_t, void*> free_;
};
using PoolPtr = std::shared_ptr<Pool>;

// A typed block from the pool, returned to it on destruction.
template <typename T>
class Buffer {
 public:
  Buffer(const PoolPtr& pool, size_t n) : pool_(pool), n_(n), p_(static_cast<T*>(pool->alloc(n * sizeof(T)))) {}
  ~Buffer() { pool_->release(p_, n_ * sizeof(T)); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  T* get() const { return p_; }
  size_t size() const { return n_; }
  void upload(const T* src, size_t n) {
    if (n) JKP_CUDA_CHECK(cudaMemcpyAsync(p_, src, n * sizeof(T), cudaMemcpyHostToDevice, pool_->stream()));
  }
  void download_async(T* dst, size_t n) const {
    if (n) JKP_CUDA_CHECK(cudaMemcpyAsync(dst, p_, n * sizeof(T), cudaMemcpyDeviceToHost, pool_->stream()));
  }
  void download(T* dst, size_t n) const {
    download_async(dst, n);
    pool_->sync();
  }

 private:
  PoolPtr pool_;
  size_t n_;
  T* p_;
};

// Ordered selection on a device map of n non-negative floats. scan(), write() and top_dev() run
// completely on the device with zero host round trips.
class Selection {
 public:
  Selection(const PoolPtr& pool, const float* v, int n)
      : pool_(pool), v_(v), n_(n), blocks_((n + kScanBlock - 1) / kScanBlock), offsets_(pool, static_cast<size_t>(blocks_) + 1) {}

  // Per-block offsets of {v `mode` th} (total at [blocks]), without a host round trip.
  void scan(int mode, float th) {
    cudaStream_t s = pool_->stream();
    launch_grid_s(s, k_select_count_blk, dim3(blocks_), dim3(kScanBlock), v_, n_, mode, th, offsets_.get());
    launch_grid_s(s, k_select_scan_blk, dim3(1), dim3(256), offsets_.get(), blocks_);
  }
  // Number of {v `mode` th}; leaves the per-block offsets for write().
  int count(int mode, float th) {
    scan(mode, th);
    unsigned total = 0;
    JKP_CUDA_CHECK(cudaMemcpyAsync(&total, offsets_.get() + blocks_, sizeof(total), cudaMemcpyDeviceToHost, pool_->stream()));
    pool_->sync();
    return static_cast<int>(total);
  }
  // Writes the first `limit` of that set in raster order; must follow the matching scan() or count().
  void write(int mode, float th, int limit, int* dst) {
    launch_grid_s(pool_->stream(), k_select_write_blk, dim3(blocks_), dim3(kScanBlock), v_, n_, mode, th,
                  offsets_.get(), static_cast<unsigned>(limit), dst);
  }
  // Indices of the `best` (<= n) highest values, best first, ties in raster order (zero host round trips).
  // When clamp_positive is true, clamps `best` on the device to the count of elements > 0 and stores the
  // effective count in state[4].
  void top_dev(int max_best, int* dst, unsigned* state, bool clamp_positive) {
    if (max_best <= 0) return;
    cudaStream_t s = pool_->stream();
    if (clamp_positive) scan(kGreater, 0.0f);
    launch_grid_s(s, k_radix_init, dim3(1), dim3(1), state, static_cast<unsigned>(max_best), offsets_.get() + blocks_,
                  clamp_positive ? 1 : 0);
    const int bins = 65536;
    Buffer<unsigned> hist_dev(pool_, bins);
    const int hblocks = (n_ + 1023) / 1024;
    for (int shift = 16; shift >= 0; shift -= 16) {
      JKP_CUDA_CHECK(cudaMemsetAsync(hist_dev.get(), 0, bins * sizeof(unsigned), s));
      launch_grid_s(s, k_histogram_dev, dim3(hblocks), dim3(256), v_, n_, shift, state, hist_dev.get());
      launch_grid_s(s, k_radix_step, dim3(1), dim3(256), hist_dev.get(), state, shift);
    }
    Buffer<int> unsorted(pool_, max_best);
    launch_grid_s(s, k_select_count_blk_dev, dim3(blocks_), dim3(kScanBlock), v_, n_, kGreater, state, offsets_.get());
    launch_grid_s(s, k_select_scan_blk, dim3(1), dim3(256), offsets_.get(), blocks_);
    launch_grid_s(s, k_select_write_blk_dev, dim3(blocks_), dim3(kScanBlock), v_, n_, kGreater, offsets_.get(), state,
                  unsorted.get());
    launch_grid_s(s, k_select_count_blk_dev, dim3(blocks_), dim3(kScanBlock), v_, n_, kEqual, state, offsets_.get());
    launch_grid_s(s, k_select_scan_blk, dim3(1), dim3(256), offsets_.get(), blocks_);
    launch_grid_s(s, k_select_write_blk_dev, dim3(blocks_), dim3(kScanBlock), v_, n_, kEqual, offsets_.get(), state,
                  unsorted.get());
    g_profile.tag("rank sort");
    launch_grid_s(s, k_rank_sort_dev, dim3((max_best + 255) / 256), dim3(256), v_, unsorted.get(), state, dst);
  }
  // Every element > 0 (count(kGreater, 0) must have returned `count`), in raster order, with
  // state[4] = count as top_dev leaves it.
  void write_all(int count, int* dst, unsigned* state) {
    launch_grid_s(pool_->stream(), k_radix_init, dim3(1), dim3(1), state, static_cast<unsigned>(count),
                  offsets_.get() + blocks_, 0);
    write(kGreater, 0.0f, count, dst);
  }
  void top(int best, int* dst) {
    Buffer<unsigned> state(pool_, 5);
    top_dev(best, dst, state.get(), false);
  }

 private:
  PoolPtr pool_;
  const float* v_;
  int n_, blocks_;
  Buffer<unsigned> offsets_;
};

struct CudaTensor;
using CudaPtr = std::shared_ptr<CudaTensor>;

// concat of parts[i] upsampled by scales[i]; with `normalized`, L2-normalized across channels and
// cropped to the tensor's size at (left, top).
struct Pyramid {
  std::vector<CudaPtr> parts;
  std::vector<int> scales;
  int height = 0, width = 0;  // full resolution
  bool normalized = false;
  int left = 0, top = 0;
  void (*store)(const CudaTensor&, void* dst) = nullptr;  // computes the tensor's values into dst
};

// A convolution of x that has not run yet, so that the operation reading its result can compute it in its own
// kernel (k_conv3x3_pair, InnerConv).
struct Deferred {
  enum Kind { Conv1x1, Conv3x3, Pair } kind;  // Pair: a second 3x3 convolution, without activation, on the first
  CudaPtr x;
  const Param *w1, *b1;
  Act act1;
  const Param *w2 = nullptr, *b2 = nullptr;
  std::function<CudaPtr()> compute;  // the result as a stored tensor, for any other reader
};

// Elements are float, or __half when the backend runs in FP16 and the tensor is not the score map.
// A pyramid or a deferred convolution has no storage until data() or read() asks for it.
struct CudaTensor : Tensor {
  PoolPtr pool;
  bool half;
  int n;
  std::shared_ptr<const Pyramid> pyramid;
  std::shared_ptr<const Deferred> deferred;
  CudaTensor(const PoolPtr& pool_, int c_, int h_, int w_, bool half_, std::shared_ptr<const Pyramid> pyramid_ = {})
      : pool(pool_), half(half_), n(count(static_cast<long long>(c_) * h_ * w_)), pyramid(std::move(pyramid_)) {
    c = c_, h = h_, w = w_;
    if (!pyramid) buf_ = std::make_unique<Buffer<uint8_t>>(pool, bytes());
  }
  CudaTensor(const PoolPtr& pool_, int c_, int h_, int w_, bool half_, std::shared_ptr<const Deferred> deferred_)
      : pool(pool_), half(half_), n(count(static_cast<long long>(c_) * h_ * w_)), deferred(std::move(deferred_)) {
    c = c_, h = h_, w = w_;
  }
  size_t bytes() const { return static_cast<size_t>(n) * (half ? sizeof(__half) : sizeof(float)); }
  void read(float* dst) const override {
    JKP_CUDA_CHECK(cudaSetDevice(pool->device()));
    const void* src = data();
    if (!n) return;
    if (!half) {
      JKP_CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes(), cudaMemcpyDeviceToHost, pool->stream()));
      pool->sync();
      return;
    }
    std::vector<uint16_t> bits(n);
    JKP_CUDA_CHECK(cudaMemcpyAsync(bits.data(), src, bytes(), cudaMemcpyDeviceToHost, pool->stream()));
    pool->sync();
    for (int i = 0; i < n; ++i) dst[i] = half_to_float(bits[i]);
  }
  void* data() const {
    if (!buf_ && deferred) {
      CudaPtr t = deferred->compute();
      buf_ = std::move(t->buf_);
    } else if (!buf_) {
      auto out = std::make_unique<Buffer<uint8_t>>(pool, bytes());
      pyramid->store(*this, out->get());
      buf_ = std::move(out);
    }
    return buf_->get();
  }
  template <typename T>
  const T* as() const {
    if ((sizeof(T) == sizeof(__half)) != half) throw std::runtime_error("cuda: tensor has another element type");
    return static_cast<const T*>(data());
  }
  template <typename T>
  T* out() {
    return const_cast<T*>(as<T>());
  }
  int size() const { return n; }
  PyramidArgs pyramid_args() const {
    PyramidArgs a;
    const Pyramid& p = *pyramid;
    for (size_t i = 0; i < p.parts.size(); ++i) {
      const CudaTensor& x = *p.parts[i];
      a.c[i] = x.c, a.h[i] = x.h, a.w[i] = x.w, a.scale[i] = p.scales[i];
      a.sx[i] = upsample_ratio(x.w, p.width), a.sy[i] = upsample_ratio(x.h, p.height);
    }
    a.H = p.height, a.W = p.width, a.left = p.left, a.top = p.top;
    return a;
  }

 private:
  mutable std::unique_ptr<Buffer<uint8_t>> buf_;
};

const CudaTensor& dev(const TensorPtr& t) { return static_cast<const CudaTensor&>(*t); }

int act_id(Act act) {
  switch (act) {
    case Act::None: return kActNone;
    case Act::Selu: return kActSelu;
    case Act::Sigmoid: return kActSigmoid;
    case Act::LeakyRelu: return kActLeakyRelu;
    case Act::Relu: return kActRelu;
  }
  throw std::runtime_error("cuda: unknown activation");
}

// Bit pattern of a host float in the storage type.
inline void encode(float v, float* dst) { *dst = v; }
inline void encode(float v, __half* dst) {
  const uint16_t bits = float_to_half(v);
  std::memcpy(dst, &bits, sizeof(bits));
}

// R: storage type of feature maps and of the dense network's weights (float or __half).
template <typename R>
class CudaOps : public Ops {
  static constexpr bool kHalf = sizeof(R) == sizeof(__half);

 public:
  explicit CudaOps(int device) {
    if (!driver_present()) throw std::runtime_error("cuda: no NVIDIA driver found");
    int devices = 0;
    JKP_CUDA_CHECK(cudaGetDeviceCount(&devices));
    if (device < 0 || device >= devices)
      throw std::runtime_error("cuda: device " + std::to_string(device) + " not found (" + std::to_string(devices) +
                               " available)");
    JKP_CUDA_CHECK(cudaSetDevice(device));
    JKP_CUDA_CHECK(cudaDeviceGetAttribute(&cc_major_, cudaDevAttrComputeCapabilityMajor, device));
    JKP_CUDA_CHECK(cudaDeviceGetAttribute(&cc_minor_, cudaDevAttrComputeCapabilityMinor, device));
    pool_ = std::make_shared<Pool>(device);
  }
  ~CudaOps() override {
    if (cudaSetDevice(pool_->device()) == cudaSuccess) {
      pool_->sync();
      for (void* p : params_owned_) cudaFree(p);
    }
    g_profile.report();
  }

  TensorPtr image(const uint8_t* data, int width, int height, int stride, int channels) override {
    use();
    if (channels != 1 && channels != 3 && channels != 4) throw std::runtime_error("unsupported pixel format");
    if (stride == 0) stride = width * channels;
    CudaPtr out = make(3, height, width);
    // The last row may be shorter than the stride.
    size_t bytes = static_cast<size_t>(stride) * (height - 1) + static_cast<size_t>(width) * channels;
    Buffer<uint8_t> src(pool_, bytes);
    if (bytes > 0) {
      if (bytes <= (32u << 20)) {
        void* pin = pool_->pinned_image(bytes);
        std::memcpy(pin, data, bytes);
        JKP_CUDA_CHECK(cudaMemcpyAsync(src.get(), pin, bytes, cudaMemcpyHostToDevice, pool_->stream()));
        pool_->mark_image_copied();
      } else {
        src.upload(data, bytes);
      }
    }
    ++g_profile.frames;
    g_profile.tag("image %dx%d", width, height);
    launch(k_image<R>, static_cast<long long>(width) * height, src.get(), stride, channels, width, height,
           out->template out<R>());
    return out;
  }

  TensorPtr pad_replicate(const TensorPtr& xp, int left, int right, int top, int bottom) override {
    use();
    const CudaTensor& x = dev(xp);
    CudaPtr out = make(x.c, x.h + top + bottom, x.w + left + right);
    g_profile.tag("pad %dx%d", out->w, out->h);
    launch(k_pad_replicate<R>, out->size(), x.as<R>(), x.c, x.h, x.w, left, top, out->h, out->w, out->template out<R>());
    return out;
  }

  TensorPtr crop(const TensorPtr& xp, int left, int top, int width, int height) override {
    use();
    const CudaTensor& x = dev(xp);
    if (left == 0 && top == 0 && width == x.w && height == x.h) return xp;  // tensors are never modified
    CudaPtr out = std::make_shared<CudaTensor>(pool_, x.c, height, width, x.half);
    g_profile.tag("crop c%d %dx%d", x.c, width, height);
    if (x.half)
      launch(k_crop<__half>, out->size(), x.as<__half>(), x.c, x.h, x.w, left, top, height, width, out->template out<__half>());
    else
      launch(k_crop<float>, out->size(), x.as<float>(), x.c, x.h, x.w, left, top, height, width, out->template out<float>());
    return out;
  }

  TensorPtr conv2d(const TensorPtr& xp, const Param& weight, const Param* bias, Act act) override {
    const CudaTensor& x = dev(xp);
    const int cout = weight.shape[0], cin = weight.shape[1], k = weight.shape[2];
    if (cin == x.c && weight.shape[3] == k && x.half == kHalf && !x.pyramid && act != Act::Sigmoid) {
      // The full-resolution part of ALIKED's and RaCo's pyramid.
      if (k == 1 && cin <= 16 && cout == kInnerC && act != Act::None)
        return defer(Deferred::Conv1x1, std::static_pointer_cast<CudaTensor>(xp), weight, bias, act);
      if (k == 3 && cin <= 16 && cout <= 16 && x.w >= 64 && x.h >= 32 && !(kHalf && has_mma())) {
        const Deferred* d = x.deferred.get();
        if (d && d->kind == Deferred::Conv3x3 && tile(cin) == tile(cout)) {
          if (act == Act::None) return defer(Deferred::Pair, d->x, *d->w1, d->b1, d->act1, &weight, bias);
          return conv_pair(*d->x, *d->w1, d->b1, d->act1, weight, bias, nullptr, nullptr, act);
        }
        return defer(Deferred::Conv3x3, std::static_pointer_cast<CudaTensor>(xp), weight, bias, act);
      }
    }
    return conv2d_impl<false>(xp, weight, bias, nullptr, act);
  }

  // act(conv3x3(act1(conv3x3(x, w1, b1)), w2, b2) + conv1x1(x, wd, bd)); wd may be null.
  CudaPtr conv_pair(const CudaTensor& x, const Param& w1, const Param* b1, Act act1, const Param& w2, const Param* b2,
                    const Param* wd, const Param* bd, Act act) {
    use();
    const int cin = x.c, cmid = w1.shape[0], cout = w2.shape[0], t = tile(cout);
    CudaPtr out = make(cout, x.h, x.w);
    const R* in = x.as<R>();
    g_profile.tag("conv3x3 x2%s %3d->%d->%-3d %4dx%-4d", wd ? "+add" : "", cin, cmid, cout, x.w, x.h);
    const R *p1 = param_tiled(w1, t), *p2 = param_tiled(w2, t), *pd = wd ? param_tiled(*wd, t) : nullptr;
    const R *q1 = b1 ? param(*b1) : nullptr, *q2 = b2 ? param(*b2) : nullptr, *qd = bd ? param(*bd) : nullptr;
    auto run = [&](auto kernel, int groups = 1) {
      launch_grid(kernel, dim3((x.w + 29) / 30, (x.h + 13) / 14), dim3(32, 4, groups), in, p1, q1, p2, q2, pd, qd, cin, cmid,
                  cout, x.h, x.w, act_id(act1), act_id(act), out->template out<R>());
    };
    if (t == 4) wd ? run(k_conv3x3_pair<R, 1, 4, true>) : run(k_conv3x3_pair<R, 1, 4, false>);
    else if (t == 8) wd ? run(k_conv3x3_pair<R, 2, 4, true>, 2) : run(k_conv3x3_pair<R, 2, 4, false>, 2);
    else if (t == 12) wd ? run(k_conv3x3_pair<R, 3, 4, true>, 3) : run(k_conv3x3_pair<R, 3, 4, false>, 3);
    else wd ? run(k_conv3x3_pair<R, 2, 8, true>, 2) : run(k_conv3x3_pair<R, 2, 8, false>, 2);
    return out;
  }

  TensorPtr conv2d_add(const TensorPtr& xp, const Param& weight, const Param* bias, const TensorPtr& residual,
                       Act act) override {
    if (const Deferred* d = dev(residual).deferred.get())
      if (d->kind == Deferred::Pair && d->x == xp && weight.shape[2] == 1 && weight.shape[0] == residual->c &&
          weight.shape[1] == xp->c)
        return conv_pair(*d->x, *d->w1, d->b1, d->act1, *d->w2, d->b2, &weight, bias, act);
    if (weight.shape[2] == 1 && !dev(xp).pyramid) return conv2d_impl<false>(xp, weight, bias, residual, act);
    return Ops::conv2d_add(xp, weight, bias, residual, act);
  }

  TensorPtr conv2d_reflect(const TensorPtr& xp, const Param& weight, const Param* bias, Act act) override {
    const int k = weight.shape[2], p = k / 2;
    if (p >= xp->h || p >= xp->w) throw std::runtime_error("conv2d_reflect: padding does not fit the tensor");
    if (k == 3 || k == 5) return conv2d_impl<true>(xp, weight, bias, nullptr, act);
    return Ops::conv2d_reflect(xp, weight, bias, act);
  }

  template <typename O>
  void dispatch_conv1x1(const R* in, const Param& weight, const R* b, const R* res, int taps, int cout, int hw, int a,
                        O* o) {
    if constexpr (kHalf) {
      if (has_mma() && cout >= 16 && taps >= 16 && hw >= 64) {
        const uint32_t* wm = param_mma_1x1(weight);
        if (hw <= 1024) {
          dim3 grid((hw + 31) / 32, (cout + 15) / 16);
          launch_grid(k_conv1x1_mma<16, 32, O>, grid, dim3(32), in, wm, b, res, taps, cout, hw, a, o);
        } else if (hw < 8192) {
          if (cout >= 32) {
            dim3 grid((hw + 63) / 64, (cout + 31) / 32);
            launch_grid(k_conv1x1_mma<32, 64, O>, grid, dim3(128), in, wm, b, res, taps, cout, hw, a, o);
          } else {
            dim3 grid((hw + 63) / 64, (cout + 15) / 16);
            launch_grid(k_conv1x1_mma<16, 64, O>, grid, dim3(64), in, wm, b, res, taps, cout, hw, a, o);
          }
        } else {
          if (cout >= 32) {
            dim3 grid((hw + 127) / 128, (cout + 31) / 32);
            launch_grid(k_conv1x1_mma<32, 128, O>, grid, dim3(256), in, wm, b, res, taps, cout, hw, a, o);
          } else {
            dim3 grid((hw + 127) / 128, (cout + 15) / 16);
            launch_grid(k_conv1x1_mma<16, 128, O>, grid, dim3(128), in, wm, b, res, taps, cout, hw, a, o);
          }
        }
        return;
      }
    }
    if (hw <= 512) {
      const int ts = cout <= 4 ? 4 : (cout >= 16 ? 4 : 8);
      const R* wt = param_tiled(weight, ts);
      dim3 grid((hw + 31) / 32, (cout + ts - 1) / ts);
      if (ts == 4) launch_grid(k_conv1x1_small<R, O, 4, 32>, grid, dim3(32), in, wt, b, res, taps, cout, hw, a, o);
      else launch_grid(k_conv1x1_small<R, O, 8, 32>, grid, dim3(32), in, wt, b, res, taps, cout, hw, a, o);
      return;
    }
    if (hw <= 4096) {
      const int ts = cout <= 4 ? 4 : 8;
      const R* wt = param_tiled(weight, ts);
      dim3 grid((hw + 63) / 64, (cout + ts - 1) / ts);
      if (ts == 4) launch_grid(k_conv1x1_small<R, O, 4, 64>, grid, dim3(64), in, wt, b, res, taps, cout, hw, a, o);
      else launch_grid(k_conv1x1_small<R, O, 8, 64>, grid, dim3(64), in, wt, b, res, taps, cout, hw, a, o);
      return;
    }
    const int t = tile(cout);
    const R* w = param_tiled(weight, t);
    dim3 grid((hw + 511) / 512, (cout + t - 1) / t);
    if (t == 4) launch_grid(k_conv1x1_smem<R, O, 4>, grid, dim3(256), in, w, b, res, taps, cout, hw, a, o);
    else if (t == 8) launch_grid(k_conv1x1_smem<R, O, 8>, grid, dim3(256), in, w, b, res, taps, cout, hw, a, o);
    else if (t == 12) launch_grid(k_conv1x1_smem<R, O, 12>, grid, dim3(256), in, w, b, res, taps, cout, hw, a, o);
    else launch_grid(k_conv1x1_smem<R, O, 16>, grid, dim3(256), in, w, b, res, taps, cout, hw, a, o);
  }

  template <bool Reflect>
  TensorPtr conv2d_impl(const TensorPtr& xp, const Param& weight, const Param* bias, const TensorPtr& residual,
                        Act act) {
    use();
    const CudaTensor& x = dev(xp);
    const int cout = weight.shape[0], cin = weight.shape[1], k = weight.shape[2];
    if (cin != x.c || weight.shape[3] != k || k % 2 == 0) throw std::runtime_error("conv2d: shape mismatch");
    const R* b = bias ? param(*bias) : nullptr;
    const R* res = residual ? dev(residual).as<R>() : nullptr;
    const int hw = x.h * x.w, a = act_id(act);
    g_profile.tag("conv%dx%d%s%s %3d->%-3d %4dx%-4d%s", k, k, Reflect ? "_r" : "", res ? "+add" : "", cin, cout, x.w,
                  x.h, x.pyramid ? " pyramid" : "");
    // FP16: the sigmoid layer produces the score map, which stays float (see the top of the file), and so do
    // XFeat's 65 keypoint logits (a 1x1 convolution without activation), so that its heatmap does not tie.
    if (!Reflect && !res && kHalf &&
        ((act == Act::Sigmoid && cout <= 4 && (k == 1 || k == 3)) || (act == Act::None && cout == 65 && k == 1))) {
      CudaPtr out = std::make_shared<CudaTensor>(pool_, cout, x.h, x.w, false);
      float* fo = out->template out<float>();
      if (k == 1) {
        dispatch_conv1x1<float>(x.as<R>(), weight, b, nullptr, cin, cout, hw, a, fo);
      } else {
        const R* w = param_tiled(weight, 4);
        if (x.w >= 48 && x.h >= 8) {
          dim3 grid((x.w + 63) / 64, (x.h + 7) / 8, (cout + 3) / 4);
          launch_grid(k_conv3x3_smem<R, float, 4, false>, grid, dim3(32, 4), x.as<R>(), w, b, cin, cout, x.h, x.w, a, fo);
        } else {
          const long long threads = static_cast<long long>((cout + 3) / 4) * hw;
          launch(k_conv2d_tile<R, float, 4, 3>, threads, x.as<R>(), w, b, cin, cout, x.h, x.w, a, fo);
        }
      }
      return out;
    }
    CudaPtr out = make(cout, x.h, x.w);
    R* o = out->template out<R>();
    const int t = tile(cout);
    const long long threads = static_cast<long long>((cout + t - 1) / t) * hw;
    if (!Reflect && !res && k == 1 && x.pyramid && !x.pyramid->normalized) {
      const PyramidArgs args = x.pyramid_args();
      const auto& parts = x.pyramid->parts;
      const R* w = param_tiled(weight, t);
      bool any_coarse = false;
      for (size_t i = 1; i < parts.size(); ++i)
        if (args.scale[i] > 1) any_coarse = true;
      if (any_coarse && args.scale[0] == 1 && args.c[0] <= 64 && x.w >= 32 && t <= 16) {
        const int blocks = (cout + t - 1) / t;
        const size_t ch_stride = static_cast<size_t>(blocks) * t;
        std::unique_ptr<Buffer<R>> qbuf[3];
        int base = args.c[0];
        for (size_t i = 1; i < parts.size(); ++i) {
          const CudaTensor& pt = *parts[i];
          const int phw = pt.h * pt.w;
          qbuf[i - 1] = std::make_unique<Buffer<R>>(pool_, static_cast<size_t>(cout) * phw);
          const R* wp = w + static_cast<size_t>(base) * ch_stride;
          if (phw <= 512) {
            dim3 pgrid((phw + 31) / 32, blocks);
            if (t == 4) launch_grid(k_conv1x1_small<R, R, 4, 32>, pgrid, dim3(32), pt.template as<R>(), wp, nullptr, nullptr, pt.c, cout, phw, kActNone, qbuf[i - 1]->get());
            else if (t == 8) launch_grid(k_conv1x1_small<R, R, 8, 32>, pgrid, dim3(32), pt.template as<R>(), wp, nullptr, nullptr, pt.c, cout, phw, kActNone, qbuf[i - 1]->get());
            else if (t == 12) launch_grid(k_conv1x1_small<R, R, 12, 32>, pgrid, dim3(32), pt.template as<R>(), wp, nullptr, nullptr, pt.c, cout, phw, kActNone, qbuf[i - 1]->get());
            else launch_grid(k_conv1x1_small<R, R, 16, 32>, pgrid, dim3(32), pt.template as<R>(), wp, nullptr, nullptr, pt.c, cout, phw, kActNone, qbuf[i - 1]->get());
          } else {
            dim3 pgrid((phw + 511) / 512, blocks);
            if (t == 4) launch_grid(k_conv1x1_smem<R, R, 4>, pgrid, dim3(256), pt.template as<R>(), wp, nullptr, nullptr, pt.c, cout, phw, kActNone, qbuf[i - 1]->get());
            else if (t == 8) launch_grid(k_conv1x1_smem<R, R, 8>, pgrid, dim3(256), pt.template as<R>(), wp, nullptr, nullptr, pt.c, cout, phw, kActNone, qbuf[i - 1]->get());
            else if (t == 12) launch_grid(k_conv1x1_smem<R, R, 12>, pgrid, dim3(256), pt.template as<R>(), wp, nullptr, nullptr, pt.c, cout, phw, kActNone, qbuf[i - 1]->get());
            else launch_grid(k_conv1x1_smem<R, R, 16>, pgrid, dim3(256), pt.template as<R>(), wp, nullptr, nullptr, pt.c, cout, phw, kActNone, qbuf[i - 1]->get());
          }
          base += pt.c;
        }
        auto qptr = [&](size_t idx) { return qbuf[idx] ? qbuf[idx]->get() : qbuf[0]->get(); };
        dim3 grid((x.w + 63) / 64, (x.h + 7) / 8, blocks);
        dim3 blk(32, 8);
        const InnerConv<R> in = cout <= 16 ? inner(x) : InnerConv<R>();
        const R* p0 = in.x ? nullptr : part(x, 0);
        auto run = [&](auto kernel) {
          launch_grid(kernel, grid, blk, p0, in, qptr(0), qptr(1), qptr(2), args, w, b, cout, a, o);
        };
        if (t == 4) in.x ? run(k_conv1x1_pyramid_fuse<R, 4, true>) : run(k_conv1x1_pyramid_fuse<R, 4, false>);
        else if (t == 8) in.x ? run(k_conv1x1_pyramid_fuse<R, 8, true>) : run(k_conv1x1_pyramid_fuse<R, 8, false>);
        else if (t == 12) in.x ? run(k_conv1x1_pyramid_fuse<R, 12, true>) : run(k_conv1x1_pyramid_fuse<R, 12, false>);
        else in.x ? run(k_conv1x1_pyramid_fuse<R, 16, true>) : run(k_conv1x1_pyramid_fuse<R, 16, false>);
      } else if (x.c <= kMaxPyramidC && x.w >= 32) {
        const R *p0 = part(x, 0), *p1 = part(x, 1), *p2 = part(x, 2), *p3 = part(x, 3);
        dim3 grid((x.w + 63) / 64, (x.h + 7) / 8, (cout + t - 1) / t);
        dim3 blk(32, 8);
        if (t == 4) launch_grid(k_conv1x1_pyramid_smem<R, R, 4>, grid, blk, p0, p1, p2, p3, args, w, b, cout, a, o);
        else if (t == 8) launch_grid(k_conv1x1_pyramid_smem<R, R, 8>, grid, blk, p0, p1, p2, p3, args, w, b, cout, a, o);
        else if (t == 12) launch_grid(k_conv1x1_pyramid_smem<R, R, 12>, grid, blk, p0, p1, p2, p3, args, w, b, cout, a, o);
        else launch_grid(k_conv1x1_pyramid_smem<R, R, 16>, grid, blk, p0, p1, p2, p3, args, w, b, cout, a, o);
      } else {
        const R *p0 = part(x, 0), *p1 = part(x, 1), *p2 = part(x, 2), *p3 = part(x, 3);
        if (t == 4) launch(k_conv1x1_pyramid<R, R, 4>, threads, p0, p1, p2, p3, args, w, b, cout, a, o);
        else if (t == 8) launch(k_conv1x1_pyramid<R, R, 8>, threads, p0, p1, p2, p3, args, w, b, cout, a, o);
        else if (t == 12) launch(k_conv1x1_pyramid<R, R, 12>, threads, p0, p1, p2, p3, args, w, b, cout, a, o);
        else launch(k_conv1x1_pyramid<R, R, 16>, threads, p0, p1, p2, p3, args, w, b, cout, a, o);
      }
    } else if (k == 3) {
      if constexpr (!kHalf) {
        if (x.pyramid && !x.pyramid->normalized && Reflect && cout >= 32 && x.w >= 48 && x.h >= 8) {
          // Two full or half resolution parts, then coarse ones: RaCo's first covariance layer.
          const PyramidArgs args = x.pyramid_args();
          const auto& parts = x.pyramid->parts;
          bool fits = parts.size() >= 3 && args.scale[0] < kCoarseScale && args.scale[1] < kCoarseScale;
          for (size_t i = 2; i < parts.size(); ++i) fits = fits && args.scale[i] >= kCoarseScale;
          if (fits) {
            const R *p0 = part(x, 0), *p1 = part(x, 1);
            g_profile.tag("conv3x3_r coarse %3d->%-3d %4dx%-4d", cin, cout, x.w, x.h);
            std::unique_ptr<Buffer<R>> q[2];
            int base = args.c[0] + args.c[1];
            for (size_t i = 2; i < parts.size(); ++i) {
              const CudaTensor& pt = *parts[i];
              const int phw = pt.h * pt.w, maps = 9 * cout;
              q[i - 2] = std::make_unique<Buffer<R>>(pool_, static_cast<size_t>(maps) * phw);
              const R* wt = param_taps(weight, base, pt.c);
              if (phw <= 512)
                launch_grid(k_conv1x1_small<R, R, 8, 32>, dim3((phw + 31) / 32, (maps + 7) / 8), dim3(32),
                            pt.template as<R>(), wt, nullptr, nullptr, pt.c, maps, phw, kActNone, q[i - 2]->get());
              else
                launch_grid(k_conv1x1_smem<R, R, 8>, dim3((phw + 511) / 512, (maps + 7) / 8), dim3(256),
                            pt.template as<R>(), wt, nullptr, nullptr, pt.c, maps, phw, kActNone, q[i - 2]->get());
              base += pt.c;
            }
            g_profile.tag("conv3x3_r %3d->%-3d %4dx%-4d pyramid", cin, cout, x.w, x.h);
            launch_grid(k_conv3x3_wino<Reflect, true>, dim3((x.w + 31) / 32, (x.h + 3) / 4, (cout + 31) / 32), dim3(256),
                        p0, p1, q[0]->get(), q[1] ? q[1]->get() : nullptr, args, param_wino(weight), b, cin, cout, x.h,
                        x.w, a, o);
            return out;
          }
        }
      }
      // Direct lazy-pyramid 3x3: avoids materializing the full-resolution tensor.
      if (!kHalf && x.pyramid && !x.pyramid->normalized && cout >= 32 && x.w >= 48 && x.h >= 8) {
        const PyramidArgs args = x.pyramid_args();
        const R* w16 = param_tiled(weight, 16);
        const R *p0 = part(x, 0), *p1 = part(x, 1), *p2 = part(x, 2), *p3 = part(x, 3);
        dim3 grid((x.w + 63) / 64, (x.h + 7) / 8, (cout + 31) / 32);
        launch_grid(k_conv3x3_pyramid_smem_m32<R, R, Reflect>, grid, dim3(32, 4, 2), p0, p1, p2, p3, args, w16, b, cout,
                    a, o);
        return out;
      }
      const R* in = x.as<R>();
      g_profile.tag("conv3x3%s %3d->%-3d %4dx%-4d", Reflect ? "_r" : "", cin, cout, x.w, x.h);
      if constexpr (kHalf) {
        if (has_mma() && cout >= 16 && cin >= 16 && hw >= 64) {
          const uint32_t* wm = param_mma_3x3(weight);
          if (x.w <= 32 || hw <= 4096) {
            if (cout >= 32 && hw > 1024) {
              dim3 grid((x.w + 15) / 16, (x.h + 3) / 4, (cout + 31) / 32);
              launch_grid(k_conv3x3_mma<32, 16, 4, Reflect>, grid, dim3(128), in, wm, b, cin, cout, x.h, x.w, a, o);
            } else {
              dim3 grid((x.w + 15) / 16, (x.h + 3) / 4, (cout + 15) / 16);
              launch_grid(k_conv3x3_mma<16, 16, 4, Reflect>, grid, dim3(64), in, wm, b, cin, cout, x.h, x.w, a, o);
            }
          } else {
            if (cout >= 32) {
              dim3 grid((x.w + 31) / 32, (x.h + 7) / 8, (cout + 31) / 32);
              launch_grid(k_conv3x3_mma<32, 32, 8, Reflect>, grid, dim3(256), in, wm, b, cin, cout, x.h, x.w, a, o);
            } else {
              dim3 grid((x.w + 31) / 32, (x.h + 7) / 8, (cout + 15) / 16);
              launch_grid(k_conv3x3_mma<16, 32, 8, Reflect>, grid, dim3(128), in, wm, b, cin, cout, x.h, x.w, a, o);
            }
          }
          return out;
        }
      }
      if constexpr (!kHalf) {
        if (cin >= 32 && cout >= 32 && hw >= kWinoMinPixels) {
          launch_grid(k_conv3x3_wino<Reflect, false>, dim3((x.w + 31) / 32, (x.h + 3) / 4, (cout + 31) / 32), dim3(256), in,
                      nullptr, nullptr, nullptr, PyramidArgs(), param_wino(weight), b, cin, cout, x.h, x.w, a, o);
          return out;
        }
      }
      // Small spatial maps (20x15, 60x34, 60x33, 80x60): compact tiles keep all SMs saturated.
      if (x.w <= 32 && hw <= 1024 && cin >= 16) {
        const int ts = cout <= 32 ? 2 : 4;
        const R* ws = param_tiled(weight, ts);
        dim3 grid((x.w + 7) / 8, (x.h + 3) / 4, (cout + ts - 1) / ts);
        if (ts == 2) launch_grid(k_conv3x3_small<R, R, 8, 4, 2, Reflect>, grid, dim3(8, 4), in, ws, b, cin, cout, x.h, x.w, a, o);
        else launch_grid(k_conv3x3_small<R, R, 8, 4, 4, Reflect>, grid, dim3(8, 4), in, ws, b, cin, cout, x.h, x.w, a, o);
      } else if (hw <= 8192 && cin >= 16) {
        const int ts = cout <= 32 ? 4 : 8;
        const R* ws = param_tiled(weight, ts);
        dim3 grid((x.w + 15) / 16, (x.h + 3) / 4, (cout + ts - 1) / ts);
        if (ts == 4) launch_grid(k_conv3x3_small<R, R, 16, 4, 4, Reflect>, grid, dim3(16, 4), in, ws, b, cin, cout, x.h, x.w, a, o);
        else launch_grid(k_conv3x3_small<R, R, 16, 4, 8, Reflect>, grid, dim3(16, 4), in, ws, b, cin, cout, x.h, x.w, a, o);
      } else if (cout >= 32 && cin >= 32 && x.w >= 64 && x.h >= 16 && t == 16) {
        const R* w16 = param_tiled(weight, 16);
        dim3 grid((x.w + 63) / 64, (x.h + 7) / 8, (cout + 31) / 32);
        launch_grid(k_conv3x3_smem_m32<R, R, Reflect>, grid, dim3(32, 4, 2), in, w16, b, cin, cout, x.h, x.w, a, o);
      } else if (Reflect || (x.w >= 48 && x.h >= 8)) {
        const R* w = param_tiled(weight, t);
        dim3 grid((x.w + 63) / 64, (x.h + 7) / 8, (cout + t - 1) / t);
        dim3 blk(32, 4);
        if (t == 4) launch_grid(k_conv3x3_smem<R, R, 4, Reflect>, grid, blk, in, w, b, cin, cout, x.h, x.w, a, o);
        else if (t == 8) launch_grid(k_conv3x3_smem<R, R, 8, Reflect>, grid, blk, in, w, b, cin, cout, x.h, x.w, a, o);
        else if (t == 12) launch_grid(k_conv3x3_smem<R, R, 12, Reflect>, grid, blk, in, w, b, cin, cout, x.h, x.w, a, o);
        else launch_grid(k_conv3x3_smem<R, R, 16, Reflect>, grid, blk, in, w, b, cin, cout, x.h, x.w, a, o);
      } else {
        const R* w = param_tiled(weight, t);
        if (t == 4) launch(k_conv2d_tile<R, R, 4, 3>, threads, in, w, b, cin, cout, x.h, x.w, a, o);
        else if (t == 8) launch(k_conv2d_tile<R, R, 8, 3>, threads, in, w, b, cin, cout, x.h, x.w, a, o);
        else if (t == 12) launch(k_conv2d_tile<R, R, 12, 3>, threads, in, w, b, cin, cout, x.h, x.w, a, o);
        else launch(k_conv2d_tile<R, R, 16, 3>, threads, in, w, b, cin, cout, x.h, x.w, a, o);
      }
    } else if (k == 1) {
      dispatch_conv1x1<R>(x.as<R>(), weight, b, res, cin, cout, hw, a, o);
    } else if (k == 5) {  // 5: RaCo's ranker output
      const R* w = param_tiled(weight, t);
      const R* in = x.as<R>();
      if (Reflect || (x.w >= 32 && x.h >= 8)) {
        dim3 grid((x.w + 63) / 64, (x.h + 7) / 8, (cout + t - 1) / t);
        dim3 blk(32, 4);
        if (t == 4) launch_grid(k_conv5x5_smem<R, R, 4, Reflect>, grid, blk, in, w, b, cin, cout, x.h, x.w, a, o);
        else if (t == 8) launch_grid(k_conv5x5_smem<R, R, 8, Reflect>, grid, blk, in, w, b, cin, cout, x.h, x.w, a, o);
        else if (t == 12) launch_grid(k_conv5x5_smem<R, R, 12, Reflect>, grid, blk, in, w, b, cin, cout, x.h, x.w, a, o);
        else launch_grid(k_conv5x5_smem<R, R, 16, Reflect>, grid, blk, in, w, b, cin, cout, x.h, x.w, a, o);
      } else {
        if (t == 4) launch(k_conv2d_tile<R, R, 4, 5>, threads, in, w, b, cin, cout, x.h, x.w, a, o);
        else if (t == 8) launch(k_conv2d_tile<R, R, 8, 5>, threads, in, w, b, cin, cout, x.h, x.w, a, o);
        else if (t == 12) launch(k_conv2d_tile<R, R, 12, 5>, threads, in, w, b, cin, cout, x.h, x.w, a, o);
        else launch(k_conv2d_tile<R, R, 16, 5>, threads, in, w, b, cin, cout, x.h, x.w, a, o);
      }
    } else {
      launch(k_conv2d<R>, out->size(), x.as<R>(), param(weight), b, cin, cout, x.h, x.w, k, a, o);
    }
    return out;
  }

  TensorPtr deform_conv2d(const TensorPtr& xp, const Param& offset_weight, const Param& offset_bias,
                          const Param& weight, const Param& bias, Act act) override {
    use();
    const CudaTensor& x = dev(xp);
    const int cout = weight.shape[0], cin = weight.shape[1], h = x.h, w = x.w, hw = h * w;
    if (cin != x.c || weight.shape[2] != 3 || weight.shape[3] != 3 || offset_weight.shape[0] != 18)
      throw std::runtime_error("deform_conv2d: shape mismatch");
    TensorPtr offset = conv2d(xp, offset_weight, &offset_bias, Act::None);
    const float max_offset = static_cast<float>(std::max(h, w)) / 4.0f;
    Buffer<R> col(pool_, static_cast<size_t>(count(static_cast<long long>(cin) * 9 * hw)));
    g_profile.tag("deform sample %3d %4dx%-4d", cin, w, h);
    launch(k_deform_sample<R>, 9LL * hw, x.as<R>(), dev(offset).as<R>(), cin, h, w, max_offset, col.get());
    CudaPtr out = make(cout, h, w);
    const R* b = param(bias);
    R* o = out->template out<R>();
    g_profile.tag("deform sum %3d->%-3d %4dx%-4d", cin, cout, w, h);
    dispatch_conv1x1<R>(col.get(), weight, b, nullptr, cin * 9, cout, hw, act_id(act), o);
    return out;
  }

  TensorPtr add(const TensorPtr& ap, const TensorPtr& bp, Act act) override {
    use();
    const CudaTensor &a = dev(ap), &b = dev(bp);
    if (a.size() != b.size()) throw std::runtime_error("add: shape mismatch");
    CudaPtr out = make(a.c, a.h, a.w);
    g_profile.tag("add c%d %dx%d", a.c, a.w, a.h);
    launch(k_add<R>, (out->size() + 3) / 4, a.as<R>(), b.as<R>(), out->size(), act_id(act), out->template out<R>());
    return out;
  }

  TensorPtr avg_pool(const TensorPtr& xp, int k) override {
    use();
    const CudaTensor& x = dev(xp);
    if (k < 1 || x.h % k || x.w % k) throw std::runtime_error("avg_pool: size is not a multiple of the window");
    CudaPtr out = make(x.c, x.h / k, x.w / k);
    g_profile.tag("avg_pool%d c%d %dx%d", k, x.c, x.w, x.h);
    launch_grid(k_avg_pool<R>, dim3((out->w + 31) / 32, (out->h + 7) / 8, x.c), dim3(32, 8), x.as<R>(), x.c, x.w,
                out->h, out->w, k, out->template out<R>());
    return out;
  }

  TensorPtr upsample(const TensorPtr& xp, int scale) override {
    use();
    const CudaTensor& x = dev(xp);
    CudaPtr out = make(x.c, x.h * scale, x.w * scale);
    g_profile.tag("upsample%d c%d -> %dx%d", scale, x.c, out->w, out->h);
    launch(k_upsample<R>, out->size(), x.as<R>(), x.c, x.h, x.w, out->h, out->w, upsample_ratio(x.w, out->w),
           upsample_ratio(x.h, out->h), out->template out<R>());
    return out;
  }

  TensorPtr concat(const std::vector<TensorPtr>& xs) override {
    use();
    int c = 0;
    for (const auto& t : xs) {
      if (t->h != xs[0]->h || t->w != xs[0]->w) throw std::runtime_error("concat: shape mismatch");
      c += t->c;
    }
    CudaPtr out = make(c, xs[0]->h, xs[0]->w);
    size_t pos = 0;
    for (const auto& t : xs) {
      const CudaTensor& x = dev(t);
      if (x.size())
        JKP_CUDA_CHECK(cudaMemcpyAsync(out->template out<R>() + pos, x.as<R>(), x.bytes(), cudaMemcpyDeviceToDevice,
                                       pool_->stream()));
      pos += x.size();
    }
    return out;
  }

  TensorPtr l2_normalize(const TensorPtr& xp) override { return l2_normalize_crop(xp, 0, 0, xp->w, xp->h); }

  // A pyramid: stored only when an operation needs its values (see the top of the file).
  TensorPtr upsample_concat(const std::vector<TensorPtr>& xs, const std::vector<int>& scales) override {
    if (xs.empty() || xs.size() != scales.size()) throw std::runtime_error("upsample_concat: bad arguments");
    if (xs.size() > 4) return Ops::upsample_concat(xs, scales);
    auto p = std::make_shared<Pyramid>();
    p->height = xs[0]->h * scales[0], p->width = xs[0]->w * scales[0];
    p->store = &CudaOps::store_pyramid;
    int c = 0;
    for (size_t i = 0; i < xs.size(); ++i) {
      if (xs[i]->h * scales[i] != p->height || xs[i]->w * scales[i] != p->width)
        throw std::runtime_error("concat: shape mismatch");
      if (dev(xs[i]).half != kHalf) throw std::runtime_error("cuda: tensor has another element type");
      c += xs[i]->c;
      p->parts.push_back(std::static_pointer_cast<CudaTensor>(xs[i]));
      p->scales.push_back(scales[i]);
    }
    return std::make_shared<CudaTensor>(pool_, c, p->height, p->width, kHalf, p);
  }

  TensorPtr l2_normalize_crop(const TensorPtr& xp, int left, int top, int width, int height) override {
    use();
    const CudaTensor& x = dev(xp);
    if (x.pyramid && !x.pyramid->normalized) {
      auto p = std::make_shared<Pyramid>(*x.pyramid);
      p->normalized = true, p->left = left, p->top = top;
      return std::make_shared<CudaTensor>(pool_, x.c, height, width, kHalf, p);
    }
    CudaPtr out = make(x.c, height, width);
    g_profile.tag("l2_normalize_crop c%d %dx%d", x.c, width, height);
    launch(k_l2_normalize_crop<R>, width * height, x.as<R>(), x.c, x.h, x.w, left, top, height, width,
           out->template out<R>());
    return out;
  }

  void detect(const TensorPtr& score_map, const DetectParams& params, Keypoints* out) override {
    use();
    const CudaTensor& sm = dev(score_map);
    const int w = sm.w, h = sm.h, n = w * h;
    out->xy_norm.clear();
    out->score.clear();
    if (n == 0) return;
    const float* s = sm.as<float>();  // the score map is float in both modes

    // Non-maximum suppression (simple_nms from SuperGlue, two refinement rounds), fused 2D 5x5 passes.
    Buffer<float> nms(pool_, n);
    g_profile.tag("detect nms %dx%d", w, h);
    {
      Buffer<float> mask(pool_, n), pooled_mask(pool_, n), supp(pool_, n);
      dim3 mgrid((w + 31) / 32, (h + 7) / 8);
      dim3 mblk(32, 8);
      launch_grid(k_nms_init_2d, mgrid, mblk, s, w, h, mask.get());
      launch_grid(k_nms_suppress_2d, mgrid, mblk, s, mask.get(), w, h, pooled_mask.get(), supp.get());
      launch_grid(k_nms_update_2d<false>, mgrid, mblk, supp.get(), pooled_mask.get(), s, w, h, mask.get(), nullptr);
      launch_grid(k_nms_suppress_2d, mgrid, mblk, s, mask.get(), w, h, pooled_mask.get(), supp.get());
      launch_grid(k_nms_update_2d<true>, mgrid, mblk, supp.get(), pooled_mask.get(), s, w, h, mask.get(), nms.get());
    }

    // Selection, on the device. `idx` receives the pixel indices of the keypoints in output order.
    g_profile.tag("detect select");
    Selection select(pool_, nms.get(), n);
    int kept = 0;         // number of keypoints
    int best = -1;        // >= 0: keep the `best` highest scores, best first
    float threshold = 0;  // otherwise: keep nms > threshold, in raster order
    if (params.top_k > 0) {
      best = std::min(params.top_k, n);
    } else {
      int passing = params.scores_th > 0 ? select.count(kGreater, threshold = params.scores_th) : 0;
      if (passing == 0) {  // fall back to the mean score
        Buffer<float> sum(pool_, 1);
        launch(k_sum_sequential, 1, s, n, sum.get());
        float total = 0;
        sum.download(&total, 1);
        passing = select.count(kGreater, threshold = total / static_cast<float>(n));
      }
      if (passing > params.n_limit) best = std::max(0, params.n_limit);
      else kept = passing;
    }
    if (best >= 0) kept = best;
    if (kept == 0) return;

    Buffer<int> idx(pool_, kept);
    if (best < 0) select.write(kGreater, threshold, kept, idx.get());
    else select.top(best, idx.get());

    // Refinement and readback of the kept keypoints only (single stream sync).
    Buffer<float> xy(pool_, 2 * static_cast<size_t>(kept)), score(pool_, kept);
    g_profile.tag("detect refine");
    launch(k_refine, kept, s, w, h, idx.get(), kept, xy.get(), score.get());
    out->xy_norm.resize(2 * static_cast<size_t>(kept));
    out->score.resize(kept);
    xy.download_async(out->xy_norm.data(), out->xy_norm.size());
    score.download_async(out->score.data(), out->score.size());
    pool_->sync();
  }

  TensorPtr normalize(const TensorPtr& xp, const float* mean, const float* std) override {
    use();
    const CudaTensor& x = dev(xp);
    CudaPtr out = make(x.c, x.h, x.w);
    g_profile.tag("normalize c%d %dx%d", x.c, x.w, x.h);
    if (x.c == 3) {
      launch(k_normalize3<R>, x.h * x.w, x.as<R>(), x.h * x.w, mean[0], mean[1], mean[2], std[0], std[1], std[2],
             out->template out<R>());
      return out;
    }
    std::vector<float> host(2 * static_cast<size_t>(x.c));
    for (int c = 0; c < x.c; ++c) host[c] = mean[c], host[x.c + c] = std[c];
    Buffer<float> ms(pool_, host.size());
    JKP_CUDA_CHECK(cudaMemcpyAsync(ms.get(), host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice,
                                   pool_->stream()));
    pool_->sync();
    launch(k_normalize<R>, out->size(), x.as<R>(), x.c, x.h * x.w, ms.get(), out->template out<R>());
    return out;
  }

  TensorPtr pad_reflect(const TensorPtr& xp, int p) override {
    use();
    const CudaTensor& x = dev(xp);
    if (p < 0 || p >= x.h || p >= x.w) throw std::runtime_error("pad_reflect: padding does not fit the tensor");
    CudaPtr out = make(x.c, x.h + 2 * p, x.w + 2 * p);
    g_profile.tag("pad_reflect c%d %dx%d", x.c, out->w, out->h);
    launch(k_pad_reflect<R>, out->size(), x.as<R>(), x.c, x.h, x.w, p, out->template out<R>());
    return out;
  }

  void detect_raco(const TensorPtr& logits_p, const TensorPtr& ranker_map, const TensorPtr& cholesky_raw,
                   const RacoDetectParams& params, RacoKeypoints* out) override {
    use();
    const CudaTensor& lm = dev(logits_p);
    const int w = lm.w, h = lm.h, n = w * h, k = params.window, r = k / 2;
    if (lm.c != 1 || k < 1 || k % 2 == 0 || k > 9) throw std::runtime_error("detect_raco: bad arguments");
    if ((ranker_map && ranker_map->c != 1) || (cholesky_raw && cholesky_raw->c != 3))
      throw std::runtime_error("detect_raco: bad arguments");
    for (const TensorPtr& t : {ranker_map, cholesky_raw})
      if (t && (t->w != w || t->h != h)) throw std::runtime_error("detect_raco: map size mismatch");
    const R* logits = lm.as<R>();
    const R* ranker = ranker_map ? dev(ranker_map).as<R>() : nullptr;
    const R* chol = cholesky_raw ? dev(cholesky_raw).as<R>() : nullptr;
    out->xy.clear(), out->score.clear(), out->rank.clear(), out->cholesky.clear();
    if (n == 0) return;

    // Probabilities: coalesced parallel softmax over the whole image.
    g_profile.tag("detect_raco softmax %dx%d", w, h);
    const int sblocks = (n + 1023) / 1024;
    Buffer<float> partial_max(pool_, sblocks), stats(pool_, 2), prob(pool_, n), nms(pool_, n);
    Buffer<double> partial_sum(pool_, sblocks);
    launch_grid(k_softmax_block_max_blk<R>, dim3(sblocks), dim3(256), logits, n, partial_max.get());
    launch_grid(k_softmax_max_blk, dim3(1), dim3(256), partial_max.get(), sblocks, stats.get());
    launch_grid(k_softmax_block_sum_blk<R>, dim3(sblocks), dim3(256), logits, n, stats.get(), partial_sum.get());
    launch_grid(k_softmax_sum_blk, dim3(1), dim3(256), partial_sum.get(), sblocks, stats.get());
    launch(k_softmax_prob<R>, n, logits, n, stats.get(), prob.get());

    // Non-maximum suppression: keep pixels equal to the maximum of their window.
    g_profile.tag("detect_raco nms %dx%d", w, h);
    {
      Buffer<float> pooled(pool_, n);
      if (r <= 4) {
        launch_grid(k_max_filter_2d, dim3((w + 31) / 32, (h + 7) / 8), dim3(32, 8), prob.get(), w, h, r, pooled.get());
      } else {
        Buffer<float> tmp(pool_, n);
        launch(k_max_filter, n, prob.get(), w, h, r, 0, tmp.get());
        launch(k_max_filter, n, tmp.get(), w, h, r, 1, pooled.get());
      }
      launch(k_raco_nms, n, prob.get(), pooled.get(), n, nms.get());
    }

    // The best top_k of the maxima; for moderate top_k (<= 8192) clamp on device -> single sync per frame!
    g_profile.tag("detect_raco select");
    Selection select(pool_, nms.get(), n);
    const int req = params.all ? n : std::min(std::max(params.top_k, 0), n);
    if (req == 0) return;
    int max_kept = req;
    bool clamp_on_dev = true;
    if (req > 8192 || params.all) {
      max_kept = std::min(req, select.count(kGreater, 0.0f));
      if (max_kept == 0) return;
      clamp_on_dev = false;
    }
    Buffer<unsigned> state(pool_, 5);
    Buffer<int> idx(pool_, max_kept);
    if (params.all) select.write_all(max_kept, idx.get(), state.get());
    else select.top_dev(max_kept, idx.get(), state.get(), clamp_on_dev);

    // Refinement and sampling of the kept keypoints only.
    const size_t mk = static_cast<size_t>(max_kept);
    Buffer<float> xy(pool_, 2 * mk), score(pool_, mk), rank(pool_, ranker ? mk : 0), cov(pool_, chol ? 3 * mk : 0);
    g_profile.tag("detect_raco refine");
    launch(k_raco_refine<R>, max_kept, logits, prob.get(), ranker, chol, w, h, idx.get(), state.get(), k,
           params.temperature, xy.get(), score.get(), rank.get(), cov.get());
    unsigned kept_u = 0;
    JKP_CUDA_CHECK(cudaMemcpyAsync(&kept_u, state.get() + 4, sizeof(kept_u), cudaMemcpyDeviceToHost, pool_->stream()));
    out->xy.resize(2 * mk);
    out->score.resize(mk);
    xy.download_async(out->xy.data(), 2 * mk);
    score.download_async(out->score.data(), mk);
    if (ranker) {
      out->rank.resize(mk);
      rank.download_async(out->rank.data(), mk);
    }
    if (chol) {
      out->cholesky.resize(3 * mk);
      cov.download_async(out->cholesky.data(), 3 * mk);
    }
    pool_->sync();
    const size_t nk = static_cast<size_t>(kept_u);
    out->xy.resize(2 * nk);
    out->score.resize(nk);
    if (ranker) out->rank.resize(nk);
    if (chol) out->cholesky.resize(3 * nk);
  }

  TensorPtr resize(const TensorPtr& xp, int oh, int ow) override {
    use();
    const CudaTensor& x = dev(xp);
    if (oh < 1 || ow < 1) throw std::runtime_error("resize: empty output");
    CudaPtr out = make(x.c, oh, ow);
    g_profile.tag("resize c%d %dx%d -> %dx%d", x.c, x.w, x.h, ow, oh);
    launch(k_resize<R>, out->size(), x.as<R>(), x.c, x.h, x.w, oh, ow, static_cast<float>(x.w) / static_cast<float>(ow),
           static_cast<float>(x.h) / static_cast<float>(oh), out->template out<R>());
    return out;
  }

  TensorPtr gray_instance_norm(const TensorPtr& xp) override {
    use();
    const CudaTensor& x = dev(xp);
    const int n = x.h * x.w;
    CudaPtr out = make(1, x.h, x.w);
    g_profile.tag("gray_instance_norm %dx%d", x.w, x.h);
    Buffer<float> g(pool_, n), ab(pool_, 2);
    Buffer<double> stats(pool_, 2);
    launch(k_gray<R>, n, x.as<R>(), x.c, n, g.get());
    for (int mode = 0; mode < 2; ++mode) {
      int blocks = (n + 1023) / 1024;
      Buffer<double> partial(pool_, std::max(blocks, 1));
      launch_grid(k_moments_block_blk<float>, dim3(blocks), dim3(256), g.get(), n, stats.get(), n, mode, partial.get());
      launch_grid(k_moments_total_blk, dim3(1), dim3(256), partial.get(), blocks, n, mode, stats.get(), ab.get());
    }
    launch(k_instance_norm<R>, (n + 3) / 4, g.get(), n, ab.get(), out->template out<R>());
    return out;
  }

  TensorPtr conv2d_stride2(const TensorPtr& xp, const Param& weight, const Param* bias, Act act) override {
    use();
    const CudaTensor& x = dev(xp);
    const int cout = weight.shape[0], cin = weight.shape[1], k = weight.shape[2];
    if (cin != x.c || weight.shape[3] != k || k != 3) throw std::runtime_error("conv2d_stride2: shape mismatch");
    const int oh = (x.h + 1) / 2, ow = (x.w + 1) / 2, t = tile(cout), a = act_id(act);
    CudaPtr out = make(cout, oh, ow);
    g_profile.tag("conv3x3/2 %3d->%-3d %4dx%-4d", cin, cout, x.w, x.h);
    const R* b = bias ? param(*bias) : nullptr;
    R* o = out->template out<R>();
    if constexpr (kHalf) {
      if (has_mma() && cout >= 16 && cin >= 8 && oh * ow >= 64) {
        const uint32_t* wm = param_mma_3x3(weight);
        if (cout >= 32) {
          dim3 grid((ow + 15) / 16, (oh + 3) / 4, (cout + 31) / 32);
          launch_grid(k_conv3x3_s2_mma<32>, grid, dim3(128), x.as<R>(), wm, b, cin, cout, x.h, x.w, oh, ow, a, o);
        } else {
          dim3 grid((ow + 15) / 16, (oh + 3) / 4, (cout + 15) / 16);
          launch_grid(k_conv3x3_s2_mma<16>, grid, dim3(64), x.as<R>(), wm, b, cin, cout, x.h, x.w, oh, ow, a, o);
        }
        return out;
      }
    }
    const R* w = param_tiled(weight, t);
    if (oh >= 8 && ow >= 8) {
      dim3 grid((ow + 15) / 16, (oh + 15) / 16, (cout + t - 1) / t);
      dim3 blk(16, 16);
      if (t == 4) launch_grid(k_conv3x3_s2_smem<R, 4>, grid, blk, x.as<R>(), w, b, cin, cout, x.h, x.w, oh, ow, a, o);
      else if (t == 8) launch_grid(k_conv3x3_s2_smem<R, 8>, grid, blk, x.as<R>(), w, b, cin, cout, x.h, x.w, oh, ow, a, o);
      else if (t == 12) launch_grid(k_conv3x3_s2_smem<R, 12>, grid, blk, x.as<R>(), w, b, cin, cout, x.h, x.w, oh, ow, a, o);
      else launch_grid(k_conv3x3_s2_smem<R, 16>, grid, blk, x.as<R>(), w, b, cin, cout, x.h, x.w, oh, ow, a, o);
    } else {
      const long long threads = static_cast<long long>((cout + t - 1) / t) * oh * ow;
      if (t == 4) launch(k_conv2d_s2_tile<R, 4, 3>, threads, x.as<R>(), w, b, cin, cout, x.h, x.w, oh, ow, a, o);
      else if (t == 8) launch(k_conv2d_s2_tile<R, 8, 3>, threads, x.as<R>(), w, b, cin, cout, x.h, x.w, oh, ow, a, o);
      else if (t == 12) launch(k_conv2d_s2_tile<R, 12, 3>, threads, x.as<R>(), w, b, cin, cout, x.h, x.w, oh, ow, a, o);
      else launch(k_conv2d_s2_tile<R, 16, 3>, threads, x.as<R>(), w, b, cin, cout, x.h, x.w, oh, ow, a, o);
    }
    return out;
  }

  TensorPtr space_to_depth(const TensorPtr& xp, int block) override {
    use();
    const CudaTensor& x = dev(xp);
    if (x.c != 1 || block < 1 || x.h % block || x.w % block) throw std::runtime_error("space_to_depth: bad arguments");
    CudaPtr out = make(block * block, x.h / block, x.w / block);
    g_profile.tag("space_to_depth %dx%d", x.w, x.h);
    launch(k_space_to_depth<R>, out->size(), x.as<R>(), x.h, x.w, block, out->template out<R>());
    return out;
  }

  void detect_xfeat(const TensorPtr& logits_p, const TensorPtr& reliability_p, const TensorPtr& feats_p,
                    const XfeatDetectParams& params, XfeatKeypoints* out) override {
    use();
    const CudaTensor &lg = dev(logits_p), &rel = dev(reliability_p), &f = dev(feats_p);
    const int h8 = lg.h, w8 = lg.w, H = 8 * h8, W = 8 * w8, n = H * W, dim = f.c;
    if (lg.c != 65 || rel.c != 1 || rel.h != h8 || rel.w != w8 || f.h != h8 || f.w != w8 || params.window % 2 == 0)
      throw std::runtime_error("detect_xfeat: bad arguments");
    out->pix.clear(), out->score.clear(), out->desc.clear();
    out->dim = dim;
    if (n == 0) return;
    const float* logits = lg.as<float>();  // float in both modes (conv2d)
    const float* reliability = rel.as<float>();

    g_profile.tag("detect_xfeat heat %dx%d", W, H);
    Buffer<float> heat(pool_, n), score(pool_, n);
    launch(k_xfeat_heat, h8 * w8, logits, h8, w8, heat.get());
    g_profile.tag("detect_xfeat nms %dx%d", W, H);
    {
      Buffer<float> pooled(pool_, n);
      const int r = params.window / 2;
      if (r <= 4) {
        launch_grid(k_max_filter_2d, dim3((W + 31) / 32, (H + 7) / 8), dim3(32, 8), heat.get(), W, H, r, pooled.get());
      } else {
        Buffer<float> tmp(pool_, n);
        launch(k_max_filter, n, heat.get(), W, H, r, 0, tmp.get());
        launch(k_max_filter, n, tmp.get(), W, H, r, 1, pooled.get());
      }
      launch(k_xfeat_score, n, heat.get(), pooled.get(), reliability, H, W, params.threshold, score.get());
    }
    g_profile.tag("detect_xfeat select");
    Selection select(pool_, score.get(), n);
    const int req = params.all ? n : std::min(std::max(params.top_k, 0), n);
    if (req == 0) return;
    int max_kept = req;
    bool clamp_on_dev = true;
    if (req > 8192 || params.all) {
      max_kept = std::min(req, select.count(kGreater, 0.0f));
      if (max_kept == 0) return;
      clamp_on_dev = false;
    }
    const size_t mk = static_cast<size_t>(max_kept);
    Buffer<unsigned> state(pool_, 5);
    Buffer<int> idx(pool_, mk), pix(pool_, 2 * mk);
    if (params.all) select.write_all(max_kept, idx.get(), state.get());
    else select.top_dev(max_kept, idx.get(), state.get(), clamp_on_dev);
    g_profile.tag("detect_xfeat describe");
    Buffer<float> desc(pool_, mk * dim), s(pool_, mk);
    launch(k_xfeat_describe<R>, static_cast<long long>(max_kept) * dim, f.as<R>(), dim, h8, w8, score.get(), idx.get(),
           state.get(), desc.get(), s.get(), pix.get());
    launch(k_normalize_rows_warp, static_cast<long long>(max_kept) * 32, desc.get(), max_kept, state.get(), dim);
    unsigned kept_u = 0;
    JKP_CUDA_CHECK(cudaMemcpyAsync(&kept_u, state.get() + 4, sizeof(kept_u), cudaMemcpyDeviceToHost, pool_->stream()));
    out->pix.resize(2 * mk);
    out->score.resize(mk);
    out->desc.resize(mk * dim);
    pix.download_async(out->pix.data(), 2 * mk);
    s.download_async(out->score.data(), mk);
    desc.download_async(out->desc.data(), mk * dim);
    pool_->sync();
    const size_t nk = static_cast<size_t>(kept_u);
    out->pix.resize(2 * nk);
    out->score.resize(nk);
    out->desc.resize(nk * dim);
  }

  void describe(const TensorPtr& feature_map, const Keypoints& kpts, const SddhParams& p,
                std::vector<float>* desc) override {
    use();
    const CudaTensor& f = dev(feature_map);
    const int c = f.c, h = f.h, w = f.w, total = kpts.n(), K = p.kernel, M = p.positions;
    const int dim = p.agg_w->shape[2];
    if (p.offset0_w->shape[1] != c || p.agg_w->shape[1] != c || p.sf_w->shape[0] != c)
      throw std::runtime_error("describe: shape mismatch");
    const float max_offset = static_cast<float>(std::max(h, w)) / 4.0f;
    desc->assign(static_cast<size_t>(total) * dim, 0.0f);
    if (total == 0) return;
    // Direct CHW pyramid sampling: no full-image CHW->HWC transpose!
    const bool lazy = f.pyramid && f.pyramid->normalized && c <= kMaxPyramidC;
    const PyramidArgs args = lazy ? f.pyramid_args() : PyramidArgs();
    const bool chw32 = lazy && args.c[0] == 32 && args.c[1] == 32 && args.c[2] == 32 && args.c[3] == 32;
    const InnerConv<R> in = chw32 && M == 16 ? inner(f) : InnerConv<R>();
    const R* p0 = lazy && !in.x ? part(f, 0) : nullptr;
    const R* p1 = lazy ? part(f, 1) : nullptr;
    const R* p2 = lazy ? part(f, 2) : nullptr;
    const R* p3 = lazy ? part(f, 3) : nullptr;
    const R* stored = lazy ? nullptr : f.as<R>();
    const int m2 = 2 * M;
    const float *off0_w = param_f32(*p.offset0_w), *off0_gemm = param_sddh_off0(*p.offset0_w),
                *off0_b = param_f32(*p.offset0_b), *off1_w = param_f32(*p.offset1_w),
                *off1_b = param_f32(*p.offset1_b), *sf_w = param_tiled_f32(*p.sf_w, 1), *agg_w = param_f32(*p.agg_w);

    auto run_gemm_selu = [&](const float* A, const float* B, const float* bias, int Gm, int Gn, int Gk, float* C) {
      const long long blks64 = static_cast<long long>((Gn + 63) / 64) * ((Gm + 63) / 64);
      if (Gn >= 64 && blks64 >= 64)
        launch_grid(k_sddh_gemm64<R, true>, dim3((Gn + 63) / 64, (Gm + 63) / 64), dim3(16, 16), A, B, bias, Gm, Gn, Gk, C);
      else
        launch_grid(k_sddh_gemm32<R, true>, dim3((Gn + 31) / 32, (Gm + 31) / 32), dim3(16, 8), A, B, bias, Gm, Gn, Gk, C);
    };
    auto run_gemm_none = [&](const float* A, const float* B, int Gm, int Gn, int Gk, float* C) {
      const long long blks64 = static_cast<long long>((Gn + 63) / 64) * ((Gm + 63) / 64);
      if (Gn >= 64 && blks64 >= 64)
        launch_grid(k_sddh_gemm64<R, false>, dim3((Gn + 63) / 64, (Gm + 63) / 64), dim3(16, 16), A, B, nullptr, Gm, Gn, Gk, C);
      else
        launch_grid(k_sddh_gemm32<R, false>, dim3((Gn + 31) / 32, (Gm + 31) / 32), dim3(16, 8), A, B, nullptr, Gm, Gn, Gk, C);
    };

    // In chunks, so the per-keypoint work buffers (M*C floats each) stay small for any keypoint count.
    const int chunk = 8192;
    for (int begin = 0; begin < total; begin += chunk) {
      const int n = std::min(chunk, total - begin);
      const size_t samples = static_cast<size_t>(n) * M * c;
      Buffer<float> xy(pool_, 2 * static_cast<size_t>(n)), o0(pool_, static_cast<size_t>(n) * m2),
          o1(pool_, static_cast<size_t>(n) * m2), sampled(pool_, samples), feat(pool_, samples),
          d(pool_, static_cast<size_t>(n) * dim);
      xy.upload(kpts.xy_norm.data() + 2 * static_cast<size_t>(begin), xy.size());
      g_profile.tag("describe offsets");
      if (lazy) {
        Buffer<float> patch(pool_, static_cast<size_t>(n) * K * K * c);
        g_profile.tag("describe patch");
        if (chw32)
          launch(k_sddh_patch_pyramid_chw32<R>, static_cast<long long>(n) * K * K * 32, p0, in, p1, p2, p3, args, h,
                 w, xy.get(), n, K, patch.get());
        else
          launch(k_sddh_patch_pyramid_chw<R>, static_cast<long long>(n) * K * K * 32, p0, p1, p2, p3, args, h, w,
                 xy.get(), n, K, patch.get());
        g_profile.tag("describe offsets");
        run_gemm_selu(patch.get(), off0_gemm, off0_b, n, m2, K * K * c, o0.get());
      } else {
        launch(k_sddh_offset0<R>, static_cast<long long>(n) * m2, stored, c, h, w, xy.get(), n, K, off0_w, off0_b, m2,
               o0.get());
      }
      launch(k_sddh_offset1, static_cast<long long>(n) * m2, o0.get(), n, m2, off1_w, off1_b, max_offset, o1.get());
      g_profile.tag("describe sample");
      if (chw32 && M == 16)
        launch_grid(k_sddh_sample_pyramid_m16<R>, dim3(n), dim3(256), p0, in, p1, p2, p3, args, h, w, xy.get(), o1.get(),
                    n, sampled.get());
      else if (chw32)
        launch(k_sddh_sample_pyramid_chw32<R>, static_cast<long long>(n) * M * 32, p0, p1, p2, p3, args, h, w, xy.get(),
               o1.get(), n, M, sampled.get());
      else if (lazy)
        launch(k_sddh_sample_pyramid_warp<R>, static_cast<long long>(n) * M * 32, p0, p1, p2, p3, args, h, w, xy.get(),
               o1.get(), n, M, sampled.get());
      else
        launch(k_sddh_sample<R>, static_cast<long long>(n) * M, stored, c, h, w, xy.get(), o1.get(), n, M, sampled.get());
      g_profile.tag("describe sf");
      run_gemm_selu(sampled.get(), sf_w, nullptr, n * M, c, c, feat.get());
      g_profile.tag("describe aggregate");
      run_gemm_none(feat.get(), agg_w, n, dim, M * c, d.get());
      g_profile.tag("describe normalize");
      launch(k_normalize_rows_warp, static_cast<long long>(n) * 32, d.get(), n, nullptr, dim);
      d.download(desc->data() + static_cast<size_t>(begin) * dim, d.size());
    }
  }

 private:
  // The current device is per host thread; select ours on entry to every operation.
  void use() const { JKP_CUDA_CHECK(cudaSetDevice(pool_->device())); }

  template <typename... Args>
  void launch_grid(void (*kernel)(Args...), dim3 grid, dim3 block, typename Identity<Args>::type... args) const {
    launch_grid_s(pool_->stream(), kernel, grid, block, args...);
  }
  template <typename... Args>
  void launch(void (*kernel)(Args...), long long n, typename Identity<Args>::type... args) const {
    launch_s(pool_->stream(), kernel, n, args...);
  }

  // A tensor in the storage type.
  CudaPtr make(int c, int h, int w) { return std::make_shared<CudaTensor>(pool_, c, h, w, kHalf); }

  // A convolution (two for Pair) to be run by whoever reads its result first. Params outlive the backend.
  CudaPtr defer(Deferred::Kind kind, const CudaPtr& x, const Param& w1, const Param* b1, Act act1,
                const Param* w2 = nullptr, const Param* b2 = nullptr) {
    auto d = std::make_shared<Deferred>();
    d->kind = kind, d->x = x, d->w1 = &w1, d->b1 = b1, d->act1 = act1, d->w2 = w2, d->b2 = b2;
    const Deferred* p = d.get();  // not a shared_ptr: the function is a member of *d
    if (kind == Deferred::Pair)
      d->compute = [this, p] { return conv_pair(*p->x, *p->w1, p->b1, p->act1, *p->w2, p->b2, nullptr, nullptr, Act::None); };
    else
      d->compute = [this, p] {
        return std::static_pointer_cast<CudaTensor>(conv2d_impl<false>(p->x, *p->w1, p->b1, nullptr, p->act1));
      };
    return std::make_shared<CudaTensor>(pool_, (w2 ? *w2 : w1).shape[0], x->h, x->w, kHalf, d);
  }

  // Part 0 of a pyramid when it is a deferred 1x1 convolution at full resolution; x = null otherwise.
  InnerConv<R> inner(const CudaTensor& x) {
    InnerConv<R> in;
    const CudaTensor& p = *x.pyramid->parts[0];
    if (!p.deferred || p.deferred->kind != Deferred::Conv1x1 || x.pyramid->scales[0] != 1 || p.c != kInnerC) return in;
    const Deferred& d = *p.deferred;
    in.x = d.x->template as<R>(), in.w = param_tiled(*d.w1, kInnerC), in.b = d.b1 ? param(*d.b1) : nullptr;
    in.c = d.x->c, in.act = act_id(d.act1);
    return in;
  }

  // Output channels per thread for the tiled kernels (instantiated for 4, 8, 12 and 16).
  static int tile(int cout) {
    static const int forced = [] {
      const char* env = std::getenv("JKP_CUDA_TILE");  // tuning aid
      return env ? std::atoi(env) : 0;
    }();
    if (forced == 4 || forced == 8 || forced == 12 || forced == 16) return forced;
    return cout <= 4 ? 4 : cout <= 8 ? 8 : cout == 12 ? 12 : 16;
  }

  // Part i of a pyramid tensor, or part 0 for an unused slot (its channel count is 0).
  static const R* part(const CudaTensor& x, size_t i) {
    const auto& parts = x.pyramid->parts;
    return parts[i < parts.size() ? i : 0]->template as<R>();
  }

  // Computes and stores the values of a pyramid tensor (the eager form of upsample_concat and
  // l2_normalize_crop).
  static void store_pyramid(const CudaTensor& t, void* dst) {
    const Pyramid& p = *t.pyramid;
    cudaStream_t s = t.pool->stream();
    int channels = 0;
    for (const auto& x : p.parts) channels += x->c;
    const size_t plane = static_cast<size_t>(p.height) * p.width;
    std::unique_ptr<Buffer<R>> full;  // the concatenation, when it is not the result itself
    R* cat = static_cast<R*>(dst);
    if (p.normalized) {
      full = std::make_unique<Buffer<R>>(t.pool, channels * plane);
      cat = full->get();
    }
    size_t pos = 0;
    for (size_t i = 0; i < p.parts.size(); ++i) {
      const CudaTensor& x = *p.parts[i];
      const size_t values = x.c * plane;
      if (p.scales[i] == 1) {
        if (values)
          JKP_CUDA_CHECK(cudaMemcpyAsync(cat + pos, x.template as<R>(), values * sizeof(R), cudaMemcpyDeviceToDevice, s));
      } else {
        g_profile.tag("upsample%d c%d -> %dx%d", p.scales[i], x.c, p.width, p.height);
        launch_s(s, k_upsample<R>, count(static_cast<long long>(values)), x.template as<R>(), x.c, x.h, x.w, p.height,
                 p.width, upsample_ratio(x.w, p.width), upsample_ratio(x.h, p.height), cat + pos);
      }
      pos += values;
    }
    g_profile.tag("l2_normalize_crop c%d %dx%d", t.c, t.w, t.h);
    if (p.normalized)
      launch_s(s, k_l2_normalize_crop<R>, t.w * t.h, cat, t.c, p.height, p.width, p.left, p.top, t.h, t.w,
               static_cast<R*>(dst));
    // `full` returns to the pool here; the kernel that reads it was launched before any later one can reuse it.
  }

  // Device copies of weight tensors, uploaded on first use. Weights outlive the backend (see jkp_ctx).
  template <typename T>
  const T* upload(const std::vector<T>& host) {
    T* d = nullptr;
    JKP_CUDA_CHECK(cudaMalloc(&d, std::max<size_t>(host.size(), 1) * sizeof(T)));
    params_owned_.push_back(d);
    if (!host.empty()) {
      JKP_CUDA_CHECK(cudaMemcpyAsync(d, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice, pool_->stream()));
      pool_->sync();
    }
    return d;
  }
  template <typename T>
  const T* cached(std::map<std::pair<const float*, int>, const void*>& cache, const Param& p, int tile) {
    const auto key = std::make_pair(p.data, tile);
    auto it = cache.find(key);
    if (it != cache.end()) return static_cast<const T*>(it->second);
    std::vector<T> host;
    if (tile == 0) {  // as stored: [cout][...]
      host.resize(p.size());
      for (size_t i = 0; i < p.size(); ++i) encode(p.data[i], &host[i]);
    } else {  // tap-major, cout padded with zeros to a multiple of `tile` (see k_conv2d_tile)
      const size_t cout = static_cast<size_t>(p.shape[0]), taps = cout ? p.size() / cout : 0;
      const size_t cpad = (cout + tile - 1) / tile * tile;
      host.resize(taps * cpad);
      for (size_t i = 0; i < host.size(); ++i) encode(0.0f, &host[i]);
      for (size_t oc = 0; oc < cout; ++oc)
        for (size_t t = 0; t < taps; ++t) encode(p.data[oc * taps + t], &host[t * cpad + oc]);
    }
    const T* d = upload(host);
    cache[key] = d;
    return d;
  }
  // Packs SDDH offset0_w [m2, C, K, K] into [K*K*C, m2] float32 row-major (q outer, ch inner) for GEMM.
  const float* param_sddh_off0(const Param& p) {
    const auto key = std::make_pair(p.data, -1);
    auto it = params_f32_.find(key);
    if (it != params_f32_.end()) return static_cast<const float*>(it->second);
    const size_t m2 = static_cast<size_t>(p.shape[0]), c = static_cast<size_t>(p.shape[1]);
    const size_t kk = static_cast<size_t>(p.shape[2]) * p.shape[3];
    std::vector<float> host(kk * c * m2);
    for (size_t j = 0; j < m2; ++j)
      for (size_t ch = 0; ch < c; ++ch)
        for (size_t q = 0; q < kk; ++q) host[(q * c + ch) * m2 + j] = p.data[(j * c + ch) * kk + q];
    const float* d = upload(host);
    params_f32_[key] = d;
    return d;
  }
  // 3x3 weights [cout, cin, 3, 3] for k_conv3x3_wino: G w G^T, [cin][16][cout padded to 32].
  const float* param_wino(const Param& p) {
    const auto key = std::make_pair(p.data, -4);
    auto it = params_f32_.find(key);
    if (it != params_f32_.end()) return static_cast<const float*>(it->second);
    const size_t cout = static_cast<size_t>(p.shape[0]), cin = static_cast<size_t>(p.shape[1]);
    const size_t cpad = (cout + 31) / 32 * 32;
    static const double g[4][3] = {{1, 0, 0}, {0.5, 0.5, 0.5}, {0.5, -0.5, 0.5}, {0, 0, 1}};
    std::vector<float> host(cin * 16 * cpad, 0.0f);
    for (size_t oc = 0; oc < cout; ++oc)
      for (size_t ic = 0; ic < cin; ++ic) {
        const float* k = p.data + (oc * cin + ic) * 9;
        for (int u = 0; u < 4; ++u)
          for (int v = 0; v < 4; ++v) {
            double sum = 0;
            for (int i = 0; i < 3; ++i)
              for (int j = 0; j < 3; ++j) sum += g[u][i] * k[i * 3 + j] * g[v][j];
            host[(ic * 16 + u * 4 + v) * cpad + oc] = static_cast<float>(sum);
          }
      }
    const float* d = upload(host);
    params_f32_[key] = d;
    return d;
  }

  // The 3x3 weights of input channels [base, base + c) as a 1x1 convolution to 9 * cout maps, map oc * 9 + tap;
  // tap-major for the 1x1 kernels with 8 channels per thread.
  const R* param_taps(const Param& p, int base, int c) {
    const auto key = std::make_pair(p.data + base, -5);
    auto it = params_.find(key);
    if (it != params_.end()) return static_cast<const R*>(it->second);
    const size_t maps = 9 * static_cast<size_t>(p.shape[0]), cin = static_cast<size_t>(p.shape[1]);
    const size_t mpad = (maps + 7) / 8 * 8;
    std::vector<R> host(static_cast<size_t>(c) * mpad);
    for (R& v : host) encode(0.0f, &v);
    for (size_t ic = 0; ic < static_cast<size_t>(c); ++ic)
      for (size_t m = 0; m < maps; ++m) encode(p.data[(m / 9 * cin + base + ic) * 9 + m % 9], &host[ic * mpad + m]);
    const R* d = upload(host);
    params_[key] = d;
    return d;
  }

  bool has_mma() const { return cc_major_ > 7 || (cc_major_ == 7 && cc_minor_ >= 5); }

  // Packs FP16 weights for k_conv1x1_mma / deform_sum: [k_blocks][oc_blocks][2 (k_hi)][16 (loc)][4 (k_lo)] uint32_t.
  const uint32_t* param_mma_1x1(const Param& p) {
    const auto key = std::make_pair(p.data, -1);
    auto it = params_.find(key);
    if (it != params_.end()) return static_cast<const uint32_t*>(it->second);
    const size_t cout = static_cast<size_t>(p.shape[0]), taps = cout ? p.size() / cout : 0;
    const size_t k_blocks = (taps + 15) / 16, oc_blocks = (cout + 15) / 16;
    std::vector<uint32_t> host(k_blocks * oc_blocks * 128, 0u);
    for (size_t kb = 0; kb < k_blocks; ++kb)
      for (size_t ob = 0; ob < oc_blocks; ++ob) {
        uint32_t* dst = &host[(kb * oc_blocks + ob) * 128];
        for (size_t k_hi = 0; k_hi < 2; ++k_hi)
          for (size_t loc = 0; loc < 16; ++loc) {
            const size_t oc = ob * 16 + loc;
            if (oc >= cout) continue;
            for (size_t k_lo = 0; k_lo < 4; ++k_lo) {
              const size_t k0 = kb * 16 + k_hi * 8 + k_lo * 2, k1 = k0 + 1;
              const uint16_t h0 = k0 < taps ? float_to_half(p.data[oc * taps + k0]) : 0u;
              const uint16_t h1 = k1 < taps ? float_to_half(p.data[oc * taps + k1]) : 0u;
              dst[(k_hi * 16 + loc) * 4 + k_lo] = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
            }
          }
      }
    const uint32_t* d = upload(host);
    params_[key] = d;
    return d;
  }

  // Packs FP16 3x3 weights [cout, cin, 3, 3] for k_conv3x3_mma / k_conv3x3_s2_mma:
  // [ic_blocks][9][oc_blocks][2 (k_hi)][16 (loc)][4 (k_lo)] uint32_t.
  const uint32_t* param_mma_3x3(const Param& p) {
    const auto key = std::make_pair(p.data, -3);
    auto it = params_.find(key);
    if (it != params_.end()) return static_cast<const uint32_t*>(it->second);
    const size_t cout = static_cast<size_t>(p.shape[0]), cin = static_cast<size_t>(p.shape[1]);
    const size_t ic_blocks = (cin + 15) / 16, oc_blocks = (cout + 15) / 16;
    std::vector<uint32_t> host(ic_blocks * 9 * oc_blocks * 128, 0u);
    for (size_t ib = 0; ib < ic_blocks; ++ib)
      for (size_t tap = 0; tap < 9; ++tap)
        for (size_t ob = 0; ob < oc_blocks; ++ob) {
          uint32_t* dst = &host[((ib * 9 + tap) * oc_blocks + ob) * 128];
          for (size_t k_hi = 0; k_hi < 2; ++k_hi)
            for (size_t loc = 0; loc < 16; ++loc) {
              const size_t oc = ob * 16 + loc;
              if (oc >= cout) continue;
              for (size_t k_lo = 0; k_lo < 4; ++k_lo) {
                const size_t c0 = ib * 16 + k_hi * 8 + k_lo * 2, c1 = c0 + 1;
                const uint16_t h0 = c0 < cin ? float_to_half(p.data[(oc * cin + c0) * 9 + tap]) : 0u;
                const uint16_t h1 = c1 < cin ? float_to_half(p.data[(oc * cin + c1) * 9 + tap]) : 0u;
                dst[(k_hi * 16 + loc) * 4 + k_lo] = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
              }
            }
        }
    const uint32_t* d = upload(host);
    params_[key] = d;
    return d;
  }

  // In the storage type / always float (descriptor head).
  const R* param(const Param& p) { return cached<R>(params_, p, 0); }
  const R* param_tiled(const Param& p, int tile) { return cached<R>(params_, p, tile); }
  const float* param_f32(const Param& p) { return cached<float>(params_f32_, p, 0); }
  const float* param_tiled_f32(const Param& p, int tile) { return cached<float>(params_f32_, p, tile); }

  int cc_major_ = 0;
  int cc_minor_ = 0;
  PoolPtr pool_;
  std::map<std::pair<const float*, int>, const void*> params_, params_f32_;
  std::vector<void*> params_owned_;
};

}  // namespace

std::unique_ptr<Ops> make_cuda_ops(int device, Precision precision) {
  if (precision == Precision::Fp16) return std::make_unique<CudaOps<__half>>(device);
  return std::make_unique<CudaOps<float>>(device);
}

}  // namespace jkp
