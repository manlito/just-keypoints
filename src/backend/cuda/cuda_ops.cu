// CUDA backend: hand-written kernels, CHW layout, same graph as the CPU backend.
//
// FP32 (the default) keeps the float32 operation order of src/backend/cpu/cpu_ops.cpp, and the file is
// compiled with --fmad=false, so the only source of difference from the CPU backend is the exp()
// implementation (SELU, sigmoid, soft-argmax).
//
// Precision: every kernel that touches a feature map is a template on its storage type R, float or
// __half. In FP16 mode feature maps and the weights of the dense network are stored as __half and
// converted to float when read; arithmetic is float32 in both modes (FP16 mode uses a fused multiply-add
// in the convolutions). The score map (the output of the sigmoid convolution) stays float so that scores
// do not tie, and so do keypoint selection and the descriptor head's own weights and buffers.
//
// Speed (PLAN.md phase 3):
// - Convolutions compute T output channels per thread, with weights stored tap-major so that the T
//   weights of a tap are adjacent. Each output accumulates in the same order as before.
// - The 128-channel full-resolution tensor of ALIKED (upsample_concat, then l2_normalize_crop) is a lazy
//   "pyramid": the 1x1 convolution of the score head and the descriptor head compute its values from
//   the four small maps where they need them. It is stored only if something else asks for its values
//   (Tensor::read in the tests, any other operation). Stored or not, FP32 results are the same.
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
#include <mma.h>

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

// acc + w * v. FP32 keeps the two roundings of the CPU backend (the file is compiled with --fmad=false);
// FP16 mode is not tied to the CPU backend's rounding and uses a fused multiply-add.
template <typename R>
__device__ __forceinline__ float mac(float acc, float w, float v) {
  return sizeof(R) == sizeof(float) ? acc + w * v : fmaf(w, v, acc);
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
__global__ void k_image(const uint8_t* src, int stride, int channels, int w, int h, R* dst) {
  int i = thread_index(), hw = h * w;
  if (i >= 3 * hw) return;
  int c = i / hw, y = (i % hw) / w, x = i % w;
  int src_c = channels == 1 ? 0 : c;
  st(dst + i, static_cast<float>(src[static_cast<size_t>(y) * stride + x * channels + src_c]) / 255.0f);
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
// Precomputes spatial offsets once outside the ic loop; preserves exact (ic, ky, kx) accumulation order.
template <typename R, typename O, int T, bool Reflect>
__global__ void k_conv3x3_smem(const R* __restrict__ x, const R* __restrict__ weight, const R* __restrict__ bias,
                               int cin, int cout, int h, int w, int act, O* __restrict__ out) {
  constexpr int kTileW = 64, kTileH = 8, kIcTile = 4;
  __shared__ float s_in[kIcTile][kTileH + 2][kTileW + 2];
  __shared__ float s_w[kIcTile][9][T];

  const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 32 + tx;
  const int ob = blockIdx.z, oc0 = ob * T;
  const int blocks_oc = (cout + T - 1) / T;
  const int bx0 = blockIdx.x * kTileW, by0 = blockIdx.y * kTileH;
  const size_t hw = static_cast<size_t>(h) * w;

  // Precompute spatial offsets for the 10x66 = 660 tile elements once outside the ic loop.
  int l_off[6];
  bool l_ok[6];
  #pragma unroll
  for (int k = 0; k < 6; ++k) {
    const int idx = tid + k * 128;
    if (idx < (kTileH + 2) * (kTileW + 2)) {
      const int ly = idx / (kTileW + 2), lx = idx - ly * (kTileW + 2);
      const int ry = by0 + ly - 1, rx = bx0 + lx - 1;
      if constexpr (Reflect) {
        l_off[k] = mirror(ry, h) * w + mirror(rx, w);
        l_ok[k] = true;
      } else {
        const bool ok = ry >= 0 && ry < h && rx >= 0 && rx < w;
        l_ok[k] = ok;
        l_off[k] = ok ? (ry * w + rx) : 0;
      }
    } else {
      l_off[k] = 0;
      l_ok[k] = false;
    }
  }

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
    for (int ic = 0; ic < ic_cnt; ++ic) {
      const R* plane = x + static_cast<size_t>(ic0 + ic) * hw;
      float* dst = &s_in[ic][0][0];
      #pragma unroll
      for (int k = 0; k < 6; ++k) {
        const int idx = tid + k * 128;
        if (idx < (kTileH + 2) * (kTileW + 2)) dst[idx] = l_ok[k] ? ld(plane[l_off[k]]) : 0.0f;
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
          const float* wp = s_w[ic][ky * 3 + kx];
          #pragma unroll
          for (int t = 0; t < T; ++t) {
            const float wt = wp[t];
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

// 2D shared-weight + 2-pixel register-tiled 1x1 convolution / deform sum.
// Block: 256 threads; tile: 512 pixels, T output channels per thread.
template <typename R, typename O, int T>
__global__ void k_conv1x1_smem(const R* __restrict__ x, const R* __restrict__ weight, const R* __restrict__ bias,
                               int taps, int cout, int hw, int act, O* __restrict__ out) {
  constexpr int kKTile = 32;
  __shared__ float s_w[kKTile][T];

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
      const float* wp = s_w[k];
      #pragma unroll
      for (int t = 0; t < T; ++t) {
        const float wt = wp[t];
        acc0[t] = mac<R>(acc0[t], wt, v0);
        acc1[t] = mac<R>(acc1[t], wt, v1);
      }
    }
    __syncthreads();
  }

  if (v0_ok) {
    #pragma unroll
    for (int t = 0; t < T; ++t)
      if (oc0 + t < cout) st(out + static_cast<size_t>(oc0 + t) * hw + pix0, activate(acc0[t], act));
  }
  if (v1_ok) {
    #pragma unroll
    for (int t = 0; t < T; ++t)
      if (oc0 + t < cout) st(out + static_cast<size_t>(oc0 + t) * hw + pix1, activate(acc1[t], act));
  }
}

// Turing+ (sm_70+) Tensor Core WMMA FP16->FP32 3x3 convolution (zero-pad or reflect-pad).
// Block: 128 threads (4 warps); spatial tile: 32 x 4 = 128 pixels (2 x 64); channel tile: BM = 16 or 32.
// Uses existing param_tiled(weight, 16) layout: w[(tap * blocks16 + ob16) * 16 + oc].
template <int BM, bool Reflect>
__global__ void k_conv3x3_wmma(const __half* __restrict__ x, const __half* __restrict__ weight,
                               const __half* __restrict__ bias, int cin, int cout, int h, int w, int act,
                               __half* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  using namespace nvcuda::wmma;
  constexpr int kTileW = 32, kTileH = 4, kSmemW = 36;  // 34 padded to 36
  constexpr int kWarpsM = BM / 16;                     // 1 or 2
  __shared__ __half s_in[16][kTileH + 2][kSmemW];      // 6.75 KB
  __shared__ __half s_a[16][BM];                       // 0.5-1 KB (col-major M x K: s_a[k][m])
  __shared__ __half s_b[16][128];                      // 4 KB (row-major K x N: s_b[k][n])
  __shared__ float s_c[BM][64];                        // 4-8 KB (reused for 2 halves of 64 pixels)

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int bx0 = blockIdx.x * kTileW, by0 = blockIdx.y * kTileH;
  const int oc0 = blockIdx.z * BM;
  const int blocks16 = (cout + 15) / 16;
  const size_t hw = static_cast<size_t>(h) * w;

  fragment<accumulator, 16, 16, 16, float> c_frag0[kWarpsM], c_frag1[kWarpsM];
  #pragma unroll
  for (int m = 0; m < kWarpsM; ++m) {
    fill_fragment(c_frag0[m], 0.0f);
    fill_fragment(c_frag1[m], 0.0f);
  }

  for (int ic0 = 0; ic0 < cin; ic0 += 16) {
    const int ic_cnt = min(16, cin - ic0);
    // Load [16][6][34] halo tile into s_in.
    for (int idx = tid; idx < 16 * (kTileH + 2) * 34; idx += 128) {
      const int lx = idx % 34, rem = idx / 34, ly = rem % (kTileH + 2), ic = rem / (kTileH + 2);
      __half val = __float2half(0.0f);
      if (ic < ic_cnt) {
        int sy = by0 + ly - 1, sx = bx0 + lx - 1;
        if constexpr (Reflect) {
          sy = mirror(sy, h);
          sx = mirror(sx, w);
          val = x[static_cast<size_t>(ic0 + ic) * hw + static_cast<size_t>(sy) * w + sx];
        } else if (sy >= 0 && sy < h && sx >= 0 && sx < w) {
          val = x[static_cast<size_t>(ic0 + ic) * hw + static_cast<size_t>(sy) * w + sx];
        }
      }
      s_in[ic][ly][lx] = val;
    }
    __syncthreads();

    #pragma unroll
    for (int ky = 0; ky < 3; ++ky) {
      #pragma unroll
      for (int kx = 0; kx < 3; ++kx) {
        const int tap_off = ky * 3 + kx;
        // Pack s_b[16][128] from s_in (n = ty * 32 + tx, ty in 0..3).
        for (int idx = tid; idx < 16 * 128; idx += 128) {
          const int n = idx & 127, ic = idx >> 7;
          const int ty = n >> 5, tx = n & 31;
          s_b[ic][n] = s_in[ic][ty + ky][tx + kx];
        }
        // Load s_a[16][BM] from param_tiled(weight, 16).
        for (int idx = tid; idx < 16 * BM; idx += 128) {
          const int m = idx % BM, ic = idx / BM;
          const int ob16 = (oc0 + m) >> 4, loc = m & 15;
          __half wv = __float2half(0.0f);
          if (ic < ic_cnt && ob16 < blocks16)
            wv = weight[(static_cast<size_t>((ic0 + ic) * 9 + tap_off) * blocks16 + ob16) * 16 + loc];
          s_a[ic][m] = wv;
        }
        __syncthreads();

        fragment<matrix_b, 16, 16, 16, __half, row_major> b_frag0, b_frag1;
        load_matrix_sync(b_frag0, &s_b[0][warp_id * 16], 128);
        load_matrix_sync(b_frag1, &s_b[0][64 + warp_id * 16], 128);
        #pragma unroll
        for (int m = 0; m < kWarpsM; ++m) {
          fragment<matrix_a, 16, 16, 16, __half, col_major> a_frag;
          load_matrix_sync(a_frag, &s_a[0][m * 16], BM);
          mma_sync(c_frag0[m], a_frag, b_frag0, c_frag0[m]);
          mma_sync(c_frag1[m], a_frag, b_frag1, c_frag1[m]);
        }
        __syncthreads();
      }
    }
  }

  // Store first 64 pixels (ty = 0, 1).
  #pragma unroll
  for (int m = 0; m < kWarpsM; ++m) store_matrix_sync(&s_c[m * 16][warp_id * 16], c_frag0[m], 64, mem_row_major);
  __syncthreads();
  for (int idx = tid; idx < BM * 64; idx += 128) {
    const int n = idx & 63, m = idx >> 6;
    const int oc = oc0 + m;
    if (oc >= cout) continue;
    const int y = by0 + (n >> 5), xo = bx0 + (n & 31);
    if (y < h && xo < w) {
      float v = s_c[m][n] + (bias ? ld(bias[oc]) : 0.0f);
      out[static_cast<size_t>(oc) * hw + static_cast<size_t>(y) * w + xo] = __float2half(activate(v, act));
    }
  }
  __syncthreads();
  // Store second 64 pixels (ty = 2, 3).
  #pragma unroll
  for (int m = 0; m < kWarpsM; ++m) store_matrix_sync(&s_c[m * 16][warp_id * 16], c_frag1[m], 64, mem_row_major);
  __syncthreads();
  for (int idx = tid; idx < BM * 64; idx += 128) {
    const int n = idx & 63, m = idx >> 6;
    const int oc = oc0 + m;
    if (oc >= cout) continue;
    const int y = by0 + 2 + (n >> 5), xo = bx0 + (n & 31);
    if (y < h && xo < w) {
      float v = s_c[m][n] + (bias ? ld(bias[oc]) : 0.0f);
      out[static_cast<size_t>(oc) * hw + static_cast<size_t>(y) * w + xo] = __float2half(activate(v, act));
    }
  }
#endif
}

// Turing+ (sm_70+) Tensor Core WMMA FP16->FP32 1x1 conv / deform_sum: C[cout, hw] = W * X[taps, hw].
// Uses param_tiled(weight, 16). Block: 128 threads (4 warps), tile: BM(16 or 32) x 64 pixels.
template <int BM>
__global__ void k_conv1x1_wmma(const __half* __restrict__ x, const __half* __restrict__ weight,
                               const __half* __restrict__ bias, int taps, int cout, int hw, int act,
                               __half* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  using namespace nvcuda::wmma;
  constexpr int kWarpsM = BM / 16;
  __shared__ __half s_a[16][BM];
  __shared__ __half s_b[16][64];
  __shared__ float s_c[BM][64];

  const int tid = threadIdx.x, warp_id = tid >> 5;
  const int pix0 = blockIdx.x * 64, oc0 = blockIdx.y * BM;
  const int blocks16 = (cout + 15) / 16;

  fragment<accumulator, 16, 16, 16, float> c_frag[kWarpsM];
  #pragma unroll
  for (int m = 0; m < kWarpsM; ++m) fill_fragment(c_frag[m], 0.0f);

  for (int k0 = 0; k0 < taps; k0 += 16) {
    const int k_cnt = min(16, taps - k0);
    for (int idx = tid; idx < 16 * 64; idx += 128) {
      const int n = idx & 63, k = idx >> 6;
      const int pix = pix0 + n;
      s_b[k][n] = (k < k_cnt && pix < hw) ? x[static_cast<size_t>(k0 + k) * hw + pix] : __float2half(0.0f);
    }
    for (int idx = tid; idx < 16 * BM; idx += 128) {
      const int m = idx % BM, k = idx / BM;
      const int ob16 = (oc0 + m) >> 4, loc = m & 15;
      s_a[k][m] = (k < k_cnt && ob16 < blocks16)
                      ? weight[(static_cast<size_t>(k0 + k) * blocks16 + ob16) * 16 + loc]
                      : __float2half(0.0f);
    }
    __syncthreads();

    fragment<matrix_b, 16, 16, 16, __half, row_major> b_frag;
    load_matrix_sync(b_frag, &s_b[0][warp_id * 16], 64);
    #pragma unroll
    for (int m = 0; m < kWarpsM; ++m) {
      fragment<matrix_a, 16, 16, 16, __half, col_major> a_frag;
      load_matrix_sync(a_frag, &s_a[0][m * 16], BM);
      mma_sync(c_frag[m], a_frag, b_frag, c_frag[m]);
    }
    __syncthreads();
  }

  #pragma unroll
  for (int m = 0; m < kWarpsM; ++m) store_matrix_sync(&s_c[m * 16][warp_id * 16], c_frag[m], 64, mem_row_major);
  __syncthreads();

  for (int idx = tid; idx < BM * 64; idx += 128) {
    const int n = idx & 63, m = idx >> 6;
    const int oc = oc0 + m, pix = pix0 + n;
    if (oc < cout && pix < hw) {
      float v = s_c[m][n] + (bias ? ld(bias[oc]) : 0.0f);
      out[static_cast<size_t>(oc) * hw + pix] = __float2half(activate(v, act));
    }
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
__global__ void k_add(const R* a, const R* b, int n, int act, R* out) {
  int i = thread_index();
  if (i >= n) return;
  st(out + i, activate(ld(a[i]) + ld(b[i]), act));
}

template <typename R>
__global__ void k_avg_pool(const R* x, int c, int w, int oh, int ow, int k, R* out) {
  int i = thread_index(), ohw = oh * ow;
  if (i >= c * ohw) return;
  int ch = i / ohw, y = (i % ohw) / ow, xo = i % ow;
  const R* in = x + static_cast<size_t>(ch) * (oh * k) * w;
  float sum = 0;
  for (int j = 0; j < k; ++j)
    for (int q = 0; q < k; ++q) sum += ld(in[(y * k + j) * w + xo * k + q]);
  st(out + i, sum / static_cast<float>(k * k));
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
      const float* wp = s_w + (base + ch) * T;
      #pragma unroll
      for (int t = 0; t < T; ++t) {
        const float wt = wp[t];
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
    const float* wp = s_w + (base + ch) * T;
    #pragma unroll
    for (int t = 0; t < T; ++t) {
      const float wt = wp[t];
      acc0[t] = mac<R>(acc0[t], wt, v0);
      acc1[t] = mac<R>(acc1[t], wt, v1);
    }
  }
}

// 1x1 convolution on a pyramid with shared-memory weights and 2 horizontal pixels per thread.
// Block: 32 x 8 = 256 threads; tile: 64 x 8 pixels, ob = blockIdx.z.
template <typename R, typename O, int T>
__global__ void k_conv1x1_pyramid_smem(const R* __restrict__ p0, const R* __restrict__ p1, const R* __restrict__ p2,
                                       const R* __restrict__ p3, PyramidArgs a, const R* __restrict__ weight,
                                       const R* __restrict__ bias, int cout, int act, O* __restrict__ out) {
  __shared__ float s_w[kMaxPyramidC * T];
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

// mask = 1 where the score is the maximum of its window.
__global__ void k_nms_init(const float* s, const float* pooled, int n, float* mask) {
  int i = thread_index();
  if (i >= n) return;
  mask[i] = s[i] == pooled[i] ? 1.0f : 0.0f;
}

// Scores with everything near a current maximum (pooled_mask > 0) set to zero.
__global__ void k_nms_suppress(const float* s, const float* pooled_mask, int n, float* supp_scores) {
  int i = thread_index();
  if (i >= n) return;
  supp_scores[i] = pooled_mask[i] > 0 ? 0.0f : s[i];
}

// Adds the maxima of the suppressed scores to the mask.
__global__ void k_nms_update(const float* supp_scores, const float* pooled_supp, const float* pooled_mask, int n,
                             float* mask) {
  int i = thread_index();
  if (i >= n) return;
  bool suppressed = pooled_mask[i] > 0;
  if (supp_scores[i] == pooled_supp[i] && !suppressed) mask[i] = 1.0f;
}

// nms = score at maxima away from the border, zero elsewhere.
__global__ void k_nms_final(const float* s, const float* mask, int w, int h, int r, float* nms) {
  int i = thread_index();
  if (i >= w * h) return;
  int y = i / w, x = i % w;
  bool border = x < r || y < r || x >= w - r || y >= h - r;
  nms[i] = (mask[i] > 0 && !border) ? s[i] : 0.0f;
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

// Device-driven radix select: state[0]=prefix, state[1]=mask, state[2]=remaining, state[3]=above.
__global__ void k_radix_init(unsigned* __restrict__ state, unsigned best) {
  if (threadIdx.x == 0) {
    state[0] = 0u;
    state[1] = 0u;
    state[2] = best;
    state[3] = 0u;
  }
}

__global__ void k_histogram_dev(const float* __restrict__ v, int n, int shift, const unsigned* __restrict__ state,
                                unsigned* __restrict__ hist) {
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

__global__ void k_radix_step(const unsigned* __restrict__ hist, unsigned* __restrict__ state, int shift,
                             unsigned best) {
  __shared__ unsigned s_blk[256];
  const unsigned tid = threadIdx.x;
  const unsigned grp = 255u - tid;
  const unsigned b0 = grp * 256u;
  unsigned sum = 0u;
  for (unsigned k = 0u; k < 256u; ++k) sum += hist[b0 + k];
  s_blk[tid] = sum;
  __syncthreads();
  if (tid == 0u) {
    unsigned rem = state[2];
    unsigned g = 0u;
    while (g < 255u && s_blk[g] < rem) {
      rem -= s_blk[g];
      ++g;
    }
    const unsigned tgrp = 255u - g;
    const unsigned lo = tgrp * 256u;
    unsigned bin = lo + 255u;
    while (bin > lo && hist[bin] < rem) {
      rem -= hist[bin];
      --bin;
    }
    state[0] |= (bin << shift);
    state[1] |= (65535u << shift);
    state[2] = rem;
    state[3] = best - rem;
  }
}

__global__ void k_select_count_blk_dev(const float* __restrict__ v, int n, int mode, const unsigned* __restrict__ state,
                                       unsigned* __restrict__ counts) {
  const int b = blockIdx.x, tid = threadIdx.x;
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

// Rank sort of k indices by (value descending, index ascending). One thread per element counts the
// elements that come before it; the keys are distinct, so every rank is used exactly once.
__global__ void k_rank_sort(const float* v, const int* idx, int k, int* sorted) {
  int i = thread_index();
  if (i >= k) return;
  int id = idx[i];
  float vi = v[id];
  int rank = 0;
  for (int j = 0; j < k; ++j) {
    int jd = idx[j];
    float vj = v[jd];
    rank += (vj > vi || (vj == vi && jd < id)) ? 1 : 0;
  }
  sorted[rank] = id;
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
    const float* wp = weight + (static_cast<size_t>(ch) * blocks + ob) * T;
    #pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = mac<R>(acc[t], wp[t], v);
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

// Shared-memory tiled float32 GEMM: C[M][N] = A[M][K] * B[K][N] (row-major), optional SELU activation.
// Block: 16 x 16 = 256 threads; tile: 32 x 32 outputs (2x2 per thread), BK = 16.
// Used for SDDH sf ([n*M, C] * [C, C], Selu=true) and aggregate ([n, M*C] * [M*C, dim], Selu=false).
template <typename R, bool Selu>
__global__ void k_sddh_gemm(const float* __restrict__ A, const float* __restrict__ B, int M, int N, int K,
                            float* __restrict__ C) {
  __shared__ float sA[32][17];
  __shared__ float sB[16][33];

  const int tx = threadIdx.x, ty = threadIdx.y;  // 0..15, 0..15
  const int row0 = blockIdx.y * 32 + ty * 2;
  const int col0 = blockIdx.x * 32 + tx * 2;
  float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;

  for (int k0 = 0; k0 < K; k0 += 16) {
    // Load A[row0..row0+1][k0+tx] (each thread loads 2 elements).
    const int k_a = k0 + tx;
    sA[ty * 2][tx] = (row0 < M && k_a < K) ? A[static_cast<size_t>(row0) * K + k_a] : 0.0f;
    sA[ty * 2 + 1][tx] = (row0 + 1 < M && k_a < K) ? A[static_cast<size_t>(row0 + 1) * K + k_a] : 0.0f;
    // Load B[k0+ty][col0..col0+1] (each thread loads 2 elements).
    const int k_b = k0 + ty;
    sB[ty][tx * 2] = (k_b < K && col0 < N) ? B[static_cast<size_t>(k_b) * N + col0] : 0.0f;
    sB[ty][tx * 2 + 1] = (k_b < K && col0 + 1 < N) ? B[static_cast<size_t>(k_b) * N + col0 + 1] : 0.0f;
    __syncthreads();

    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      const float a0 = sA[ty * 2][k], a1 = sA[ty * 2 + 1][k];
      const float b0 = sB[k][tx * 2], b1 = sB[k][tx * 2 + 1];
      c00 = mac<R>(c00, a0, b0);
      c01 = mac<R>(c01, a0, b1);
      c10 = mac<R>(c10, a1, b0);
      c11 = mac<R>(c11, a1, b1);
    }
    __syncthreads();
  }

  if constexpr (Selu) {
    c00 = selu(c00), c01 = selu(c01), c10 = selu(c10), c11 = selu(c11);
  }
  if (row0 < M && col0 < N) C[static_cast<size_t>(row0) * N + col0] = c00;
  if (row0 < M && col0 + 1 < N) C[static_cast<size_t>(row0) * N + col0 + 1] = c01;
  if (row0 + 1 < M && col0 < N) C[static_cast<size_t>(row0 + 1) * N + col0] = c10;
  if (row0 + 1 < M && col0 + 1 < N) C[static_cast<size_t>(row0 + 1) * N + col0 + 1] = c11;
}

// Fast coalesced shared-memory transpose CHW [c, hw] -> HWC [hw, c] (32x32 tile).
template <typename R>
__global__ void k_chw_to_hwc(const R* __restrict__ src, int c, int hw, R* __restrict__ dst) {
  __shared__ R tile[32][33];
  const int tx = threadIdx.x, ty = threadIdx.y;  // 32 x 8 threads
  const int p0 = blockIdx.x * 32, c0 = blockIdx.y * 32;
  #pragma unroll
  for (int j = 0; j < 32; j += 8) {
    const int ch = c0 + ty + j, pix = p0 + tx;
    if (ch < c && pix < hw) tile[ty + j][tx] = src[static_cast<size_t>(ch) * hw + pix];
  }
  __syncthreads();
  #pragma unroll
  for (int j = 0; j < 32; j += 8) {
    const int pix = p0 + ty + j, ch = c0 + tx;
    if (pix < hw && ch < c) dst[static_cast<size_t>(pix) * c + ch] = tile[tx][ty + j];
  }
}

template <typename R>
__device__ __forceinline__ float part_value_hwc(const R* m_hwc, int c_p, int ch, const Taps& t) {
  if (t.direct) return ld(m_hwc[static_cast<size_t>(t.i00) * c_p + ch]);
  return t.h0 * (t.w0 * ld(m_hwc[static_cast<size_t>(t.i00) * c_p + ch]) +
                 t.w1 * ld(m_hwc[static_cast<size_t>(t.i01) * c_p + ch])) +
         t.h1 * (t.w0 * ld(m_hwc[static_cast<size_t>(t.i10) * c_p + ch]) +
                 t.w1 * ld(m_hwc[static_cast<size_t>(t.i11) * c_p + ch]));
}

// Zero-spill register-only warp kernel for the standard 4x32=128ch ALIKED pyramid (HWC parts).
template <typename R>
__global__ void k_sddh_patch_pyramid_hwc32(const R* __restrict__ p0, const R* __restrict__ p1,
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

  const int X = px + a.left, Y = py + a.top;
  const float v0 = part_value_hwc(p0, 32, lane, part_taps(a, 0, X, Y));
  const float v1 = part_value_hwc(p1, 32, lane, part_taps(a, 1, X, Y));
  const float v2 = part_value_hwc(p2, 32, lane, part_taps(a, 2, X, Y));
  const float v3 = part_value_hwc(p3, 32, lane, part_taps(a, 3, X, Y));
  float my_norm = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
  for (int s = 16; s > 0; s >>= 1) my_norm += __shfl_xor_sync(0xffffffffu, my_norm, s);
  const float norm = fmaxf(sqrtf(my_norm), 1e-12f);

  float* out = patch + static_cast<size_t>(t) * 128;
  out[lane] = v0 / norm;
  out[32 + lane] = v1 / norm;
  out[64 + lane] = v2 / norm;
  out[96 + lane] = v3 / norm;
}

template <typename R>
__global__ void k_sddh_sample_pyramid_hwc32(const R* __restrict__ p0, const R* __restrict__ p1,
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
    const float v0 = part_value_hwc(p0, 32, lane, part_taps(a, 0, X, Y));
    const float v1 = part_value_hwc(p1, 32, lane, part_taps(a, 1, X, Y));
    const float v2 = part_value_hwc(p2, 32, lane, part_taps(a, 2, X, Y));
    const float v3 = part_value_hwc(p3, 32, lane, part_taps(a, 3, X, Y));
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

// Warp-parallel normalized KxK patch on HWC-transposed pyramid parts: 1 warp per (keypoint, patch pixel).
// 100% coalesced reads from HWC parts + pure FP32 warp reduction + 100% coalesced writes!
template <typename R>
__global__ void k_sddh_patch_pyramid_hwc(const R* __restrict__ p0, const R* __restrict__ p1,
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
  float my_norm = 0.0f;
  int nv = 0;
  for (int ch = lane; ch < c; ch += 32) {
    int p = (ch >= p_off[2]) ? (ch >= p_off[3] ? 3 : 2) : (ch >= p_off[1] ? 1 : 0);
    const float v = part_value_hwc(parts[p], a.c[p], ch - p_off[p], taps[p]);
    vals[nv++] = v;
    my_norm += v * v;
  }
  for (int s = 16; s > 0; s >>= 1) my_norm += __shfl_xor_sync(0xffffffffu, my_norm, s);
  const float norm = fmaxf(sqrtf(my_norm), 1e-12f);

  float* out = patch + static_cast<size_t>(t) * c;
  nv = 0;
  for (int ch = lane; ch < c; ch += 32) out[ch] = vals[nv++] / norm;
}

// Warp-parallel bilinear sample on HWC-transposed pyramid parts: 1 warp per (keypoint, m).
// 100% coalesced reads from HWC parts + pure FP32 warp reduction + 100% coalesced writes!
template <typename R>
__global__ void k_sddh_sample_pyramid_hwc(const R* __restrict__ p0, const R* __restrict__ p1,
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
    float my_norm = 0.0f;
    int nv = 0;
    for (int ch = lane; ch < c; ch += 32) {
      int p = (ch >= p_off[2]) ? (ch >= p_off[3] ? 3 : 2) : (ch >= p_off[1] ? 1 : 0);
      const float v = part_value_hwc(parts[p], a.c[p], ch - p_off[p], taps[p]);
      vals[nv++] = v;
      my_norm += v * v;
    }
    for (int s = 16; s > 0; s >>= 1) my_norm += __shfl_xor_sync(0xffffffffu, my_norm, s);
    const float norm = fmaxf(sqrtf(my_norm), 1e-12f);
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

// Warp-parallel L2 row normalization (1 warp per keypoint, coalesced loads/stores).
__global__ void k_normalize_rows_warp(float* __restrict__ desc, int n, int dim) {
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

// Coalesced k_sddh_offset0_patch using tap-major weights w[tap * m2_pad + j] (stride m2_pad = 32).
// One thread per (keypoint, output channel j); all 32 threads in a warp read contiguous weights & broadcast patch.
__global__ void k_sddh_offset0_patch_t(const float* __restrict__ patch, int c, int h, int w,
                                       const float* __restrict__ xy_norm, int n, int K,
                                       const float* __restrict__ weight_t, const float* __restrict__ bias, int m2,
                                       int m2_pad, float* __restrict__ o0) {
  const int t = thread_index();
  if (t >= n * m2) return;
  const int i = t / m2, j = t % m2, lo = (K - 1) / 2;
  const float kx = (xy_norm[2 * i] / 2.0f + 0.5f) * static_cast<float>(w - 1);
  const float ky = (xy_norm[2 * i + 1] / 2.0f + 0.5f) * static_cast<float>(h - 1);
  const int ix = static_cast<int>(kx), iy = static_cast<int>(ky);
  const float* in = patch + static_cast<size_t>(i) * K * K * c;
  // Precompute valid flags for the K*K patch pixels (K=3 -> 9 bools).
  bool valid[9];
  for (int a = 0; a < K; ++a)
    for (int b = 0; b < K; ++b) {
      int py = iy - lo + a, px = ix - lo + b;
      valid[a * K + b] = (px >= 0 && px < w && py >= 0 && py < h);
    }
  float acc = 0.0f;
  for (int ch = 0; ch < c; ++ch) {
    for (int q = 0; q < K * K; ++q) {
      if (valid[q]) {
        const size_t tap = static_cast<size_t>(ch) * K * K + q;
        acc += weight_t[tap * m2_pad + j] * in[static_cast<size_t>(q) * c + ch];
      }
    }
  }
  o0[t] = selu(acc + bias[j]);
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

// k_sddh_offset0 on the patches of k_sddh_patch_pyramid.
__global__ void k_sddh_offset0_patch(const float* patch, int c, int h, int w, const float* xy_norm, int n, int K,
                                     const float* weight, const float* bias, int m2, float* o0) {
  int t = thread_index();
  if (t >= n * m2) return;
  int i = t / m2, j = t % m2, lo = (K - 1) / 2;
  const float kx = (xy_norm[2 * i] / 2.0f + 0.5f) * static_cast<float>(w - 1);
  const float ky = (xy_norm[2 * i + 1] / 2.0f + 0.5f) * static_cast<float>(h - 1);
  const int ix = static_cast<int>(kx), iy = static_cast<int>(ky);  // truncation
  const float* wk = weight + static_cast<size_t>(j) * c * K * K;
  const float* in = patch + static_cast<size_t>(i) * K * K * c;
  float acc = 0;
  for (int ch = 0; ch < c; ++ch)
    for (int a = 0; a < K; ++a)
      for (int b = 0; b < K; ++b) {
        int py = iy - lo + a, px = ix - lo + b;
        if (px >= 0 && px < w && py >= 0 && py < h) acc += wk[(ch * K + a) * K + b] * in[(a * K + b) * c + ch];
      }
  o0[t] = selu(acc + bias[j]);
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

// Softmax over the whole map: block maxima, the maximum (stats[0]); block sums of exp(l - max) in double,
// their sum as float (stats[1]); then the probabilities. One thread per block of kScanBlock elements for
// the block steps, one thread for the reductions. The double sums keep the result as close to the CPU
// backend's raster-order double sum as float32 can show.
template <typename R>
__global__ void k_softmax_block_max(const R* l, int n, float* partial) {
  int b = thread_index(), begin = b * kScanBlock;
  if (begin >= n) return;
  int end = min(n, begin + kScanBlock);
  float m = ld(l[begin]);
  for (int i = begin + 1; i < end; ++i) m = fmaxf(m, ld(l[i]));
  partial[b] = m;
}
__global__ void k_softmax_max(const float* partial, int blocks, float* stats) {
  if (thread_index() != 0) return;
  float m = partial[0];
  for (int b = 1; b < blocks; ++b) m = fmaxf(m, partial[b]);
  stats[0] = m;
}
template <typename R>
__global__ void k_softmax_block_sum(const R* l, int n, const float* stats, double* partial) {
  int b = thread_index(), begin = b * kScanBlock;
  if (begin >= n) return;
  int end = min(n, begin + kScanBlock);
  const float m = stats[0];
  double sum = 0;
  for (int i = begin; i < end; ++i) sum += static_cast<double>(expf(ld(l[i]) - m));
  partial[b] = sum;
}
__global__ void k_softmax_sum(const double* partial, int blocks, float* stats) {
  if (thread_index() != 0) return;
  double sum = 0;
  for (int b = 0; b < blocks; ++b) sum += partial[b];
  stats[1] = static_cast<float>(sum);
}
template <typename R>
__global__ void k_softmax_prob(const R* l, int n, const float* stats, float* prob) {
  int i = thread_index();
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
__global__ void k_raco_refine(const R* logits, const float* prob, const R* ranker, const R* chol, int w, int h,
                              const int* idx, int n, int k, float temperature, float* xy_out, float* score,
                              float* rank, float* chol_out) {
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
  __shared__ float s_w[kIcTile][9][T];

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
          const float* wp = s_w[ic][ky * 3 + kx];
          #pragma unroll
          for (int t = 0; t < T; ++t) acc[t] = mac<R>(acc[t], wp[t], v);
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

// Instance-norm statistics in double, as the CPU backend: one thread per block of kScanBlock values sums
// v (mode 0) or (v - mean)^2 with mean = stats[0] / total (mode 1). Applied again to the block sums
// (mode 0) until one is left, which goes to stats[slot].
template <typename V>
__global__ void k_moments_block(const V* v, int n, const double* stats, int total, int mode, double* partial) {
  int b = thread_index(), begin = b * kScanBlock;
  if (begin >= n) return;
  int end = min(n, begin + kScanBlock);
  const double mean = mode ? stats[0] / static_cast<double>(total) : 0.0;
  double sum = 0;
  for (int i = begin; i < end; ++i) {
    const double d = static_cast<double>(v[i]) - mean;
    sum += mode ? d * d : static_cast<double>(v[i]);
  }
  partial[b] = sum;
}
__global__ void k_moments_total(const double* partial, int blocks, int slot, double* stats) {
  if (thread_index() != 0) return;
  double sum = 0;
  for (int b = 0; b < blocks; ++b) sum += partial[b];
  stats[slot] = sum;
}
// g * alpha + beta with alpha = invstd, beta = -mean * invstd rounded to float (PyTorch's batch norm).
template <typename R>
__global__ void k_instance_norm(const float* g, int n, const double* stats, R* out) {
  int i = thread_index();
  if (i >= n) return;
  const double mean = stats[0] / static_cast<double>(n);
  const double invstd = 1.0 / sqrt(stats[1] / static_cast<double>(n) + 1e-5);
  const float alpha = static_cast<float>(invstd), beta = static_cast<float>(-mean * invstd);
  st(out + i, g[i] * alpha + beta);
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
__global__ void k_xfeat_describe(const R* f, int dim, int h8, int w8, const float* score, const int* idx, int n,
                                 float* desc, float* score_out, int* pix) {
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

// Launches `kernel` with explicit 2D/3D grid and block dimensions.
template <typename... Args>
void launch_grid(void (*kernel)(Args...), dim3 grid, dim3 block, typename Identity<Args>::type... args) {
  if (grid.x == 0 || grid.y == 0 || grid.z == 0) return;
  std::chrono::steady_clock::time_point t0;
  if (g_profile.on) {
    cudaDeviceSynchronize();
    t0 = std::chrono::steady_clock::now();
  }
  kernel<<<grid, block>>>(args...);
  check(cudaGetLastError(), "kernel launch");
  if (g_profile.on) {
    cudaDeviceSynchronize();
    auto& st = g_profile.stats[g_profile.label];
    st.first += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++st.second;
  }
}

// Launches `kernel` with at least n threads. The kernel's parameter types fix the argument types.
template <typename... Args>
void launch(void (*kernel)(Args...), long long n, typename Identity<Args>::type... args) {
  if (n <= 0) return;
  if (n > static_cast<long long>(INT_MAX)) throw std::runtime_error("cuda: grid too large");
  std::chrono::steady_clock::time_point t0;
  if (g_profile.on) {
    cudaDeviceSynchronize();
    t0 = std::chrono::steady_clock::now();
  }
  kernel<<<(static_cast<unsigned>(n) + kBlock - 1) / kBlock, kBlock>>>(args...);
  check(cudaGetLastError(), "kernel launch");
  if (g_profile.on) {
    cudaDeviceSynchronize();
    auto& st = g_profile.stats[g_profile.label];
    st.first += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++st.second;
  }
}

// Element count as int; the kernels index with 32-bit integers.
int count(long long n) {
  if (n < 0 || n > INT_MAX) throw std::runtime_error("cuda: tensor too large");
  return static_cast<int>(n);
}

float upsample_ratio(int in, int out) { return out > 1 ? static_cast<float>(in - 1) / static_cast<float>(out - 1) : 0.0f; }

// Device memory with reuse: released blocks are kept and handed out again for the same size, so a
// stream of equally sized images allocates only on the first frame.
class Pool {
 public:
  explicit Pool(int device) : device_(device) {}
  ~Pool() {
    if (cudaSetDevice(device_) == cudaSuccess) trim();
  }
  int device() const { return device_; }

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
    for (auto& kv : free_) cudaFree(kv.second);
    free_.clear();
  }

 private:
  int device_;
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
    if (n) JKP_CUDA_CHECK(cudaMemcpy(p_, src, n * sizeof(T), cudaMemcpyHostToDevice));
  }
  void download(T* dst, size_t n) const {
    if (n) JKP_CUDA_CHECK(cudaMemcpy(dst, p_, n * sizeof(T), cudaMemcpyDeviceToHost));
  }

 private:
  PoolPtr pool_;
  size_t n_;
  T* p_;
};

// Ordered selection on a device map of n non-negative floats. Counting is a round trip to the host.
class Selection {
 public:
  Selection(const PoolPtr& pool, const float* v, int n)
      : pool_(pool), v_(v), n_(n), blocks_((n + kScanBlock - 1) / kScanBlock), offsets_(pool, static_cast<size_t>(blocks_) + 1) {}

  // Per-block offsets of {v `mode` th} (total at [blocks]), without a host round trip.
  void scan(int mode, float th) {
    launch_grid(k_select_count_blk, dim3(blocks_), dim3(kScanBlock), v_, n_, mode, th, offsets_.get());
    launch_grid(k_select_scan_blk, dim3(1), dim3(256), offsets_.get(), blocks_);
  }
  // Number of {v `mode` th}; leaves the per-block offsets for write().
  int count(int mode, float th) {
    scan(mode, th);
    unsigned total = 0;
    JKP_CUDA_CHECK(cudaMemcpy(&total, offsets_.get() + blocks_, sizeof(total), cudaMemcpyDeviceToHost));
    return static_cast<int>(total);
  }
  // Writes the first `limit` of that set in raster order; must follow the matching scan() or count().
  void write(int mode, float th, int limit, int* dst) {
    launch_grid(k_select_write_blk, dim3(blocks_), dim3(kScanBlock), v_, n_, mode, th, offsets_.get(),
                static_cast<unsigned>(limit), dst);
  }
  // Indices of the `best` (<= n) highest values, best first, ties in raster order (zero host round trips).
  void top(int best, int* dst) {
    const int bins = 65536;
    Buffer<unsigned> hist_dev(pool_, bins), state(pool_, 4);
    launch_grid(k_radix_init, dim3(1), dim3(1), state.get(), static_cast<unsigned>(best));
    const int hblocks = (n_ + 1023) / 1024;
    for (int shift = 16; shift >= 0; shift -= 16) {
      JKP_CUDA_CHECK(cudaMemset(hist_dev.get(), 0, bins * sizeof(unsigned)));
      launch_grid(k_histogram_dev, dim3(hblocks), dim3(256), v_, n_, shift, state.get(), hist_dev.get());
      launch_grid(k_radix_step, dim3(1), dim3(256), hist_dev.get(), state.get(), shift, static_cast<unsigned>(best));
    }
    Buffer<int> unsorted(pool_, best);
    launch_grid(k_select_count_blk_dev, dim3(blocks_), dim3(kScanBlock), v_, n_, kGreater, state.get(), offsets_.get());
    launch_grid(k_select_scan_blk, dim3(1), dim3(256), offsets_.get(), blocks_);
    launch_grid(k_select_write_blk_dev, dim3(blocks_), dim3(kScanBlock), v_, n_, kGreater, offsets_.get(), state.get(),
                unsorted.get());
    launch_grid(k_select_count_blk_dev, dim3(blocks_), dim3(kScanBlock), v_, n_, kEqual, state.get(), offsets_.get());
    launch_grid(k_select_scan_blk, dim3(1), dim3(256), offsets_.get(), blocks_);
    launch_grid(k_select_write_blk_dev, dim3(blocks_), dim3(kScanBlock), v_, n_, kEqual, offsets_.get(), state.get(),
                unsorted.get());
    g_profile.tag("rank sort");
    launch(k_rank_sort, best, v_, unsorted.get(), best, dst);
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

// Elements are float, or __half when the backend runs in FP16 and the tensor is not the score map.
// A tensor with a pyramid has no storage until data() or read() asks for it.
struct CudaTensor : Tensor {
  PoolPtr pool;
  bool half;
  int n;
  std::shared_ptr<const Pyramid> pyramid;
  CudaTensor(const PoolPtr& pool_, int c_, int h_, int w_, bool half_, std::shared_ptr<const Pyramid> pyramid_ = {})
      : pool(pool_), half(half_), n(count(static_cast<long long>(c_) * h_ * w_)), pyramid(std::move(pyramid_)) {
    c = c_, h = h_, w = w_;
    if (!pyramid) buf_ = std::make_unique<Buffer<uint8_t>>(pool, bytes());
  }
  size_t bytes() const { return static_cast<size_t>(n) * (half ? sizeof(__half) : sizeof(float)); }
  void read(float* dst) const override {
    JKP_CUDA_CHECK(cudaSetDevice(pool->device()));
    const void* src = data();
    if (!n) return;
    if (!half) {
      JKP_CUDA_CHECK(cudaMemcpy(dst, src, bytes(), cudaMemcpyDeviceToHost));
      return;
    }
    std::vector<uint16_t> bits(n);
    JKP_CUDA_CHECK(cudaMemcpy(bits.data(), src, bytes(), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i) dst[i] = half_to_float(bits[i]);
  }
  void* data() const {
    if (!buf_) {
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
    pool_ = std::make_shared<Pool>(device);
  }
  ~CudaOps() override {
    if (cudaSetDevice(pool_->device()) == cudaSuccess)
      for (void* p : params_owned_) cudaFree(p);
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
    src.upload(data, bytes);
    ++g_profile.frames;
    g_profile.tag("image %dx%d", width, height);
    launch(k_image<R>, out->size(), src.get(), stride, channels, width, height, out->template out<R>());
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
    return conv2d_impl<false>(xp, weight, bias, act);
  }

  TensorPtr conv2d_reflect(const TensorPtr& xp, const Param& weight, const Param* bias, Act act) override {
    const int p = weight.shape[2] / 2;
    if (p >= xp->h || p >= xp->w) throw std::runtime_error("conv2d_reflect: padding does not fit the tensor");
    if (weight.shape[2] == 3) return conv2d_impl<true>(xp, weight, bias, act);
    return Ops::conv2d_reflect(xp, weight, bias, act);
  }

  template <bool Reflect>
  TensorPtr conv2d_impl(const TensorPtr& xp, const Param& weight, const Param* bias, Act act) {
    use();
    const CudaTensor& x = dev(xp);
    const int cout = weight.shape[0], cin = weight.shape[1], k = weight.shape[2];
    if (cin != x.c || weight.shape[3] != k || k % 2 == 0) throw std::runtime_error("conv2d: shape mismatch");
    const R* b = bias ? param(*bias) : nullptr;
    const int hw = x.h * x.w, a = act_id(act);
    g_profile.tag("conv%dx%d%s %3d->%-3d %4dx%-4d%s", k, k, Reflect ? "_r" : "", cin, cout, x.w, x.h,
                  x.pyramid && k == 1 ? " pyramid" : "");
    // FP16: the sigmoid layer produces the score map, which stays float (see the top of the file), and so do
    // XFeat's 65 keypoint logits (a 1x1 convolution without activation), so that its heatmap does not tie.
    if (!Reflect && kHalf &&
        ((act == Act::Sigmoid && cout <= 4 && (k == 1 || k == 3)) || (act == Act::None && cout == 65 && k == 1))) {
      CudaPtr out = std::make_shared<CudaTensor>(pool_, cout, x.h, x.w, false);
      const R* w = param_tiled(weight, 4);
      const long long threads = static_cast<long long>((cout + 3) / 4) * hw;
      if (k == 1) launch(k_conv2d_tile<R, float, 4, 1>, threads, x.as<R>(), w, b, cin, cout, x.h, x.w, a, out->template out<float>());
      else launch(k_conv2d_tile<R, float, 4, 3>, threads, x.as<R>(), w, b, cin, cout, x.h, x.w, a, out->template out<float>());
      return out;
    }
    CudaPtr out = make(cout, x.h, x.w);
    R* o = out->template out<R>();
    const int t = tile(cout);
    const long long threads = static_cast<long long>((cout + t - 1) / t) * hw;
    if (!Reflect && k == 1 && x.pyramid && !x.pyramid->normalized) {
      const PyramidArgs args = x.pyramid_args();
      const R* w = param_tiled(weight, t);
      const R *p0 = part(x, 0), *p1 = part(x, 1), *p2 = part(x, 2), *p3 = part(x, 3);
      if (x.c <= kMaxPyramidC && x.w >= 32) {
        dim3 grid((x.w + 63) / 64, (x.h + 7) / 8, (cout + t - 1) / t);
        dim3 blk(32, 8);
        if (t == 4) launch_grid(k_conv1x1_pyramid_smem<R, R, 4>, grid, blk, p0, p1, p2, p3, args, w, b, cout, a, o);
        else if (t == 8) launch_grid(k_conv1x1_pyramid_smem<R, R, 8>, grid, blk, p0, p1, p2, p3, args, w, b, cout, a, o);
        else launch_grid(k_conv1x1_pyramid_smem<R, R, 16>, grid, blk, p0, p1, p2, p3, args, w, b, cout, a, o);
      } else {
        if (t == 4) launch(k_conv1x1_pyramid<R, R, 4>, threads, p0, p1, p2, p3, args, w, b, cout, a, o);
        else if (t == 8) launch(k_conv1x1_pyramid<R, R, 8>, threads, p0, p1, p2, p3, args, w, b, cout, a, o);
        else launch(k_conv1x1_pyramid<R, R, 16>, threads, p0, p1, p2, p3, args, w, b, cout, a, o);
      }
    } else if (k == 3) {
      const R* in = x.as<R>();
      g_profile.tag("conv3x3%s %3d->%-3d %4dx%-4d", Reflect ? "_r" : "", cin, cout, x.w, x.h);
      if constexpr (kHalf) {
        if (cc_major_ >= 7 && cout >= 16 && cin >= 16 && hw >= 256) {
          const __half* w16 = param_tiled(weight, 16);
          if (cout >= 32) {
            dim3 grid((x.w + 31) / 32, (x.h + 3) / 4, (cout + 31) / 32);
            launch_grid(k_conv3x3_wmma<32, Reflect>, grid, dim3(128), in, w16, b, cin, cout, x.h, x.w, a, o);
          } else {
            dim3 grid((x.w + 31) / 32, (x.h + 3) / 4, (cout + 15) / 16);
            launch_grid(k_conv3x3_wmma<16, Reflect>, grid, dim3(128), in, w16, b, cin, cout, x.h, x.w, a, o);
          }
          return out;
        }
      }
      const R* w = param_tiled(weight, t);
      if (Reflect || (x.w >= 48 && x.h >= 8)) {
        dim3 grid((x.w + 63) / 64, (x.h + 7) / 8, (cout + t - 1) / t);
        dim3 blk(32, 4);
        if (t == 4) launch_grid(k_conv3x3_smem<R, R, 4, Reflect>, grid, blk, in, w, b, cin, cout, x.h, x.w, a, o);
        else if (t == 8) launch_grid(k_conv3x3_smem<R, R, 8, Reflect>, grid, blk, in, w, b, cin, cout, x.h, x.w, a, o);
        else launch_grid(k_conv3x3_smem<R, R, 16, Reflect>, grid, blk, in, w, b, cin, cout, x.h, x.w, a, o);
      } else {
        if (t == 4) launch(k_conv2d_tile<R, R, 4, 3>, threads, in, w, b, cin, cout, x.h, x.w, a, o);
        else if (t == 8) launch(k_conv2d_tile<R, R, 8, 3>, threads, in, w, b, cin, cout, x.h, x.w, a, o);
        else launch(k_conv2d_tile<R, R, 16, 3>, threads, in, w, b, cin, cout, x.h, x.w, a, o);
      }
    } else if (k == 1) {
      const R* in = x.as<R>();
      if constexpr (kHalf) {
        if (cc_major_ >= 7 && cout >= 16 && cin >= 16 && hw >= 512) {
          const __half* w16 = param_tiled(weight, 16);
          if (cout >= 32) {
            dim3 grid((hw + 63) / 64, (cout + 31) / 32);
            launch_grid(k_conv1x1_wmma<32>, grid, dim3(128), in, w16, b, cin, cout, hw, a, o);
          } else {
            dim3 grid((hw + 63) / 64, (cout + 15) / 16);
            launch_grid(k_conv1x1_wmma<16>, grid, dim3(128), in, w16, b, cin, cout, hw, a, o);
          }
          return out;
        }
      }
      const R* w = param_tiled(weight, t);
      if (hw >= 512) {
        dim3 grid((hw + 511) / 512, (cout + t - 1) / t);
        if (t == 4) launch_grid(k_conv1x1_smem<R, R, 4>, grid, dim3(256), in, w, b, cin, cout, hw, a, o);
        else if (t == 8) launch_grid(k_conv1x1_smem<R, R, 8>, grid, dim3(256), in, w, b, cin, cout, hw, a, o);
        else launch_grid(k_conv1x1_smem<R, R, 16>, grid, dim3(256), in, w, b, cin, cout, hw, a, o);
      } else {
        if (t == 4) launch(k_conv2d_tile<R, R, 4, 1>, threads, in, w, b, cin, cout, x.h, x.w, a, o);
        else if (t == 8) launch(k_conv2d_tile<R, R, 8, 1>, threads, in, w, b, cin, cout, x.h, x.w, a, o);
        else launch(k_conv2d_tile<R, R, 16, 1>, threads, in, w, b, cin, cout, x.h, x.w, a, o);
      }
    } else if (k == 5) {  // 5: RaCo's ranker output
      const R* w = param_tiled(weight, t);
      const R* in = x.as<R>();
      if (t == 4) launch(k_conv2d_tile<R, R, 4, 5>, threads, in, w, b, cin, cout, x.h, x.w, a, o);
      else if (t == 8) launch(k_conv2d_tile<R, R, 8, 5>, threads, in, w, b, cin, cout, x.h, x.w, a, o);
      else launch(k_conv2d_tile<R, R, 16, 5>, threads, in, w, b, cin, cout, x.h, x.w, a, o);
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
    if constexpr (kHalf) {
      if (cc_major_ >= 7 && cout >= 16 && hw >= 256) {
        const __half* w16 = param_tiled(weight, 16);
        if (cout >= 32) {
          dim3 grid((hw + 63) / 64, (cout + 31) / 32);
          launch_grid(k_conv1x1_wmma<32>, grid, dim3(128), col.get(), w16, b, cin * 9, cout, hw, act_id(act), o);
        } else {
          dim3 grid((hw + 63) / 64, (cout + 15) / 16);
          launch_grid(k_conv1x1_wmma<16>, grid, dim3(128), col.get(), w16, b, cin * 9, cout, hw, act_id(act), o);
        }
        return out;
      }
    }
    const int t = tile(cout);
    const R* wt = param_tiled(weight, t);
    if (hw >= 512) {
      dim3 grid((hw + 511) / 512, (cout + t - 1) / t);
      if (t == 4) launch_grid(k_conv1x1_smem<R, R, 4>, grid, dim3(256), col.get(), wt, b, cin * 9, cout, hw, act_id(act), o);
      else if (t == 8) launch_grid(k_conv1x1_smem<R, R, 8>, grid, dim3(256), col.get(), wt, b, cin * 9, cout, hw, act_id(act), o);
      else launch_grid(k_conv1x1_smem<R, R, 16>, grid, dim3(256), col.get(), wt, b, cin * 9, cout, hw, act_id(act), o);
    } else {
      const long long threads = static_cast<long long>((cout + t - 1) / t) * hw;
      if (t == 4) launch(k_deform_sum_tile<R, 4>, threads, col.get(), wt, b, cin * 9, cout, hw, act_id(act), o);
      else if (t == 8) launch(k_deform_sum_tile<R, 8>, threads, col.get(), wt, b, cin * 9, cout, hw, act_id(act), o);
      else launch(k_deform_sum_tile<R, 16>, threads, col.get(), wt, b, cin * 9, cout, hw, act_id(act), o);
    }
    return out;
  }

  TensorPtr add(const TensorPtr& ap, const TensorPtr& bp, Act act) override {
    use();
    const CudaTensor &a = dev(ap), &b = dev(bp);
    if (a.size() != b.size()) throw std::runtime_error("add: shape mismatch");
    CudaPtr out = make(a.c, a.h, a.w);
    g_profile.tag("add c%d %dx%d", a.c, a.w, a.h);
    launch(k_add<R>, out->size(), a.as<R>(), b.as<R>(), out->size(), act_id(act), out->template out<R>());
    return out;
  }

  TensorPtr avg_pool(const TensorPtr& xp, int k) override {
    use();
    const CudaTensor& x = dev(xp);
    if (k < 1 || x.h % k || x.w % k) throw std::runtime_error("avg_pool: size is not a multiple of the window");
    CudaPtr out = make(x.c, x.h / k, x.w / k);
    g_profile.tag("avg_pool%d c%d %dx%d", k, x.c, x.w, x.h);
    launch(k_avg_pool<R>, out->size(), x.as<R>(), x.c, x.w, out->h, out->w, k, out->template out<R>());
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
        JKP_CUDA_CHECK(cudaMemcpy(out->template out<R>() + pos, x.as<R>(), x.bytes(), cudaMemcpyDeviceToDevice));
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

    // Non-maximum suppression (simple_nms from SuperGlue, two refinement rounds).
    Buffer<float> nms(pool_, n);
    g_profile.tag("detect nms %dx%d", w, h);
    {
      Buffer<float> mask(pool_, n), pooled_mask(pool_, n), supp(pool_, n), pooled_supp(pool_, n);
      dim3 mgrid((w + 31) / 32, (h + 7) / 8);
      dim3 mblk(32, 8);
      auto max_filter = [&](const float* src, float* dst) {
        launch_grid(k_max_filter_2d, mgrid, mblk, src, w, h, kRadius, dst);
      };
      max_filter(s, pooled_supp.get());
      launch(k_nms_init, n, s, pooled_supp.get(), n, mask.get());
      for (int round = 0; round < 2; ++round) {
        max_filter(mask.get(), pooled_mask.get());
        launch(k_nms_suppress, n, s, pooled_mask.get(), n, supp.get());
        max_filter(supp.get(), pooled_supp.get());
        launch(k_nms_update, n, supp.get(), pooled_supp.get(), pooled_mask.get(), n, mask.get());
      }
      launch(k_nms_final, n, s, mask.get(), w, h, kRadius, nms.get());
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

    // Refinement and readback of the kept keypoints only.
    Buffer<float> xy(pool_, 2 * static_cast<size_t>(kept)), score(pool_, kept);
    g_profile.tag("detect refine");
    launch(k_refine, kept, s, w, h, idx.get(), kept, xy.get(), score.get());
    out->xy_norm.resize(2 * static_cast<size_t>(kept));
    out->score.resize(kept);
    xy.download(out->xy_norm.data(), out->xy_norm.size());
    score.download(out->score.data(), out->score.size());
  }

  TensorPtr normalize(const TensorPtr& xp, const float* mean, const float* std) override {
    use();
    const CudaTensor& x = dev(xp);
    CudaPtr out = make(x.c, x.h, x.w);
    std::vector<float> host(2 * static_cast<size_t>(x.c));
    for (int c = 0; c < x.c; ++c) host[c] = mean[c], host[x.c + c] = std[c];
    Buffer<float> ms(pool_, host.size());
    ms.upload(host.data(), host.size());
    g_profile.tag("normalize c%d %dx%d", x.c, x.w, x.h);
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

    // Probabilities: softmax over the whole image (stats: maximum logit, sum of the exponentials).
    g_profile.tag("detect_raco softmax %dx%d", w, h);
    const int blocks = (n + kScanBlock - 1) / kScanBlock;
    Buffer<float> partial_max(pool_, blocks), stats(pool_, 2), prob(pool_, n), nms(pool_, n);
    Buffer<double> partial_sum(pool_, blocks);
    launch(k_softmax_block_max<R>, blocks, logits, n, partial_max.get());
    launch(k_softmax_max, 1, partial_max.get(), blocks, stats.get());
    launch(k_softmax_block_sum<R>, blocks, logits, n, stats.get(), partial_sum.get());
    launch(k_softmax_sum, 1, partial_sum.get(), blocks, stats.get());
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

    // The best top_k of the maxima; suppressed pixels (zero) are not keypoints.
    g_profile.tag("detect_raco select");
    Selection select(pool_, nms.get(), n);
    const int maxima = select.count(kGreater, 0.0f);
    const int kept = params.all ? maxima : std::min(std::max(params.top_k, 0), maxima);
    if (kept == 0) return;
    Buffer<int> idx(pool_, kept);
    if (params.all) select.write(kGreater, 0.0f, kept, idx.get());
    else select.top(kept, idx.get());

    // Refinement and sampling of the kept keypoints only.
    const size_t nk = static_cast<size_t>(kept);
    Buffer<float> xy(pool_, 2 * nk), score(pool_, nk), rank(pool_, ranker ? nk : 0), cov(pool_, chol ? 3 * nk : 0);
    g_profile.tag("detect_raco refine");
    launch(k_raco_refine<R>, kept, logits, prob.get(), ranker, chol, w, h, idx.get(), kept, k, params.temperature,
           xy.get(), score.get(), rank.get(), cov.get());
    out->xy.resize(2 * nk);
    out->score.resize(nk);
    xy.download(out->xy.data(), out->xy.size());
    score.download(out->score.data(), out->score.size());
    if (ranker) {
      out->rank.resize(nk);
      rank.download(out->rank.data(), nk);
    }
    if (chol) {
      out->cholesky.resize(3 * nk);
      cov.download(out->cholesky.data(), 3 * nk);
    }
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
    Buffer<float> g(pool_, n);
    Buffer<double> stats(pool_, 2);
    launch(k_gray<R>, n, x.as<R>(), x.c, n, g.get());
    for (int mode = 0; mode < 2; ++mode) {
      int blocks = (n + 1023) / 1024;
      Buffer<double> partial(pool_, std::max(blocks, 1)), partial2(pool_, std::max(blocks, 1));
      launch_grid(k_moments_block_blk<float>, dim3(blocks), dim3(256), g.get(), n, stats.get(), n, mode, partial.get());
      double *cur = partial.get(), *next = partial2.get();
      while (blocks > 256) {
        const int up = (blocks + 1023) / 1024;
        launch_grid(k_moments_block_blk<double>, dim3(up), dim3(256), cur, blocks, stats.get(), n, 0, next);
        std::swap(cur, next);
        blocks = up;
      }
      launch(k_moments_total, 1, cur, blocks, mode, stats.get());
    }
    launch(k_instance_norm<R>, n, g.get(), n, stats.get(), out->template out<R>());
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
    const R* w = param_tiled(weight, t);
    R* o = out->template out<R>();
    if (oh >= 8 && ow >= 8) {
      dim3 grid((ow + 15) / 16, (oh + 15) / 16, (cout + t - 1) / t);
      dim3 blk(16, 16);
      if (t == 4) launch_grid(k_conv3x3_s2_smem<R, 4>, grid, blk, x.as<R>(), w, b, cin, cout, x.h, x.w, oh, ow, a, o);
      else if (t == 8) launch_grid(k_conv3x3_s2_smem<R, 8>, grid, blk, x.as<R>(), w, b, cin, cout, x.h, x.w, oh, ow, a, o);
      else launch_grid(k_conv3x3_s2_smem<R, 16>, grid, blk, x.as<R>(), w, b, cin, cout, x.h, x.w, oh, ow, a, o);
    } else {
      const long long threads = static_cast<long long>((cout + t - 1) / t) * oh * ow;
      if (t == 4) launch(k_conv2d_s2_tile<R, 4, 3>, threads, x.as<R>(), w, b, cin, cout, x.h, x.w, oh, ow, a, o);
      else if (t == 8) launch(k_conv2d_s2_tile<R, 8, 3>, threads, x.as<R>(), w, b, cin, cout, x.h, x.w, oh, ow, a, o);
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
    const int passing = select.count(kGreater, 0.0f);
    const int kept = params.all ? passing : std::min(std::max(params.top_k, 0), passing);
    if (kept == 0) return;
    const size_t nk = static_cast<size_t>(kept);
    Buffer<int> idx(pool_, nk), pix(pool_, 2 * nk);
    if (params.all) select.write(kGreater, 0.0f, kept, idx.get());
    else select.top(kept, idx.get());
    g_profile.tag("detect_xfeat describe");
    Buffer<float> desc(pool_, nk * dim), s(pool_, nk);
    launch(k_xfeat_describe<R>, static_cast<long long>(kept) * dim, f.as<R>(), dim, h8, w8, score.get(), idx.get(), kept,
           desc.get(), s.get(), pix.get());
    launch(k_normalize_rows_warp, static_cast<long long>(kept) * 32, desc.get(), kept, dim);
    out->pix.resize(2 * nk);
    out->score.resize(nk);
    out->desc.resize(nk * dim);
    pix.download(out->pix.data(), out->pix.size());
    s.download(out->score.data(), nk);
    desc.download(out->desc.data(), out->desc.size());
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
    // On a normalized pyramid the head transposes the small parts to HWC once so every warp read is coalesced.
    const bool lazy = f.pyramid && f.pyramid->normalized && c <= kMaxPyramidC;
    const PyramidArgs args = lazy ? f.pyramid_args() : PyramidArgs();
    std::vector<std::unique_ptr<Buffer<R>>> hwc_bufs;
    const R* hwc_parts[4] = {nullptr, nullptr, nullptr, nullptr};
    if (lazy) {
      g_profile.tag("describe hwc transpose");
      const auto& parts = f.pyramid->parts;
      for (size_t pi = 0; pi < parts.size(); ++pi) {
        const CudaTensor& pt = *parts[pi];
        hwc_bufs.push_back(std::make_unique<Buffer<R>>(pool_, static_cast<size_t>(pt.size())));
        const int phw = pt.h * pt.w;
        launch_grid(k_chw_to_hwc<R>, dim3((phw + 31) / 32, (pt.c + 31) / 32), dim3(32, 8), pt.template as<R>(), pt.c,
                    phw, hwc_bufs.back()->get());
        hwc_parts[pi] = hwc_bufs.back()->get();
      }
      for (size_t pi = parts.size(); pi < 4; ++pi) hwc_parts[pi] = hwc_parts[0];
    }
    const R* stored = lazy ? nullptr : f.as<R>();
    const int m2 = 2 * M, m2_pad = ((m2 + 31) / 32) * 32;
    const float *off0_w = param_f32(*p.offset0_w), *off0_wt = param_tiled_f32(*p.offset0_w, m2_pad),
                *off0_b = param_f32(*p.offset0_b), *off1_w = param_f32(*p.offset1_w),
                *off1_b = param_f32(*p.offset1_b), *sf_w = param_tiled_f32(*p.sf_w, 1), *agg_w = param_f32(*p.agg_w);

    // In chunks, so the per-keypoint work buffers (M*C floats each) stay small for any keypoint count.
    const int chunk = 8192;
    for (int begin = 0; begin < total; begin += chunk) {
      const int n = std::min(chunk, total - begin);
      const size_t samples = static_cast<size_t>(n) * M * c;
      Buffer<float> xy(pool_, 2 * static_cast<size_t>(n)), o0(pool_, static_cast<size_t>(n) * m2),
          o1(pool_, static_cast<size_t>(n) * m2), sampled(pool_, samples), feat(pool_, samples),
          d(pool_, static_cast<size_t>(n) * dim);
      xy.upload(kpts.xy_norm.data() + 2 * static_cast<size_t>(begin), xy.size());
      const bool hwc32 = lazy && args.c[0] == 32 && args.c[1] == 32 && args.c[2] == 32 && args.c[3] == 32;
      g_profile.tag("describe offsets");
      if (lazy) {
        Buffer<float> patch(pool_, static_cast<size_t>(n) * K * K * c);
        g_profile.tag("describe patch");
        if (hwc32)
          launch(k_sddh_patch_pyramid_hwc32<R>, static_cast<long long>(n) * K * K * 32, hwc_parts[0], hwc_parts[1],
                 hwc_parts[2], hwc_parts[3], args, h, w, xy.get(), n, K, patch.get());
        else
          launch(k_sddh_patch_pyramid_hwc<R>, static_cast<long long>(n) * K * K * 32, hwc_parts[0], hwc_parts[1],
                 hwc_parts[2], hwc_parts[3], args, h, w, xy.get(), n, K, patch.get());
        g_profile.tag("describe offsets");
        if (K <= 3)
          launch(k_sddh_offset0_patch_t, static_cast<long long>(n) * m2, patch.get(), c, h, w, xy.get(), n, K, off0_wt,
                 off0_b, m2, m2_pad, o0.get());
        else
          launch(k_sddh_offset0_patch, static_cast<long long>(n) * m2, patch.get(), c, h, w, xy.get(), n, K, off0_w,
                 off0_b, m2, o0.get());
      } else {
        launch(k_sddh_offset0<R>, static_cast<long long>(n) * m2, stored, c, h, w, xy.get(), n, K, off0_w, off0_b, m2,
               o0.get());
      }
      launch(k_sddh_offset1, static_cast<long long>(n) * m2, o0.get(), n, m2, off1_w, off1_b, max_offset, o1.get());
      g_profile.tag("describe sample");
      if (hwc32)
        launch(k_sddh_sample_pyramid_hwc32<R>, static_cast<long long>(n) * M * 32, hwc_parts[0], hwc_parts[1],
               hwc_parts[2], hwc_parts[3], args, h, w, xy.get(), o1.get(), n, M, sampled.get());
      else if (lazy)
        launch(k_sddh_sample_pyramid_hwc<R>, static_cast<long long>(n) * M * 32, hwc_parts[0], hwc_parts[1],
               hwc_parts[2], hwc_parts[3], args, h, w, xy.get(), o1.get(), n, M, sampled.get());
      else
        launch(k_sddh_sample<R>, static_cast<long long>(n) * M, stored, c, h, w, xy.get(), o1.get(), n, M, sampled.get());
      g_profile.tag("describe sf");
      launch_grid(k_sddh_gemm<R, true>, dim3((c + 31) / 32, (n * M + 31) / 32), dim3(16, 16), sampled.get(), sf_w,
                  n * M, c, c, feat.get());
      g_profile.tag("describe aggregate");
      launch_grid(k_sddh_gemm<R, false>, dim3((dim + 31) / 32, (n + 31) / 32), dim3(16, 16), feat.get(), agg_w, n, dim,
                  M * c, d.get());
      g_profile.tag("describe normalize");
      launch(k_normalize_rows_warp, static_cast<long long>(n) * 32, d.get(), n, dim);
      d.download(desc->data() + static_cast<size_t>(begin) * dim, d.size());
    }
  }

 private:
  // The current device is per host thread; select ours on entry to every operation.
  void use() const { JKP_CUDA_CHECK(cudaSetDevice(pool_->device())); }

  // A tensor in the storage type.
  CudaPtr make(int c, int h, int w) { return std::make_shared<CudaTensor>(pool_, c, h, w, kHalf); }

  // Output channels per thread for the tiled kernels (instantiated for 4, 8 and 16).
  static int tile(int cout) {
    static const int forced = [] {
      const char* env = std::getenv("JKP_CUDA_TILE");  // tuning aid
      return env ? std::atoi(env) : 0;
    }();
    if (forced == 4 || forced == 8 || forced == 16) return forced;
    return cout <= 4 ? 4 : cout <= 8 ? 8 : 16;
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
          JKP_CUDA_CHECK(cudaMemcpy(cat + pos, x.template as<R>(), values * sizeof(R), cudaMemcpyDeviceToDevice));
      } else {
        g_profile.tag("upsample%d c%d -> %dx%d", p.scales[i], x.c, p.width, p.height);
        launch(k_upsample<R>, count(static_cast<long long>(values)), x.template as<R>(), x.c, x.h, x.w, p.height, p.width,
               upsample_ratio(x.w, p.width), upsample_ratio(x.h, p.height), cat + pos);
      }
      pos += values;
    }
    g_profile.tag("l2_normalize_crop c%d %dx%d", t.c, t.w, t.h);
    if (p.normalized)
      launch(k_l2_normalize_crop<R>, t.w * t.h, cat, t.c, p.height, p.width, p.left, p.top, t.h, t.w, static_cast<R*>(dst));
    // `full` returns to the pool here; the kernel that reads it was launched before any later one can reuse it.
  }

  // Device copies of weight tensors, uploaded on first use. Weights outlive the backend (see jkp_ctx).
  template <typename T>
  const T* upload(const std::vector<T>& host) {
    T* d = nullptr;
    JKP_CUDA_CHECK(cudaMalloc(&d, std::max<size_t>(host.size(), 1) * sizeof(T)));
    params_owned_.push_back(d);
    if (!host.empty()) JKP_CUDA_CHECK(cudaMemcpy(d, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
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
  // In the storage type / always float (descriptor head).
  const R* param(const Param& p) { return cached<R>(params_, p, 0); }
  const R* param_tiled(const Param& p, int tile) { return cached<R>(params_, p, tile); }
  const float* param_f32(const Param& p) { return cached<float>(params_f32_, p, 0); }
  const float* param_tiled_f32(const Param& p, int tile) { return cached<float>(params_f32_, p, tile); }

  int cc_major_ = 0;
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
