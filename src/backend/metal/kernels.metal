// Metal backend kernels: one compute kernel per operation, FP32, CHW layout, same graph as the CPU backend.
//
// Each kernel is a port of the CUDA kernel of the same name (src/backend/cuda/cuda_ops.cu) and keeps the
// float32 operation order of src/backend/cpu/cpu_ops.cpp. The sums of the convolutions use explicit fused
// multiply-adds (JKP_MAC, SIMD-group matrices); elsewhere contraction is off and the library is compiled in
// safe math mode with precise functions (see metal_ops.mm). The backends then differ by the order of the sums
// and through exp() (SELU, sigmoid, soft-argmax).
//
// The source is compiled at run time (newLibraryWithSource), so building needs no Metal toolchain.
// Scalar arguments are passed one per buffer index with setBytes, in the order of the CUDA signatures.
//
// Precision: `real` is the storage type of feature maps and of the weights of the dense network. It is
// float by default and half when the source is compiled with JKP_FP16. Every value is converted to float
// when it is read, so the arithmetic is float32 in both modes and the FP32 results do not depend on this.
// The score map (the sigmoid output), keypoint selection and the descriptor head's own buffers and
// weights are float in both modes.
#include <metal_stdlib>
#ifdef JKP_SIMDGROUP_MATRIX
#include <metal_simdgroup_matrix>
#endif
using namespace metal;

#pragma METAL fp contract(off)

#ifdef JKP_FP16
typedef half real;
typedef packed_half4 real4;
#else
typedef float real;
typedef packed_float4 real4;
#endif
// acc += w * v, fused as in the kernels of the CPU backend.
#define JKP_MAC(acc, w, v) acc = fma(w, v, acc)

// Weights of the tiled kernels are stored tap-major: w[(tap * cpad + oc)], tap = (ic * K + ky) * K + kx,
// cpad = cout rounded up to the tile size T (zeros in the padding). The T weights one thread needs for a
// tap are then adjacent and are read four at a time.

constant int kActNone = 0;
constant int kActSelu = 1;
constant int kActSigmoid = 2;
constant int kActLeakyRelu = 3;  // slope 0.01
constant int kActRelu = 4;
constant int kGreater = 0;
constant int kRadius = 2;       // NMS and soft-argmax window radius
constant int kScanBlock = 256;  // elements handled by one thread in the compaction kernels

// ---------------------------------------------------------------------------------------------
// Helpers shared by the kernels
// ---------------------------------------------------------------------------------------------

inline float selu(float x) {
  const float alpha = 1.6732632423543772848170429916717f, scale = 1.0507009873554804934193349852946f;
  return x > 0 ? scale * x : scale * (alpha * (precise::exp(x) - 1.0f));
}

inline float activate(float v, int act) {
  if (act == kActSelu) return selu(v);
  if (act == kActSigmoid) return 1.0f / (1.0f + precise::exp(-v));
  if (act == kActLeakyRelu) return v > 0 ? v : 0.01f * v;
  if (act == kActRelu) return fmax(v, 0.0f);
  return v;
}

inline float clampf(float v, float lo, float hi) { return v < lo ? lo : (hi < v ? hi : v); }

// Mirror padding helper (PyTorch "reflect"): mirrors without repeating the border pixel.
inline int mirror(int i, int n) { return i < 0 ? -i : (i >= n ? 2 * (n - 1) - i : i); }

// Bilinear sample with zeros outside the map (PyTorch grid_sample, padding_mode = zeros).
inline void bilinear_setup(float x, float y, int w, int h, thread int* idx, thread float* wt) {
  float x0f = precise::floor(x), y0f = precise::floor(y);
  int x0 = int(x0f), y0 = int(y0f), x1 = x0 + 1, y1 = y0 + 1;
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
inline float bilinear_apply(device const P* plane, thread const int* idx, thread const float* wt) {
  return wt[0] * float(plane[idx[0]]) + wt[1] * float(plane[idx[1]]) + wt[2] * float(plane[idx[2]]) +
         wt[3] * float(plane[idx[3]]);
}

// ---------------------------------------------------------------------------------------------
// Dense kernels. One thread per output element unless noted.
// ---------------------------------------------------------------------------------------------

// One thread per pixel (writes all 3 CHW planes, reading RGB once instead of 3 times).
kernel void k_image(device const uchar* src [[buffer(0)]], constant int& stride [[buffer(1)]],
                    constant int& channels [[buffer(2)]], constant int& w [[buffer(3)]], constant int& h [[buffer(4)]],
                    device real* dst [[buffer(5)]], uint gid [[thread_position_in_grid]]) {
  const int i = int(gid), hw = h * w;
  if (i >= hw) return;
  const int y = i / w, x = i % w;
  device const uchar* p = src + size_t(y) * stride + x * channels;
  if (channels == 1) {
    const real v = real(float(p[0]) / 255.0f);
    dst[i] = v;
    dst[size_t(hw) + i] = v;
    dst[size_t(2) * hw + i] = v;
  } else {
    dst[i] = real(float(p[0]) / 255.0f);
    dst[size_t(hw) + i] = real(float(p[1]) / 255.0f);
    dst[size_t(2) * hw + i] = real(float(p[2]) / 255.0f);
  }
}

kernel void k_pad_replicate(device const real* src [[buffer(0)]], constant int& c [[buffer(1)]],
                            constant int& h [[buffer(2)]], constant int& w [[buffer(3)]],
                            constant int& left [[buffer(4)]], constant int& top [[buffer(5)]],
                            constant int& oh [[buffer(6)]], constant int& ow [[buffer(7)]],
                            device real* dst [[buffer(8)]], uint gid [[thread_position_in_grid]]) {
  int i = int(gid), ohw = oh * ow;
  if (i >= c * ohw) return;
  int ch = i / ohw, y = (i % ohw) / ow, x = i % ow;
  int sy = min(max(y - top, 0), h - 1), sx = min(max(x - left, 0), w - 1);
  dst[i] = src[(size_t(ch) * h + sy) * w + sx];
}

template <typename P>
kernel void k_crop_any(device const P* src [[buffer(0)]], constant int& c [[buffer(1)]], constant int& h [[buffer(2)]],
                       constant int& w [[buffer(3)]], constant int& left [[buffer(4)]], constant int& top [[buffer(5)]],
                       constant int& oh [[buffer(6)]], constant int& ow [[buffer(7)]], device P* dst [[buffer(8)]],
                       uint gid [[thread_position_in_grid]]) {
  int i = int(gid), ohw = oh * ow;
  if (i >= c * ohw) return;
  int ch = i / ohw, y = (i % ohw) / ow, x = i % ow;
  dst[i] = src[(size_t(ch) * h + y + top) * w + x + left];
}
#define JKP_CROP(NAME, P)                                                                                   \
  template [[host_name(NAME)]] kernel void k_crop_any<P>(device const P*, constant int&, constant int&,     \
      constant int&, constant int&, constant int&, constant int&, constant int&, device P*, uint);
JKP_CROP("k_crop", real)
#ifdef JKP_FP16
JKP_CROP("k_crop_f32", float)  // the score map
#endif

kernel void k_conv2d(device const real* x [[buffer(0)]], device const real* weight [[buffer(1)]],
                     device const real* bias [[buffer(2)]], constant int& has_bias [[buffer(3)]],
                     constant int& cin [[buffer(4)]], constant int& cout [[buffer(5)]], constant int& h [[buffer(6)]],
                     constant int& w [[buffer(7)]], constant int& k [[buffer(8)]], constant int& act [[buffer(9)]],
                     device real* out [[buffer(10)]], uint gid [[thread_position_in_grid]]) {
  int i = int(gid), hw = h * w;
  if (i >= cout * hw) return;
  int oc = i / hw, y = (i % hw) / w, xo = i % w, pad = k / 2;
  float acc = has_bias ? float(bias[oc]) : 0.0f;
  device const real* wk = weight + size_t(oc) * cin * k * k;
  for (int ic = 0; ic < cin; ++ic, wk += k * k) {
    device const real* in = x + size_t(ic) * hw;
    for (int ky = 0; ky < k; ++ky) {
      int sy = y + ky - pad;
      if (sy < 0 || sy >= h) continue;
      for (int kx = 0; kx < k; ++kx) {
        int sx = xo + kx - pad;
        if (sx < 0 || sx >= w) continue;
        acc += float(wk[ky * k + kx]) * float(in[sy * w + sx]);
      }
    }
  }
  out[i] = real(activate(acc, act));
}

// Convolution, T output channels per thread for one pixel, KxK kernel known at compile time. Each input
// value is read once for all T outputs instead of once per output, and each output accumulates in the
// same order as k_conv2d, so the results are identical. Weights are tap-major (see above), uniform across
// the threads of a SIMD group and read through the constant address space.
// Grid: ceil(cout / T) * h * w, pixel fastest. T is a multiple of 4.
// O is the output storage type: `real`, or float for the score map in FP16 mode.
template <int T, int K, typename O>
kernel void k_conv2d_tile(device const real* x [[buffer(0)]], constant real4* weight [[buffer(1)]],
                          constant real* bias [[buffer(2)]], constant int& has_bias [[buffer(3)]],
                          constant int& cin [[buffer(4)]], constant int& cout [[buffer(5)]], constant int& h [[buffer(6)]],
                          constant int& w [[buffer(7)]], constant int& act [[buffer(8)]], device O* out [[buffer(9)]],
                          uint gid [[thread_position_in_grid]]) {
  const int hw = h * w, blocks = (cout + T - 1) / T;
  const int i = int(gid);
  if (i >= blocks * hw) return;
  const int ob = i / hw, pix = i % hw, y = pix / w, xo = pix % w, pad = K / 2, oc0 = ob * T;
  float4 acc[T / 4];
  for (int t = 0; t < T; ++t) acc[t / 4][t % 4] = has_bias && oc0 + t < cout ? float(bias[oc0 + t]) : 0.0f;
  for (int ic = 0; ic < cin; ++ic) {
    device const real* in = x + size_t(ic) * hw;
    const int wic = ic * K * K;
    for (int ky = 0; ky < K; ++ky) {
      const int sy = y + ky - pad;
      if (sy < 0 || sy >= h) continue;
      for (int kx = 0; kx < K; ++kx) {
        const int sx = xo + kx - pad;
        if (sx < 0 || sx >= w) continue;
        const float4 v = float4(float(in[sy * w + sx]));
        constant real4* wp = weight + ((wic + ky * K + kx) * blocks + ob) * (T / 4);
        for (int q = 0; q < T / 4; ++q) JKP_MAC(acc[q], float4(wp[q]), v);
      }
    }
  }
  for (int t = 0; t < T; ++t)
    if (oc0 + t < cout) out[size_t(oc0 + t) * hw + pix] = O(activate(acc[t / 4][t % 4], act));
}

#define JKP_CONV_TILE(NAME, T, K, O)                                                                     \
  template [[host_name(NAME)]] kernel void k_conv2d_tile<T, K, O>(                                        \
      device const real*, constant real4*, constant real*, constant int&, constant int&, constant int&,  \
      constant int&, constant int&, constant int&, device O*, uint);
JKP_CONV_TILE("k_conv2d_t4_k1", 4, 1, real)
JKP_CONV_TILE("k_conv2d_t8_k1", 8, 1, real)
JKP_CONV_TILE("k_conv2d_t16_k1", 16, 1, real)
JKP_CONV_TILE("k_conv2d_t32_k1", 32, 1, real)
JKP_CONV_TILE("k_conv2d_t4_k3", 4, 3, real)
JKP_CONV_TILE("k_conv2d_t8_k3", 8, 3, real)
JKP_CONV_TILE("k_conv2d_t16_k3", 16, 3, real)
JKP_CONV_TILE("k_conv2d_t32_k3", 32, 3, real)
JKP_CONV_TILE("k_conv2d_t4_k5", 4, 5, real)  // RaCo's ranker output
JKP_CONV_TILE("k_conv2d_t8_k5", 8, 5, real)
JKP_CONV_TILE("k_conv2d_t16_k5", 16, 5, real)
JKP_CONV_TILE("k_conv2d_t32_k5", 32, 5, real)
#ifdef JKP_FP16
JKP_CONV_TILE("k_conv2d_t4_k1_f32", 4, 1, float)  // the score map
JKP_CONV_TILE("k_conv2d_t4_k3_f32", 4, 3, float)
#endif

// 2D threadgroup-memory tiled 3x3 convolution (zero-pad or reflect-pad).
// Threadgroup: (32, 4) = 128 threads; spatial tile: 32x8 (2 vertical pixels/thread: (tx, 2*ty) and (tx, 2*ty+1)).
// kIcTile = 8 cuts threadgroup barriers in half while keeping threadgroup memory ~13 KB (FP32) / ~7.7 KB (FP16).
// Preserves exact (ic, ky, kx) accumulation order.
template <int T, bool Reflect, typename O>
kernel void k_conv3x3_smem(device const real* x [[buffer(0)]], constant real4* weight [[buffer(1)]],
                           constant real* bias [[buffer(2)]], constant int& has_bias [[buffer(3)]],
                           constant int& cin [[buffer(4)]], constant int& cout [[buffer(5)]],
                           constant int& h [[buffer(6)]], constant int& w [[buffer(7)]],
                           constant int& act [[buffer(8)]], device O* out [[buffer(9)]],
                           uint3 tg_id [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {
  constexpr int kTileW = 32, kTileH = 8, kInW = kTileW + 2, kInH = kTileH + 2, kInSz = kInW * kInH;  // 34 * 10 = 340
  constexpr int kIcTile = 8, kT4 = T / 4;
  threadgroup real s_in[kIcTile][kInH][kInW];
  threadgroup float4 s_w[kIcTile][9][kT4];

  const int tx = int(lid.x), ty = int(lid.y), tid = ty * 32 + tx;
  const int ob = int(tg_id.z), oc0 = ob * T;
  const int blocks = (cout + T - 1) / T;
  const int bx0 = int(tg_id.x) * kTileW, by0 = int(tg_id.y) * kTileH;
  const size_t hw = size_t(h) * w;

  // Precompute the 3 (ceil(340 / 128)) spatial input offsets once outside the ic loop.
  int l_off[3];
  bool l_ok[3];
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const int idx = tid + k * 128;
    if (idx < kInSz) {
      const int ly = idx / kInW, lx = idx - ly * kInW;
      const int ry = by0 + ly - 1, rx = bx0 + lx - 1;
      if (Reflect) {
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

  float4 acc0[kT4], acc1[kT4];
#pragma unroll
  for (int t = 0; t < T; ++t) {
    const float bv = (has_bias && oc0 + t < cout) ? float(bias[oc0 + t]) : 0.0f;
    acc0[t / 4][t % 4] = bv;
    acc1[t / 4][t % 4] = bv;
  }

  for (int ic0 = 0; ic0 < cin; ic0 += kIcTile) {
    const int ic_cnt = min(kIcTile, cin - ic0);
    for (int ic = 0; ic < ic_cnt; ++ic) {
      device const real* plane = x + size_t(ic0 + ic) * hw;
      threadgroup real* dst = &s_in[ic][0][0];
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const int idx = tid + k * 128;
        if (idx < kInSz) dst[idx] = l_ok[k] ? plane[l_off[k]] : real(0.0f);
      }
    }
    const int total_w = ic_cnt * 9 * kT4;
    for (int idx = tid; idx < total_w; idx += 128) {
      const int q = idx % kT4, tmp = idx / kT4, tap = tmp % 9, ic = tmp / 9;
      s_w[ic][tap][q] = float4(weight[((size_t(ic0 + ic) * 9 + tap) * blocks + ob) * kT4 + q]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int ic = 0; ic < ic_cnt; ++ic) {
      float u_cur0 = float(s_in[ic][2 * ty][tx]);
      float u_cur1 = float(s_in[ic][2 * ty][tx + 1]);
      float u_cur2 = float(s_in[ic][2 * ty][tx + 2]);
#pragma unroll
      for (int ky = 0; ky < 3; ++ky) {
        const float u_nxt0 = float(s_in[ic][2 * ty + ky + 1][tx]);
        const float u_nxt1 = float(s_in[ic][2 * ty + ky + 1][tx + 1]);
        const float u_nxt2 = float(s_in[ic][2 * ty + ky + 1][tx + 2]);
        {
          const float4 u0 = float4(u_cur0), u1 = float4(u_nxt0);
          threadgroup const float4* wp = s_w[ic][ky * 3 + 0];
#pragma unroll
          for (int q = 0; q < kT4; ++q) {
            const float4 wt = wp[q];
            JKP_MAC(acc0[q], wt, u0);
            JKP_MAC(acc1[q], wt, u1);
          }
        }
        {
          const float4 u0 = float4(u_cur1), u1 = float4(u_nxt1);
          threadgroup const float4* wp = s_w[ic][ky * 3 + 1];
#pragma unroll
          for (int q = 0; q < kT4; ++q) {
            const float4 wt = wp[q];
            JKP_MAC(acc0[q], wt, u0);
            JKP_MAC(acc1[q], wt, u1);
          }
        }
        {
          const float4 u0 = float4(u_cur2), u1 = float4(u_nxt2);
          threadgroup const float4* wp = s_w[ic][ky * 3 + 2];
#pragma unroll
          for (int q = 0; q < kT4; ++q) {
            const float4 wt = wp[q];
            JKP_MAC(acc0[q], wt, u0);
            JKP_MAC(acc1[q], wt, u1);
          }
        }
        u_cur0 = u_nxt0;
        u_cur1 = u_nxt1;
        u_cur2 = u_nxt2;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const int xo = bx0 + tx;
  const int y0 = by0 + 2 * ty, y1 = y0 + 1;
  if (xo < w) {
    if (y0 < h) {
      const size_t pix = size_t(y0) * w + xo;
#pragma unroll
      for (int t = 0; t < T; ++t)
        if (oc0 + t < cout) out[size_t(oc0 + t) * hw + pix] = O(activate(acc0[t / 4][t % 4], act));
    }
    if (y1 < h) {
      const size_t pix = size_t(y1) * w + xo;
#pragma unroll
      for (int t = 0; t < T; ++t)
        if (oc0 + t < cout) out[size_t(oc0 + t) * hw + pix] = O(activate(acc1[t / 4][t % 4], act));
    }
  }
}

#define JKP_CONV3X3_SMEM(NAME, T, REFLECT, O)                                                               \
  template [[host_name(NAME)]] kernel void k_conv3x3_smem<T, REFLECT, O>(                                   \
      device const real*, constant real4*, constant real*, constant int&, constant int&, constant int&,     \
      constant int&, constant int&, constant int&, device O*, uint3, uint3);
JKP_CONV3X3_SMEM("k_conv3x3_smem_t4", 4, false, real)
JKP_CONV3X3_SMEM("k_conv3x3_smem_t8", 8, false, real)
JKP_CONV3X3_SMEM("k_conv3x3_smem_t12", 12, false, real)
JKP_CONV3X3_SMEM("k_conv3x3_smem_t16", 16, false, real)
JKP_CONV3X3_SMEM("k_conv3x3_smem_r_t4", 4, true, real)
JKP_CONV3X3_SMEM("k_conv3x3_smem_r_t8", 8, true, real)
JKP_CONV3X3_SMEM("k_conv3x3_smem_r_t12", 12, true, real)
JKP_CONV3X3_SMEM("k_conv3x3_smem_r_t16", 16, true, real)
#ifdef JKP_FP16
JKP_CONV3X3_SMEM("k_conv3x3_smem_t4_f32", 4, false, float)
#endif

// 4-pixel-per-thread 64x8 threadgroup-memory 3x3 conv (T=8 -> 32 accumulators) for compute-heavy
// FP32 layers (cin >= 32, cout >= 32, e.g. RaCo covariance head). 4x weight reuse per thread.
template <int T, bool Reflect>
kernel void k_conv3x3_smem4(device const real* x [[buffer(0)]], constant real4* weight [[buffer(1)]],
                            constant real* bias [[buffer(2)]], constant int& has_bias [[buffer(3)]],
                            constant int& cin [[buffer(4)]], constant int& cout [[buffer(5)]],
                            constant int& h [[buffer(6)]], constant int& w [[buffer(7)]],
                            constant int& act [[buffer(8)]], device real* out [[buffer(9)]],
                            uint3 tg_id [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {
  constexpr int kTileW = 64, kTileH = 8, kInW = kTileW + 2, kInH = kTileH + 2, kInSz = kInW * kInH;  // 66 * 10 = 660
  constexpr int kIcTile = 4, kT4 = T / 4;
  threadgroup real s_in[kIcTile][kInH][kInW];
  threadgroup float4 s_w[kIcTile][9][kT4];

  const int tx = int(lid.x), ty = int(lid.y), tid = ty * 32 + tx;
  const int ob = int(tg_id.z), oc0 = ob * T;
  const int blocks = (cout + T - 1) / T;
  const int bx0 = int(tg_id.x) * kTileW, by0 = int(tg_id.y) * kTileH;
  const size_t hw = size_t(h) * w;

  int l_off[6];
  bool l_ok[6];
#pragma unroll
  for (int k = 0; k < 6; ++k) {
    const int idx = tid + k * 128;
    if (idx < kInSz) {
      const int ly = idx / kInW, lx = idx - ly * kInW;
      const int ry = by0 + ly - 1, rx = bx0 + lx - 1;
      if (Reflect) {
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

  float4 acc00[kT4], acc01[kT4], acc10[kT4], acc11[kT4];
#pragma unroll
  for (int t = 0; t < T; ++t) {
    const float bv = (has_bias && oc0 + t < cout) ? float(bias[oc0 + t]) : 0.0f;
    acc00[t / 4][t % 4] = bv;
    acc01[t / 4][t % 4] = bv;
    acc10[t / 4][t % 4] = bv;
    acc11[t / 4][t % 4] = bv;
  }

  for (int ic0 = 0; ic0 < cin; ic0 += kIcTile) {
    const int ic_cnt = min(kIcTile, cin - ic0);
    for (int ic = 0; ic < ic_cnt; ++ic) {
      device const real* plane = x + size_t(ic0 + ic) * hw;
      threadgroup real* dst = &s_in[ic][0][0];
#pragma unroll
      for (int k = 0; k < 6; ++k) {
        const int idx = tid + k * 128;
        if (idx < kInSz) dst[idx] = l_ok[k] ? plane[l_off[k]] : real(0.0f);
      }
    }
    const int total_w = ic_cnt * 9 * kT4;
    for (int idx = tid; idx < total_w; idx += 128) {
      const int q = idx % kT4, tmp = idx / kT4, tap = tmp % 9, ic = tmp / 9;
      s_w[ic][tap][q] = float4(weight[((size_t(ic0 + ic) * 9 + tap) * blocks + ob) * kT4 + q]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int ic = 0; ic < ic_cnt; ++ic) {
#pragma unroll
      for (int ky = 0; ky < 3; ++ky) {
#pragma unroll
        for (int kx = 0; kx < 3; ++kx) {
          const float4 u0 = float4(float(s_in[ic][2 * ty + ky][tx + kx]));
          const float4 v0 = float4(float(s_in[ic][2 * ty + ky][tx + 32 + kx]));
          const float4 u1 = float4(float(s_in[ic][2 * ty + 1 + ky][tx + kx]));
          const float4 v1 = float4(float(s_in[ic][2 * ty + 1 + ky][tx + 32 + kx]));
          threadgroup const float4* wp = s_w[ic][ky * 3 + kx];
#pragma unroll
          for (int q = 0; q < kT4; ++q) {
            const float4 wt = wp[q];
            JKP_MAC(acc00[q], wt, u0);
            JKP_MAC(acc01[q], wt, v0);
            JKP_MAC(acc10[q], wt, u1);
            JKP_MAC(acc11[q], wt, v1);
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const int x0 = bx0 + tx, x1 = x0 + 32;
  const int y0 = by0 + 2 * ty, y1 = y0 + 1;
  if (y0 < h) {
    if (x0 < w) {
      const size_t pix = size_t(y0) * w + x0;
#pragma unroll
      for (int t = 0; t < T; ++t)
        if (oc0 + t < cout) out[size_t(oc0 + t) * hw + pix] = real(activate(acc00[t / 4][t % 4], act));
    }
    if (x1 < w) {
      const size_t pix = size_t(y0) * w + x1;
#pragma unroll
      for (int t = 0; t < T; ++t)
        if (oc0 + t < cout) out[size_t(oc0 + t) * hw + pix] = real(activate(acc01[t / 4][t % 4], act));
    }
  }
  if (y1 < h) {
    if (x0 < w) {
      const size_t pix = size_t(y1) * w + x0;
#pragma unroll
      for (int t = 0; t < T; ++t)
        if (oc0 + t < cout) out[size_t(oc0 + t) * hw + pix] = real(activate(acc10[t / 4][t % 4], act));
    }
    if (x1 < w) {
      const size_t pix = size_t(y1) * w + x1;
#pragma unroll
      for (int t = 0; t < T; ++t)
        if (oc0 + t < cout) out[size_t(oc0 + t) * hw + pix] = real(activate(acc11[t / 4][t % 4], act));
    }
  }
}

#define JKP_CONV3X3_SMEM4(NAME, T, REFLECT)                                                                 \
  template [[host_name(NAME)]] kernel void k_conv3x3_smem4<T, REFLECT>(                                     \
      device const real*, constant real4*, constant real*, constant int&, constant int&, constant int&,     \
      constant int&, constant int&, constant int&, device real*, uint3, uint3);
JKP_CONV3X3_SMEM4("k_conv3x3_smem4_t8", 8, false)
JKP_CONV3X3_SMEM4("k_conv3x3_smem4_r_t8", 8, true)

// Winograd F(2x2, 3x3) convolution: 2.25x fewer multiplications than the direct kernels, for wide layers.
// A threadgroup (256 threads) computes 32x8 pixels (16x4 blocks of 2x2) of T output channels. Every block takes
// four threads, one per row of its 4x4 transformed input, so a thread transforms the values it multiplies and no
// transformed map is stored. weight: w[((ic * 16 + f) * blocks + ob) * T + t] (core/winograd.h).
// Input channels go four at a time, one per vector component.
template <int T, bool Reflect>
kernel void k_conv3x3_wino(device const real* x [[buffer(0)]], constant packed_float4* weight [[buffer(1)]],
                           constant real* bias [[buffer(2)]], constant int& has_bias [[buffer(3)]],
                           constant int& cin [[buffer(4)]], constant int& cout [[buffer(5)]],
                           constant int& h [[buffer(6)]], constant int& w [[buffer(7)]],
                           constant int& act [[buffer(8)]], device real* out [[buffer(9)]],
                           uint3 tg_id [[threadgroup_position_in_grid]],
                           uint li [[thread_index_in_threadgroup]]) {
  constexpr int kT4 = T / 4, kInW = 34, kIn = 34 * 10, kReach = Reflect ? 1 : 0;
  threadgroup float4 s_buf[512];           // input: 34 x 10 pixels; output: 64 blocks x 4 rows x 2
  threadgroup float4 s_w[16][kT4][4];      // [f][q][ic]
  const int tid = int(li), block = tid / 4, row = tid % 4;
  const int ob = int(tg_id.z), oc0 = ob * T, blocks = (cout + T - 1) / T;
  const int x0 = int(tg_id.x) * 32, y0 = int(tg_id.y) * 8;
  const int bx = 2 * (block % 16), by = 2 * (block / 16);
  const size_t hw = size_t(h) * w;

  // The two input pixels this thread loads per channel. Reflection reaches one pixel past the border; what lies
  // further only feeds pixels that are not written.
  int l_off[2];
  bool l_ok[2];
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int idx = tid + k * 256;
    int ry = y0 + idx / kInW - 1, rx = x0 + idx % kInW - 1;
    l_ok[k] = idx < kIn && ry >= -kReach && ry < h + kReach && rx >= -kReach && rx < w + kReach;
    if (ry < 0) ry = -ry;
    if (ry >= h) ry = 2 * (h - 1) - ry;
    if (rx < 0) rx = -rx;
    if (rx >= w) rx = 2 * (w - 1) - rx;
    l_off[k] = l_ok[k] ? ry * w + rx : 0;
  }

  // Row `row` of the input transform combines two rows of the 4x4 block: a + sign * b.
  const int ra = row == 3 ? 1 : row, rb = row == 3 ? 3 : (row == 2 ? 1 : 2);
  const float sign = row == 1 ? 1.0f : -1.0f;
  threadgroup const float4* pa = s_buf + (by + ra) * kInW + bx;
  threadgroup const float4* pb = s_buf + (by + rb) * kInW + bx;

  float4 acc[4][kT4];
#pragma unroll
  for (int f = 0; f < 4; ++f)
#pragma unroll
    for (int q = 0; q < kT4; ++q) acc[f][q] = float4(0.0f);

  for (int ic0 = 0; ic0 < cin; ic0 += 4) {
    const int nch = min(4, cin - ic0);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int idx = tid + k * 256;
      if (idx >= kIn) continue;
      float4 v = float4(0.0f);
      if (l_ok[k])
#pragma unroll
        for (int ch = 0; ch < 4; ++ch)
          if (ch < nch) v[ch] = float(x[size_t(ic0 + ch) * hw + l_off[k]]);
      s_buf[idx] = v;
    }
    for (int idx = tid; idx < 64 * kT4; idx += 256) {
      const int ch = idx % 4, q = (idx / 4) % kT4, f = idx / (4 * kT4);
      s_w[f][q][ch] = ch < nch ? float4(weight[((size_t(ic0 + ch) * 16 + f) * blocks + ob) * kT4 + q]) : float4(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float4 r0 = pa[0] + sign * pb[0], r1 = pa[1] + sign * pb[1];
    const float4 r2 = pa[2] + sign * pb[2], r3 = pa[3] + sign * pb[3];
    const float4 v[4] = {r0 - r2, r1 + r2, r2 - r1, r1 - r3};
#pragma unroll
    for (int f = 0; f < 4; ++f)
#pragma unroll
      for (int q = 0; q < kT4; ++q) {
        threadgroup const float4* wp = s_w[row * 4 + f][q];
        JKP_MAC(acc[f][q], wp[0], v[f].x);
        JKP_MAC(acc[f][q], wp[1], v[f].y);
        JKP_MAC(acc[f][q], wp[2], v[f].z);
        JKP_MAC(acc[f][q], wp[3], v[f].w);
      }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Output transform: along x in each thread, along y across the four threads of a block; each of them then
  // writes one pixel of the block.
  const int col = row % 2, px = x0 + bx + col, py = y0 + by + row / 2;
  const bool inside = px < w && py < h;
  const size_t pix = size_t(py) * w + px;
  threadgroup float4* sb = s_buf + block * 8;
#pragma unroll
  for (int q = 0; q < kT4; ++q) {
    sb[row * 2] = acc[0][q] + acc[1][q] + acc[2][q];
    sb[row * 2 + 1] = acc[1][q] - acc[2][q] - acc[3][q];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (inside) {
      const float4 m1 = sb[2 + col], m2 = sb[4 + col];
      const float4 v = row < 2 ? sb[col] + m1 + m2 : m1 - m2 - sb[6 + col];
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int oc = oc0 + q * 4 + t;
        if (oc < cout) out[size_t(oc) * hw + pix] = real(activate(v[t] + (has_bias ? float(bias[oc]) : 0.0f), act));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
#define JKP_CONV3X3_WINO(NAME, T, REFLECT)                                                                   \
  template [[host_name(NAME)]] kernel void k_conv3x3_wino<T, REFLECT>(                                      \
      device const real*, constant packed_float4*, constant real*, constant int&, constant int&,            \
      constant int&, constant int&, constant int&, constant int&, device real*, uint3, uint);
JKP_CONV3X3_WINO("k_conv3x3_wino_t16", 16, false)
JKP_CONV3X3_WINO("k_conv3x3_wino_r_t16", 16, true)

// 2D threadgroup-memory tiled 5x5 convolution (zero-pad or reflect-pad, for RaCo ranker output).
// Threadgroup: (32, 4) = 128 threads; spatial tile: 64x8 (4 pixels/thread).
template <int T, bool Reflect>
kernel void k_conv5x5_smem(device const real* x [[buffer(0)]], constant real4* weight [[buffer(1)]],
                           constant real* bias [[buffer(2)]], constant int& has_bias [[buffer(3)]],
                           constant int& cin [[buffer(4)]], constant int& cout [[buffer(5)]],
                           constant int& h [[buffer(6)]], constant int& w [[buffer(7)]],
                           constant int& act [[buffer(8)]], device real* out [[buffer(9)]],
                           uint3 tg_id [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {
  constexpr int kTileW = 64, kTileH = 8, kIcTile = 4, kT4 = T / 4;
  constexpr int kInW = kTileW + 4, kInH = kTileH + 4, kInSz = kInW * kInH;  // 68 * 12 = 816
  threadgroup real s_in[kIcTile][kInH][kInW];
  threadgroup float4 s_w[kIcTile][25][kT4];

  const int tx = int(lid.x), ty = int(lid.y), tid = ty * 32 + tx;
  const int ob = int(tg_id.z), oc0 = ob * T;
  const int blocks = (cout + T - 1) / T;
  const int bx0 = int(tg_id.x) * kTileW, by0 = int(tg_id.y) * kTileH;
  const size_t hw = size_t(h) * w;

  int l_off[7];
  bool l_ok[7];
  for (int k = 0; k < 7; ++k) {
    const int idx = tid + k * 128;
    if (idx < kInSz) {
      const int ly = idx / kInW, lx = idx - ly * kInW;
      const int ry = by0 + ly - 2, rx = bx0 + lx - 2;
      if (Reflect) {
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

  float4 acc00[kT4], acc01[kT4], acc10[kT4], acc11[kT4];
  for (int t = 0; t < T; ++t) {
    const float bv = (has_bias && oc0 + t < cout) ? float(bias[oc0 + t]) : 0.0f;
    acc00[t / 4][t % 4] = bv;
    acc01[t / 4][t % 4] = bv;
    acc10[t / 4][t % 4] = bv;
    acc11[t / 4][t % 4] = bv;
  }

  for (int ic0 = 0; ic0 < cin; ic0 += kIcTile) {
    const int ic_cnt = min(kIcTile, cin - ic0);
    for (int ic = 0; ic < ic_cnt; ++ic) {
      device const real* plane = x + size_t(ic0 + ic) * hw;
      threadgroup real* dst = &s_in[ic][0][0];
      for (int k = 0; k < 7; ++k) {
        const int idx = tid + k * 128;
        if (idx < kInSz) dst[idx] = l_ok[k] ? plane[l_off[k]] : real(0.0f);
      }
    }
    const int total_w = ic_cnt * 25 * kT4;
    for (int idx = tid; idx < total_w; idx += 128) {
      const int q = idx % kT4, tmp = idx / kT4, tap = tmp % 25, ic = tmp / 25;
      s_w[ic][tap][q] = float4(weight[((size_t(ic0 + ic) * 25 + tap) * blocks + ob) * kT4 + q]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int ic = 0; ic < ic_cnt; ++ic) {
      for (int ky = 0; ky < 5; ++ky) {
        for (int kx = 0; kx < 5; ++kx) {
          const float4 u0 = float4(float(s_in[ic][2 * ty + ky][tx + kx]));
          const float4 v0 = float4(float(s_in[ic][2 * ty + ky][tx + 32 + kx]));
          const float4 u1 = float4(float(s_in[ic][2 * ty + 1 + ky][tx + kx]));
          const float4 v1 = float4(float(s_in[ic][2 * ty + 1 + ky][tx + 32 + kx]));
          threadgroup const float4* wp = s_w[ic][ky * 5 + kx];
          for (int q = 0; q < kT4; ++q) {
            const float4 wt = wp[q];
            JKP_MAC(acc00[q], wt, u0);
            JKP_MAC(acc01[q], wt, v0);
            JKP_MAC(acc10[q], wt, u1);
            JKP_MAC(acc11[q], wt, v1);
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const int x0 = bx0 + tx, x1 = x0 + 32;
  const int y0 = by0 + 2 * ty, y1 = y0 + 1;
  if (y0 < h) {
    if (x0 < w) {
      const size_t pix = size_t(y0) * w + x0;
      for (int t = 0; t < T; ++t)
        if (oc0 + t < cout) out[size_t(oc0 + t) * hw + pix] = real(activate(acc00[t / 4][t % 4], act));
    }
    if (x1 < w) {
      const size_t pix = size_t(y0) * w + x1;
      for (int t = 0; t < T; ++t)
        if (oc0 + t < cout) out[size_t(oc0 + t) * hw + pix] = real(activate(acc01[t / 4][t % 4], act));
    }
  }
  if (y1 < h) {
    if (x0 < w) {
      const size_t pix = size_t(y1) * w + x0;
      for (int t = 0; t < T; ++t)
        if (oc0 + t < cout) out[size_t(oc0 + t) * hw + pix] = real(activate(acc10[t / 4][t % 4], act));
    }
    if (x1 < w) {
      const size_t pix = size_t(y1) * w + x1;
      for (int t = 0; t < T; ++t)
        if (oc0 + t < cout) out[size_t(oc0 + t) * hw + pix] = real(activate(acc11[t / 4][t % 4], act));
    }
  }
}

#define JKP_CONV5X5_SMEM(NAME, T, REFLECT)                                                                  \
  template [[host_name(NAME)]] kernel void k_conv5x5_smem<T, REFLECT>(                                      \
      device const real*, constant real4*, constant real*, constant int&, constant int&, constant int&,     \
      constant int&, constant int&, constant int&, device real*, uint3, uint3);
JKP_CONV5X5_SMEM("k_conv5x5_smem_t4", 4, false)
JKP_CONV5X5_SMEM("k_conv5x5_smem_r_t4", 4, true)
JKP_CONV5X5_SMEM("k_conv5x5_smem_r_t8", 8, true)
JKP_CONV5X5_SMEM("k_conv5x5_smem_r_t16", 16, true)

// Shared-weight + 2-pixel register-tiled 1x1 convolution / deform sum.
// Threadgroup: 256 threads; tile: 512 pixels, T output channels per thread.
template <int T, typename O>
kernel void k_conv1x1_smem(device const real* x [[buffer(0)]], constant real4* weight [[buffer(1)]],
                           constant real* bias [[buffer(2)]], constant int& has_bias [[buffer(3)]],
                           constant int& taps [[buffer(4)]], constant int& cout [[buffer(5)]],
                           constant int& hw [[buffer(6)]], constant int& act [[buffer(7)]],
                           device O* out [[buffer(8)]], device const real* add [[buffer(9)]],
                           constant int& has_add [[buffer(10)]], uint3 tg_id [[threadgroup_position_in_grid]],
                           uint lid [[thread_index_in_threadgroup]]) {
  constexpr int kKTile = 32, kT4 = T / 4;
  threadgroup float4 s_w[kKTile][kT4];

  const int tid = int(lid);
  const int ob = int(tg_id.y), oc0 = ob * T;
  const int blocks = (cout + T - 1) / T;
  const int pix0 = int(tg_id.x) * 512 + tid;
  const int pix1 = pix0 + 256;
  const bool v0_ok = pix0 < hw, v1_ok = pix1 < hw;

  float4 acc0[kT4], acc1[kT4];
  for (int t = 0; t < T; ++t) {
    const float bv = (has_bias && oc0 + t < cout) ? float(bias[oc0 + t]) : 0.0f;
    acc0[t / 4][t % 4] = bv;
    acc1[t / 4][t % 4] = bv;
  }

  for (int k0 = 0; k0 < taps; k0 += kKTile) {
    const int k_cnt = min(kKTile, taps - k0);
    const int total_w = k_cnt * kT4;
    for (int idx = tid; idx < total_w; idx += 256) {
      const int q = idx % kT4, k = idx / kT4;
      s_w[k][q] = float4(weight[(size_t(k0 + k) * blocks + ob) * kT4 + q]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k = 0; k < k_cnt; ++k) {
      device const real* plane = x + size_t(k0 + k) * hw;
      const float4 v0 = float4(v0_ok ? float(plane[pix0]) : 0.0f);
      const float4 v1 = float4(v1_ok ? float(plane[pix1]) : 0.0f);
      threadgroup const float4* wp = s_w[k];
      for (int q = 0; q < kT4; ++q) {
        const float4 wt = wp[q];
        JKP_MAC(acc0[q], wt, v0);
        JKP_MAC(acc1[q], wt, v1);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (v0_ok) {
    for (int t = 0; t < T; ++t)
      if (oc0 + t < cout) {
        const size_t at = size_t(oc0 + t) * hw + pix0;
        const float v = acc0[t / 4][t % 4];
        out[at] = O(activate(has_add ? float(add[at]) + v : v, act));
      }
  }
  if (v1_ok) {
    for (int t = 0; t < T; ++t)
      if (oc0 + t < cout) {
        const size_t at = size_t(oc0 + t) * hw + pix1;
        const float v = acc1[t / 4][t % 4];
        out[at] = O(activate(has_add ? float(add[at]) + v : v, act));
      }
  }
}

#define JKP_CONV1X1_SMEM(NAME, T, O)                                                                        \
  template [[host_name(NAME)]] kernel void k_conv1x1_smem<T, O>(                                            \
      device const real*, constant real4*, constant real*, constant int&, constant int&, constant int&,     \
      constant int&, constant int&, device O*, device const real*, constant int&, uint3, uint);
JKP_CONV1X1_SMEM("k_conv1x1_smem_t4", 4, real)
JKP_CONV1X1_SMEM("k_conv1x1_smem_t8", 8, real)
JKP_CONV1X1_SMEM("k_conv1x1_smem_t12", 12, real)
JKP_CONV1X1_SMEM("k_conv1x1_smem_t16", 16, real)
#ifdef JKP_FP16
JKP_CONV1X1_SMEM("k_conv1x1_smem_t4_f32", 4, float)
JKP_CONV1X1_SMEM("k_conv1x1_smem_t8_f32", 8, float)
JKP_CONV1X1_SMEM("k_conv1x1_smem_t16_f32", 16, float)
#endif

#ifdef JKP_SIMDGROUP_MATRIX
#ifdef JKP_FP16
typedef simdgroup_half8x8 real8x8;
#else
typedef simdgroup_float8x8 real8x8;
#endif
// Apple Silicon (Apple7+) SIMD-group matrix 3x3 convolution (real8x8 inputs, float8x8 sums; zero-pad or reflect-pad).
// Threadgroup: 128 threads = 4 SIMD groups; spatial tile: 32x4 = 128 pixels (SIMD group sg owns row sg, 32 pixels).
// Channel tile: BM in {16, 32}, BK = 8. Uses param_tiled(weight, 16) layout.
// Zero s_b repacking and only 1 threadgroup_barrier per 8 input channels!
template <int BM, bool Reflect>
kernel void k_conv3x3_sgemm(device const real* x [[buffer(0)]], constant real* weight [[buffer(1)]],
                            constant real* bias [[buffer(2)]], constant int& has_bias [[buffer(3)]],
                            constant int& cin [[buffer(4)]], constant int& cout [[buffer(5)]],
                            constant int& h [[buffer(6)]], constant int& w [[buffer(7)]],
                            constant int& act [[buffer(8)]], device real* out [[buffer(9)]],
                            uint3 tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr int kTileW = 32, kTileH = 4, kInW = 36, kInH = 6, kInPlane = kInH * kInW;  // 216 values/ch
  constexpr int kBK = 8, kMTiles = BM / 8;
  threadgroup real s_in[kBK][kInH][kInW];   // 8 * 6 * 36 * 2 = 3,456 B
  threadgroup real s_w[9][BM][kBK];         // 9 * BM * 8 * 2 <= 4,608 B
  threadgroup float s_c[4][8][32];          // 4 * 8 * 32 * 4 = 4,096 B (per-SIMD-group epilogue)

  const int bx0 = int(tg_id.x) * kTileW, by0 = int(tg_id.y) * kTileH;
  const int oc0 = int(tg_id.z) * BM;
  const int blocks16 = (cout + 15) / 16;
  const size_t hw = size_t(h) * w;

  // Precompute the 2 (ceil(204 / 128)) spatial input offsets for the 6x34 halo region once outside the ic loop.
  int l_off0 = 0, l_off1 = 0;
  bool l_ok0 = false, l_ok1 = false;
  int l_ly0 = 0, l_lx0 = 0, l_ly1 = 0, l_lx1 = 0;
  {
    l_ly0 = int(tid) / 34;
    l_lx0 = int(tid) - l_ly0 * 34;
    const int ry = by0 + l_ly0 - 1, rx = bx0 + l_lx0 - 1;
    if (Reflect) {
      l_off0 = mirror(ry, h) * w + mirror(rx, w);
      l_ok0 = true;
    } else if (ry >= 0 && ry < h && rx >= 0 && rx < w) {
      l_off0 = ry * w + rx;
      l_ok0 = true;
    }
  }
  const int idx1 = int(tid) + 128;
  if (idx1 < 6 * 34) {
    l_ly1 = idx1 / 34;
    l_lx1 = idx1 - l_ly1 * 34;
    const int ry = by0 + l_ly1 - 1, rx = bx0 + l_lx1 - 1;
    if (Reflect) {
      l_off1 = mirror(ry, h) * w + mirror(rx, w);
      l_ok1 = true;
    } else if (ry >= 0 && ry < h && rx >= 0 && rx < w) {
      l_off1 = ry * w + rx;
      l_ok1 = true;
    }
  }

  simdgroup_float8x8 acc[kMTiles][4];
#pragma unroll
  for (int m = 0; m < kMTiles; ++m)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[m][j] = simdgroup_float8x8(0.0f);

  for (int ic0 = 0; ic0 < cin; ic0 += kBK) {
    const int ic_cnt = min(kBK, cin - ic0);
    for (int ic = 0; ic < kBK; ++ic) {
      if (ic < ic_cnt) {
        device const real* plane = x + size_t(ic0 + ic) * hw;
        s_in[ic][l_ly0][l_lx0] = l_ok0 ? plane[l_off0] : real(0.0f);
        if (idx1 < 6 * 34) s_in[ic][l_ly1][l_lx1] = l_ok1 ? plane[l_off1] : real(0.0f);
      } else {
        s_in[ic][l_ly0][l_lx0] = real(0.0f);
        if (idx1 < 6 * 34) s_in[ic][l_ly1][l_lx1] = real(0.0f);
      }
    }
    // Load weights for all 9 taps into s_w[tap][m][ic] from param_tiled(weight, 16).
    const int total_w = 9 * BM * kBK;
    for (int idx = int(tid); idx < total_w; idx += 128) {
      const int ic = idx & 7;
      const int rem = idx >> 3;
      const int m = rem % BM;
      const int tap = rem / BM;
      const int ob16 = (oc0 + m) >> 4, loc = m & 15;
      real wv = real(0.0f);
      if (ic < ic_cnt && ob16 < blocks16)
        wv = weight[(size_t((ic0 + ic) * 9 + tap) * blocks16 + ob16) * 16 + loc];
      s_w[tap][m][ic] = wv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (int ky = 0; ky < 3; ++ky) {
#pragma unroll
      for (int kx = 0; kx < 3; ++kx) {
        const int tap = ky * 3 + kx;
        real8x8 b_frag[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
          simdgroup_load(b_frag[j], &s_in[0][sg + ky][kx + j * 8], kInPlane);
#pragma unroll
        for (int m = 0; m < kMTiles; ++m) {
          real8x8 a_frag;
          simdgroup_load(a_frag, &s_w[tap][m * 8][0], kBK);
#pragma unroll
          for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[m][j], a_frag, b_frag[j], acc[m][j]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const int y = by0 + int(sg);
  const int xo = bx0 + int(lane);
  const bool pix_ok = (y < h && xo < w);
  const size_t pix = size_t(y) * w + xo;
#pragma unroll
  for (int m = 0; m < kMTiles; ++m) {
#pragma unroll
    for (int j = 0; j < 4; ++j) simdgroup_store(acc[m][j], &s_c[sg][0][j * 8], 32);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (pix_ok) {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int oc = oc0 + m * 8 + r;
        if (oc < cout) {
          const float v = s_c[sg][r][lane] + (has_bias ? float(bias[oc]) : 0.0f);
          out[size_t(oc) * hw + pix] = real(activate(v, act));
        }
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
}

#define JKP_CONV3X3_SGEMM(NAME, BM, REFLECT)                                                                \
  template [[host_name(NAME)]] kernel void k_conv3x3_sgemm<BM, REFLECT>(                                    \
      device const real*, constant real*, constant real*, constant int&, constant int&, constant int&,      \
      constant int&, constant int&, constant int&, device real*, uint3, uint, uint, uint);
JKP_CONV3X3_SGEMM("k_conv3x3_sgemm_m16", 16, false)
JKP_CONV3X3_SGEMM("k_conv3x3_sgemm_m32", 32, false)
JKP_CONV3X3_SGEMM("k_conv3x3_sgemm_r_m16", 16, true)
JKP_CONV3X3_SGEMM("k_conv3x3_sgemm_r_m32", 32, true)

// 2-rows-per-SIMD-group 32x8 spatial tile for BM=16 (e.g. ALIKED 16->16 1088x800):
// Cuts halo DRAM amplification from 1.59x to 1.33x, reuses b_frag across adjacent rows (-33% loads),
// and halves weight loads per pixel. Only 32 float registers/thread (16 8x8 tiles).
template <bool Reflect>
kernel void k_conv3x3_sgemm_m16_2r(device const real* x [[buffer(0)]], constant real* weight [[buffer(1)]],
                                   constant real* bias [[buffer(2)]], constant int& has_bias [[buffer(3)]],
                                   constant int& cin [[buffer(4)]], constant int& cout [[buffer(5)]],
                                   constant int& h [[buffer(6)]], constant int& w [[buffer(7)]],
                                   constant int& act [[buffer(8)]], device real* out [[buffer(9)]],
                                   uint3 tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr int kTileW = 32, kTileH = 8, kInW = 36, kInH = 10, kInPlane = kInH * kInW;  // 360 values/ch
  constexpr int kBK = 8, kInSz = 10 * 34;                                               // 340
  threadgroup real s_in[kBK][kInH][kInW];  // 8 * 10 * 36 * 2 = 5,760 B
  threadgroup real s_w[9][16][kBK];        // 9 * 16 * 8 * 2 = 2,304 B
  threadgroup float s_c[4][8][32];         // 4,096 B

  const int bx0 = int(tg_id.x) * kTileW, by0 = int(tg_id.y) * kTileH;
  const int oc0 = int(tg_id.z) * 16;
  const int blocks16 = (cout + 15) / 16;
  const size_t hw = size_t(h) * w;

  // Precompute the 3 (ceil(340 / 128)) spatial offsets for the 10x34 halo region once.
  int l_off[3], l_ly[3], l_lx[3];
  bool l_ok[3];
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const int idx = int(tid) + k * 128;
    if (idx < kInSz) {
      l_ly[k] = idx / 34;
      l_lx[k] = idx - l_ly[k] * 34;
      const int ry = by0 + l_ly[k] - 1, rx = bx0 + l_lx[k] - 1;
      if (Reflect) {
        l_off[k] = mirror(ry, h) * w + mirror(rx, w);
        l_ok[k] = true;
      } else {
        const bool ok = ry >= 0 && ry < h && rx >= 0 && rx < w;
        l_ok[k] = ok;
        l_off[k] = ok ? (ry * w + rx) : 0;
      }
    } else {
      l_off[k] = 0;
      l_ly[k] = 0;
      l_lx[k] = 0;
      l_ok[k] = false;
    }
  }

  simdgroup_float8x8 acc0[2][4], acc1[2][4];
#pragma unroll
  for (int m = 0; m < 2; ++m)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      acc0[m][j] = simdgroup_float8x8(0.0f);
      acc1[m][j] = simdgroup_float8x8(0.0f);
    }

  const int row0 = int(sg) * 2;
  for (int ic0 = 0; ic0 < cin; ic0 += kBK) {
    const int ic_cnt = min(kBK, cin - ic0);
    for (int ic = 0; ic < kBK; ++ic) {
      if (ic < ic_cnt) {
        device const real* plane = x + size_t(ic0 + ic) * hw;
#pragma unroll
        for (int k = 0; k < 3; ++k)
          if (int(tid) + k * 128 < kInSz) s_in[ic][l_ly[k]][l_lx[k]] = l_ok[k] ? plane[l_off[k]] : real(0.0f);
      } else {
#pragma unroll
        for (int k = 0; k < 3; ++k)
          if (int(tid) + k * 128 < kInSz) s_in[ic][l_ly[k]][l_lx[k]] = real(0.0f);
      }
    }
    const int total_w = 9 * 16 * kBK;
    for (int idx = int(tid); idx < total_w; idx += 128) {
      const int ic = idx & 7, rem = idx >> 3, m = rem & 15, tap = rem >> 4;
      const int ob16 = (oc0 + m) >> 4;
      real wv = real(0.0f);
      if (ic < ic_cnt && ob16 < blocks16)
        wv = weight[(size_t((ic0 + ic) * 9 + tap) * blocks16 + ob16) * 16 + m];
      s_w[tap][m][ic] = wv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (int kx = 0; kx < 3; ++kx) {
      real8x8 b_cur[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) simdgroup_load(b_cur[j], &s_in[0][row0][kx + j * 8], kInPlane);
#pragma unroll
      for (int ky = 0; ky < 3; ++ky) {
        real8x8 b_nxt[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) simdgroup_load(b_nxt[j], &s_in[0][row0 + ky + 1][kx + j * 8], kInPlane);
        const int tap = ky * 3 + kx;
#pragma unroll
        for (int m = 0; m < 2; ++m) {
          real8x8 a_frag;
          simdgroup_load(a_frag, &s_w[tap][m * 8][0], kBK);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            simdgroup_multiply_accumulate(acc0[m][j], a_frag, b_cur[j], acc0[m][j]);
            simdgroup_multiply_accumulate(acc1[m][j], a_frag, b_nxt[j], acc1[m][j]);
          }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) b_cur[j] = b_nxt[j];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const int y0 = by0 + row0, y1 = y0 + 1, xo = bx0 + int(lane);
  const bool x_ok = xo < w;
  if (y0 < h) {
    const size_t pix = size_t(y0) * w + xo;
#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
      for (int j = 0; j < 4; ++j) simdgroup_store(acc0[m][j], &s_c[sg][0][j * 8], 32);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if (x_ok) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const int oc = oc0 + m * 8 + r;
          if (oc < cout) {
            const float v = s_c[sg][r][lane] + (has_bias ? float(bias[oc]) : 0.0f);
            out[size_t(oc) * hw + pix] = real(activate(v, act));
          }
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  if (y1 < h) {
    const size_t pix = size_t(y1) * w + xo;
#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
      for (int j = 0; j < 4; ++j) simdgroup_store(acc1[m][j], &s_c[sg][0][j * 8], 32);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if (x_ok) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const int oc = oc0 + m * 8 + r;
          if (oc < cout) {
            const float v = s_c[sg][r][lane] + (has_bias ? float(bias[oc]) : 0.0f);
            out[size_t(oc) * hw + pix] = real(activate(v, act));
          }
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}
template [[host_name("k_conv3x3_sgemm_m16_2r")]] kernel void k_conv3x3_sgemm_m16_2r<false>(
    device const real*, constant real*, constant real*, constant int&, constant int&, constant int&, constant int&,
    constant int&, constant int&, device real*, uint3, uint, uint, uint);
template [[host_name("k_conv3x3_sgemm_r_m16_2r")]] kernel void k_conv3x3_sgemm_m16_2r<true>(
    device const real*, constant real*, constant real*, constant int&, constant int&, constant int&, constant int&,
    constant int&, constant int&, device real*, uint3, uint, uint, uint);

// Apple Silicon (Apple7+) SIMD-group matrix (real8x8 inputs, float8x8 sums) 1x1 conv / deform_sum:
// C[cout, hw] = W * X[taps, hw]. Threadgroup: 128 threads = 4 SIMD groups; tile: BM(16 or 32) x 128 pixels.
template <int BM, typename O>
kernel void k_conv1x1_sgemm(device const real* x [[buffer(0)]], constant real* weight [[buffer(1)]],
                            constant real* bias [[buffer(2)]], constant int& has_bias [[buffer(3)]],
                            constant int& taps [[buffer(4)]], constant int& cout [[buffer(5)]],
                            constant int& hw [[buffer(6)]], constant int& act [[buffer(7)]],
                            device O* out [[buffer(8)]], device const real* add [[buffer(9)]],
                            constant int& has_add [[buffer(10)]], uint3 tg_id [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  constexpr int kBK = 16, kMTiles = BM / 8;
  threadgroup vec<real, 4> s_b4[kBK][32];  // 4,096 B (FP16), 8,192 B (FP32); vectors, for their alignment
  threadgroup real(*s_b)[128] = reinterpret_cast<threadgroup real(*)[128]>(&s_b4[0][0]);
  threadgroup real s_a[BM][kBK];    // 512 - 1,024 B
  threadgroup float s_c[4][8][32];  // 4,096 B

  const int pix0 = int(tg_id.x) * 128;
  const int oc0 = int(tg_id.y) * BM;
  const int blocks16 = (cout + 15) / 16;

  simdgroup_float8x8 acc[kMTiles][4];
#pragma unroll
  for (int m = 0; m < kMTiles; ++m)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[m][j] = simdgroup_float8x8(0.0f);

  for (int k0 = 0; k0 < taps; k0 += kBK) {
    const int k_cnt = min(kBK, taps - k0);
    if (pix0 + 128 <= hw) {
      // Fast vectorized vec<real, 4> loads (4 loads/thread instead of 16 scalar loads).
#pragma unroll
      for (int iter = 0; iter < 4; ++iter) {
        const int idx4 = int(tid) + iter * 128;
        const int n4 = idx4 & 31, k = idx4 >> 5;
        vec<real, 4> v = vec<real, 4>(0.0f);
        if (k < k_cnt) v = vec<real, 4>(reinterpret_cast<device const real4*>(x + size_t(k0 + k) * hw + pix0 + n4 * 4)[0]);
        s_b4[k][n4] = v;
      }
    } else {
      for (int idx = int(tid); idx < kBK * 128; idx += 128) {
        const int n = idx & 127, k = idx >> 7;
        const int pix = pix0 + n;
        s_b[k][n] = (k < k_cnt && pix < hw) ? x[size_t(k0 + k) * hw + pix] : real(0.0f);
      }
    }
    for (int idx = int(tid); idx < BM * kBK; idx += 128) {
      const int k = idx & 15, m = idx >> 4;
      const int ob16 = (oc0 + m) >> 4, loc = m & 15;
      s_a[m][k] = (k < k_cnt && ob16 < blocks16) ? weight[(size_t(k0 + k) * blocks16 + ob16) * 16 + loc] : real(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (int ks = 0; ks < kBK; ks += 8) {
      real8x8 b_frag[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) simdgroup_load(b_frag[j], &s_b[ks][sg * 32 + j * 8], 128);
#pragma unroll
      for (int m = 0; m < kMTiles; ++m) {
        real8x8 a_frag;
        simdgroup_load(a_frag, &s_a[m * 8][ks], kBK);
#pragma unroll
        for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[m][j], a_frag, b_frag[j], acc[m][j]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const int pix = pix0 + int(sg) * 32 + int(lane);
  const bool pix_ok = pix < hw;
#pragma unroll
  for (int m = 0; m < kMTiles; ++m) {
#pragma unroll
    for (int j = 0; j < 4; ++j) simdgroup_store(acc[m][j], &s_c[sg][0][j * 8], 32);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (pix_ok) {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int oc = oc0 + m * 8 + r;
        if (oc < cout) {
          const float v = s_c[sg][r][lane] + (has_bias ? float(bias[oc]) : 0.0f);
          const size_t at = size_t(oc) * hw + pix;
          out[at] = O(activate(has_add ? float(add[at]) + v : v, act));
        }
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
}

#define JKP_CONV1X1_SGEMM(NAME, BM, O)                                                                      \
  template [[host_name(NAME)]] kernel void k_conv1x1_sgemm<BM, O>(                                          \
      device const real*, constant real*, constant real*, constant int&, constant int&, constant int&,      \
      constant int&, constant int&, device O*, device const real*, constant int&, uint3, uint, uint, uint);
JKP_CONV1X1_SGEMM("k_conv1x1_sgemm_m16", 16, real)
JKP_CONV1X1_SGEMM("k_conv1x1_sgemm_m32", 32, real)
#ifdef JKP_FP16
JKP_CONV1X1_SGEMM("k_conv1x1_sgemm_m32_f32", 32, float)
#endif

// Smaller BN=64 variant of k_conv1x1_sgemm for small spatial maps (e.g. 34x25 deform layers)
// to generate 2x-4x more threadgroups across all 20 GPU cores.
template <int BM>
kernel void k_conv1x1_sgemm_n64(device const real* x [[buffer(0)]], constant real* weight [[buffer(1)]],
                                constant real* bias [[buffer(2)]], constant int& has_bias [[buffer(3)]],
                                constant int& taps [[buffer(4)]], constant int& cout [[buffer(5)]],
                                constant int& hw [[buffer(6)]], constant int& act [[buffer(7)]],
                                device real* out [[buffer(8)]], uint3 tg_id [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  constexpr int kBK = 16, kMTiles = BM / 8;
  threadgroup real s_b[kBK][64];    // 2,048 B
  threadgroup real s_a[BM][kBK];    // 512 - 1,024 B
  threadgroup float s_c[4][8][16];  // 2,048 B

  const int pix0 = int(tg_id.x) * 64;
  const int oc0 = int(tg_id.y) * BM;
  const int blocks16 = (cout + 15) / 16;

  simdgroup_float8x8 acc[kMTiles][2];
#pragma unroll
  for (int m = 0; m < kMTiles; ++m) {
    acc[m][0] = simdgroup_float8x8(0.0f);
    acc[m][1] = simdgroup_float8x8(0.0f);
  }

  for (int k0 = 0; k0 < taps; k0 += kBK) {
    const int k_cnt = min(kBK, taps - k0);
    for (int idx = int(tid); idx < kBK * 64; idx += 128) {
      const int n = idx & 63, k = idx >> 6;
      const int pix = pix0 + n;
      s_b[k][n] = (k < k_cnt && pix < hw) ? x[size_t(k0 + k) * hw + pix] : real(0.0f);
    }
    for (int idx = int(tid); idx < BM * kBK; idx += 128) {
      const int k = idx & 15, m = idx >> 4;
      const int ob16 = (oc0 + m) >> 4, loc = m & 15;
      s_a[m][k] = (k < k_cnt && ob16 < blocks16) ? weight[(size_t(k0 + k) * blocks16 + ob16) * 16 + loc] : real(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (int ks = 0; ks < kBK; ks += 8) {
      real8x8 b0, b1;
      simdgroup_load(b0, &s_b[ks][sg * 16], 64);
      simdgroup_load(b1, &s_b[ks][sg * 16 + 8], 64);
#pragma unroll
      for (int m = 0; m < kMTiles; ++m) {
        real8x8 a_frag;
        simdgroup_load(a_frag, &s_a[m * 8][ks], kBK);
        simdgroup_multiply_accumulate(acc[m][0], a_frag, b0, acc[m][0]);
        simdgroup_multiply_accumulate(acc[m][1], a_frag, b1, acc[m][1]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const int lx = int(lane) & 15, row_half = int(lane) >> 4;
  const int pix = pix0 + int(sg) * 16 + lx;
  const bool pix_ok = pix < hw;
#pragma unroll
  for (int m = 0; m < kMTiles; ++m) {
    simdgroup_store(acc[m][0], &s_c[sg][0][0], 16);
    simdgroup_store(acc[m][1], &s_c[sg][0][8], 16);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (pix_ok) {
#pragma unroll
      for (int r = row_half * 4; r < row_half * 4 + 4; ++r) {
        const int oc = oc0 + m * 8 + r;
        if (oc < cout) {
          const float v = s_c[sg][r][lx] + (has_bias ? float(bias[oc]) : 0.0f);
          out[size_t(oc) * hw + pix] = real(activate(v, act));
        }
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
}
template [[host_name("k_conv1x1_sgemm_n64_m16")]] kernel void k_conv1x1_sgemm_n64<16>(
    device const real*, constant real*, constant real*, constant int&, constant int&, constant int&, constant int&,
    constant int&, device real*, uint3, uint, uint, uint);
template [[host_name("k_conv1x1_sgemm_n64_m32")]] kernel void k_conv1x1_sgemm_n64<32>(
    device const real*, constant real*, constant real*, constant int&, constant int&, constant int&, constant int&,
    constant int&, device real*, uint3, uint, uint, uint);

// Apple Silicon (Apple7+) SIMD-group matrix (real8x8 inputs, float8x8 sums) stride-2 3x3 conv (XFeat).
// Threadgroup: 128 threads = 4 SIMD groups; spatial output tile: 16x4 = 64 pixels (sg owns row sg, 16 pixels).
// Splits input halo (33x9) into even/odd columns so every kx tap is contiguous for simdgroup_load!
template <int BM>
kernel void k_conv3x3_s2_sgemm(device const real* x [[buffer(0)]], constant real* weight [[buffer(1)]],
                               constant real* bias [[buffer(2)]], constant int& has_bias [[buffer(3)]],
                               constant int& cin [[buffer(4)]], constant int& cout [[buffer(5)]],
                               constant int& h [[buffer(6)]], constant int& w [[buffer(7)]],
                               constant int& oh [[buffer(8)]], constant int& ow [[buffer(9)]],
                               constant int& act [[buffer(10)]], device real* out [[buffer(11)]],
                               uint3 tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr int kTileW = 16, kTileH = 4, kInH = 9, kHalfW = 18, kPlane = kInH * kHalfW;  // 162 values/ch
  constexpr int kBK = 8, kMTiles = BM / 8;
  // s_even holds sx = 2*bx0 + 2*c (c in 0..16), s_odd holds sx = 2*bx0 - 1 + 2*c (c in 0..16).
  threadgroup real s_even[kBK][kInH][kHalfW];  // 2,592 B
  threadgroup real s_odd[kBK][kInH][kHalfW];   // 2,592 B
  threadgroup real s_w[9][BM][kBK];            // <= 4,608 B
  threadgroup float s_c[4][8][16];             // 2,048 B

  const int bx0 = int(tg_id.x) * kTileW, by0 = int(tg_id.y) * kTileH;
  const int oc0 = int(tg_id.z) * BM;
  const int blocks16 = (cout + 15) / 16;
  const size_t in_hw = size_t(h) * w, out_hw = size_t(oh) * ow;

  simdgroup_float8x8 acc[kMTiles][2];
#pragma unroll
  for (int m = 0; m < kMTiles; ++m)
#pragma unroll
    for (int j = 0; j < 2; ++j) acc[m][j] = simdgroup_float8x8(0.0f);

  for (int ic0 = 0; ic0 < cin; ic0 += kBK) {
    const int ic_cnt = min(kBK, cin - ic0);
    // Load 9 x 33 input halo per channel into s_even / s_odd.
    for (int ic = 0; ic < kBK; ++ic) {
      device const real* plane = x + size_t(ic0 + ic) * in_hw;
      for (int idx = int(tid); idx < kInH * 17; idx += 128) {
        const int ly = idx / 17, c = idx - ly * 17;
        const int sy = 2 * by0 + ly - 1;
        const int sx_odd = 2 * bx0 + 2 * c - 1;
        const int sx_even = 2 * bx0 + 2 * c;
        const bool y_ok = (ic < ic_cnt && sy >= 0 && sy < h);
        s_odd[ic][ly][c] = (y_ok && sx_odd >= 0 && sx_odd < w) ? plane[size_t(sy) * w + sx_odd] : real(0.0f);
        s_even[ic][ly][c] = (y_ok && sx_even >= 0 && sx_even < w) ? plane[size_t(sy) * w + sx_even] : real(0.0f);
      }
    }
    const int total_w = 9 * BM * kBK;
    for (int idx = int(tid); idx < total_w; idx += 128) {
      const int ic = idx & 7;
      const int rem = idx >> 3;
      const int m = rem % BM;
      const int tap = rem / BM;
      const int ob16 = (oc0 + m) >> 4, loc = m & 15;
      real wv = real(0.0f);
      if (ic < ic_cnt && ob16 < blocks16)
        wv = weight[(size_t((ic0 + ic) * 9 + tap) * blocks16 + ob16) * 16 + loc];
      s_w[tap][m][ic] = wv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (int ky = 0; ky < 3; ++ky) {
      const int row = 2 * int(sg) + ky;
      // kx = 0 -> s_odd[..][row][0..15]
      // kx = 1 -> s_even[..][row][0..15]
      // kx = 2 -> s_odd[..][row][1..16]
#pragma unroll
      for (int kx = 0; kx < 3; ++kx) {
        const int tap = ky * 3 + kx;
        real8x8 b_frag[2];
        if (kx == 0) {
          simdgroup_load(b_frag[0], &s_odd[0][row][0], kPlane);
          simdgroup_load(b_frag[1], &s_odd[0][row][8], kPlane);
        } else if (kx == 1) {
          simdgroup_load(b_frag[0], &s_even[0][row][0], kPlane);
          simdgroup_load(b_frag[1], &s_even[0][row][8], kPlane);
        } else {
          simdgroup_load(b_frag[0], &s_odd[0][row][1], kPlane);
          simdgroup_load(b_frag[1], &s_odd[0][row][9], kPlane);
        }
#pragma unroll
        for (int m = 0; m < kMTiles; ++m) {
          real8x8 a_frag;
          simdgroup_load(a_frag, &s_w[tap][m * 8][0], kBK);
          simdgroup_multiply_accumulate(acc[m][0], a_frag, b_frag[0], acc[m][0]);
          simdgroup_multiply_accumulate(acc[m][1], a_frag, b_frag[1], acc[m][1]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const int y = by0 + int(sg);
  const int lx = int(lane) & 15, row_half = int(lane) >> 4;  // 2 threads per col -> 4 rows each
  const int xo = bx0 + lx;
  const bool pix_ok = (y < oh && xo < ow);
  const size_t pix = size_t(y) * ow + xo;
#pragma unroll
  for (int m = 0; m < kMTiles; ++m) {
    simdgroup_store(acc[m][0], &s_c[sg][0][0], 16);
    simdgroup_store(acc[m][1], &s_c[sg][0][8], 16);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (pix_ok) {
#pragma unroll
      for (int r = row_half * 4; r < row_half * 4 + 4; ++r) {
        const int oc = oc0 + m * 8 + r;
        if (oc < cout) {
          const float v = s_c[sg][r][lx] + (has_bias ? float(bias[oc]) : 0.0f);
          out[size_t(oc) * out_hw + pix] = real(activate(v, act));
        }
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
}

#define JKP_CONV3X3_S2_SGEMM(NAME, BM)                                                                      \
  template [[host_name(NAME)]] kernel void k_conv3x3_s2_sgemm<BM>(                                          \
      device const real*, constant real*, constant real*, constant int&, constant int&, constant int&,      \
      constant int&, constant int&, constant int&, constant int&, constant int&, device real*, uint3, uint, \
      uint, uint);
JKP_CONV3X3_S2_SGEMM("k_conv3x3_s2_sgemm_m16", 16)
JKP_CONV3X3_S2_SGEMM("k_conv3x3_s2_sgemm_m32", 32)
#endif

// Deformable convolution, step 1. One thread per (kernel tap, pixel): samples every input channel at
// the offset position. col[(ic * 9 + tap) * hw + pixel].
kernel void k_deform_sample(device const real* x [[buffer(0)]], device const real* off [[buffer(1)]],
                            constant int& cin [[buffer(2)]], constant int& h [[buffer(3)]], constant int& w [[buffer(4)]],
                            constant float& max_offset [[buffer(5)]], device real* col [[buffer(6)]],
                            uint gid [[thread_position_in_grid]]) {
  int i = int(gid), hw = h * w;
  if (i >= 9 * hw) return;
  int k = i / hw, pix = i % hw, y = pix / w, xo = pix % w;
  float off_y = off[size_t(2 * k) * hw + pix], off_x = off[size_t(2 * k + 1) * hw + pix];
  float py = float(y - 1 + k / 3) + clampf(off_y, -max_offset, max_offset);
  float px = float(xo - 1 + k % 3) + clampf(off_x, -max_offset, max_offset);
  int idx[4] = {0, 0, 0, 0};
  float wt[4] = {0, 0, 0, 0};
  if (py > -1 && py < h && px > -1 && px < w) bilinear_setup(px, py, w, h, idx, wt);
  for (int ic = 0; ic < cin; ++ic)
    col[(size_t(ic) * 9 + k) * hw + pix] = real(bilinear_apply(x + size_t(ic) * hw, idx, wt));
}

// Deformable convolution, step 2: weighted sum over the sampled columns.
kernel void k_deform_sum(device const real* col [[buffer(0)]], device const real* weight [[buffer(1)]],
                         device const real* bias [[buffer(2)]], constant int& taps [[buffer(3)]],
                         constant int& cout [[buffer(4)]], constant int& hw [[buffer(5)]], constant int& act [[buffer(6)]],
                         device real* out [[buffer(7)]], uint gid [[thread_position_in_grid]]) {
  int i = int(gid);
  if (i >= cout * hw) return;
  int oc = i / hw, pix = i % hw;
  device const real* wk = weight + size_t(oc) * taps;
  float acc = float(bias[oc]);
  for (int j = 0; j < taps; ++j) acc += float(wk[j]) * float(col[size_t(j) * hw + pix]);
  out[i] = real(activate(acc, act));
}

// Deformable convolution, step 2, T output channels per thread (same order per output as k_deform_sum).
// Weights are tap-major, tap = ic * 9 + kernel tap.
template <int T>
kernel void k_deform_sum_tile(device const real* col [[buffer(0)]], constant real4* weight [[buffer(1)]],
                              constant real* bias [[buffer(2)]], constant int& taps [[buffer(3)]],
                              constant int& cout [[buffer(4)]], constant int& hw [[buffer(5)]],
                              constant int& act [[buffer(6)]], device real* out [[buffer(7)]],
                              uint gid [[thread_position_in_grid]]) {
  const int blocks = (cout + T - 1) / T;
  const int i = int(gid);
  if (i >= blocks * hw) return;
  const int ob = i / hw, pix = i % hw, oc0 = ob * T;
  float4 acc[T / 4];
  for (int t = 0; t < T; ++t) acc[t / 4][t % 4] = oc0 + t < cout ? float(bias[oc0 + t]) : 0.0f;
  for (int j = 0; j < taps; ++j) {
    const float4 v = float4(float(col[size_t(j) * hw + pix]));
    constant real4* wp = weight + (j * blocks + ob) * (T / 4);
    for (int q = 0; q < T / 4; ++q) JKP_MAC(acc[q], float4(wp[q]), v);
  }
  for (int t = 0; t < T; ++t)
    if (oc0 + t < cout) out[size_t(oc0 + t) * hw + pix] = real(activate(acc[t / 4][t % 4], act));
}

#define JKP_DEFORM_TILE(T)                                                                                   \
  template [[host_name("k_deform_sum_t" #T)]] kernel void k_deform_sum_tile<T>(                              \
      device const real*, constant real4*, constant real*, constant int&, constant int&, constant int&,     \
      constant int&, device real*, uint);
JKP_DEFORM_TILE(4)
JKP_DEFORM_TILE(8)
JKP_DEFORM_TILE(16)
JKP_DEFORM_TILE(32)

// Vectorized elementwise add + activation (4 elements per thread).
kernel void k_add(device const real* a [[buffer(0)]], device const real* b [[buffer(1)]], constant int& n [[buffer(2)]],
                  constant int& act [[buffer(3)]], device real* out [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
  const int i0 = int(gid) * 4;
  if (i0 >= n) return;
  if (i0 + 4 <= n) {
    const float4 va = float4(reinterpret_cast<device const real4*>(a + i0)[0]);
    const float4 vb = float4(reinterpret_cast<device const real4*>(b + i0)[0]);
    const float4 s = va + vb;
    float4 r;
    if (act == kActNone) {
      r = s;
    } else if (act == kActRelu) {
      r = fmax(s, float4(0.0f));
    } else {
      r = float4(activate(s.x, act), activate(s.y, act), activate(s.z, act), activate(s.w, act));
    }
    reinterpret_cast<device real4*>(out + i0)[0] = real4(r);
  } else {
    for (int i = i0; i < n; ++i) out[i] = real(activate(float(a[i]) + float(b[i]), act));
  }
}

kernel void k_avg_pool(device const real* x [[buffer(0)]], constant int& c [[buffer(1)]], constant int& w [[buffer(2)]],
                       constant int& oh [[buffer(3)]], constant int& ow [[buffer(4)]], constant int& k [[buffer(5)]],
                       device real* out [[buffer(6)]], uint gid [[thread_position_in_grid]]) {
  const int i = int(gid), ohw = oh * ow;
  if (i >= c * ohw) return;
  const int ch = i / ohw, rem = i - ch * ohw, y = rem / ow, xo = rem - y * ow;
  device const real* in = x + size_t(ch) * (oh * k) * w;
  if (k == 2) {
    device const real* r0 = in + size_t(y * 2) * w + xo * 2;
    device const real* r1 = r0 + w;
    const float sum = ((float(r0[0]) + float(r0[1])) + float(r1[0])) + float(r1[1]);
    out[i] = real(sum * 0.25f);
    return;
  }
  if (k == 4) {
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      device const real* r = in + size_t(y * 4 + j) * w + xo * 4;
      const float4 v = float4(reinterpret_cast<device const real4*>(r)[0]);
      sum = (((sum + v.x) + v.y) + v.z) + v.w;
    }
    out[i] = real(sum * 0.0625f);
    return;
  }
  float sum = 0;
  for (int j = 0; j < k; ++j)
    for (int q = 0; q < k; ++q) sum += float(in[(y * k + j) * w + xo * k + q]);
  out[i] = real(sum / float(k * k));
}

// Bilinear, align_corners = true: source position = dst * (in - 1) / (out - 1); sx, sy are those ratios.
kernel void k_upsample(device const real* x [[buffer(0)]], constant int& c [[buffer(1)]], constant int& h [[buffer(2)]],
                       constant int& w [[buffer(3)]], constant int& oh [[buffer(4)]], constant int& ow [[buffer(5)]],
                       constant float& sx [[buffer(6)]], constant float& sy [[buffer(7)]], device real* out [[buffer(8)]],
                       uint gid [[thread_position_in_grid]]) {
  int i = int(gid), ohw = oh * ow;
  if (i >= c * ohw) return;
  int ch = i / ohw, y = (i % ohw) / ow, xo = i % ow;
  float src_x = sx * float(xo), src_y = sy * float(y);
  int x0 = min(int(src_x), w - 1), y0 = min(int(src_y), h - 1);
  int x1 = x0 + (x0 < w - 1 ? 1 : 0), y1 = y0 + (y0 < h - 1 ? 1 : 0);
  float w1 = src_x - float(x0), w0 = 1.0f - w1;
  float h1 = src_y - float(y0), h0 = 1.0f - h1;
  device const real* r0 = x + (size_t(ch) * h + y0) * w;
  device const real* r1 = x + (size_t(ch) * h + y1) * w;
  out[i] = real(h0 * (w0 * float(r0[x0]) + w1 * float(r0[x1])) + h1 * (w0 * float(r1[x0]) + w1 * float(r1[x1])));
}

// Vectorized copy (4 elements per thread).
kernel void k_copy(device const real* src [[buffer(0)]], constant int& n [[buffer(1)]], device real* dst [[buffer(2)]],
                   uint gid [[thread_position_in_grid]]) {
  const int i0 = int(gid) * 4;
  if (i0 >= n) return;
  if (i0 + 4 <= n) {
    reinterpret_cast<device real4*>(dst + i0)[0] = reinterpret_cast<device const real4*>(src + i0)[0];
  } else {
    for (int i = i0; i < n; ++i) dst[i] = src[i];
  }
}

// One thread per pixel.
kernel void k_l2_normalize(device const real* x [[buffer(0)]], constant int& c [[buffer(1)]],
                           constant int& hw [[buffer(2)]], device real* out [[buffer(3)]],
                           uint gid [[thread_position_in_grid]]) {
  int i = int(gid);
  if (i >= hw) return;
  float norm = 0;
  for (int ch = 0; ch < c; ++ch) {
    float v = float(x[size_t(ch) * hw + i]);
    norm += v * v;
  }
  norm = fmax(precise::sqrt(norm), 1e-12f);
  for (int ch = 0; ch < c; ++ch) out[size_t(ch) * hw + i] = real(float(x[size_t(ch) * hw + i]) / norm);
}

// L2 normalization across channels of the cropped region of x (c x h x w) at (left, top); out is
// c x oh x ow. Same arithmetic as k_l2_normalize followed by k_crop. One thread per output pixel.
kernel void k_l2_normalize_crop(device const real* x [[buffer(0)]], constant int& c [[buffer(1)]],
                                constant int& h [[buffer(2)]], constant int& w [[buffer(3)]],
                                constant int& left [[buffer(4)]], constant int& top [[buffer(5)]],
                                constant int& oh [[buffer(6)]], constant int& ow [[buffer(7)]],
                                device real* out [[buffer(8)]], uint gid [[thread_position_in_grid]]) {
  const int i = int(gid), ohw = oh * ow;
  if (i >= ohw) return;
  const int hw = h * w, src = (i / ow + top) * w + i % ow + left;
  float norm = 0;
  for (int ch = 0; ch < c; ++ch) {
    float v = float(x[size_t(ch) * hw + src]);
    norm += v * v;
  }
  norm = fmax(precise::sqrt(norm), 1e-12f);
  for (int ch = 0; ch < c; ++ch) out[size_t(ch) * ohw + i] = real(float(x[size_t(ch) * hw + src]) / norm);
}

// ---------------------------------------------------------------------------------------------
// Pyramid: the concatenation of up to four maps, each upsampled to the full resolution (k_upsample's
// arithmetic, or as is for scale 1). The kernels below compute its values where they are needed
// instead of storing it: 128 channels at full resolution is the largest tensor of the network.
// In FP32 they give exactly what the stored tensor would hold.
// ---------------------------------------------------------------------------------------------

struct PyramidArgs {
  int c[4], h[4], w[4], scale[4];  // per part; c = 0 for an unused part
  float sx[4], sy[4];              // k_upsample's ratios
  int H, W;                        // full resolution
  int left, top;                   // origin of the cropped map inside the pyramid (descriptor kernels)
};

// Where one part is read for a full-resolution pixel.
struct Taps {
  int i00, i01, i10, i11;
  float w0, w1, h0, h1;
  bool direct;
};

inline Taps part_taps(constant PyramidArgs& a, int p, int X, int Y) {
  Taps t;
  const int w = a.w[p], h = a.h[p];
  t.direct = a.scale[p] == 1;
  if (t.direct) {
    t.i00 = t.i01 = t.i10 = t.i11 = Y * w + X;
    t.w0 = t.h0 = 1.0f, t.w1 = t.h1 = 0.0f;
    return t;
  }
  float src_x = a.sx[p] * float(X), src_y = a.sy[p] * float(Y);
  int x0 = min(int(src_x), w - 1), y0 = min(int(src_y), h - 1);
  int x1 = x0 + (x0 < w - 1 ? 1 : 0), y1 = y0 + (y0 < h - 1 ? 1 : 0);
  t.w1 = src_x - float(x0), t.w0 = 1.0f - t.w1;
  t.h1 = src_y - float(y0), t.h0 = 1.0f - t.h1;
  t.i00 = y0 * w + x0, t.i01 = y0 * w + x1, t.i10 = y1 * w + x0, t.i11 = y1 * w + x1;
  return t;
}

// Channel `ch` of part p (stored at m) at those taps.
inline float part_value(device const real* m, constant PyramidArgs& a, int p, int ch, Taps t) {
  device const real* plane = m + size_t(ch) * (a.h[p] * a.w[p]);
  if (t.direct) return float(plane[t.i00]);
  return t.h0 * (t.w0 * float(plane[t.i00]) + t.w1 * float(plane[t.i01])) +
         t.h1 * (t.w0 * float(plane[t.i10]) + t.w1 * float(plane[t.i11]));
}

// 1x1 convolution on a pyramid, T output channels per thread; same accumulation order as
// k_conv2d_tile<T, 1> on the stored pyramid, tap-major weights. Grid: ceil(cout / T) * H * W, pixel fastest.
template <int T>
inline void pyramid_accumulate(device const real* m, constant PyramidArgs& a, int p, int X, int Y,
                               constant real4* weight, int blocks, int ob, thread int& base, thread float4* acc) {
  if (a.c[p] == 0) return;
  const Taps taps = part_taps(a, p, X, Y);
  for (int ch = 0; ch < a.c[p]; ++ch) {
    const float4 v = float4(part_value(m, a, p, ch, taps));
    constant real4* wp = weight + ((base + ch) * blocks + ob) * (T / 4);
    for (int q = 0; q < T / 4; ++q) JKP_MAC(acc[q], float4(wp[q]), v);
  }
  base += a.c[p];
}

template <int T, typename O>
kernel void k_conv1x1_pyramid(device const real* p0 [[buffer(0)]], device const real* p1 [[buffer(1)]],
                              device const real* p2 [[buffer(2)]], device const real* p3 [[buffer(3)]],
                              constant PyramidArgs& a [[buffer(4)]], constant real4* weight [[buffer(5)]],
                              constant real* bias [[buffer(6)]], constant int& has_bias [[buffer(7)]],
                              constant int& cout [[buffer(8)]], constant int& act [[buffer(9)]],
                              device O* out [[buffer(10)]], uint gid [[thread_position_in_grid]]) {
  const int hw = a.H * a.W, blocks = (cout + T - 1) / T;
  const int i = int(gid);
  if (i >= blocks * hw) return;
  const int ob = i / hw, pix = i % hw, Y = pix / a.W, X = pix % a.W, oc0 = ob * T;
  float4 acc[T / 4];
  for (int t = 0; t < T; ++t) acc[t / 4][t % 4] = has_bias && oc0 + t < cout ? float(bias[oc0 + t]) : 0.0f;
  int base = 0;
  pyramid_accumulate<T>(p0, a, 0, X, Y, weight, blocks, ob, base, acc);
  pyramid_accumulate<T>(p1, a, 1, X, Y, weight, blocks, ob, base, acc);
  pyramid_accumulate<T>(p2, a, 2, X, Y, weight, blocks, ob, base, acc);
  pyramid_accumulate<T>(p3, a, 3, X, Y, weight, blocks, ob, base, acc);
  for (int t = 0; t < T; ++t)
    if (oc0 + t < cout) out[size_t(oc0 + t) * hw + pix] = O(activate(acc[t / 4][t % 4], act));
}

#define JKP_CONV_PYRAMID(NAME, T, O)                                                                        \
  template [[host_name(NAME)]] kernel void k_conv1x1_pyramid<T, O>(                                          \
      device const real*, device const real*, device const real*, device const real*, constant PyramidArgs&, \
      constant real4*, constant real*, constant int&, constant int&, constant int&, device O*, uint);
JKP_CONV_PYRAMID("k_conv1x1_pyramid_t4", 4, real)
JKP_CONV_PYRAMID("k_conv1x1_pyramid_t8", 8, real)
JKP_CONV_PYRAMID("k_conv1x1_pyramid_t16", 16, real)

// 1x1 convolution on a pyramid with threadgroup-cached weights and 2 horizontal pixels per thread.
// Threadgroup: (32, 8) = 256 threads; spatial tile: 64x8 pixels, ob = tg_id.z.
template <int T>
inline void pyramid_accum_part_smem(device const real* mp, constant PyramidArgs& a, int p, int base, int X0, int X1,
                                    int Y, bool ok0, bool ok1, threadgroup const float4* s_w, thread float4* acc0,
                                    thread float4* acc1) {
  constexpr int kT4 = T / 4;
  const int cp = a.c[p];
  if (cp == 0) return;
  const size_t pplane = size_t(a.h[p]) * a.w[p];
  if (a.scale[p] == 1) {
    const int idx0 = ok0 ? Y * a.w[p] + X0 : 0;
    const int idx1 = ok1 ? Y * a.w[p] + X1 : 0;
    for (int ch = 0; ch < cp; ++ch) {
      device const real* pl = mp + size_t(ch) * pplane;
      const float4 v0 = float4(ok0 ? float(pl[idx0]) : 0.0f);
      const float4 v1 = float4(ok1 ? float(pl[idx1]) : 0.0f);
      threadgroup const float4* wp = s_w + (base + ch) * kT4;
      for (int q = 0; q < kT4; ++q) {
        const float4 wt = wp[q];
        JKP_MAC(acc0[q], wt, v0);
        JKP_MAC(acc1[q], wt, v1);
      }
    }
    return;
  }
  const Taps t0 = ok0 ? part_taps(a, p, X0, Y) : Taps{};
  const Taps t1 = ok1 ? part_taps(a, p, X1, Y) : Taps{};
  for (int ch = 0; ch < cp; ++ch) {
    device const real* pl = mp + size_t(ch) * pplane;
    const float4 v0 = float4(ok0 ? (t0.h0 * (t0.w0 * float(pl[t0.i00]) + t0.w1 * float(pl[t0.i01])) +
                                    t0.h1 * (t0.w0 * float(pl[t0.i10]) + t0.w1 * float(pl[t0.i11])))
                                 : 0.0f);
    const float4 v1 = float4(ok1 ? (t1.h0 * (t1.w0 * float(pl[t1.i00]) + t1.w1 * float(pl[t1.i01])) +
                                    t1.h1 * (t1.w0 * float(pl[t1.i10]) + t1.w1 * float(pl[t1.i11])))
                                 : 0.0f);
    threadgroup const float4* wp = s_w + (base + ch) * kT4;
    for (int q = 0; q < kT4; ++q) {
      const float4 wt = wp[q];
      JKP_MAC(acc0[q], wt, v0);
      JKP_MAC(acc1[q], wt, v1);
    }
  }
}

template <int T, typename O>
kernel void k_conv1x1_pyramid_smem(device const real* p0 [[buffer(0)]], device const real* p1 [[buffer(1)]],
                                   device const real* p2 [[buffer(2)]], device const real* p3 [[buffer(3)]],
                                   constant PyramidArgs& a [[buffer(4)]], constant real4* weight [[buffer(5)]],
                                   constant real* bias [[buffer(6)]], constant int& has_bias [[buffer(7)]],
                                   constant int& cout [[buffer(8)]], constant int& act [[buffer(9)]],
                                   device O* out [[buffer(10)]], uint3 tg_id [[threadgroup_position_in_grid]],
                                   uint3 lid [[thread_position_in_threadgroup]]) {
  constexpr int kT4 = T / 4;
  threadgroup float4 s_w[128 * kT4];
  const int tx = int(lid.x), ty = int(lid.y), tid = ty * 32 + tx;
  const int ob = int(tg_id.z), oc0 = ob * T;
  const int blocks = (cout + T - 1) / T;
  const int total_c = a.c[0] + a.c[1] + a.c[2] + a.c[3];

  const int w_total = total_c * kT4;
  for (int idx = tid; idx < w_total; idx += 256) {
    const int q = idx % kT4, ch = idx / kT4;
    s_w[idx] = float4(weight[(size_t(ch) * blocks + ob) * kT4 + q]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int Y = int(tg_id.y) * 8 + ty;
  if (Y >= a.H) return;
  const int X0 = int(tg_id.x) * 64 + tx, X1 = X0 + 32;
  const bool ok0 = X0 < a.W, ok1 = X1 < a.W;
  if (!ok0 && !ok1) return;

  float4 acc0[kT4], acc1[kT4];
  for (int t = 0; t < T; ++t) {
    const float bv = (has_bias && oc0 + t < cout) ? float(bias[oc0 + t]) : 0.0f;
    acc0[t / 4][t % 4] = bv;
    acc1[t / 4][t % 4] = bv;
  }
  int base = 0;
  pyramid_accum_part_smem<T>(p0, a, 0, base, X0, X1, Y, ok0, ok1, s_w, acc0, acc1);
  base += a.c[0];
  pyramid_accum_part_smem<T>(p1, a, 1, base, X0, X1, Y, ok0, ok1, s_w, acc0, acc1);
  base += a.c[1];
  pyramid_accum_part_smem<T>(p2, a, 2, base, X0, X1, Y, ok0, ok1, s_w, acc0, acc1);
  base += a.c[2];
  pyramid_accum_part_smem<T>(p3, a, 3, base, X0, X1, Y, ok0, ok1, s_w, acc0, acc1);

  const size_t hw = size_t(a.H) * a.W;
  if (ok0) {
    const size_t pix = size_t(Y) * a.W + X0;
    for (int t = 0; t < T; ++t)
      if (oc0 + t < cout) out[size_t(oc0 + t) * hw + pix] = O(activate(acc0[t / 4][t % 4], act));
  }
  if (ok1) {
    const size_t pix = size_t(Y) * a.W + X1;
    for (int t = 0; t < T; ++t)
      if (oc0 + t < cout) out[size_t(oc0 + t) * hw + pix] = O(activate(acc1[t / 4][t % 4], act));
  }
}

#define JKP_CONV_PYRAMID_SMEM(NAME, T, O)                                                                   \
  template [[host_name(NAME)]] kernel void k_conv1x1_pyramid_smem<T, O>(                                    \
      device const real*, device const real*, device const real*, device const real*, constant PyramidArgs&,\
      constant real4*, constant real*, constant int&, constant int&, constant int&, device O*, uint3, uint3);
JKP_CONV_PYRAMID_SMEM("k_conv1x1_pyramid_smem_t4", 4, real)
JKP_CONV_PYRAMID_SMEM("k_conv1x1_pyramid_smem_t8", 8, real)
JKP_CONV_PYRAMID_SMEM("k_conv1x1_pyramid_smem_t16", 16, real)

// Factored 1x1 pyramid fusion: part 0 (scale 1) is convolved on the fly with W[0..c0), while coarse parts
// q1, q2, q3 have ALREADY been convolved at their native resolutions to `cout` float channels and are just
// bilinearly upsampled and added (4x fewer MACs and 4x fewer bilinear loads at full resolution!).
// Threadgroup: (32, 8) = 256 threads; spatial tile: 64x8 (2 horizontal pixels/thread).
template <int T, typename O>
kernel void k_conv1x1_pyramid_fuse(device const real* p0 [[buffer(0)]], device const real* q1 [[buffer(1)]],
                                   device const real* q2 [[buffer(2)]], device const real* q3 [[buffer(3)]],
                                   constant PyramidArgs& a [[buffer(4)]], constant real4* weight [[buffer(5)]],
                                   constant real* bias [[buffer(6)]], constant int& has_bias [[buffer(7)]],
                                   constant int& cout [[buffer(8)]], constant int& act [[buffer(9)]],
                                   device O* out [[buffer(10)]], uint3 tg_id [[threadgroup_position_in_grid]],
                                   uint3 lid [[thread_position_in_threadgroup]]) {
  constexpr int kT4 = T / 4;
  threadgroup float4 s_w[64 * kT4];
  const int tx = int(lid.x), ty = int(lid.y), tid = ty * 32 + tx;
  const int ob = int(tg_id.z), oc0 = ob * T;
  const int blocks = (cout + T - 1) / T;
  const int c0 = a.c[0];

  const int w_total = c0 * kT4;
  for (int idx = tid; idx < w_total; idx += 256) {
    const int q = idx % kT4, ch = idx / kT4;
    s_w[idx] = float4(weight[(size_t(ch) * blocks + ob) * kT4 + q]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int Y = int(tg_id.y) * 8 + ty;
  if (Y >= a.H) return;
  const int X0 = int(tg_id.x) * 64 + tx, X1 = X0 + 32;
  const bool ok0 = X0 < a.W, ok1 = X1 < a.W;
  if (!ok0 && !ok1) return;

  float4 acc0[kT4], acc1[kT4];
#pragma unroll
  for (int t = 0; t < T; ++t) {
    const float bv = (has_bias && oc0 + t < cout) ? float(bias[oc0 + t]) : 0.0f;
    acc0[t / 4][t % 4] = bv;
    acc1[t / 4][t % 4] = bv;
  }

  // Part 0 (scale 1, direct).
  const size_t hw0 = size_t(a.h[0]) * a.w[0];
  const int idx0 = ok0 ? Y * a.w[0] + X0 : 0;
  const int idx1 = ok1 ? Y * a.w[0] + X1 : 0;
  for (int ch = 0; ch < c0; ++ch) {
    device const real* pl = p0 + size_t(ch) * hw0;
    const float4 v0 = float4(ok0 ? float(pl[idx0]) : 0.0f);
    const float4 v1 = float4(ok1 ? float(pl[idx1]) : 0.0f);
    threadgroup const float4* wp = s_w + ch * kT4;
#pragma unroll
    for (int q = 0; q < kT4; ++q) {
      const float4 wt = wp[q];
      JKP_MAC(acc0[q], wt, v0);
      JKP_MAC(acc1[q], wt, v1);
    }
  }

  // Coarse parts 1..3: bilinearly sample the pre-convolved `cout`-channel maps.
  device const real* qs[3] = {q1, q2, q3};
#pragma unroll
  for (int p = 1; p < 4; ++p) {
    if (a.c[p] == 0) continue;
    const size_t phw = size_t(a.h[p]) * a.w[p];
    const Taps t0 = ok0 ? part_taps(a, p, X0, Y) : Taps{};
    const Taps t1 = ok1 ? part_taps(a, p, X1, Y) : Taps{};
    device const real* qp = qs[p - 1];
#pragma unroll
    for (int t = 0; t < T; ++t) {
      const int oc = oc0 + t;
      if (oc >= cout) continue;
      device const real* pl = qp + size_t(oc) * phw;
      if (ok0) {
        const float v = t0.direct ? float(pl[t0.i00])
                                  : (t0.h0 * (t0.w0 * float(pl[t0.i00]) + t0.w1 * float(pl[t0.i01])) +
                                     t0.h1 * (t0.w0 * float(pl[t0.i10]) + t0.w1 * float(pl[t0.i11])));
        acc0[t / 4][t % 4] += v;
      }
      if (ok1) {
        const float v = t1.direct ? float(pl[t1.i00])
                                  : (t1.h0 * (t1.w0 * float(pl[t1.i00]) + t1.w1 * float(pl[t1.i01])) +
                                     t1.h1 * (t1.w0 * float(pl[t1.i10]) + t1.w1 * float(pl[t1.i11])));
        acc1[t / 4][t % 4] += v;
      }
    }
  }

  const size_t hw = size_t(a.H) * a.W;
  if (ok0) {
    const size_t pix = size_t(Y) * a.W + X0;
#pragma unroll
    for (int t = 0; t < T; ++t)
      if (oc0 + t < cout) out[size_t(oc0 + t) * hw + pix] = O(activate(acc0[t / 4][t % 4], act));
  }
  if (ok1) {
    const size_t pix = size_t(Y) * a.W + X1;
#pragma unroll
    for (int t = 0; t < T; ++t)
      if (oc0 + t < cout) out[size_t(oc0 + t) * hw + pix] = O(activate(acc1[t / 4][t % 4], act));
  }
}

#define JKP_CONV_PYRAMID_FUSE(NAME, T, O)                                                                   \
  template [[host_name(NAME)]] kernel void k_conv1x1_pyramid_fuse<T, O>(                                    \
      device const real*, device const real*, device const real*, device const real*, constant PyramidArgs&,\
      constant real4*, constant real*, constant int&, constant int&, constant int&, device O*, uint3, uint3);
JKP_CONV_PYRAMID_FUSE("k_conv1x1_pyramid_fuse_t4", 4, real)
JKP_CONV_PYRAMID_FUSE("k_conv1x1_pyramid_fuse_t8", 8, real)
JKP_CONV_PYRAMID_FUSE("k_conv1x1_pyramid_fuse_t16", 16, real)

// L2 norm across the channels of the pyramid at one pixel, as k_l2_normalize computes it.
inline float pyramid_norm(device const real* p0, device const real* p1, device const real* p2, device const real* p3,
                          constant PyramidArgs& a, thread const Taps* taps) {
  float norm = 0;
  for (int ch = 0; ch < a.c[0]; ++ch) { float v = part_value(p0, a, 0, ch, taps[0]); norm += v * v; }
  for (int ch = 0; ch < a.c[1]; ++ch) { float v = part_value(p1, a, 1, ch, taps[1]); norm += v * v; }
  for (int ch = 0; ch < a.c[2]; ++ch) { float v = part_value(p2, a, 2, ch, taps[2]); norm += v * v; }
  for (int ch = 0; ch < a.c[3]; ++ch) { float v = part_value(p3, a, 3, ch, taps[3]); norm += v * v; }
  return fmax(precise::sqrt(norm), 1e-12f);
}

// ---------------------------------------------------------------------------------------------
// Detection kernels
// ---------------------------------------------------------------------------------------------

// Separable (2r+1) max filter, window clipped at the borders. dir 0 = along x, 1 = along y.
kernel void k_max_filter(device const float* src [[buffer(0)]], constant int& w [[buffer(1)]],
                         constant int& h [[buffer(2)]], constant int& r [[buffer(3)]], constant int& dir [[buffer(4)]],
                         device float* dst [[buffer(5)]], uint gid [[thread_position_in_grid]]) {
  int i = int(gid);
  if (i >= w * h) return;
  int y = i / w, x = i % w;
  float m = src[i];
  if (dir == 0) {
    for (int k = max(0, x - r); k <= min(w - 1, x + r); ++k) m = fmax(m, src[y * w + k]);
  } else {
    for (int k = max(0, y - r); k <= min(h - 1, y + r); ++k) m = fmax(m, src[k * w + x]);
  }
  dst[i] = m;
}

// Single-pass 2D threadgroup-memory (2r+1)x(2r+1) max filter (r <= 4), 32x8 output tile.
// Threadgroup: (32, 8) = 256 threads. Eliminates the intermediate horizontal-pass buffer.
kernel void k_max_filter_2d(device const float* src [[buffer(0)]], constant int& w [[buffer(1)]],
                            constant int& h [[buffer(2)]], constant int& r [[buffer(3)]],
                            device float* dst [[buffer(4)]], uint3 tg_id [[threadgroup_position_in_grid]],
                            uint3 lid [[thread_position_in_threadgroup]]) {
  threadgroup float s_tile[16 * 40];
  threadgroup float s_row[16 * 32];
  const int tx = int(lid.x), ty = int(lid.y), tid = ty * 32 + tx;
  const int x0 = int(tg_id.x) * 32, y0 = int(tg_id.y) * 8;
  const int tw = 32 + 2 * r, th = 8 + 2 * r, total = tw * th;
  for (int idx = tid; idx < total; idx += 256) {
    const int ly = idx / tw, lx = idx - ly * tw;
    const int sy = min(max(y0 + ly - r, 0), h - 1);
    const int sx = min(max(x0 + lx - r, 0), w - 1);
    s_tile[idx] = src[size_t(sy) * w + sx];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int win = 2 * r + 1;
  for (int ly = ty; ly < th; ly += 8) {
    const int base = ly * tw + tx;
    float m = s_tile[base];
    for (int dx = 1; dx < win; ++dx) m = fmax(m, s_tile[base + dx]);
    s_row[ly * 32 + tx] = m;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int y = y0 + ty, x = x0 + tx;
  if (y < h && x < w) {
    float m = s_row[ty * 32 + tx];
    for (int dy = 1; dy < win; ++dy) m = fmax(m, s_row[(ty + dy) * 32 + tx]);
    dst[size_t(y) * w + x] = m;
  }
}

// Fused 2D max filter + k_nms_init (r = kRadius = 2): mask[i] = (s[i] == max_window(s)[i]) ? 1 : 0.
kernel void k_nms_init_2d(device const float* s [[buffer(0)]], constant int& w [[buffer(1)]],
                          constant int& h [[buffer(2)]], device float* mask [[buffer(3)]],
                          uint3 tg_id [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {
  constexpr int r = kRadius, tw = 32 + 2 * r, th = 8 + 2 * r, total = tw * th;
  threadgroup float s_tile[12 * 36];
  threadgroup float s_row[12 * 32];
  const int tx = int(lid.x), ty = int(lid.y), tid = ty * 32 + tx;
  const int x0 = int(tg_id.x) * 32, y0 = int(tg_id.y) * 8;
  for (int idx = tid; idx < total; idx += 256) {
    const int ly = idx / tw, lx = idx - ly * tw;
    const int sy = min(max(y0 + ly - r, 0), h - 1), sx = min(max(x0 + lx - r, 0), w - 1);
    s_tile[idx] = s[size_t(sy) * w + sx];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int ly = ty; ly < th; ly += 8) {
    const int base = ly * tw + tx;
    float m = s_tile[base];
#pragma unroll
    for (int dx = 1; dx < 2 * r + 1; ++dx) m = fmax(m, s_tile[base + dx]);
    s_row[ly * 32 + tx] = m;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int y = y0 + ty, x = x0 + tx;
  if (y < h && x < w) {
    float m = s_row[ty * 32 + tx];
#pragma unroll
    for (int dy = 1; dy < 2 * r + 1; ++dy) m = fmax(m, s_row[(ty + dy) * 32 + tx]);
    const size_t i = size_t(y) * w + x;
    mask[i] = (s_tile[(ty + r) * tw + tx + r] == m) ? 1.0f : 0.0f;
  }
}

// Fused 2D max filter(mask) + k_nms_suppress (r = kRadius = 2): writes pooled_mask and supp.
kernel void k_nms_suppress_2d(device const float* s [[buffer(0)]], device const float* mask [[buffer(1)]],
                              constant int& w [[buffer(2)]], constant int& h [[buffer(3)]],
                              device float* pooled_mask [[buffer(4)]], device float* supp [[buffer(5)]],
                              uint3 tg_id [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {
  constexpr int r = kRadius, tw = 32 + 2 * r, th = 8 + 2 * r, total = tw * th;
  threadgroup float s_tile[12 * 36];
  threadgroup float s_row[12 * 32];
  const int tx = int(lid.x), ty = int(lid.y), tid = ty * 32 + tx;
  const int x0 = int(tg_id.x) * 32, y0 = int(tg_id.y) * 8;
  for (int idx = tid; idx < total; idx += 256) {
    const int ly = idx / tw, lx = idx - ly * tw;
    const int sy = min(max(y0 + ly - r, 0), h - 1), sx = min(max(x0 + lx - r, 0), w - 1);
    s_tile[idx] = mask[size_t(sy) * w + sx];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int ly = ty; ly < th; ly += 8) {
    const int base = ly * tw + tx;
    float m = s_tile[base];
#pragma unroll
    for (int dx = 1; dx < 2 * r + 1; ++dx) m = fmax(m, s_tile[base + dx]);
    s_row[ly * 32 + tx] = m;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int y = y0 + ty, x = x0 + tx;
  if (y < h && x < w) {
    float m = s_row[ty * 32 + tx];
#pragma unroll
    for (int dy = 1; dy < 2 * r + 1; ++dy) m = fmax(m, s_row[(ty + dy) * 32 + tx]);
    const size_t i = size_t(y) * w + x;
    pooled_mask[i] = m;
    supp[i] = m > 0.0f ? 0.0f : s[i];
  }
}

// Fused 2D max filter(supp) + k_nms_update (r = kRadius = 2): updates mask in place.
kernel void k_nms_update_2d(device const float* supp [[buffer(0)]], device const float* pooled_mask [[buffer(1)]],
                            constant int& w [[buffer(2)]], constant int& h [[buffer(3)]],
                            device float* mask [[buffer(4)]], uint3 tg_id [[threadgroup_position_in_grid]],
                            uint3 lid [[thread_position_in_threadgroup]]) {
  constexpr int r = kRadius, tw = 32 + 2 * r, th = 8 + 2 * r, total = tw * th;
  threadgroup float s_tile[12 * 36];
  threadgroup float s_row[12 * 32];
  const int tx = int(lid.x), ty = int(lid.y), tid = ty * 32 + tx;
  const int x0 = int(tg_id.x) * 32, y0 = int(tg_id.y) * 8;
  for (int idx = tid; idx < total; idx += 256) {
    const int ly = idx / tw, lx = idx - ly * tw;
    const int sy = min(max(y0 + ly - r, 0), h - 1), sx = min(max(x0 + lx - r, 0), w - 1);
    s_tile[idx] = supp[size_t(sy) * w + sx];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int ly = ty; ly < th; ly += 8) {
    const int base = ly * tw + tx;
    float m = s_tile[base];
#pragma unroll
    for (int dx = 1; dx < 2 * r + 1; ++dx) m = fmax(m, s_tile[base + dx]);
    s_row[ly * 32 + tx] = m;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int y = y0 + ty, x = x0 + tx;
  if (y < h && x < w) {
    float m = s_row[ty * 32 + tx];
#pragma unroll
    for (int dy = 1; dy < 2 * r + 1; ++dy) m = fmax(m, s_row[(ty + dy) * 32 + tx]);
    const size_t i = size_t(y) * w + x;
    if (s_tile[(ty + r) * tw + tx + r] == m && !(pooled_mask[i] > 0.0f)) mask[i] = 1.0f;
  }
}

// mask = 1 where the score is the maximum of its window.
kernel void k_nms_init(device const float* s [[buffer(0)]], device const float* pooled [[buffer(1)]],
                       constant int& n [[buffer(2)]], device float* mask [[buffer(3)]],
                       uint gid [[thread_position_in_grid]]) {
  int i = int(gid);
  if (i >= n) return;
  mask[i] = s[i] == pooled[i] ? 1.0f : 0.0f;
}

// Scores with everything near a current maximum (pooled_mask > 0) set to zero.
kernel void k_nms_suppress(device const float* s [[buffer(0)]], device const float* pooled_mask [[buffer(1)]],
                           constant int& n [[buffer(2)]], device float* supp_scores [[buffer(3)]],
                           uint gid [[thread_position_in_grid]]) {
  int i = int(gid);
  if (i >= n) return;
  supp_scores[i] = pooled_mask[i] > 0 ? 0.0f : s[i];
}

// Adds the maxima of the suppressed scores to the mask.
kernel void k_nms_update(device const float* supp_scores [[buffer(0)]], device const float* pooled_supp [[buffer(1)]],
                         device const float* pooled_mask [[buffer(2)]], constant int& n [[buffer(3)]],
                         device float* mask [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
  int i = int(gid);
  if (i >= n) return;
  bool suppressed = pooled_mask[i] > 0;
  if (supp_scores[i] == pooled_supp[i] && !suppressed) mask[i] = 1.0f;
}

// nms = score at maxima away from the border, zero elsewhere.
kernel void k_nms_final(device const float* s [[buffer(0)]], device const float* mask [[buffer(1)]],
                        constant int& w [[buffer(2)]], constant int& h [[buffer(3)]], constant int& r [[buffer(4)]],
                        device float* nms [[buffer(5)]], uint gid [[thread_position_in_grid]]) {
  int i = int(gid);
  if (i >= w * h) return;
  int y = i / w, x = i % w;
  bool border = x < r || y < r || x >= w - r || y >= h - r;
  nms[i] = (mask[i] > 0 && !border) ? s[i] : 0.0f;
}

inline bool selected(float v, int mode, float th) { return mode == kGreater ? v > th : v == th; }

// Ordered compaction of {i : selected(v[i])}. The exclusive prefix sum over the block counts runs on
// the host between the two kernels (the buffers are shared memory).
// 1. One thread per block of kScanBlock elements counts the selected elements.
kernel void k_select_count(device const float* v [[buffer(0)]], constant int& n [[buffer(1)]],
                           constant int& mode [[buffer(2)]], constant float& th [[buffer(3)]],
                           device uint* counts [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
  int b = int(gid), begin = b * kScanBlock;
  if (begin >= n) return;
  int end = min(n, begin + kScanBlock);
  uint count = 0;
  for (int i = begin; i < end; ++i) count += selected(v[i], mode, th) ? 1u : 0u;
  counts[b] = count;
}
// 2. One thread per block writes its indices at the block offset; only the first `limit` are kept.
kernel void k_select_write(device const float* v [[buffer(0)]], constant int& n [[buffer(1)]],
                           constant int& mode [[buffer(2)]], constant float& th [[buffer(3)]],
                           device const uint* offsets [[buffer(4)]], constant uint& limit [[buffer(5)]],
                           device int* out [[buffer(6)]], uint gid [[thread_position_in_grid]]) {
  int b = int(gid), begin = b * kScanBlock;
  if (begin >= n) return;
  int end = min(n, begin + kScanBlock);
  uint pos = offsets[b];
  for (int i = begin; i < end && pos < limit; ++i)
    if (selected(v[i], mode, th)) out[pos++] = i;
}

// Radix select: histogram of 16 bits of the float bits, over the values whose higher bits equal `prefix`.
// Values are non-negative, so the bit patterns order like the floats.
kernel void k_histogram(device const float* v [[buffer(0)]], constant int& n [[buffer(1)]],
                        constant uint& mask [[buffer(2)]], constant uint& prefix [[buffer(3)]],
                        constant int& shift [[buffer(4)]], device atomic_uint* hist [[buffer(5)]],
                        uint gid [[thread_position_in_grid]]) {
  int i = int(gid);
  if (i >= n) return;
  uint bits = as_type<uint>(v[i]);
  if ((bits & mask) == prefix) atomic_fetch_add_explicit(&hist[(bits >> shift) & 65535u], 1u, memory_order_relaxed);
}

// Rank sort of k indices by (value descending, index ascending). One thread per element counts the
// elements that come before it; the keys are distinct, so every rank is used exactly once.
kernel void k_rank_sort(device const float* v [[buffer(0)]], device const int* idx [[buffer(1)]],
                        constant int& k [[buffer(2)]], device int* sorted [[buffer(3)]],
                        uint gid [[thread_position_in_grid]]) {
  int i = int(gid);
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

// Fast zero-fill for uint buffers inside the active compute encoder (4 uints/thread).
kernel void k_zero_u32(device uint* dst [[buffer(0)]], constant int& n [[buffer(1)]],
                       uint gid [[thread_position_in_grid]]) {
  const int i0 = int(gid) * 4;
  if (i0 >= n) return;
  if (i0 + 4 <= n) {
    reinterpret_cast<device packed_uint4*>(dst + i0)[0] = uint4(0u);
  } else {
    for (int i = i0; i < n; ++i) dst[i] = 0u;
  }
}

// Coalesced SIMD-group parallel count & write for ordered compaction (1 threadgroup of 256 threads per kScanBlock).
kernel void k_select_count_blk(device const float* v [[buffer(0)]], constant int& n [[buffer(1)]],
                               constant int& mode [[buffer(2)]], constant float& th [[buffer(3)]],
                               device uint* counts [[buffer(4)]], uint tg_id [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  const int idx = int(tg_id) * kScanBlock + int(tid);
  const uint hit = (idx < n && selected(v[idx], mode, th)) ? 1u : 0u;
  const uint ssum = simd_sum(hit);
  threadgroup uint sg_sums[8];
  if (lane == 0) sg_sums[sg] = ssum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    uint total = 0u;
#pragma unroll
    for (int s = 0; s < 8; ++s) total += sg_sums[s];
    counts[tg_id] = total;
  }
}

// Parallel exclusive prefix sum over block counts in one 256-thread threadgroup; counts[blocks] = total.
kernel void k_select_scan_blk(device uint* counts [[buffer(0)]], constant int& blocks [[buffer(1)]],
                              uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint s_tot[256];
  const int chunk = (blocks + 255) / 256;
  const int start = int(tid) * chunk, end = min(blocks, start + chunk);
  uint local_sum = 0u;
  for (int b = start; b < end; ++b) local_sum += counts[b];
  s_tot[tid] = local_sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int off = 1; off < 256; off <<= 1) {
    const uint prev = int(tid) >= off ? s_tot[tid - off] : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s_tot[tid] += prev;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  uint run_sum = s_tot[tid] - local_sum;
  for (int b = start; b < end; ++b) {
    const uint c = counts[b];
    counts[b] = run_sum;
    run_sum += c;
  }
  if (tid == 255) counts[blocks] = s_tot[255];
}

kernel void k_select_write_blk(device const float* v [[buffer(0)]], constant int& n [[buffer(1)]],
                               constant int& mode [[buffer(2)]], constant float& th [[buffer(3)]],
                               device const uint* offsets [[buffer(4)]], constant uint& limit [[buffer(5)]],
                               device int* out [[buffer(6)]], uint tg_id [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  const uint base = offsets[tg_id];
  if (base >= limit) return;
  const int idx = int(tg_id) * kScanBlock + int(tid);
  const uint hit = (idx < n && selected(v[idx], mode, th)) ? 1u : 0u;
  const uint sg_rank = simd_prefix_exclusive_sum(hit);
  const uint sg_tot = simd_sum(hit);
  threadgroup uint sg_totals[8];
  if (lane == 0) sg_totals[sg] = sg_tot;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint sg_off = 0u;
  for (uint s = 0; s < sg; ++s) sg_off += sg_totals[s];
  if (hit) {
    const uint pos = base + sg_off + sg_rank;
    if (pos < limit) out[pos] = idx;
  }
}

// Device-driven radix select: state[0]=prefix, state[1]=mask, state[2]=remaining, state[3]=above, state[4]=kept.
kernel void k_radix_init(device uint* state [[buffer(0)]], constant uint& best [[buffer(1)]],
                         device const uint* total_ptr [[buffer(2)]], constant int& clamp_total [[buffer(3)]],
                         uint gid [[thread_position_in_grid]]) {
  if (gid == 0) {
    const uint kept = clamp_total ? min(best, total_ptr[0]) : best;
    state[0] = 0u;
    state[1] = 0u;
    state[2] = kept;
    state[3] = 0u;
    state[4] = kept;
  }
}

kernel void k_histogram_dev(device const float* v [[buffer(0)]], constant int& n [[buffer(1)]],
                            constant int& shift [[buffer(2)]], device const uint* state [[buffer(3)]],
                            device atomic_uint* hist [[buffer(4)]], uint tg_id [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
  if (state[4] == 0u) return;
  threadgroup atomic_uint s_zero;
  if (tid == 0) atomic_store_explicit(&s_zero, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint prefix = state[0], mask = state[1];
  const int base = int(tg_id) * 1024 + int(tid);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = base + k * 256;
    if (i < n) {
      const uint bits = as_type<uint>(v[i]);
      if ((bits & mask) == prefix) {
        const uint bin = (bits >> shift) & 65535u;
        if (bin == 0u) atomic_fetch_add_explicit(&s_zero, 1u, memory_order_relaxed);
        else atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    const uint z = atomic_load_explicit(&s_zero, memory_order_relaxed);
    if (z > 0u) atomic_fetch_add_explicit(&hist[0], z, memory_order_relaxed);
  }
}

kernel void k_radix_step(device const uint* hist [[buffer(0)]], device uint* state [[buffer(1)]],
                         constant int& shift [[buffer(2)]], uint tid [[thread_index_in_threadgroup]]) {
  if (state[4] == 0u) return;
  threadgroup uint s_blk[256];
  const uint grp = 255u - tid;
  const uint b0 = grp * 256u;
  uint sum = 0u;
  for (uint k = 0u; k < 256u; ++k) sum += hist[b0 + k];
  s_blk[tid] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint rem = state[2];
    uint g = 0u;
    while (g < 255u && s_blk[g] < rem) {
      rem -= s_blk[g];
      ++g;
    }
    const uint tgrp = 255u - g;
    const uint lo = tgrp * 256u;
    uint bin = lo + 255u;
    while (bin > lo && hist[bin] < rem) {
      rem -= hist[bin];
      --bin;
    }
    state[0] |= (bin << shift);
    state[1] |= (65535u << shift);
    state[2] = rem;
    state[3] = state[4] - rem;
  }
}

kernel void k_select_count_blk_dev(device const float* v [[buffer(0)]], constant int& n [[buffer(1)]],
                                   constant int& mode [[buffer(2)]], device const uint* state [[buffer(3)]],
                                   device uint* counts [[buffer(4)]], uint tg_id [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
  if (state[4] == 0u) return;
  const int idx = int(tg_id) * kScanBlock + int(tid);
  const float th = as_type<float>(state[0]);
  const uint hit = (idx < n && selected(v[idx], mode, th)) ? 1u : 0u;
  const uint ssum = simd_sum(hit);
  threadgroup uint sg_sums[8];
  if (lane == 0) sg_sums[sg] = ssum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    uint total = 0u;
#pragma unroll
    for (int s = 0; s < 8; ++s) total += sg_sums[s];
    counts[tg_id] = total;
  }
}

kernel void k_select_write_blk_dev(device const float* v [[buffer(0)]], constant int& n [[buffer(1)]],
                                   constant int& mode [[buffer(2)]], device const uint* offsets [[buffer(3)]],
                                   device const uint* state [[buffer(4)]], device int* out [[buffer(5)]],
                                   uint tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  if (state[4] == 0u) return;
  const uint limit = mode == kGreater ? state[3] : state[2];
  const uint base = offsets[tg_id];
  if (base >= limit) return;
  const int out_off = mode == kGreater ? 0 : int(state[3]);
  const int idx = int(tg_id) * kScanBlock + int(tid);
  const float th = as_type<float>(state[0]);
  const uint hit = (idx < n && selected(v[idx], mode, th)) ? 1u : 0u;
  const uint sg_rank = simd_prefix_exclusive_sum(hit);
  const uint sg_tot = simd_sum(hit);
  threadgroup uint sg_totals[8];
  if (lane == 0) sg_totals[sg] = sg_tot;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint sg_off = 0u;
  for (uint s = 0; s < sg; ++s) sg_off += sg_totals[s];
  if (hit) {
    const uint pos = base + sg_off + sg_rank;
    if (pos < limit) out[out_off + int(pos)] = idx;
  }
}

// Threadgroup-tiled rank sort (256-thread blocks): loads idx/v into threadgroup memory once per tile
// instead of k random gathers per thread. Reads k = int(state[4]).
kernel void k_rank_sort_dev(device const float* v [[buffer(0)]], device const int* idx [[buffer(1)]],
                            device const uint* state [[buffer(2)]], device int* sorted [[buffer(3)]],
                            uint tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const int k = int(state[4]);
  if (k <= 0) return;
  threadgroup int s_id[256];
  threadgroup float s_val[256];
  const int i = int(tg_id) * 256 + int(tid);
  const bool active = i < k;
  const int id = active ? idx[i] : 0;
  const float vi = active ? v[id] : 0.0f;
  int rank = 0;
  for (int base = 0; base < k; base += 256) {
    const int j = base + int(tid);
    if (j < k) {
      const int jd = idx[j];
      s_id[tid] = jd;
      s_val[tid] = v[jd];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (active) {
      const int cnt = min(256, k - base);
      for (int q = 0; q < cnt; ++q) {
        const float vj = s_val[q];
        const int jd = s_id[q];
        rank += (vj > vi || (vj == vi && jd < id)) ? 1 : 0;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (active) sorted[rank] = id;
}

// Soft-argmax refinement in a 5x5 window (temperature 0.1); outside the map counts as score 0.
// One thread per keypoint.
kernel void k_refine(device const float* s [[buffer(0)]], constant int& w [[buffer(1)]], constant int& h [[buffer(2)]],
                     device const int* idx [[buffer(3)]], constant int& n [[buffer(4)]], device float* xy_norm [[buffer(5)]],
                     device float* score [[buffer(6)]], uint gid [[thread_position_in_grid]]) {
  int i = int(gid);
  if (i >= n) return;
  const float temperature = 0.1f;
  const float wh[2] = {float(w - 1), float(h - 1)};
  const int x = idx[i] % w, y = idx[i] / w;
  float patch[25], max_v = -INFINITY;
  for (int dy = -kRadius; dy <= kRadius; ++dy)
    for (int dx = -kRadius; dx <= kRadius; ++dx) {
      int px = x + dx, py = y + dy;
      float v = (px >= 0 && px < w && py >= 0 && py < h) ? s[py * w + px] : 0.0f;
      patch[(dy + kRadius) * 5 + dx + kRadius] = v;
      max_v = fmax(max_v, v);
    }
  float sum = 0, sx = 0, sy = 0;
  for (int j = 0; j < 25; ++j) {
    float e = precise::exp((patch[j] - max_v) / temperature);
    sum += e;
    sx += e * float(j % 5 - kRadius);
    sy += e * float(j / 5 - kRadius);
  }
  // Normalized to [-1, 1]; the descriptor head truncates the pixel position recovered from this value,
  // so the float32 operation order here and in the descriptor kernels follows the original exactly.
  const float xy[2] = {float(x) + sx / sum, float(y) + sy / sum};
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
// Only the feature map `f` is `real`; the head's weights and buffers are float in both modes.
// ---------------------------------------------------------------------------------------------

// Offsets, first layer: KxK convolution on the patch centred on the truncated keypoint (zeros outside
// the map), then SELU. One thread per (keypoint, output channel); o0[n][2M].
kernel void k_sddh_offset0(device const real* f [[buffer(0)]], constant int& c [[buffer(1)]],
                           constant int& h [[buffer(2)]], constant int& w [[buffer(3)]],
                           device const float* xy_norm [[buffer(4)]], constant int& n [[buffer(5)]],
                           constant int& K [[buffer(6)]], device const float* weight [[buffer(7)]],
                           device const float* bias [[buffer(8)]], constant int& m2 [[buffer(9)]],
                           device float* o0 [[buffer(10)]], uint gid [[thread_position_in_grid]]) {
  int t = int(gid);
  if (t >= n * m2) return;
  int i = t / m2, j = t % m2, hw = h * w, lo = (K - 1) / 2;
  const float kx = (xy_norm[2 * i] / 2.0f + 0.5f) * float(w - 1);
  const float ky = (xy_norm[2 * i + 1] / 2.0f + 0.5f) * float(h - 1);
  const int ix = int(kx), iy = int(ky);  // truncation
  device const float* wk = weight + size_t(j) * c * K * K;
  float acc = 0;
  for (int ch = 0; ch < c; ++ch) {
    device const real* plane = f + size_t(ch) * hw;
    for (int a = 0; a < K; ++a)
      for (int b = 0; b < K; ++b) {
        int py = iy - lo + a, px = ix - lo + b;
        if (px >= 0 && px < w && py >= 0 && py < h) acc += wk[(ch * K + a) * K + b] * float(plane[py * w + px]);
      }
  }
  o0[t] = selu(acc + bias[j]);
}

// Offsets, second layer: 1x1 convolution, clamped. o1[n][2M] (x offsets first, then y).
kernel void k_sddh_offset1(device const float* o0 [[buffer(0)]], constant int& n [[buffer(1)]],
                           constant int& m2 [[buffer(2)]], device const float* weight [[buffer(3)]],
                           device const float* bias [[buffer(4)]], constant float& max_offset [[buffer(5)]],
                           device float* o1 [[buffer(6)]], uint gid [[thread_position_in_grid]]) {
  int t = int(gid);
  if (t >= n * m2) return;
  int i = t / m2, j = t % m2;
  device const float* wk = weight + size_t(j) * m2;
  device const float* in = o0 + size_t(i) * m2;
  float acc = 0;
  for (int q = 0; q < m2; ++q) acc += wk[q] * in[q];
  o1[t] = clampf(acc + bias[j], -max_offset, max_offset);
}

// Bilinear samples of the feature map at keypoint + offset. One thread per (keypoint, position);
// sampled[n][M][C].
kernel void k_sddh_sample(device const real* f [[buffer(0)]], constant int& c [[buffer(1)]],
                          constant int& h [[buffer(2)]], constant int& w [[buffer(3)]],
                          device const float* xy_norm [[buffer(4)]], device const float* o1 [[buffer(5)]],
                          constant int& n [[buffer(6)]], constant int& M [[buffer(7)]], device float* sampled [[buffer(8)]],
                          uint gid [[thread_position_in_grid]]) {
  int t = int(gid);
  if (t >= n * M) return;
  int i = t / M, m = t % M, hw = h * w;
  const float wh[2] = {float(w - 1), float(h - 1)};
  const float kx = (xy_norm[2 * i] / 2.0f + 0.5f) * wh[0];
  const float ky = (xy_norm[2 * i + 1] / 2.0f + 0.5f) * wh[1];
  device const float* off = o1 + size_t(i) * 2 * M;
  float gx = 2.0f * (kx + off[m]) / wh[0] - 1.0f, gy = 2.0f * (ky + off[M + m]) / wh[1] - 1.0f;
  gx = ((gx + 1.0f) / 2.0f) * wh[0], gy = ((gy + 1.0f) / 2.0f) * wh[1];
  int bi[4];
  float bw[4];
  bilinear_setup(gx, gy, w, h, bi, bw);
  device float* out = sampled + size_t(t) * c;
  for (int ch = 0; ch < c; ++ch) out[ch] = bilinear_apply(f + size_t(ch) * hw, bi, bw);
}

// 1x1 convolution + SELU on the samples. One thread per (keypoint, position, output channel).
kernel void k_sddh_sf(device const float* sampled [[buffer(0)]], constant int& total [[buffer(1)]],
                      constant int& c [[buffer(2)]], device const float* weight [[buffer(3)]],
                      device float* feat [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
  int t = int(gid);
  if (t >= total) return;
  int oc = t % c;
  device const float* wk = weight + size_t(oc) * c;
  device const float* in = sampled + size_t(t - oc);
  float acc = 0;
  for (int q = 0; q < c; ++q) acc += wk[q] * in[q];
  feat[t] = selu(acc);
}

// Aggregation with one CxD matrix per position. One thread per (keypoint, descriptor element).
kernel void k_sddh_aggregate(device const float* feat [[buffer(0)]], constant int& n [[buffer(1)]],
                             constant int& mc [[buffer(2)]], constant int& dim [[buffer(3)]],
                             device const float* weight [[buffer(4)]], device float* desc [[buffer(5)]],
                             uint gid [[thread_position_in_grid]]) {
  int t = int(gid);
  if (t >= n * dim) return;
  int i = t / dim, j = t % dim;
  device const float* in = feat + size_t(i) * mc;
  float d = 0;
  for (int q = 0; q < mc; ++q) d += in[q] * weight[size_t(q) * dim + j];
  desc[t] = d;
}

// k_sddh_sf, T output channels per thread; weights tap-major (input channel major), same order per output.
// One thread per (keypoint, position, block of T output channels).
template <int T>
kernel void k_sddh_sf_tile(device const float* sampled [[buffer(0)]], constant int& total [[buffer(1)]],
                           constant int& c [[buffer(2)]], constant packed_float4* weight [[buffer(3)]],
                           device float* feat [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
  const int blocks = (c + T - 1) / T, i = int(gid);
  if (i >= total / c * blocks) return;
  const int s = i / blocks, ob = i % blocks, oc0 = ob * T;
  device const float* in = sampled + size_t(s) * c;
  float4 acc[T / 4];
  for (int q = 0; q < T / 4; ++q) acc[q] = float4(0.0f);
  for (int ch = 0; ch < c; ++ch) {
    const float4 v = float4(in[ch]);
    constant packed_float4* wp = weight + (ch * blocks + ob) * (T / 4);
    for (int q = 0; q < T / 4; ++q) JKP_MAC(acc[q], float4(wp[q]), v);
  }
  for (int t = 0; t < T; ++t)
    if (oc0 + t < c) feat[size_t(s) * c + oc0 + t] = selu(acc[t / 4][t % 4]);
}
template [[host_name("k_sddh_sf_t16")]] kernel void k_sddh_sf_tile<16>(device const float*, constant int&, constant int&,
                                                                    constant packed_float4*, device float*, uint);

// k_sddh_aggregate, T descriptor elements per thread (dim is a multiple of T); weight[M*C][dim] as it is.
// One thread per (keypoint, block of T elements).
template <int T>
kernel void k_sddh_aggregate_tile(device const float* feat [[buffer(0)]], constant int& n [[buffer(1)]],
                                  constant int& mc [[buffer(2)]], constant int& dim [[buffer(3)]],
                                  constant packed_float4* weight [[buffer(4)]], device float* desc [[buffer(5)]],
                                  uint gid [[thread_position_in_grid]]) {
  const int blocks = dim / T, t = int(gid);
  if (t >= n * blocks) return;
  const int i = t / blocks, j0 = (t % blocks) * T;
  device const float* in = feat + size_t(i) * mc;
  float4 acc[T / 4];
  for (int q = 0; q < T / 4; ++q) acc[q] = float4(0.0f);
  for (int k = 0; k < mc; ++k) {
    const float4 v = float4(in[k]);
    constant packed_float4* wp = weight + (k * dim + j0) / 4;
    for (int q = 0; q < T / 4; ++q) JKP_MAC(acc[q], v, float4(wp[q]));
  }
  for (int q = 0; q < T; ++q) desc[size_t(i) * dim + j0 + q] = acc[q / 4][q % 4];
}
template [[host_name("k_sddh_aggregate_t16")]] kernel void k_sddh_aggregate_tile<16>(
    device const float*, constant int&, constant int&, constant int&, constant packed_float4*, device float*, uint);

// L2 normalization of each descriptor. One thread per keypoint.
kernel void k_normalize_rows(device float* desc [[buffer(0)]], constant int& n [[buffer(1)]],
                             constant int& dim [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
  int i = int(gid);
  if (i >= n) return;
  device float* d = desc + size_t(i) * dim;
  float norm = 0;
  for (int j = 0; j < dim; ++j) norm += d[j] * d[j];
  norm = fmax(precise::sqrt(norm), 1e-12f);
  for (int j = 0; j < dim; ++j) d[j] /= norm;
}

// SIMD-group parallel L2 row normalization (1 SIMD group = 32 threads per keypoint, coalesced).
// When use_state != 0, reads keypoint count from state[4].
kernel void k_normalize_rows_simd(device float* desc [[buffer(0)]], constant int& n_const [[buffer(1)]],
                                  device const uint* state [[buffer(2)]], constant int& use_state [[buffer(3)]],
                                  constant int& dim [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
  const int n = use_state ? int(state[4]) : n_const;
  const int i = int(gid >> 5), lane = int(gid & 31u);
  if (i >= n) return;
  device float* d = desc + size_t(i) * dim;
  float sum = 0.0f;
  for (int j = lane; j < dim; j += 32) {
    const float v = d[j];
    sum += v * v;
  }
  sum = simd_sum(sum);
  const float norm = fmax(precise::sqrt(sum), 1e-12f);
  for (int j = lane; j < dim; j += 32) d[j] /= norm;
}

// Threadgroup-tiled float32 GEMM: C[M][N] = A[M][K] * B[K][N] (+ bias), optional SELU activation.
// Threadgroup: (16, 16) = 256 threads; tile: 32x32 outputs (2x2 per thread), BK = 16.
// Used for SDDH offset0, sf ([n*M, C] * [C, C], Selu=true), and aggregate ([n, M*C] * [M*C, dim], Selu=false).
template <bool Selu>
kernel void k_sddh_gemm(device const float* A [[buffer(0)]], device const float* B [[buffer(1)]],
                        device const float* bias [[buffer(2)]], constant int& has_bias [[buffer(3)]],
                        constant int& M [[buffer(4)]], constant int& N [[buffer(5)]], constant int& K [[buffer(6)]],
                        device float* C [[buffer(7)]], uint3 tg_id [[threadgroup_position_in_grid]],
                        uint3 lid [[thread_position_in_threadgroup]]) {
  threadgroup float sA[32][17];
  threadgroup float sB[16][33];

  const int tx = int(lid.x), ty = int(lid.y);
  const int row0 = int(tg_id.y) * 32 + ty * 2;
  const int col0 = int(tg_id.x) * 32 + tx * 2;
  float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;

  for (int k0 = 0; k0 < K; k0 += 16) {
    const int k_a = k0 + tx;
    sA[ty * 2][tx] = (row0 < M && k_a < K) ? A[size_t(row0) * K + k_a] : 0.0f;
    sA[ty * 2 + 1][tx] = (row0 + 1 < M && k_a < K) ? A[size_t(row0 + 1) * K + k_a] : 0.0f;
    const int k_b = k0 + ty;
    sB[ty][tx * 2] = (k_b < K && col0 < N) ? B[size_t(k_b) * N + col0] : 0.0f;
    sB[ty][tx * 2 + 1] = (k_b < K && col0 + 1 < N) ? B[size_t(k_b) * N + col0 + 1] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const float a0 = sA[ty * 2][k], a1 = sA[ty * 2 + 1][k];
      const float b0 = sB[k][tx * 2], b1 = sB[k][tx * 2 + 1];
      JKP_MAC(c00, a0, b0);
      JKP_MAC(c01, a0, b1);
      JKP_MAC(c10, a1, b0);
      JKP_MAC(c11, a1, b1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (has_bias) {
    const float b0 = col0 < N ? bias[col0] : 0.0f;
    const float b1 = col0 + 1 < N ? bias[col0 + 1] : 0.0f;
    c00 += b0; c10 += b0;
    c01 += b1; c11 += b1;
  }
  if (Selu) {
    c00 = selu(c00);
    c01 = selu(c01);
    c10 = selu(c10);
    c11 = selu(c11);
  }
  if (row0 < M && col0 < N) C[size_t(row0) * N + col0] = c00;
  if (row0 < M && col0 + 1 < N) C[size_t(row0) * N + col0 + 1] = c01;
  if (row0 + 1 < M && col0 < N) C[size_t(row0 + 1) * N + col0] = c10;
  if (row0 + 1 < M && col0 + 1 < N) C[size_t(row0 + 1) * N + col0 + 1] = c11;
}
template [[host_name("k_sddh_gemm_selu")]] kernel void k_sddh_gemm<true>(
    device const float*, device const float*, device const float*, constant int&, constant int&, constant int&,
    constant int&, device float*, uint3, uint3);
template [[host_name("k_sddh_gemm_none")]] kernel void k_sddh_gemm<false>(
    device const float*, device const float*, device const float*, constant int&, constant int&, constant int&,
    constant int&, device float*, uint3, uint3);

#ifdef JKP_SIMDGROUP_MATRIX
// Apple Silicon simdgroup_float8x8 GEMM: C[M][N] = A[M][K] * B[K][N] (+ bias) (full FP32).
// Threadgroup: 128 threads = 4 SIMD groups (2x2); tile: 32x32 outputs (16x16 per SIMD group), BK = 16.
template <bool Selu>
kernel void k_sddh_gemm_sgemm(device const float* A [[buffer(0)]], device const float* B [[buffer(1)]],
                              device const float* bias [[buffer(2)]], constant int& has_bias [[buffer(3)]],
                              constant int& M [[buffer(4)]], constant int& N [[buffer(5)]], constant int& K [[buffer(6)]],
                              device float* C [[buffer(7)]], uint3 tg_id [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sA[32][16];
  threadgroup float sB[16][32];
  threadgroup float sC[32][32];

  const int m0 = int(tg_id.y) * 32, n0 = int(tg_id.x) * 32;
  const int sg_r = int(sg >> 1) * 16, sg_c = int(sg & 1u) * 16;

  simdgroup_float8x8 acc[2][2];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 2; ++j) acc[i][j] = simdgroup_float8x8(0.0f);

  for (int k0 = 0; k0 < K; k0 += 16) {
    for (int idx = int(tid); idx < 32 * 16; idx += 128) {
      const int k = idx & 15, r = idx >> 4;
      sA[r][k] = (m0 + r < M && k0 + k < K) ? A[size_t(m0 + r) * K + k0 + k] : 0.0f;
    }
    for (int idx = int(tid); idx < 16 * 32; idx += 128) {
      const int c = idx & 31, k = idx >> 5;
      sB[k][c] = (k0 + k < K && n0 + c < N) ? B[size_t(k0 + k) * N + n0 + c] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (int ks = 0; ks < 16; ks += 8) {
      simdgroup_float8x8 a0, a1, b0, b1;
      simdgroup_load(a0, &sA[sg_r][ks], 16);
      simdgroup_load(a1, &sA[sg_r + 8][ks], 16);
      simdgroup_load(b0, &sB[ks][sg_c], 32);
      simdgroup_load(b1, &sB[ks][sg_c + 8], 32);
      simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
      simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
      simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
      simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_store(acc[0][0], &sC[sg_r][sg_c], 32);
  simdgroup_store(acc[0][1], &sC[sg_r][sg_c + 8], 32);
  simdgroup_store(acc[1][0], &sC[sg_r + 8][sg_c], 32);
  simdgroup_store(acc[1][1], &sC[sg_r + 8][sg_c + 8], 32);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int idx = int(tid); idx < 32 * 32; idx += 128) {
    const int c = idx & 31, r = idx >> 5;
    if (m0 + r < M && n0 + c < N) {
      float v = sC[r][c] + (has_bias ? bias[n0 + c] : 0.0f);
      if (Selu) v = selu(v);
      C[size_t(m0 + r) * N + n0 + c] = v;
    }
  }
}
template [[host_name("k_sddh_gemm_sgemm_selu")]] kernel void k_sddh_gemm_sgemm<true>(
    device const float*, device const float*, device const float*, constant int&, constant int&, constant int&,
    constant int&, device float*, uint3, uint, uint);
template [[host_name("k_sddh_gemm_sgemm_none")]] kernel void k_sddh_gemm_sgemm<false>(
    device const float*, device const float*, device const float*, constant int&, constant int&, constant int&,
    constant int&, device float*, uint3, uint, uint);
#endif

// SIMD-group parallel normalized KxK patch on the 4x32=128ch ALIKED pyramid (direct CHW, zero spills!).
// 1 SIMD group (32 lanes) per (keypoint, patch pixel); lane owns ch = lane in each of the 4 parts.
kernel void k_sddh_patch_pyramid_chw32(device const real* p0 [[buffer(0)]], device const real* p1 [[buffer(1)]],
                                       device const real* p2 [[buffer(2)]], device const real* p3 [[buffer(3)]],
                                       constant PyramidArgs& a [[buffer(4)]], constant int& h [[buffer(5)]],
                                       constant int& w [[buffer(6)]], device const float* xy_norm [[buffer(7)]],
                                       constant int& n [[buffer(8)]], constant int& K [[buffer(9)]],
                                       device float* patch [[buffer(10)]], uint gid [[thread_position_in_grid]]) {
  const int t = int(gid >> 5), lane = int(gid & 31u), kk = K * K;
  if (t >= n * kk) return;
  const int i = t / kk, q = t % kk, lo = (K - 1) / 2;
  const float kx = (xy_norm[2 * i] / 2.0f + 0.5f) * float(w - 1);
  const float ky = (xy_norm[2 * i + 1] / 2.0f + 0.5f) * float(h - 1);
  const int px = int(kx) - lo + q % K, py = int(ky) - lo + q / K;
  device float* out = patch + size_t(t) * 128;
  if (px < 0 || px >= w || py < 0 || py >= h) {
    out[lane] = 0.0f;
    out[32 + lane] = 0.0f;
    out[64 + lane] = 0.0f;
    out[96 + lane] = 0.0f;
    return;
  }
  const int X = px + a.left, Y = py + a.top;
  const float v0 = part_value(p0, a, 0, lane, part_taps(a, 0, X, Y));
  const float v1 = part_value(p1, a, 1, lane, part_taps(a, 1, X, Y));
  const float v2 = part_value(p2, a, 2, lane, part_taps(a, 2, X, Y));
  const float v3 = part_value(p3, a, 3, lane, part_taps(a, 3, X, Y));
  const float my_norm = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
  const float norm = fmax(precise::sqrt(simd_sum(my_norm)), 1e-12f);
  out[lane] = v0 / norm;
  out[32 + lane] = v1 / norm;
  out[64 + lane] = v2 / norm;
  out[96 + lane] = v3 / norm;
}

// SIMD-group parallel bilinear sample on the 4x32=128ch ALIKED pyramid (direct CHW, zero spills!).
// 1 SIMD group (32 lanes) per (keypoint, sample position m).
kernel void k_sddh_sample_pyramid_chw32(device const real* p0 [[buffer(0)]], device const real* p1 [[buffer(1)]],
                                        device const real* p2 [[buffer(2)]], device const real* p3 [[buffer(3)]],
                                        constant PyramidArgs& a [[buffer(4)]], constant int& h [[buffer(5)]],
                                        constant int& w [[buffer(6)]], device const float* xy_norm [[buffer(7)]],
                                        device const float* o1 [[buffer(8)]], constant int& n [[buffer(9)]],
                                        constant int& M [[buffer(10)]], device float* sampled [[buffer(11)]],
                                        uint gid [[thread_position_in_grid]]) {
  const int t = int(gid >> 5), lane = int(gid & 31u);
  if (t >= n * M) return;
  const int i = t / M, m = t % M;
  const float wh[2] = {float(w - 1), float(h - 1)};
  const float kx = (xy_norm[2 * i] / 2.0f + 0.5f) * wh[0];
  const float ky = (xy_norm[2 * i + 1] / 2.0f + 0.5f) * wh[1];
  device const float* off = o1 + size_t(i) * 2 * M;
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
    const float my_norm = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    const float norm = fmax(precise::sqrt(simd_sum(my_norm)), 1e-12f);
    a0 += wk * (v0 / norm);
    a1 += wk * (v1 / norm);
    a2 += wk * (v2 / norm);
    a3 += wk * (v3 / norm);
  }
  device float* out = sampled + size_t(t) * 128;
  out[lane] = a0;
  out[32 + lane] = a1;
  out[64 + lane] = a2;
  out[96 + lane] = a3;
}

// ---------------------------------------------------------------------------------------------
// Descriptor head on a pyramid: the feature map is the L2-normalized pyramid, cropped to w x h at
// (a.left, a.top). These kernels normalize only the pixels the keypoints touch; they replace
// k_sddh_offset0 and k_sddh_sample and give the same values as those do on the stored feature map.
// ---------------------------------------------------------------------------------------------

// Normalized KxK patch around the truncated keypoint. One thread per (keypoint, patch pixel);
// patch[n][K*K][C], left untouched (and unused) for pixels outside the map.
kernel void k_sddh_patch_pyramid(device const real* p0 [[buffer(0)]], device const real* p1 [[buffer(1)]],
                                 device const real* p2 [[buffer(2)]], device const real* p3 [[buffer(3)]],
                                 constant PyramidArgs& a [[buffer(4)]], constant int& h [[buffer(5)]],
                                 constant int& w [[buffer(6)]], device const float* xy_norm [[buffer(7)]],
                                 constant int& n [[buffer(8)]], constant int& K [[buffer(9)]],
                                 device float* patch [[buffer(10)]], uint gid [[thread_position_in_grid]]) {
  const int t = int(gid), kk = K * K;
  if (t >= n * kk) return;
  const int i = t / kk, q = t % kk, lo = (K - 1) / 2;
  const float kx = (xy_norm[2 * i] / 2.0f + 0.5f) * float(w - 1);
  const float ky = (xy_norm[2 * i + 1] / 2.0f + 0.5f) * float(h - 1);
  const int px = int(kx) - lo + q % K, py = int(ky) - lo + q / K;  // truncation
  device float* out = patch + size_t(t) * (a.c[0] + a.c[1] + a.c[2] + a.c[3]);
  if (px < 0 || px >= w || py < 0 || py >= h) {
    const int c = a.c[0] + a.c[1] + a.c[2] + a.c[3];
    for (int ch = 0; ch < c; ++ch) out[ch] = 0.0f;
    return;
  }
  const int X = px + a.left, Y = py + a.top;
  Taps taps[4];
  for (int p = 0; p < 4; ++p) taps[p] = part_taps(a, p, X, Y);
  const float norm = pyramid_norm(p0, p1, p2, p3, a, taps);
  for (int ch = 0; ch < a.c[0]; ++ch) *out++ = part_value(p0, a, 0, ch, taps[0]) / norm;
  for (int ch = 0; ch < a.c[1]; ++ch) *out++ = part_value(p1, a, 1, ch, taps[1]) / norm;
  for (int ch = 0; ch < a.c[2]; ++ch) *out++ = part_value(p2, a, 2, ch, taps[2]) / norm;
  for (int ch = 0; ch < a.c[3]; ++ch) *out++ = part_value(p3, a, 3, ch, taps[3]) / norm;
}

// k_sddh_offset0 on the patches of k_sddh_patch_pyramid.
kernel void k_sddh_offset0_patch(device const float* patch [[buffer(0)]], constant int& c [[buffer(1)]],
                                 constant int& h [[buffer(2)]], constant int& w [[buffer(3)]],
                                 device const float* xy_norm [[buffer(4)]], constant int& n [[buffer(5)]],
                                 constant int& K [[buffer(6)]], device const float* weight [[buffer(7)]],
                                 device const float* bias [[buffer(8)]], constant int& m2 [[buffer(9)]],
                                 device float* o0 [[buffer(10)]], uint gid [[thread_position_in_grid]]) {
  int t = int(gid);
  if (t >= n * m2) return;
  int i = t / m2, j = t % m2, lo = (K - 1) / 2;
  const float kx = (xy_norm[2 * i] / 2.0f + 0.5f) * float(w - 1);
  const float ky = (xy_norm[2 * i + 1] / 2.0f + 0.5f) * float(h - 1);
  const int ix = int(kx), iy = int(ky);  // truncation
  device const float* wk = weight + size_t(j) * c * K * K;
  device const float* in = patch + size_t(i) * K * K * c;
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
constant int kMaxPyramidC = 128;

inline void pyramid_read_part(device const real* m, constant PyramidArgs& a, int p, Taps taps, thread float* vals,
                              thread int& pos, thread float& norm) {
  for (int ch = 0; ch < a.c[p]; ++ch) {
    const float v = part_value(m, a, p, ch, taps);
    vals[pos++] = v;
    norm += v * v;
  }
}

kernel void k_sddh_sample_pyramid(device const real* p0 [[buffer(0)]], device const real* p1 [[buffer(1)]],
                                  device const real* p2 [[buffer(2)]], device const real* p3 [[buffer(3)]],
                                  constant PyramidArgs& a [[buffer(4)]], constant int& h [[buffer(5)]],
                                  constant int& w [[buffer(6)]], device const float* xy_norm [[buffer(7)]],
                                  device const float* o1 [[buffer(8)]], constant int& n [[buffer(9)]],
                                  constant int& M [[buffer(10)]], device float* sampled [[buffer(11)]],
                                  uint gid [[thread_position_in_grid]]) {
  int t = int(gid);
  if (t >= n * M) return;
  int i = t / M, m = t % M;
  const float wh[2] = {float(w - 1), float(h - 1)};
  const float kx = (xy_norm[2 * i] / 2.0f + 0.5f) * wh[0];
  const float ky = (xy_norm[2 * i + 1] / 2.0f + 0.5f) * wh[1];
  device const float* off = o1 + size_t(i) * 2 * M;
  float gx = 2.0f * (kx + off[m]) / wh[0] - 1.0f, gy = 2.0f * (ky + off[M + m]) / wh[1] - 1.0f;
  gx = ((gx + 1.0f) / 2.0f) * wh[0], gy = ((gy + 1.0f) / 2.0f) * wh[1];
  int bi[4];
  float bw[4];
  bilinear_setup(gx, gy, w, h, bi, bw);
  const int c = a.c[0] + a.c[1] + a.c[2] + a.c[3];
  float vals[kMaxPyramidC], acc[kMaxPyramidC];
  // A corner outside the map has weight 0 and index 0, as in bilinear_apply: it adds 0 * (pixel 0).
  for (int k = 0; k < 4; ++k) {
    const int X = bi[k] % w + a.left, Y = bi[k] / w + a.top;
    int pos = 0;
    float norm = 0;
    pyramid_read_part(p0, a, 0, part_taps(a, 0, X, Y), vals, pos, norm);
    pyramid_read_part(p1, a, 1, part_taps(a, 1, X, Y), vals, pos, norm);
    pyramid_read_part(p2, a, 2, part_taps(a, 2, X, Y), vals, pos, norm);
    pyramid_read_part(p3, a, 3, part_taps(a, 3, X, Y), vals, pos, norm);
    norm = fmax(precise::sqrt(norm), 1e-12f);
    for (int ch = 0; ch < c; ++ch) {
      const float v = bw[k] * (vals[ch] / norm);
      acc[ch] = k == 0 ? v : acc[ch] + v;
    }
  }
  device float* out = sampled + size_t(t) * c;
  for (int ch = 0; ch < c; ++ch) out[ch] = acc[ch];
}

// ---------------------------------------------------------------------------------------------
// RaCo kernels (normalize, pad_reflect, detect_raco). Same float32 steps as the CPU backend, except
// that the softmax sum is a compensated float sum in blocks instead of a double sum in raster order, and
// softplus is computed without log1p (see softplus below).
// ---------------------------------------------------------------------------------------------

// (x - mean[c]) / std[c]; ms holds the c means, then the c standard deviations.
kernel void k_normalize(device const real* x [[buffer(0)]], constant int& c [[buffer(1)]], constant int& hw [[buffer(2)]],
                        device const float* ms [[buffer(3)]], device real* out [[buffer(4)]],
                        uint gid [[thread_position_in_grid]]) {
  int i = int(gid);
  if (i >= c * hw) return;
  int ch = i / hw;
  out[i] = real((float(x[i]) - ms[ch]) / ms[c + ch]);
}

// Mirror padding by p on every side, without repeating the border pixel (PyTorch "reflect").
kernel void k_pad_reflect(device const real* src [[buffer(0)]], constant int& c [[buffer(1)]], constant int& h [[buffer(2)]],
                          constant int& w [[buffer(3)]], constant int& p [[buffer(4)]], device real* dst [[buffer(5)]],
                          uint gid [[thread_position_in_grid]]) {
  const int oh = h + 2 * p, ow = w + 2 * p, ohw = oh * ow;
  int i = int(gid);
  if (i >= c * ohw) return;
  int ch = i / ohw, y = (i % ohw) / ow, x = i % ow;
  dst[i] = src[(size_t(ch) * h + mirror(y - p, h)) * w + mirror(x - p, w)];
}

// Softmax over the whole map, in four steps: block maxima, the maximum (stats[0]), block sums of
// exp(l - max), the sum (stats[1]); then the probabilities. One thread per block of kScanBlock elements
// for the block steps, one thread for the reductions.
kernel void k_softmax_block_max(device const real* l [[buffer(0)]], constant int& n [[buffer(1)]],
                                device float* partial [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
  int b = int(gid), begin = b * kScanBlock;
  if (begin >= n) return;
  int end = min(n, begin + kScanBlock);
  float m = float(l[begin]);
  for (int i = begin + 1; i < end; ++i) m = fmax(m, float(l[i]));
  partial[b] = m;
}
kernel void k_softmax_max(device const float* partial [[buffer(0)]], constant int& blocks [[buffer(1)]],
                          device float* stats [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
  if (gid != 0) return;
  float m = partial[0];
  for (int b = 1; b < blocks; ++b) m = fmax(m, partial[b]);
  stats[0] = m;
}
// Kahan summation, so the result stays close to the CPU backend's double sum.
kernel void k_softmax_block_sum(device const real* l [[buffer(0)]], constant int& n [[buffer(1)]],
                                device const float* stats [[buffer(2)]], device float* partial [[buffer(3)]],
                                uint gid [[thread_position_in_grid]]) {
  int b = int(gid), begin = b * kScanBlock;
  if (begin >= n) return;
  int end = min(n, begin + kScanBlock);
  const float m = stats[0];
  float sum = 0, comp = 0;
  for (int i = begin; i < end; ++i) {
    float y = precise::exp(float(l[i]) - m) - comp, t = sum + y;
    comp = (t - sum) - y;
    sum = t;
  }
  partial[b] = sum;
}
kernel void k_softmax_sum(device const float* partial [[buffer(0)]], constant int& blocks [[buffer(1)]],
                          device float* stats [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
  if (gid != 0) return;
  float sum = 0, comp = 0;
  for (int b = 0; b < blocks; ++b) {
    float y = partial[b] - comp, t = sum + y;
    comp = (t - sum) - y;
    sum = t;
  }
  stats[1] = sum;
}
kernel void k_softmax_prob(device const real* l [[buffer(0)]], constant int& n [[buffer(1)]],
                           device const float* stats [[buffer(2)]], device float* prob [[buffer(3)]],
                           uint gid [[thread_position_in_grid]]) {
  int i = int(gid);
  if (i >= n) return;
  prob[i] = precise::exp(float(l[i]) - stats[0]) / stats[1];
}

// Coalesced 256-thread block reductions for RaCo softmax (1024 elements/block, 4/thread).
kernel void k_softmax_block_max_blk(device const real* l [[buffer(0)]], constant int& n [[buffer(1)]],
                                    device float* partial [[buffer(2)]], uint tg_id [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
  const int base = int(tg_id) * 1024 + int(tid);
  float m = -INFINITY;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = base + k * 256;
    if (i < n) m = fmax(m, float(l[i]));
  }
  m = simd_max(m);
  threadgroup float sg_max[8];
  if (lane == 0) sg_max[sg] = m;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float r = sg_max[0];
#pragma unroll
    for (int s = 1; s < 8; ++s) r = fmax(r, sg_max[s]);
    partial[tg_id] = r;
  }
}

kernel void k_softmax_max_blk(device const float* partial [[buffer(0)]], constant int& blocks [[buffer(1)]],
                              device float* stats [[buffer(2)]], uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  float m = -INFINITY;
  for (int b = int(tid); b < blocks; b += 256) m = fmax(m, partial[b]);
  m = simd_max(m);
  threadgroup float sg_max[8];
  if (lane == 0) sg_max[sg] = m;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float r = sg_max[0];
#pragma unroll
    for (int s = 1; s < 8; ++s) r = fmax(r, sg_max[s]);
    stats[0] = r;
  }
}

kernel void k_softmax_block_sum_blk(device const real* l [[buffer(0)]], constant int& n [[buffer(1)]],
                                    device const float* stats [[buffer(2)]], device float* partial [[buffer(3)]],
                                    uint tg_id [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
  const float m = stats[0];
  const int base = int(tg_id) * 1024 + int(tid);
  float sum = 0.0f, comp = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = base + k * 256;
    if (i < n) {
      const float y = precise::exp(float(l[i]) - m) - comp, t = sum + y;
      comp = (t - sum) - y;
      sum = t;
    }
  }
  threadgroup float s_sum[256];
  s_sum[tid] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int s = 128; s > 0; s >>= 1) {
    if (int(tid) < s) s_sum[tid] += s_sum[tid + s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) partial[tg_id] = s_sum[0];
}

kernel void k_softmax_sum_blk(device const float* partial [[buffer(0)]], constant int& blocks [[buffer(1)]],
                              device float* stats [[buffer(2)]], uint tid [[thread_index_in_threadgroup]]) {
  float sum = 0.0f, comp = 0.0f;
  for (int b = int(tid); b < blocks; b += 256) {
    const float y = partial[b] - comp, t = sum + y;
    comp = (t - sum) - y;
    sum = t;
  }
  threadgroup float s_sum[256];
  s_sum[tid] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float tot = 0.0f, tc = 0.0f;
    for (int i = 0; i < 256; ++i) {
      const float y = s_sum[i] - tc, t = tot + y;
      tc = (t - tot) - y;
      tot = t;
    }
    stats[1] = tot;
  }
}

// nms = probability where it equals the maximum of its window, zero elsewhere (no border exclusion).
// Probabilities below FLT_MIN are not maxima, as on the CPU: the GPU may flush them to zero.
kernel void k_raco_nms(device const float* prob [[buffer(0)]], device const float* pooled [[buffer(1)]],
                       constant int& n [[buffer(2)]], device float* nms [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
  int i = int(gid);
  if (i >= n) return;
  nms[i] = prob[i] == pooled[i] && prob[i] >= FLT_MIN ? prob[i] : 0.0f;
}

// log(1 + exp(x)), linear above 20 as in PyTorch. Metal has no log1p; this form is accurate to a few ulp.
inline float softplus(float x) {
  if (x > 20.0f) return x;
  const float u = precise::exp(x), y = 1.0f + u, z = y - 1.0f;
  return z == 0.0f ? u : precise::log(y) * (u / z);
}

// Subpixel refinement and sampling, one thread per keypoint: softmax of logit / temperature in the k x k
// window (outside the map counts as logit 0), expected offset; then bilinear samples at the refined
// position, clamped to the map, of the probabilities, the ranker map and the Cholesky map (softplus on
// channels 0 and 2 at each of the four neighbours).
kernel void k_raco_refine(device const real* logits [[buffer(0)]], device const float* prob [[buffer(1)]],
                          device const real* ranker [[buffer(2)]], device const real* chol [[buffer(3)]],
                          constant int& has_ranker [[buffer(4)]], constant int& has_chol [[buffer(5)]],
                          constant int& w [[buffer(6)]], constant int& h [[buffer(7)]], device const int* idx [[buffer(8)]],
                          device const uint* state [[buffer(9)]], constant int& k [[buffer(10)]],
                          constant float& temperature [[buffer(11)]], device float* xy_out [[buffer(12)]],
                          device float* score [[buffer(13)]], device float* rank [[buffer(14)]],
                          device float* chol_out [[buffer(15)]], uint gid [[thread_position_in_grid]]) {
  int i = int(gid);
  if (i >= int(state[4])) return;
  const int r = k / 2, x = idx[i] % w, y = idx[i] / w;
  float patch[81], max_v = -INFINITY;
  for (int dy = -r; dy <= r; ++dy)
    for (int dx = -r; dx <= r; ++dx) {
      int px = x + dx, py = y + dy;
      float v = ((px >= 0 && px < w && py >= 0 && py < h) ? float(logits[py * w + px]) : 0.0f) / temperature;
      patch[(dy + r) * k + dx + r] = v;
      max_v = fmax(max_v, v);
    }
  float psum = 0, sx = 0, sy = 0;
  for (int j = 0; j < k * k; ++j) {
    patch[j] = precise::exp(patch[j] - max_v);
    psum += patch[j];
  }
  for (int j = 0; j < k * k; ++j) {
    const float p = patch[j] / psum;
    sx += p * float(j % k - r);
    sy += p * float(j / k - r);
  }
  const float xy[2] = {float(x) + sx, float(y) + sy};
  xy_out[2 * i] = xy[0];
  xy_out[2 * i + 1] = xy[1];

  // grid_sample, padding_mode = border, align_corners = true: normalize to [-1, 1], map back, clamp.
  const float wh[2] = {float(w - 1), float(h - 1)};
  float g[2];
  for (int a = 0; a < 2; ++a) {
    g[a] = wh[a] > 0 ? ((2.0f * xy[a] / wh[a] - 1.0f) + 1.0f) / 2.0f * wh[a] : 0.0f;
    g[a] = fmin(wh[a], fmax(g[a], 0.0f));
  }
  int bi[4];
  float bw[4];
  bilinear_setup(g[0], g[1], w, h, bi, bw);
  score[i] = bilinear_apply(prob, bi, bw);
  if (has_ranker) rank[i] = bilinear_apply(ranker, bi, bw);
  if (has_chol) {
    const int hw = w * h;
    for (int c = 0; c < 3; ++c) {
      device const real* plane = chol + size_t(c) * hw;
      float v[4];
      for (int j = 0; j < 4; ++j) v[j] = c == 1 ? float(plane[bi[j]]) : softplus(float(plane[bi[j]]));
      chol_out[3 * i + c] = bw[0] * v[0] + bw[1] * v[1] + bw[2] * v[2] + bw[3] * v[3];
    }
  }
}

// ---------------------------------------------------------------------------------------------
// XFeat (ported from the CPU backend; see tools/xfeat_folded.py)
// ---------------------------------------------------------------------------------------------

// Bilinear resize, align_corners = false: source = max((dst + 0.5) * scale - 0.5, 0), scale = in / out.
kernel void k_resize(device const real* x [[buffer(0)]], constant int& c [[buffer(1)]], constant int& h [[buffer(2)]],
                     constant int& w [[buffer(3)]], constant int& oh [[buffer(4)]], constant int& ow [[buffer(5)]],
                     constant float& sx [[buffer(6)]], constant float& sy [[buffer(7)]], device real* out [[buffer(8)]],
                     uint gid [[thread_position_in_grid]]) {
  int i = int(gid), ohw = oh * ow;
  if (i >= c * ohw) return;
  int ch = i / ohw, y = (i % ohw) / ow, xo = i % ow;
  float src_x = fmax(sx * (float(xo) + 0.5f) - 0.5f, 0.0f), src_y = fmax(sy * (float(y) + 0.5f) - 0.5f, 0.0f);
  int x0 = min(int(src_x), w - 1), y0 = min(int(src_y), h - 1);
  int x1 = x0 + (x0 < w - 1 ? 1 : 0), y1 = y0 + (y0 < h - 1 ? 1 : 0);
  float w1 = clampf(src_x - float(x0), 0.0f, 1.0f), w0 = 1.0f - w1;
  float h1 = clampf(src_y - float(y0), 0.0f, 1.0f), h0 = 1.0f - h1;
  device const real* r0 = x + (size_t(ch) * h + y0) * w;
  device const real* r1 = x + (size_t(ch) * h + y1) * w;
  out[i] = real(h0 * (w0 * float(r0[x0]) + w1 * float(r0[x1])) + h1 * (w0 * float(r1[x0]) + w1 * float(r1[x1])));
}

// Mean of the channels (sum, then times 1 / c).
kernel void k_gray(device const real* x [[buffer(0)]], constant int& c [[buffer(1)]], constant int& hw [[buffer(2)]],
                   device float* g [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
  int i = int(gid);
  if (i >= hw) return;
  float sum = 0;
  for (int ch = 0; ch < c; ++ch) sum += float(x[size_t(ch) * hw + i]);
  g[i] = sum * (1.0f / float(c));
}

// Instance norm statistics in blocks of kScanBlock, Kahan sums: mode 0 sums v, mode 1 sums (v - mean)^2 with
// mean = stats[0] / n. Then k_moments_total puts the sum of the blocks in stats[slot].
kernel void k_moments_block(device const float* v [[buffer(0)]], constant int& n [[buffer(1)]],
                            device const float* stats [[buffer(2)]], constant int& mode [[buffer(3)]],
                            device float* partial [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
  int b = int(gid), begin = b * kScanBlock;
  if (begin >= n) return;
  int end = min(n, begin + kScanBlock);
  const float mean = mode ? stats[0] / float(n) : 0.0f;
  float sum = 0, comp = 0;
  for (int i = begin; i < end; ++i) {
    float d = v[i] - mean;
    float y = (mode ? d * d : v[i]) - comp, t = sum + y;
    comp = (t - sum) - y;
    sum = t;
  }
  partial[b] = sum;
}
kernel void k_moments_total(device const float* partial [[buffer(0)]], constant int& blocks [[buffer(1)]],
                            constant int& slot [[buffer(2)]], device float* stats [[buffer(3)]],
                            uint gid [[thread_position_in_grid]]) {
  if (gid != 0) return;
  float sum = 0, comp = 0;
  for (int b = 0; b < blocks; ++b) {
    float y = partial[b] - comp, t = sum + y;
    comp = (t - sum) - y;
    sum = t;
  }
  stats[slot] = sum;
}

// Coalesced 256-thread block reduction for XFeat gray_instance_norm (1024 elements/block, 4/thread).
kernel void k_moments_block_blk(device const float* v [[buffer(0)]], constant int& n [[buffer(1)]],
                                device const float* stats [[buffer(2)]], constant int& mode [[buffer(3)]],
                                device float* partial [[buffer(4)]], uint tg_id [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
  const float mean = mode ? stats[0] / float(n) : 0.0f;
  const int base = int(tg_id) * 1024 + int(tid);
  float sum = 0.0f, comp = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = base + k * 256;
    if (i < n) {
      const float d = v[i] - mean;
      const float val = mode ? d * d : v[i];
      const float y = val - comp, t = sum + y;
      comp = (t - sum) - y;
      sum = t;
    }
  }
  threadgroup float s_sum[256];
  s_sum[tid] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int s = 128; s > 0; s >>= 1) {
    if (int(tid) < s) s_sum[tid] += s_sum[tid + s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) partial[tg_id] = s_sum[0];
}

kernel void k_moments_total_blk(device const float* partial [[buffer(0)]], constant int& blocks [[buffer(1)]],
                                constant int& slot [[buffer(2)]], device float* stats [[buffer(3)]],
                                uint tid [[thread_index_in_threadgroup]]) {
  float sum = 0.0f, comp = 0.0f;
  for (int b = int(tid); b < blocks; b += 256) {
    const float y = partial[b] - comp, t = sum + y;
    comp = (t - sum) - y;
    sum = t;
  }
  threadgroup float s_sum[256];
  s_sum[tid] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float tot = 0.0f, tc = 0.0f;
    for (int i = 0; i < 256; ++i) {
      const float y = s_sum[i] - tc, t = tot + y;
      tc = (t - tot) - y;
      tot = t;
    }
    stats[slot] = tot;
  }
}
// g * invstd - mean * invstd, invstd = 1 / sqrt(var + 1e-5) (biased variance), as PyTorch's batch norm.
kernel void k_instance_norm(device const float* g [[buffer(0)]], constant int& n [[buffer(1)]],
                            device const float* stats [[buffer(2)]], device real* out [[buffer(3)]],
                            uint gid [[thread_position_in_grid]]) {
  int i = int(gid);
  if (i >= n) return;
  const float mean = stats[0] / float(n), invstd = 1.0f / precise::sqrt(stats[1] / float(n) + 1e-5f);
  out[i] = real(g[i] * invstd + (-mean * invstd));
}

// Stride-2 convolution, T output channels per thread for one output pixel, zero padding K / 2. Same order of
// accumulation as the CPU backend. Grid: ceil(cout / T) * oh * ow.
template <int T, int K>
kernel void k_conv2d_s2_tile(device const real* x [[buffer(0)]], constant real4* weight [[buffer(1)]],
                             constant real* bias [[buffer(2)]], constant int& has_bias [[buffer(3)]],
                             constant int& cin [[buffer(4)]], constant int& cout [[buffer(5)]],
                             constant int& h [[buffer(6)]], constant int& w [[buffer(7)]],
                             constant int& oh [[buffer(8)]], constant int& ow [[buffer(9)]],
                             constant int& act [[buffer(10)]], device real* out [[buffer(11)]],
                             uint gid [[thread_position_in_grid]]) {
  const int ohw = oh * ow, blocks = (cout + T - 1) / T;
  const int i = int(gid);
  if (i >= blocks * ohw) return;
  const int ob = i / ohw, pix = i % ohw, y = pix / ow, xo = pix % ow, pad = K / 2, oc0 = ob * T;
  float4 acc[T / 4];
  for (int t = 0; t < T; ++t) acc[t / 4][t % 4] = has_bias && oc0 + t < cout ? float(bias[oc0 + t]) : 0.0f;
  for (int ic = 0; ic < cin; ++ic) {
    device const real* in = x + size_t(ic) * h * w;
    const int wic = ic * K * K;
    for (int ky = 0; ky < K; ++ky) {
      const int sy = 2 * y + ky - pad;
      if (sy < 0 || sy >= h) continue;
      for (int kx = 0; kx < K; ++kx) {
        const int sx = 2 * xo + kx - pad;
        if (sx < 0 || sx >= w) continue;
        const float4 v = float4(float(in[sy * w + sx]));
        constant real4* wp = weight + ((wic + ky * K + kx) * blocks + ob) * (T / 4);
        for (int q = 0; q < T / 4; ++q) JKP_MAC(acc[q], float4(wp[q]), v);
      }
    }
  }
  for (int t = 0; t < T; ++t)
    if (oc0 + t < cout) out[size_t(oc0 + t) * ohw + pix] = real(activate(acc[t / 4][t % 4], act));
}
#define JKP_CONV_S2(T, K)                                                                                  \
  template [[host_name("k_conv2d_s2_t" #T "_k" #K)]] kernel void k_conv2d_s2_tile<T, K>(                  \
      device const real*, constant real4*, constant real*, constant int&, constant int&, constant int&,    \
      constant int&, constant int&, constant int&, constant int&, constant int&, device real*, uint);
JKP_CONV_S2(4, 3)
JKP_CONV_S2(8, 3)
JKP_CONV_S2(16, 3)
JKP_CONV_S2(32, 3)

// 1xHxW -> (b*b)x(H/b)x(W/b); channel ky * b + kx holds pixel (b y + ky, b x + kx).
kernel void k_space_to_depth(device const real* x [[buffer(0)]], constant int& h [[buffer(1)]],
                             constant int& w [[buffer(2)]], constant int& b [[buffer(3)]], device real* out [[buffer(4)]],
                             uint gid [[thread_position_in_grid]]) {
  int i = int(gid), oh = h / b, ow = w / b, ohw = oh * ow;
  if (i >= h * w) return;
  int ch = i / ohw, y = (i % ohw) / ow, xo = i % ow, ky = ch / b, kx = ch % b;
  out[i] = x[size_t(y * b + ky) * w + xo * b + kx];
}

// Softmax over the 65 logits of each cell; the first 64 go to their pixels of the full-resolution heatmap.
kernel void k_xfeat_heat(device const float* logits [[buffer(0)]], constant int& h8 [[buffer(1)]],
                         constant int& w8 [[buffer(2)]], device float* heat [[buffer(3)]],
                         uint gid [[thread_position_in_grid]]) {
  int i = int(gid), plane = h8 * w8;
  if (i >= plane) return;
  int y = i / w8, x = i % w8, W = 8 * w8;
  float m = -INFINITY;
  for (int c = 0; c < 65; ++c) m = fmax(m, logits[size_t(c) * plane + i]);
  float e[65], sum = 0;
  for (int c = 0; c < 65; ++c) sum += e[c] = precise::exp(logits[size_t(c) * plane + i] - m);
  for (int c = 0; c < 64; ++c) heat[size_t(8 * y + c / 8) * W + 8 * x + c % 8] = e[c] / sum;
}

// XFeat's sampling positions: pixel p of a `full`-wide image, normalized as 2 * (p / (full - 1)) - 1 and read
// with align_corners = false from a map `size` wide.
inline float xfeat_source(int p, int full, int size) {
  const float g = 2.0f * (float(p) / float(full - 1)) - 1.0f;
  return ((g + 1.0f) * float(size) - 1.0f) / 2.0f;
}

// Score map: for each local maximum above the threshold, the nearest heatmap value (round half to even, 0
// outside) times the bilinear reliability; 0 elsewhere and at pixel (0, 0).
kernel void k_xfeat_score(device const float* heat [[buffer(0)]], device const float* pooled [[buffer(1)]],
                          device const float* rel [[buffer(2)]], constant int& H [[buffer(3)]],
                          constant int& W [[buffer(4)]], constant float& th [[buffer(5)]],
                          device float* score [[buffer(6)]], uint gid [[thread_position_in_grid]]) {
  int i = int(gid);
  if (i >= H * W) return;
  int px = i % W, py = i / W, h8 = H / 8, w8 = W / 8;
  float s = 0;
  if (heat[i] == pooled[i] && heat[i] > th && (px != 0 || py != 0)) {
    int nx = int(rint(xfeat_source(px, W, W))), ny = int(rint(xfeat_source(py, H, H)));
    float hv = nx >= 0 && nx < W && ny >= 0 && ny < H ? heat[size_t(ny) * W + nx] : 0.0f;
    int bi[4];
    float bw[4];
    bilinear_setup(xfeat_source(px, W, w8), xfeat_source(py, H, h8), w8, h8, bi, bw);
    s = hv * bilinear_apply(rel, bi, bw);
  }
  score[i] = s;
}

inline void cubic_coeffs(float t, thread float* c) {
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
kernel void k_xfeat_describe(device const real* f [[buffer(0)]], constant int& dim [[buffer(1)]],
                             constant int& h8 [[buffer(2)]], constant int& w8 [[buffer(3)]],
                             device const float* score [[buffer(4)]], device const int* idx [[buffer(5)]],
                             device const uint* state [[buffer(6)]], device float* desc [[buffer(7)]],
                             device float* score_out [[buffer(8)]], device int* pix [[buffer(9)]],
                             uint gid [[thread_position_in_grid]]) {
  const int n = int(state[4]);
  int t = int(gid);
  if (t >= n * dim) return;
  int i = t / dim, ch = t % dim, H = 8 * h8, W = 8 * w8;
  int px = idx[i] % W, py = idx[i] / W;
  if (ch == 0) {
    score_out[i] = score[idx[i]];
    pix[2 * i] = px, pix[2 * i + 1] = py;
  }
  const float sx = xfeat_source(px, W, w8), sy = xfeat_source(py, H, h8);
  const float fx = precise::floor(sx), fy = precise::floor(sy);
  const int x0 = int(fx) - 1, y0 = int(fy) - 1;
  float cx[4], cy[4];
  cubic_coeffs(sx - fx, cx);
  cubic_coeffs(sy - fy, cy);
  device const real* plane = f + size_t(ch) * h8 * w8;
  float v = 0;
  for (int a = 0; a < 4; ++a) {
    const int yy = y0 + a;
    float tap[4];
    for (int b = 0; b < 4; ++b) {
      const int xx = x0 + b;
      tap[b] = xx >= 0 && xx < w8 && yy >= 0 && yy < h8 ? float(plane[yy * w8 + xx]) : 0.0f;
    }
    const float row = tap[0] * cx[0] + tap[1] * cx[1] + tap[2] * cx[2] + tap[3] * cx[3];
    v += row * cy[a];
  }
  desc[size_t(i) * dim + ch] = v;
}
