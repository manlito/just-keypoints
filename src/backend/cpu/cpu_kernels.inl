// The kernels of cpu_kernels.h, written against a small vector type. The including file defines
// JKP_KERNELS_FN (the function that returns the table) and JKP_KERNELS_NAME, and is compiled for one
// instruction set. Everything here has internal linkage, and no inline function of the C++ library is used:
// the linker could otherwise keep this file's AVX copy of one for code that runs on every machine.
#include <math.h>
#include <string.h>

#if defined(__AVX512F__) || defined(__AVX2__) || defined(__SSE2__) || defined(_M_X64)
#include <immintrin.h>
#elif defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

#include "backend/cpu/cpu_kernels.h"

#if defined(_MSC_VER) && !defined(__clang__)
#define JKP_INLINE __forceinline
#define JKP_RESTRICT __restrict
#else
#define JKP_INLINE inline __attribute__((always_inline))
#define JKP_RESTRICT __restrict__
#endif

namespace jkp {
namespace {

// kW: floats per vector. The accumulate tile is kOuts outputs x kTile vectors, the gemm tile is kRows x kCols
// vectors: as large as the register file allows, so that no multiply-add waits for the one before it.
#if defined(__AVX512F__)
using vf = __m512;
constexpr int kW = 16, kOuts = 8, kTile = 3, kRows = 6, kCols = 4;
JKP_INLINE vf load(const float* p) { return _mm512_loadu_ps(p); }
JKP_INLINE void store(float* p, vf v) { _mm512_storeu_ps(p, v); }
JKP_INLINE vf set1(float x) { return _mm512_set1_ps(x); }
JKP_INLINE vf add(vf a, vf b) { return _mm512_add_ps(a, b); }
JKP_INLINE vf sub(vf a, vf b) { return _mm512_sub_ps(a, b); }
JKP_INLINE vf mul(vf a, vf b) { return _mm512_mul_ps(a, b); }
JKP_INLINE vf div(vf a, vf b) { return _mm512_div_ps(a, b); }
JKP_INLINE vf madd(vf a, vf b, vf c) { return _mm512_fmadd_ps(a, b, c); }
JKP_INLINE vf vmax(vf a, vf b) { return _mm512_max_ps(a, b); }
JKP_INLINE vf vmin(vf a, vf b) { return _mm512_min_ps(a, b); }
JKP_INLINE vf vfloor(vf a) { return _mm512_roundscale_ps(a, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC); }
JKP_INLINE vf if_gt(vf a, vf b, vf yes, vf no) {
  return _mm512_mask_blend_ps(_mm512_cmp_ps_mask(a, b, _CMP_GT_OQ), no, yes);
}
JKP_INLINE vf pow2(vf n) {
  return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(_mm512_cvttps_epi32(n), _mm512_set1_epi32(127)), 23));
}
JKP_INLINE vf gather(const float* p, const int* at) {
  return _mm512_i32gather_ps(_mm512_loadu_si512(static_cast<const void*>(at)), p, 4);
}
#elif defined(__AVX2__)
using vf = __m256;
constexpr int kW = 8, kOuts = 4, kTile = 3, kRows = 6, kCols = 2;
JKP_INLINE vf load(const float* p) { return _mm256_loadu_ps(p); }
JKP_INLINE void store(float* p, vf v) { _mm256_storeu_ps(p, v); }
JKP_INLINE vf set1(float x) { return _mm256_set1_ps(x); }
JKP_INLINE vf add(vf a, vf b) { return _mm256_add_ps(a, b); }
JKP_INLINE vf sub(vf a, vf b) { return _mm256_sub_ps(a, b); }
JKP_INLINE vf mul(vf a, vf b) { return _mm256_mul_ps(a, b); }
JKP_INLINE vf div(vf a, vf b) { return _mm256_div_ps(a, b); }
JKP_INLINE vf madd(vf a, vf b, vf c) { return _mm256_fmadd_ps(a, b, c); }
JKP_INLINE vf vmax(vf a, vf b) { return _mm256_max_ps(a, b); }
JKP_INLINE vf vmin(vf a, vf b) { return _mm256_min_ps(a, b); }
JKP_INLINE vf vfloor(vf a) { return _mm256_floor_ps(a); }
JKP_INLINE vf if_gt(vf a, vf b, vf yes, vf no) { return _mm256_blendv_ps(no, yes, _mm256_cmp_ps(a, b, _CMP_GT_OQ)); }
JKP_INLINE vf pow2(vf n) {
  return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvttps_epi32(n), _mm256_set1_epi32(127)), 23));
}
JKP_INLINE vf gather(const float* p, const int* at) {
  return _mm256_i32gather_ps(p, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(at)), 4);
}
#elif defined(__ARM_NEON) && defined(__aarch64__)
using vf = float32x4_t;
constexpr int kW = 4, kOuts = 8, kTile = 3, kRows = 6, kCols = 4;
JKP_INLINE vf load(const float* p) { return vld1q_f32(p); }
JKP_INLINE void store(float* p, vf v) { vst1q_f32(p, v); }
JKP_INLINE vf set1(float x) { return vdupq_n_f32(x); }
JKP_INLINE vf add(vf a, vf b) { return vaddq_f32(a, b); }
JKP_INLINE vf sub(vf a, vf b) { return vsubq_f32(a, b); }
JKP_INLINE vf mul(vf a, vf b) { return vmulq_f32(a, b); }
JKP_INLINE vf div(vf a, vf b) { return vdivq_f32(a, b); }
JKP_INLINE vf madd(vf a, vf b, vf c) { return vfmaq_f32(c, a, b); }
JKP_INLINE vf vmax(vf a, vf b) { return vmaxq_f32(a, b); }
JKP_INLINE vf vmin(vf a, vf b) { return vminq_f32(a, b); }
JKP_INLINE vf vfloor(vf a) { return vrndmq_f32(a); }
JKP_INLINE vf if_gt(vf a, vf b, vf yes, vf no) { return vbslq_f32(vcgtq_f32(a, b), yes, no); }
JKP_INLINE vf pow2(vf n) {
  return vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23));
}
JKP_INLINE vf gather(const float* p, const int* at) {
  const float v[4] = {p[at[0]], p[at[1]], p[at[2]], p[at[3]]};
  return vld1q_f32(v);
}
#elif defined(__wasm_simd128__)
using vf = v128_t;
constexpr int kW = 4, kOuts = 4, kTile = 3, kRows = 6, kCols = 2;
JKP_INLINE vf load(const float* p) { return wasm_v128_load(p); }
JKP_INLINE void store(float* p, vf v) { wasm_v128_store(p, v); }
JKP_INLINE vf set1(float x) { return wasm_f32x4_splat(x); }
JKP_INLINE vf add(vf a, vf b) { return wasm_f32x4_add(a, b); }
JKP_INLINE vf sub(vf a, vf b) { return wasm_f32x4_sub(a, b); }
JKP_INLINE vf mul(vf a, vf b) { return wasm_f32x4_mul(a, b); }
JKP_INLINE vf div(vf a, vf b) { return wasm_f32x4_div(a, b); }
JKP_INLINE vf madd(vf a, vf b, vf c) { return wasm_f32x4_add(c, wasm_f32x4_mul(a, b)); }
JKP_INLINE vf vmax(vf a, vf b) { return wasm_f32x4_pmax(a, b); }
JKP_INLINE vf vmin(vf a, vf b) { return wasm_f32x4_pmin(a, b); }
JKP_INLINE vf vfloor(vf a) { return wasm_f32x4_floor(a); }
JKP_INLINE vf if_gt(vf a, vf b, vf yes, vf no) { return wasm_v128_bitselect(yes, no, wasm_f32x4_gt(a, b)); }
JKP_INLINE vf pow2(vf n) {
  return wasm_i32x4_shl(wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(n), wasm_i32x4_splat(127)), 23);
}
JKP_INLINE vf gather(const float* p, const int* at) {
  return wasm_f32x4_make(p[at[0]], p[at[1]], p[at[2]], p[at[3]]);
}
#elif defined(__SSE2__) || defined(_M_X64)
using vf = __m128;
constexpr int kW = 4, kOuts = 4, kTile = 3, kRows = 6, kCols = 2;
JKP_INLINE vf load(const float* p) { return _mm_loadu_ps(p); }
JKP_INLINE void store(float* p, vf v) { _mm_storeu_ps(p, v); }
JKP_INLINE vf set1(float x) { return _mm_set1_ps(x); }
JKP_INLINE vf add(vf a, vf b) { return _mm_add_ps(a, b); }
JKP_INLINE vf sub(vf a, vf b) { return _mm_sub_ps(a, b); }
JKP_INLINE vf mul(vf a, vf b) { return _mm_mul_ps(a, b); }
JKP_INLINE vf div(vf a, vf b) { return _mm_div_ps(a, b); }
JKP_INLINE vf madd(vf a, vf b, vf c) { return _mm_add_ps(c, _mm_mul_ps(a, b)); }
JKP_INLINE vf vmax(vf a, vf b) { return _mm_max_ps(a, b); }
JKP_INLINE vf vmin(vf a, vf b) { return _mm_min_ps(a, b); }
JKP_INLINE vf if_gt(vf a, vf b, vf yes, vf no) {
  const __m128 m = _mm_cmpgt_ps(a, b);
  return _mm_or_ps(_mm_and_ps(m, yes), _mm_andnot_ps(m, no));
}
JKP_INLINE vf vfloor(vf a) {  // |a| < 2^31
  const __m128 t = _mm_cvtepi32_ps(_mm_cvttps_epi32(a));
  return _mm_sub_ps(t, _mm_and_ps(_mm_cmpgt_ps(t, a), _mm_set1_ps(1.0f)));
}
JKP_INLINE vf pow2(vf n) {
  return _mm_castsi128_ps(_mm_slli_epi32(_mm_add_epi32(_mm_cvttps_epi32(n), _mm_set1_epi32(127)), 23));
}
JKP_INLINE vf gather(const float* p, const int* at) { return _mm_setr_ps(p[at[0]], p[at[1]], p[at[2]], p[at[3]]); }
#else
using vf = float;
constexpr int kW = 1, kOuts = 4, kTile = 3, kRows = 6, kCols = 2;
JKP_INLINE vf load(const float* p) { return *p; }
JKP_INLINE void store(float* p, vf v) { *p = v; }
JKP_INLINE vf set1(float x) { return x; }
JKP_INLINE vf add(vf a, vf b) { return a + b; }
JKP_INLINE vf sub(vf a, vf b) { return a - b; }
JKP_INLINE vf mul(vf a, vf b) { return a * b; }
JKP_INLINE vf div(vf a, vf b) { return a / b; }
JKP_INLINE vf madd(vf a, vf b, vf c) { return c + a * b; }
JKP_INLINE vf vmax(vf a, vf b) { return a > b ? a : b; }
JKP_INLINE vf vmin(vf a, vf b) { return a < b ? a : b; }
JKP_INLINE vf vfloor(vf a) { return floorf(a); }
JKP_INLINE vf if_gt(vf a, vf b, vf yes, vf no) { return a > b ? yes : no; }
JKP_INLINE vf pow2(vf n) { return ldexpf(1.0f, static_cast<int>(n)); }
JKP_INLINE vf gather(const float* p, const int* at) { return p[*at]; }
#endif
static_assert(kStrip % (kTile * kW) == 0 && kW <= kOverread, "strip and tile sizes");

// exp(x): Cody-Waite reduction and the Cephes degree-5 polynomial, < 2 ULP; 0 below the normal range.
JKP_INLINE vf vexp(vf x0) {
  const vf lo = set1(-87.33654475f);
  const vf x = vmax(vmin(x0, set1(88.37626266f)), lo);
  const vf n = vfloor(add(mul(x, set1(1.44269504088896341f)), set1(0.5f)));
  const vf r = sub(sub(x, mul(n, set1(0.693359375f))), mul(n, set1(-2.12194440e-4f)));
  vf p = set1(1.9875691500e-4f);
  p = madd(p, r, set1(1.3981999507e-3f));
  p = madd(p, r, set1(8.3334519073e-3f));
  p = madd(p, r, set1(4.1665795894e-2f));
  p = madd(p, r, set1(1.6666665459e-1f));
  p = madd(p, r, set1(5.0000001201e-1f));
  p = add(add(mul(p, mul(r, r)), r), set1(1.0f));
  return if_gt(lo, x0, set1(0.0f), mul(p, pow2(n)));
}

template <Act A>
JKP_INLINE vf activate(vf x) {
  const vf zero = set1(0.0f);
  if (A == Act::Selu) {
    const vf scale = set1(1.0507009873554804934193349852946f), alpha = set1(1.6732632423543772848170429916717f);
    const vf neg = mul(scale, mul(alpha, sub(vexp(vmin(x, zero)), set1(1.0f))));
    return if_gt(x, zero, mul(scale, x), neg);
  }
  if (A == Act::Sigmoid) return div(set1(1.0f), add(set1(1.0f), vexp(sub(zero, x))));
  if (A == Act::LeakyRelu) return if_gt(x, zero, x, mul(x, set1(0.01f)));
  if (A == Act::Relu) return vmax(x, zero);
  return x;
}

// Runs f(i) for whole vectors of [0, n) and the rest through buffers, so nothing past n is touched.
template <Act A, bool Add>
void finish_as(float* dst, const float* src, const float* res, int n) {
  int i = 0;
  for (; i + kW <= n; i += kW) {
    const vf v = load(src + i);
    store(dst + i, activate<A>(Add ? add(load(res + i), v) : v));
  }
  if (i < n) {
    float s[kW] = {}, r[kW] = {}, d[kW];
    for (int j = i; j < n; ++j) s[j - i] = src[j];
    if (Add)
      for (int j = i; j < n; ++j) r[j - i] = res[j];
    store(d, activate<A>(Add ? add(load(r), load(s)) : load(s)));
    for (int j = i; j < n; ++j) dst[j] = d[j - i];
  }
}

template <bool Add>
void finish_any(float* dst, const float* src, const float* res, int n, Act act) {
  switch (act) {
    case Act::Selu: return finish_as<Act::Selu, Add>(dst, src, res, n);
    case Act::Sigmoid: return finish_as<Act::Sigmoid, Add>(dst, src, res, n);
    case Act::LeakyRelu: return finish_as<Act::LeakyRelu, Add>(dst, src, res, n);
    case Act::Relu: return finish_as<Act::Relu, Add>(dst, src, res, n);
    case Act::None: break;
  }
  if (Add || dst != src) finish_as<Act::None, Add>(dst, src, res, n);
}

void finish(float* dst, const float* src, const float* res, int n, Act act) {
  if (res) finish_any<true>(dst, src, res, n, act);
  else finish_any<false>(dst, src, nullptr, n, act);
}

// One tile: M outputs x N vectors of pixels, starting at pixel x.
template <int M, int N>
JKP_INLINE void accumulate_tile(float* acc, const float* const* rows, const float* w, int taps, int x) {
  vf a[M][N];
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) a[m][n] = load(acc + m * kStrip + x + n * kW);
  for (int t = 0; t < taps; ++t, w += 8) {
    const float* row = rows[t] + x;
    vf v[N];
    for (int n = 0; n < N; ++n) v[n] = load(row + n * kW);
    for (int m = 0; m < M; ++m) {
      const vf wm = set1(w[m]);
      for (int n = 0; n < N; ++n) a[m][n] = madd(wm, v[n], a[m][n]);
    }
  }
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) store(acc + m * kStrip + x + n * kW, a[m][n]);
}

template <int M>
void accumulate_outs(float* acc, const float* const* rows, const float* w, int taps, int len) {
  int x = 0;
  for (; x + kTile * kW <= len; x += kTile * kW) accumulate_tile<M, kTile>(acc, rows, w, taps, x);
  for (; x < len; x += kW) accumulate_tile<M, 1>(acc, rows, w, taps, x);
}

void accumulate(float* acc, const float* const* rows, const float* w, int taps, int len, int outs) {
  if (outs == 1) return accumulate_outs<1>(acc, rows, w, taps, len);
  if (kOuts == 8 && outs > 4) return accumulate_outs<kOuts>(acc, rows, w, taps, len);
  for (int o = 0; o < outs; o += 4) accumulate_outs<4>(acc + o * kStrip, rows, w + o, taps, len);
}

void wino_input(float* v, int vp, const float* const rows[4], int n) {
  const float *JKP_RESTRICT r0 = rows[0], *JKP_RESTRICT r1 = rows[1], *JKP_RESTRICT r2 = rows[2],
              *JKP_RESTRICT r3 = rows[3];
  for (int f = 0; f < 4; ++f, v += 4 * vp) {
    // Along y: one combination of two rows, split into even and odd columns. Then along x.
    const float* a = f == 0 ? r0 : f == 2 ? r2 : r1;
    const float* b = f == 0 ? r2 : f == 1 ? r2 : f == 2 ? r1 : r3;
    const float sign = f == 1 ? 1.0f : -1.0f;
    alignas(64) float even[kStrip + 1], odd[kStrip + 1];
    for (int i = 0; i <= n; ++i) {
      even[i] = a[2 * i] + sign * b[2 * i];
      odd[i] = a[2 * i + 1] + sign * b[2 * i + 1];
    }
    float *JKP_RESTRICT v0 = v, *JKP_RESTRICT v1 = v + vp, *JKP_RESTRICT v2 = v + 2 * vp, *JKP_RESTRICT v3 = v + 3 * vp;
    for (int i = 0; i < n; ++i) {
      v0[i] = even[i] - even[i + 1];
      v1[i] = odd[i] + even[i + 1];
      v2[i] = even[i + 1] - odd[i];
      v3[i] = odd[i] - odd[i + 1];
    }
  }
}

void wino_output(float* const dst[2], const float* acc, int ap, int n) {
  for (int y = 0; y < 2; ++y) {
    alignas(64) float t[4][kStrip];
    for (int f = 0; f < 4; ++f) {
      const float *JKP_RESTRICT m0 = acc + f * ap, *JKP_RESTRICT m1 = acc + (4 + f) * ap,
                  *JKP_RESTRICT m2 = acc + (8 + f) * ap, *JKP_RESTRICT m3 = acc + (12 + f) * ap;
      float* JKP_RESTRICT o = t[f];
      if (y == 0)
        for (int i = 0; i < n; ++i) o[i] = m0[i] + m1[i] + m2[i];
      else
        for (int i = 0; i < n; ++i) o[i] = m1[i] - m2[i] - m3[i];
    }
    float* JKP_RESTRICT d = dst[y];
    for (int i = 0; i < n; ++i) {
      d[2 * i] = t[0][i] + t[1][i] + t[2][i];
      d[2 * i + 1] = t[1][i] - t[2][i] - t[3][i];
    }
  }
}

void deinterleave(float* JKP_RESTRICT even, float* JKP_RESTRICT odd, const float* JKP_RESTRICT src, int n) {
  for (int i = 0; i < n; ++i) even[i] = src[2 * i], odd[i] = src[2 * i + 1];
}

void gather4(float* dst, const float* plane, const int* const at[4], const float* const w[4], int n) {
  int i = 0;
  for (; i + kW <= n; i += kW) {
    vf v = mul(load(w[0] + i), gather(plane, at[0] + i));
    for (int j = 1; j < 4; ++j) v = madd(load(w[j] + i), gather(plane, at[j] + i), v);
    store(dst + i, v);
  }
  for (; i < n; ++i) {
    float v = 0;
    for (int j = 0; j < 4; ++j) v += w[j][i] * plane[at[j][i]];
    dst[i] = v;
  }
}

void lerp_x(float* dst, const float* src, const int* i0, const int* i1, const float* l, int n) {
  int i = 0;
  const vf one = set1(1.0f);
  for (; i + kW <= n; i += kW) {
    const vf w1 = load(l + i);
    store(dst + i, madd(w1, gather(src, i1 + i), mul(sub(one, w1), gather(src, i0 + i))));
  }
  for (; i < n; ++i) dst[i] = (1.0f - l[i]) * src[i0[i]] + l[i] * src[i1[i]];
}

void lerp_y(float* dst, const float* x, const float* y, float a, float b, int n, bool accumulate_dst) {
  int i = 0;
  const vf va = set1(a), vb = set1(b);
  for (; i + kW <= n; i += kW) {
    const vf v = madd(vb, load(y + i), mul(va, load(x + i)));
    store(dst + i, accumulate_dst ? add(load(dst + i), v) : v);
  }
  for (; i < n; ++i) {
    const float v = a * x[i] + b * y[i];
    dst[i] = accumulate_dst ? dst[i] + v : v;
  }
}

void bilinear4(float* dst, const float* const p[4], float w0, float w1, float h0, float h1, int n) {
  int i = 0;
  const vf vw0 = set1(w0), vw1 = set1(w1), vh0 = set1(h0), vh1 = set1(h1);
  for (; i + kW <= n; i += kW) {
    const vf top = madd(vw1, load(p[1] + i), mul(vw0, load(p[0] + i)));
    const vf bottom = madd(vw1, load(p[3] + i), mul(vw0, load(p[2] + i)));
    store(dst + i, madd(vh1, bottom, mul(vh0, top)));
  }
  for (; i < n; ++i) dst[i] = h0 * (w0 * p[0][i] + w1 * p[1][i]) + h1 * (w0 * p[2][i] + w1 * p[3][i]);
}

void axpy(float a, const float* x, float* y, int n) {
  int i = 0;
  const vf va = set1(a);
  for (; i + kW <= n; i += kW) store(y + i, madd(va, load(x + i), load(y + i)));
  for (; i < n; ++i) y[i] += a * x[i];
}

float sum_squares(const float* x, int n) {
  vf s0 = set1(0.0f), s1 = set1(0.0f);
  int i = 0;
  for (; i + 2 * kW <= n; i += 2 * kW) {
    const vf a = load(x + i), b = load(x + i + kW);
    s0 = madd(a, a, s0), s1 = madd(b, b, s1);
  }
  float t[kW], s = 0;
  store(t, add(s0, s1));
  for (int j = 0; j < kW; ++j) s += t[j];
  for (; i < n; ++i) s += x[i] * x[i];
  return s;
}

// Four blocks of 8 outputs at a time, so that the loop is not bound by the latency of the multiply-add.
void matvec(float* out, const float* x, const float* w_packed, const float* bias, int taps, int outs) {
  constexpr int kLanes = kW > 8 ? 1 : 8 / kW, kBlocks = 4;
  const int blocks = (outs + 7) / 8;
  for (int b0 = 0; b0 < blocks; b0 += kBlocks) {
    const int nb = blocks - b0 < kBlocks ? blocks - b0 : kBlocks;
    const float* w = w_packed + static_cast<size_t>(b0) * taps * 8;
    float t[kBlocks * 8 + kW] = {};
#if defined(__AVX512F__)
    __m256 a[kBlocks] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    (void)kLanes;
    for (int j = 0; j < taps; ++j) {
      const __m256 v = _mm256_set1_ps(x[j]);
      for (int b = 0; b < nb; ++b)
        a[b] = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + (static_cast<size_t>(b) * taps + j) * 8), a[b]);
    }
    for (int b = 0; b < nb; ++b) _mm256_storeu_ps(t + b * 8, a[b]);
#else
    vf a[kBlocks][kLanes];
    for (int b = 0; b < kBlocks; ++b)
      for (int l = 0; l < kLanes; ++l) a[b][l] = set1(0.0f);
    for (int j = 0; j < taps; ++j) {
      const vf v = set1(x[j]);
      for (int b = 0; b < nb; ++b)
        for (int l = 0; l < kLanes; ++l)
          a[b][l] = madd(v, load(w + (static_cast<size_t>(b) * taps + j) * 8 + l * kW), a[b][l]);
    }
    for (int b = 0; b < nb; ++b)
      for (int l = 0; l < kLanes; ++l) store(t + b * 8 + l * kW, a[b][l]);
#endif
    for (int o = b0 * 8; o < outs && o < (b0 + nb) * 8; ++o) out[o] = t[o - b0 * 8] + bias[o];
  }
}

template <int R, int C>
JKP_INLINE void gemm_tile(float* d, int dim, const float* f, int fs, const float* a, int rows) {
  vf s[R][C];
  for (int r = 0; r < R; ++r)
    for (int c = 0; c < C; ++c) s[r][c] = load(d + r * dim + c * kW);
  for (int k = 0; k < rows; ++k, a += dim, ++f) {
    vf v[C];
    for (int c = 0; c < C; ++c) v[c] = load(a + c * kW);
    for (int r = 0; r < R; ++r) {
      const vf x = set1(f[static_cast<size_t>(r) * fs]);
      for (int c = 0; c < C; ++c) s[r][c] = madd(x, v[c], s[r][c]);
    }
  }
  for (int r = 0; r < R; ++r)
    for (int c = 0; c < C; ++c) store(d + r * dim + c * kW, s[r][c]);
}

void gemm(float* d, const float* f, int fs, const float* a, int rows, int dim, int n) {
  constexpr int kBlock = 64;  // rows of a at a time: a column panel of them stays in the L1 cache
  for (int k0 = 0; k0 < rows; k0 += kBlock) {
    const int nk = rows - k0 < kBlock ? rows - k0 : kBlock;
    const float* ak = a + static_cast<size_t>(k0) * dim;
    int j = 0;
    for (; j + kCols * kW <= dim; j += kCols * kW) {
      int r = 0;
      for (; r + kRows <= n; r += kRows)
        gemm_tile<kRows, kCols>(d + r * dim + j, dim, f + static_cast<size_t>(r) * fs + k0, fs, ak + j, nk);
      for (; r < n; ++r)
        gemm_tile<1, kCols>(d + r * dim + j, dim, f + static_cast<size_t>(r) * fs + k0, fs, ak + j, nk);
    }
    for (; j < dim; ++j)
      for (int r = 0; r < n; ++r) {
        const float* fr = f + static_cast<size_t>(r) * fs + k0;
        float s = d[r * dim + j];
        for (int k = 0; k < nk; ++k) s += fr[k] * ak[static_cast<size_t>(k) * dim + j];
        d[r * dim + j] = s;
      }
  }
}

template <int R>
int max_row_as(float* dst, const float* src, int x, int end) {
  for (; x + kW <= end; x += kW) {
    vf m = load(src + x - R);
    for (int k = 1 - R; k <= R; ++k) m = vmax(m, load(src + x + k));
    store(dst + x, m);
  }
  return x;
}

void max_row(float* dst, const float* src, int n, int r) {
  auto one = [&](int x) {
    const int a = x - r < 0 ? 0 : x - r, b = x + r >= n ? n - 1 : x + r;
    float m = src[a];
    for (int k = a + 1; k <= b; ++k) m = src[k] > m ? src[k] : m;
    dst[x] = m;
  };
  int x = 0;
  for (; x < r && x < n; ++x) one(x);
  if (r == 1) x = max_row_as<1>(dst, src, x, n - r);
  if (r == 2) x = max_row_as<2>(dst, src, x, n - r);
  for (; x < n; ++x) one(x);
}

void max_rows(float* dst, const float* const* rows, int count, int n) {
  int i = 0;
  for (; i + kW <= n; i += kW) {
    vf m = load(rows[0] + i);
    for (int k = 1; k < count; ++k) m = vmax(m, load(rows[k] + i));
    store(dst + i, m);
  }
  for (; i < n; ++i) {
    float m = rows[0][i];
    for (int k = 1; k < count; ++k) m = rows[k][i] > m ? rows[k][i] : m;
    dst[i] = m;
  }
}

void exp_minus(float* dst, const float* src, float m, int n) {
  const vf vm = set1(m);
  int i = 0;
  for (; i + kW <= n; i += kW) store(dst + i, vexp(sub(load(src + i), vm)));
  if (i < n) {
    float s[kW] = {}, d[kW];
    for (int j = i; j < n; ++j) s[j - i] = src[j];
    store(d, vexp(sub(load(s), vm)));
    for (int j = i; j < n; ++j) dst[j] = d[j - i];
  }
}

JKP_INLINE void softmax_column(float* const* rows, int count, int i) {
  vf m = load(rows[0] + i), s = set1(0.0f);
  for (int k = 1; k < count; ++k) m = vmax(m, load(rows[k] + i));
  for (int k = 0; k < count; ++k) {
    const vf e = vexp(sub(load(rows[k] + i), m));
    s = add(s, e);
    store(rows[k] + i, e);
  }
  for (int k = 0; k < count; ++k) store(rows[k] + i, div(load(rows[k] + i), s));
}

void softmax_rows(float* const* rows, int count, int n) {
  int i = 0;
  for (; i + kW <= n; i += kW) softmax_column(rows, count, i);
  if (i < n) {  // the last columns, gathered into a buffer (count <= 128)
    float buf[128][kW];
    float* at[128];
    for (int k = 0; k < count; ++k) {
      at[k] = buf[k];
      for (int j = 0; j < kW; ++j) buf[k][j] = rows[k][i + j < n ? i + j : n - 1];
    }
    softmax_column(at, count, 0);
    for (int k = 0; k < count; ++k)
      for (int j = i; j < n; ++j) rows[k][j] = buf[k][j - i];
  }
}

void avg_pool(float* JKP_RESTRICT dst, const float* const* rows, int k, int n) {
  if (k == 2) {
    const float *JKP_RESTRICT a = rows[0], *JKP_RESTRICT b = rows[1];
    for (int i = 0; i < n; ++i) dst[i] = ((a[2 * i] + a[2 * i + 1]) + (b[2 * i] + b[2 * i + 1])) / 4.0f;
    return;
  }
  const float area = static_cast<float>(k * k);
  if (k == 4) {
    const float *JKP_RESTRICT a = rows[0], *JKP_RESTRICT b = rows[1], *JKP_RESTRICT c = rows[2],
                *JKP_RESTRICT d = rows[3];
    for (int i = 0; i < n; ++i) {
      const float s0 = (a[4 * i] + b[4 * i]) + (c[4 * i] + d[4 * i]);
      const float s1 = (a[4 * i + 1] + b[4 * i + 1]) + (c[4 * i + 1] + d[4 * i + 1]);
      const float s2 = (a[4 * i + 2] + b[4 * i + 2]) + (c[4 * i + 2] + d[4 * i + 2]);
      const float s3 = (a[4 * i + 3] + b[4 * i + 3]) + (c[4 * i + 3] + d[4 * i + 3]);
      dst[i] = ((s0 + s1) + (s2 + s3)) / area;
    }
    return;
  }
  for (int i = 0; i < n; ++i) {
    float s = 0;
    for (int j = 0; j < k; ++j)
      for (int l = 0; l < k; ++l) s += rows[j][i * k + l];
    dst[i] = s / area;
  }
}

void nms_equal(float* JKP_RESTRICT mask, const float* JKP_RESTRICT s, const float* JKP_RESTRICT pooled, int n) {
  for (int i = 0; i < n; ++i) mask[i] = s[i] == pooled[i] ? 1.0f : 0.0f;
}

void nms_suppress(float* JKP_RESTRICT suppressed, float* JKP_RESTRICT rest, const float* JKP_RESTRICT s,
                  const float* JKP_RESTRICT pooled, int n) {
  for (int i = 0; i < n; ++i) {
    const bool hit = pooled[i] > 0.0f;
    suppressed[i] = hit ? 1.0f : 0.0f;
    rest[i] = hit ? 0.0f : s[i];
  }
}

void nms_restore(float* JKP_RESTRICT mask, const float* JKP_RESTRICT rest, const float* JKP_RESTRICT pooled,
                 const float* JKP_RESTRICT suppressed, int n) {
  for (int i = 0; i < n; ++i) {
    const float fresh = rest[i] == pooled[i] ? 1.0f - suppressed[i] : 0.0f;
    mask[i] = mask[i] > fresh ? mask[i] : fresh;
  }
}

const CpuKernels kTable = {JKP_KERNELS_NAME, accumulate,  finish,       wino_input, wino_output, deinterleave,
                           gather4,          lerp_x,      lerp_y,       bilinear4,  axpy,        sum_squares,
                           matvec,           gemm,        max_row,      max_rows,   exp_minus,   softmax_rows,
                           avg_pool,         nms_equal,   nms_suppress, nms_restore};

}  // namespace

const CpuKernels* JKP_KERNELS_FN() { return &kTable; }

}  // namespace jkp
