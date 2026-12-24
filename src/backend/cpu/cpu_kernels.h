// Vector kernels of the CPU backend. One source (cpu_kernels.inl) is compiled once per instruction set:
//   base     NEON on arm64, SIMD128 in WebAssembly, SSE2 on x86-64, scalar elsewhere
//   avx2     AVX2 + FMA      (x86-64, chosen at run time)
//   avx512   AVX-512F + FMA  (x86-64, chosen at run time)
// cpu_kernels() picks the best one the machine supports; JKP_CPU_ISA=base|avx2|avx512 forces one.
#pragma once

#include "core/ops.h"

namespace jkp {

// Convolutions accumulate strips of kStrip pixels: a multiple of every vector kernel's tile (12, 24, 48).
constexpr int kStrip = 96;
// Kernels may read (never write) up to this many floats past the end of an input row.
constexpr int kOverread = 16;

struct CpuKernels {
  const char* name;

  // acc[o][x] += sum over t of w[t * 8 + o] * rows[t][x], for o < outs (<= 8) and x < len (<= kStrip).
  // acc holds 8 rows of kStrip floats, 64-byte aligned. Reads rows[t] up to len rounded up to the vector width.
  void (*accumulate)(float* acc, const float* const* rows, const float* w, int taps, int len, int outs);
  // dst[x] = act(add[x] + src[x]), or act(src[x]) when add is null. dst may be src.
  void (*finish)(float* dst, const float* src, const float* add, int n, Act act);

  // Winograd F(2x2, 3x3) transforms (see CpuOps::wino_rows) for n blocks of 2x2 pixels in a row. v and acc are 16
  // rows, 4 * vertical + horizontal frequency, vp and ap floats apart. rows: 2 n + 2 pixels of 4 input rows.
  void (*wino_input)(float* v, int vp, const float* const rows[4], int n);
  // Two output rows of 2 n pixels.
  void (*wino_output)(float* const dst[2], const float* acc, int ap, int n);

  // Even and odd elements: even[i] = src[2 i], odd[i] = src[2 i + 1], i < n.
  void (*deinterleave)(float* even, float* odd, const float* src, int n);
  // dst[i] = sum over j < 4 of w[j][i] * plane[at[j][i]].
  void (*gather4)(float* dst, const float* plane, const int* const at[4], const float* const w[4], int n);
  // dst[i] = (1 - l[i]) * src[i0[i]] + l[i] * src[i1[i]].
  void (*lerp_x)(float* dst, const float* src, const int* i0, const int* i1, const float* l, int n);
  // dst[i] = a * x[i] + b * y[i]; with accumulate, dst[i] += that.
  void (*lerp_y)(float* dst, const float* x, const float* y, float a, float b, int n, bool accumulate);
  // dst[i] = h0 * (w0 * p[0][i] + w1 * p[1][i]) + h1 * (w0 * p[2][i] + w1 * p[3][i]).
  void (*bilinear4)(float* dst, const float* const p[4], float w0, float w1, float h0, float h1, int n);
  // y[i] += a * x[i].
  void (*axpy)(float a, const float* x, float* y, int n);
  float (*sum_squares)(const float* x, int n);

  // out[o] = bias[o] + sum over t of w_packed[(o / 8) * taps * 8 + t * 8 + o % 8] * x[t].
  void (*matvec)(float* out, const float* x, const float* w_packed, const float* bias, int taps, int outs);
  // d[k][0..dim) += f[k][0..rows) * a[rows][dim], for k < n; rows of f are fs apart, rows of d are dim apart.
  void (*gemm)(float* d, const float* f, int fs, const float* a, int rows, int dim, int n);

  // dst[x] = max of src[x - r .. x + r], clipped at the ends.
  void (*max_row)(float* dst, const float* src, int n, int r);
  // dst[x] = max over k < count of rows[k][x].
  void (*max_rows)(float* dst, const float* const* rows, int count, int n);
  // dst[i] = exp(src[i] - m).
  void (*exp_minus)(float* dst, const float* src, float m, int n);
  // Softmax over `count` rows, per column, in place.
  void (*softmax_rows)(float* const* rows, int count, int n);
  // k x k means of n output pixels; rows holds the k input rows.
  void (*avg_pool)(float* dst, const float* const* rows, int k, int n);

  // Non-maximum suppression (detect): the element-wise steps on one row.
  void (*nms_equal)(float* mask, const float* s, const float* pooled, int n);  // mask = s == pooled ? 1 : 0
  // suppressed = pooled > 0; rest = suppressed ? 0 : s.
  void (*nms_suppress)(float* suppressed, float* rest, const float* s, const float* pooled, int n);
  // mask = mask or (rest == pooled and not suppressed).
  void (*nms_restore)(float* mask, const float* rest, const float* pooled, const float* suppressed, int n);
};

const CpuKernels& cpu_kernels();

// Null when the build has no such version.
const CpuKernels* cpu_kernels_base();
const CpuKernels* cpu_kernels_avx2();
const CpuKernels* cpu_kernels_avx512();

}  // namespace jkp
