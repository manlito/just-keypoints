// WebGPU backend kernels (WGSL): a kernel-by-kernel port of src/backend/metal/kernels.metal, same names,
// same arithmetic and order of operations per output value, CHW layout.
//
// Layout of this file (read by webgpu_ops.cpp):
// - Everything before the first `//@kernel` line is the prelude, included in every kernel's module.
// - `//@kernel NAME` starts a kernel section; `//@helpers NAME` starts a block that a kernel pulls in with a
//   `//@use NAME` line. Each kernel is compiled as its own module (prelude + helpers + section), so
//   sections declare their own bindings and may reuse names and binding numbers.
// - A section defines `fn run(i: i32)`; the host appends the entry point, which calls it once per thread
//   (1-D index over a 2-D grid of 256-thread groups; surplus threads have i >= the kernel's count).
// - `$T`, `$T4` (= T / 4), `$K`, `$O` are replaced per instance (WGSL has no templates): k_conv2d_t8_k3
//   is the section k_conv2d_tile with T = 8, K = 3; a `_f32` suffix sets O = f32 (the score map).
// - Binding 0 is the kernel's scalar arguments (`P`, 64 words, read with pi / pu / pf by position, in
//   the order the host passes them). Buffers bind to 1, 2, ... in the order the host passes them.
//
// `real` is the storage type of feature maps and of the dense network's weights: f32, or f16 in FP16
// mode (the host prepends `enable f16;` and the alias). Arithmetic is f32 in both modes.
//
// Differences from the Metal source forced by WGSL: no pointers into storage buffers (planes are a base
// index), no 8-bit storage (the image is read from 32-bit words), no infinity literal, and no way to turn
// off contraction into fused multiply-add (the WebGPU implementation decides).

struct Params {
  v: array<vec4<u32>, 16>,
}
@group(0) @binding(0) var<uniform> P: Params;

fn pu(i: u32) -> u32 { return P.v[i >> 2u][i & 3u]; }
fn pi(i: u32) -> i32 { return bitcast<i32>(pu(i)); }
fn pf(i: u32) -> f32 { return bitcast<f32>(pu(i)); }

const kActNone = 0;
const kActSelu = 1;
const kActSigmoid = 2;
const kActLeakyRelu = 3;  // slope 0.01
const kActRelu = 4;
const kGreater = 0;
const kRadius = 2;        // NMS and soft-argmax window radius
const kScanBlock = 256;   // elements handled by one thread in the compaction kernels
const kLowest = -3.4028234663852886e38;

fn selu(x: f32) -> f32 {
  let alpha = 1.6732632423543772848170429916717;
  let scale = 1.0507009873554804934193349852946;
  if (x > 0.0) { return scale * x; }
  return scale * (alpha * (exp(x) - 1.0));
}

fn activate(v: f32, act: i32) -> f32 {
  if (act == kActSelu) { return selu(v); }
  if (act == kActSigmoid) { return 1.0 / (1.0 + exp(-v)); }
  if (act == kActLeakyRelu) { return select(0.01 * v, v, v > 0.0); }
  if (act == kActRelu) { return max(v, 0.0); }
  return v;
}

// a / b rounded to nearest, as the CPU backend computes it. WGSL's division may be approximate (it is on
// Dawn's Metal path); two corrections with exact fused multiply-adds round it correctly.
// Used where the descriptor head truncates the result: a keypoint on an integer pixel must stay there.
fn div_rn(a: f32, b: f32) -> f32 {
  let y = 1.0 / b;
  var q = a * y;
  q = fma(fma(-q, b, a), y, q);
  return fma(fma(-q, b, a), y, q);
}

fn clampf(v: f32, lo: f32, hi: f32) -> f32 {
  if (v < lo) { return lo; }
  if (hi < v) { return hi; }
  return v;
}

fn mirror_idx(i: i32, n: i32) -> i32 {
  if (i < 0) { return -i; }
  if (i >= n) { return 2 * (n - 1) - i; }
  return i;
}

// Bilinear sample with zeros outside the map (PyTorch grid_sample, padding_mode = zeros): four indices
// into a plane and their weights; corners outside the map get index 0 and weight 0.
struct Bilinear {
  idx: array<i32, 4>,
  wt: array<f32, 4>,
}

fn bilinear_setup(x: f32, y: f32, w: i32, h: i32) -> Bilinear {
  let x0f = floor(x);
  let y0f = floor(y);
  let x0 = i32(x0f);
  let y0 = i32(y0f);
  let wx1 = x - x0f;
  let wy1 = y - y0f;
  let wx0 = (x0f + 1.0) - x;
  let wy0 = (y0f + 1.0) - y;
  let xs = array<i32, 4>(x0, x0 + 1, x0, x0 + 1);
  let ys = array<i32, 4>(y0, y0, y0 + 1, y0 + 1);
  let ws = array<f32, 4>(wx0 * wy0, wx1 * wy0, wx0 * wy1, wx1 * wy1);
  var b: Bilinear;
  for (var k = 0; k < 4; k++) {
    let inside = xs[k] >= 0 && xs[k] < w && ys[k] >= 0 && ys[k] < h;
    b.idx[k] = select(0, ys[k] * w + xs[k], inside);
    b.wt[k] = select(0.0, ws[k], inside);
  }
  return b;
}

fn bilinear_zero() -> Bilinear {
  var b: Bilinear;
  for (var k = 0; k < 4; k++) {
    b.idx[k] = 0;
    b.wt[k] = 0.0;
  }
  return b;
}

// ---------------------------------------------------------------------------------------------
// Dense kernels. One thread per output element unless noted.
// ---------------------------------------------------------------------------------------------

//@kernel k_image
// 8-bit pixels, read from 32-bit words. One thread per output pixel (writes all 3 channels).
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<real>;
fn run(i: i32) {
  let stride = pi(0u);
  let channels = pi(1u);
  let w = pi(2u);
  let h = pi(3u);
  let hw = h * w;
  if (i >= hw) { return; }
  let y = i / w;
  let x = i % w;
  let b0 = u32(y * stride + x * channels);
  let inv255 = 1.0 / 255.0;
  if (channels == 1) {
    let v = real(f32((src[b0 >> 2u] >> ((b0 & 3u) * 8u)) & 255u) * inv255);
    dst[i] = v;
    dst[hw + i] = v;
    dst[2 * hw + i] = v;
  } else {
    let b1 = b0 + 1u;
    let b2 = b0 + 2u;
    let v0 = (src[b0 >> 2u] >> ((b0 & 3u) * 8u)) & 255u;
    let v1 = (src[b1 >> 2u] >> ((b1 & 3u) * 8u)) & 255u;
    let v2 = (src[b2 >> 2u] >> ((b2 & 3u) * 8u)) & 255u;
    dst[i] = real(f32(v0) * inv255);
    dst[hw + i] = real(f32(v1) * inv255);
    dst[2 * hw + i] = real(f32(v2) * inv255);
  }
}

//@kernel k_pad_replicate
@group(0) @binding(1) var<storage, read> src: array<real>;
@group(0) @binding(2) var<storage, read_write> dst: array<real>;
fn run(i: i32) {
  let c = pi(0u);
  let h = pi(1u);
  let w = pi(2u);
  let left = pi(3u);
  let top = pi(4u);
  let oh = pi(5u);
  let ow = pi(6u);
  let ohw = oh * ow;
  if (i >= c * ohw) { return; }
  let ch = i / ohw;
  let y = (i % ohw) / ow;
  let x = i % ow;
  let sy = min(max(y - top, 0), h - 1);
  let sx = min(max(x - left, 0), w - 1);
  dst[i] = src[(ch * h + sy) * w + sx];
}

//@kernel k_crop
// $O: real, or f32 for the score map (k_crop_f32).
@group(0) @binding(1) var<storage, read> src: array<$O>;
@group(0) @binding(2) var<storage, read_write> dst: array<$O>;
fn run(i: i32) {
  let c = pi(0u);
  let h = pi(1u);
  let w = pi(2u);
  let left = pi(3u);
  let top = pi(4u);
  let oh = pi(5u);
  let ow = pi(6u);
  let ohw = oh * ow;
  if (i >= c * ohw) { return; }
  let ch = i / ohw;
  let y = (i % ohw) / ow;
  let x = i % ow;
  dst[i] = src[(ch * h + y + top) * w + x + left];
}

//@kernel k_conv2d
@group(0) @binding(1) var<storage, read> x: array<real>;
@group(0) @binding(2) var<storage, read> weight: array<real>;
@group(0) @binding(3) var<storage, read> bias: array<real>;
@group(0) @binding(4) var<storage, read_write> out: array<real>;
fn run(i: i32) {
  let has_bias = pi(0u);
  let cin = pi(1u);
  let cout = pi(2u);
  let h = pi(3u);
  let w = pi(4u);
  let k = pi(5u);
  let act = pi(6u);
  let hw = h * w;
  if (i >= cout * hw) { return; }
  let oc = i / hw;
  let y = (i % hw) / w;
  let xo = i % w;
  let pad = k / 2;
  var acc = 0.0;
  if (has_bias != 0) { acc = f32(bias[oc]); }
  var wk = oc * cin * k * k;
  for (var ic = 0; ic < cin; ic++) {
    let base = ic * hw;
    for (var ky = 0; ky < k; ky++) {
      let sy = y + ky - pad;
      if (sy < 0 || sy >= h) { continue; }
      for (var kx = 0; kx < k; kx++) {
        let sx = xo + kx - pad;
        if (sx < 0 || sx >= w) { continue; }
        acc += f32(weight[wk + ky * k + kx]) * f32(x[base + sy * w + sx]);
      }
    }
    wk += k * k;
  }
  out[i] = real(activate(acc, act));
}

//@kernel k_conv2d_tile
// T output channels per thread for one pixel, KxK kernel ($R = 1: reflect padding, else zeros). Weights tap-major: w[tap * cpad + oc],
// tap = (ic * K + ky) * K + kx, cpad = cout rounded up to T, read four at a time.
// Grid: ceil(cout / T) * h * w, pixel fastest. Each output accumulates in k_conv2d's order.
@group(0) @binding(1) var<storage, read> x: array<real>;
@group(0) @binding(2) var<storage, read> weight: array<vec4<real>>;
@group(0) @binding(3) var<storage, read> bias: array<real>;
@group(0) @binding(4) var<storage, read_write> out: array<$O>;
fn run(i: i32) {
  let has_bias = pi(0u);
  let cin = pi(1u);
  let cout = pi(2u);
  let h = pi(3u);
  let w = pi(4u);
  let act = pi(5u);
  let hw = h * w;
  let blocks = (cout + $T - 1) / $T;
  if (i >= blocks * hw) { return; }
  let ob = i / hw;
  let pix = i % hw;
  let y = pix / w;
  let xo = pix % w;
  let pad = $K / 2;
  let oc0 = ob * $T;
  var acc: array<vec4<f32>, $T4>;
  for (var t = 0; t < $T; t++) {
    var b = 0.0;
    if (has_bias != 0 && oc0 + t < cout) { b = f32(bias[oc0 + t]); }
    acc[t / 4][t % 4] = b;
  }
  for (var ic = 0; ic < cin; ic++) {
    let base = ic * hw;
    let wic = ic * $K * $K;
    for (var ky = 0; ky < $K; ky++) {
      var sy = y + ky - pad;
      if ($R == 1) { sy = mirror_idx(sy, h); }
      if (sy < 0 || sy >= h) { continue; }
      for (var kx = 0; kx < $K; kx++) {
        var sx = xo + kx - pad;
        if ($R == 1) { sx = mirror_idx(sx, w); }
        if (sx < 0 || sx >= w) { continue; }
        let v = vec4<f32>(f32(x[base + sy * w + sx]));
        let wp = ((wic + ky * $K + kx) * blocks + ob) * $T4;
        for (var q = 0; q < $T4; q++) { acc[q] = mac(acc[q], vec4<f32>(weight[wp + q]), v); }
      }
    }
  }
  for (var t = 0; t < $T; t++) {
    if (oc0 + t < cout) { out[(oc0 + t) * hw + pix] = $O(activate(acc[t / 4][t % 4], act)); }
  }
}

//@kernel k_conv3x3_smem
//@entry
// Shared-memory tiled 3x3 convolution: 64x8 spatial tile (4 pixels/thread, 32x4 workgroup),
// T output channels per thread ($T in {4, 8, 12, 16}), 4 input channels per tile.
// Precomputes per-thread tile offsets once outside the ic loop; shares middle rows across 2y/2y+1.
// $R = 0: zero padding; $R = 1: reflect padding. Workgroup storage <= 12,864 bytes (< 16 KB).
@group(0) @binding(1) var<storage, read> x: array<real>;
@group(0) @binding(2) var<storage, read> weight: array<vec4<real>>;
@group(0) @binding(3) var<storage, read> bias: array<real>;
@group(0) @binding(4) var<storage, read_write> out: array<$O>;
var<workgroup> s_in: array<f32, 2640>;
var<workgroup> s_w: array<vec4<f32>, 36 * $T4>;
@compute @workgroup_size(32, 4, 1)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let has_bias = pi(0u);
  let cin = pi(1u);
  let cout = pi(2u);
  let h = pi(3u);
  let w = pi(4u);
  let act = pi(5u);
  let hw = h * w;
  let blocks = (cout + $T - 1) / $T;
  let ob = i32(wg.z);
  let oc0 = ob * $T;
  let tx = i32(lid.x);
  let ty = i32(lid.y);
  let tid = ty * 32 + tx;
  let x0 = i32(wg.x) * 64;
  let y0 = i32(wg.y) * 8;

  // Precompute the 6 (660 / 128) spatial input offsets per thread once outside the ic loop.
  var l_off: array<i32, 6>;
  var l_ok: array<bool, 6>;
  for (var k = 0; k < 6; k++) {
    let idx = tid + k * 128;
    if (idx < 660) {
      let ly = idx / 66;
      let lx = idx - ly * 66;
      let ry = y0 + ly - 1;
      let rx = x0 + lx - 1;
      if ($R == 1) {
        l_off[k] = mirror_idx(ry, h) * w + mirror_idx(rx, w);
        l_ok[k] = true;
      } else {
        let ok = ry >= 0 && ry < h && rx >= 0 && rx < w;
        l_ok[k] = ok;
        l_off[k] = select(0, ry * w + rx, ok);
      }
    } else {
      l_off[k] = 0;
      l_ok[k] = false;
    }
  }

  var acc00: array<vec4<f32>, $T4>;
  var acc01: array<vec4<f32>, $T4>;
  var acc10: array<vec4<f32>, $T4>;
  var acc11: array<vec4<f32>, $T4>;
  for (var t = 0; t < $T; t++) {
    var b = 0.0;
    if (has_bias != 0 && oc0 + t < cout) { b = f32(bias[oc0 + t]); }
    acc00[t / 4][t % 4] = b;
    acc01[t / 4][t % 4] = b;
    acc10[t / 4][t % 4] = b;
    acc11[t / 4][t % 4] = b;
  }

  for (var ic0 = 0; ic0 < cin; ic0 += 4) {
    let nch = min(4, cin - ic0);
    for (var ch = 0; ch < nch; ch++) {
      let cbase = (ic0 + ch) * hw;
      let sbase = ch * 660;
      for (var k = 0; k < 6; k++) {
        let idx = tid + k * 128;
        if (idx < 660) {
          s_in[sbase + idx] = select(0.0, f32(x[cbase + l_off[k]]), l_ok[k]);
        }
      }
    }
    let w_total = nch * 9 * $T4;
    for (var idx = tid; idx < w_total; idx += 128) {
      let tap = idx / $T4;
      let q = idx % $T4;
      let ic = ic0 + tap / 9;
      s_w[idx] = vec4<f32>(weight[((ic * 9 + tap % 9) * blocks + ob) * $T4 + q]);
    }
    workgroupBarrier();

    for (var ch = 0; ch < nch; ch++) {
      let base = ch * 660 + (2 * ty) * 66 + tx;
      let wbase = ch * 9 * $T4;
      for (var kx = 0; kx < 3; kx++) {
        let r0 = base + kx;
        let u0 = vec4<f32>(s_in[r0]);
        let u1 = vec4<f32>(s_in[r0 + 66]);
        let u2 = vec4<f32>(s_in[r0 + 132]);
        let u3 = vec4<f32>(s_in[r0 + 198]);
        let v0 = vec4<f32>(s_in[r0 + 32]);
        let v1 = vec4<f32>(s_in[r0 + 98]);
        let v2 = vec4<f32>(s_in[r0 + 164]);
        let v3 = vec4<f32>(s_in[r0 + 230]);
        let wp0 = wbase + kx * $T4;
        let wp1 = wp0 + 3 * $T4;
        let wp2 = wp0 + 6 * $T4;
        for (var q = 0; q < $T4; q++) {
          let w0 = s_w[wp0 + q];
          acc00[q] = mac(acc00[q], w0, u0);
          acc01[q] = mac(acc01[q], w0, v0);
          acc10[q] = mac(acc10[q], w0, u1);
          acc11[q] = mac(acc11[q], w0, v1);
          let w1 = s_w[wp1 + q];
          acc00[q] = mac(acc00[q], w1, u1);
          acc01[q] = mac(acc01[q], w1, v1);
          acc10[q] = mac(acc10[q], w1, u2);
          acc11[q] = mac(acc11[q], w1, v2);
          let w2 = s_w[wp2 + q];
          acc00[q] = mac(acc00[q], w2, u2);
          acc01[q] = mac(acc01[q], w2, v2);
          acc10[q] = mac(acc10[q], w2, u3);
          acc11[q] = mac(acc11[q], w2, v3);
        }
      }
    }
    workgroupBarrier();
  }

  let y_a = y0 + 2 * ty;
  let y_b = y_a + 1;
  let px0 = x0 + tx;
  let px1 = px0 + 32;
  if (y_a < h) {
    if (px0 < w) {
      let pix = y_a * w + px0;
      for (var t = 0; t < $T; t++) {
        if (oc0 + t < cout) { out[(oc0 + t) * hw + pix] = $O(activate(acc00[t / 4][t % 4], act)); }
      }
    }
    if (px1 < w) {
      let pix = y_a * w + px1;
      for (var t = 0; t < $T; t++) {
        if (oc0 + t < cout) { out[(oc0 + t) * hw + pix] = $O(activate(acc01[t / 4][t % 4], act)); }
      }
    }
  }
  if (y_b < h) {
    if (px0 < w) {
      let pix = y_b * w + px0;
      for (var t = 0; t < $T; t++) {
        if (oc0 + t < cout) { out[(oc0 + t) * hw + pix] = $O(activate(acc10[t / 4][t % 4], act)); }
      }
    }
    if (px1 < w) {
      let pix = y_b * w + px1;
      for (var t = 0; t < $T; t++) {
        if (oc0 + t < cout) { out[(oc0 + t) * hw + pix] = $O(activate(acc11[t / 4][t % 4], act)); }
      }
    }
  }
}

//@kernel k_conv3x3_wino_tile
//@entry
// Winograd F(2x2, 3x3) convolution: 2.25x fewer multiplications than k_conv3x3_smem, for wide layers.
// A workgroup computes 32x8 pixels (16x4 blocks of 2x2) of $T output channels. Every block takes four threads,
// one per row of its 4x4 transformed input, so a thread transforms the values it multiplies and no transformed
// map is stored. `weight` holds the transformed weights (float): w[((ic * 16 + f) * blocks + ob) * T + t].
// Input channels go four at a time, one per vector component.
// $R = 0: zero padding; $R = 1: reflect padding. Workgroup storage: 8,192 + 64 * $T4 * 16 <= 12,288 bytes.
@group(0) @binding(1) var<storage, read> x: array<real>;
@group(0) @binding(2) var<storage, read> weight: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> bias: array<real>;
@group(0) @binding(4) var<storage, read_write> out: array<real>;
var<workgroup> s_buf: array<vec4<f32>, 512>;       // input: 34 x 10 pixels; output: 64 blocks x 4 rows x 2
var<workgroup> s_w: array<vec4<f32>, 64 * $T4>;    // [f][q][ic]
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let has_bias = pi(0u);
  let cin = pi(1u);
  let cout = pi(2u);
  let h = pi(3u);
  let w = pi(4u);
  let act = pi(5u);
  let hw = h * w;
  let blocks = (cout + $T - 1) / $T;
  let ob = i32(wg.z);
  let oc0 = ob * $T;
  let tid = i32(li);
  let x0 = i32(wg.x) * 32;
  let y0 = i32(wg.y) * 8;
  let block = tid / 4;
  let row = tid % 4;
  let bx = 2 * (block % 16);
  let by = 2 * (block / 16);

  // The two input pixels this thread loads per channel.
  var l_off: array<i32, 2>;
  var l_ok: array<bool, 2>;
  for (var k = 0; k < 2; k++) {
    let idx = tid + k * 256;
    let ry = y0 + idx / 34 - 1;
    let rx = x0 + idx % 34 - 1;
    // Reflection reaches one pixel past the border; what lies further only feeds pixels that are not written.
    let reach = $R;
    let ok = idx < 340 && ry >= -reach && ry < h + reach && rx >= -reach && rx < w + reach;
    l_ok[k] = ok;
    l_off[k] = select(0, mirror_idx(ry, h) * w + mirror_idx(rx, w), ok);
  }

  // Row `row` of the input transform combines two rows of the 4x4 block: a + sign * b.
  let ra = select(row, 1, row == 3);
  let rb = select(select(2, 1, row == 2), 3, row == 3);
  let sign = select(-1.0, 1.0, row == 1);
  let pa = (by + ra) * 34 + bx;
  let pb = (by + rb) * 34 + bx;

  var acc: array<array<vec4<f32>, 4>, $T4>;
  let w_total = 64 * $T4;
  for (var ic0 = 0; ic0 < cin; ic0 += 4) {
    let nch = min(4, cin - ic0);
    for (var k = 0; k < 2; k++) {
      let idx = tid + k * 256;
      if (idx < 340) {
        var v = vec4<f32>(0.0);
        if (l_ok[k]) {
          for (var ch = 0; ch < nch; ch++) { v[ch] = f32(x[(ic0 + ch) * hw + l_off[k]]); }
        }
        s_buf[idx] = v;
      }
    }
    for (var idx = tid; idx < w_total; idx += 256) {
      let ch = idx % 4;
      let q = (idx / 4) % $T4;
      let f = idx / (4 * $T4);
      var v = vec4<f32>(0.0);
      if (ch < nch) { v = weight[(((ic0 + ch) * 16 + f) * blocks + ob) * $T4 + q]; }
      s_w[idx] = v;
    }
    workgroupBarrier();

    let r0 = s_buf[pa] + sign * s_buf[pb];
    let r1 = s_buf[pa + 1] + sign * s_buf[pb + 1];
    let r2 = s_buf[pa + 2] + sign * s_buf[pb + 2];
    let r3 = s_buf[pa + 3] + sign * s_buf[pb + 3];
    let v = array<vec4<f32>, 4>(r0 - r2, r1 + r2, r2 - r1, r1 - r3);
    for (var f = 0; f < 4; f++) {
      let vf = v[f];
      let wf = (row * 4 + f) * $T4;
      for (var q = 0; q < $T4; q++) {
        let wp = (wf + q) * 4;
        var a = acc[q][f];
        a = mac(a, s_w[wp], vec4<f32>(vf.x));
        a = mac(a, s_w[wp + 1], vec4<f32>(vf.y));
        a = mac(a, s_w[wp + 2], vec4<f32>(vf.z));
        a = mac(a, s_w[wp + 3], vec4<f32>(vf.w));
        acc[q][f] = a;
      }
    }
    workgroupBarrier();
  }

  // Output transform: along x in each thread, along y across the four threads of a block; each of them then
  // writes one pixel of the block.
  let col = row % 2;
  let px = x0 + bx + col;
  let py = y0 + by + row / 2;
  let pix = py * w + px;
  let inside = px < w && py < h;
  let sb = block * 8;
  for (var q = 0; q < $T4; q++) {
    s_buf[sb + row * 2] = acc[q][0] + acc[q][1] + acc[q][2];
    s_buf[sb + row * 2 + 1] = acc[q][1] - acc[q][2] - acc[q][3];
    workgroupBarrier();
    if (inside) {
      let m1 = s_buf[sb + 2 + col];
      let m2 = s_buf[sb + 4 + col];
      var v: vec4<f32>;
      if (row < 2) { v = s_buf[sb + col] + m1 + m2; } else { v = m1 - m2 - s_buf[sb + 6 + col]; }
      for (var t = 0; t < 4; t++) {
        let oc = oc0 + q * 4 + t;
        if (oc < cout) {
          var b = 0.0;
          if (has_bias != 0) { b = f32(bias[oc]); }
          out[oc * hw + pix] = real(activate(v[t] + b, act));
        }
      }
    }
    workgroupBarrier();
  }
}

//@kernel k_conv1x1_smem
//@entry
// Shared-weight 1x1 convolution (also used for deform_sum): 512 pixels/workgroup (2 pixels/thread),
// T output channels per thread ($T in {4, 8, 12, 16}), 32 input channels per tile.
// Weights start at input channel ic_off of `weight` (one part of a pyramid). With has_add, `add` (same shape
// as out) is added before the activation: a residual connection.
// Workgroup storage: 32 * $T4 * 16 <= 2,048 bytes.
@group(0) @binding(1) var<storage, read> x: array<real>;
@group(0) @binding(2) var<storage, read> weight: array<vec4<real>>;
@group(0) @binding(3) var<storage, read> bias: array<real>;
@group(0) @binding(4) var<storage, read_write> out: array<$O>;
@group(0) @binding(5) var<storage, read> add: array<real>;
var<workgroup> s_w: array<vec4<f32>, 32 * $T4>;
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let has_bias = pi(0u);
  let cin = pi(1u);
  let cout = pi(2u);
  let hw = pi(3u);
  let act = pi(4u);
  let ic_off = pi(5u);
  let has_add = pi(6u);
  let blocks = (cout + $T - 1) / $T;
  let ob = i32(wg.y);
  let oc0 = ob * $T;
  let tx = i32(lid.x);
  let p0 = i32(wg.x) * 512 + tx;
  let p1 = p0 + 256;

  var acc0: array<vec4<f32>, $T4>;
  var acc1: array<vec4<f32>, $T4>;
  for (var t = 0; t < $T; t++) {
    var b = 0.0;
    if (has_bias != 0 && oc0 + t < cout) { b = f32(bias[oc0 + t]); }
    acc0[t / 4][t % 4] = b;
    acc1[t / 4][t % 4] = b;
  }

  let w_total = 32 * $T4;
  for (var ic0 = 0; ic0 < cin; ic0 += 32) {
    for (var idx = tx; idx < w_total; idx += 256) {
      let ch = idx / $T4;
      let q = idx % $T4;
      let ic = ic0 + ch;
      if (ic < cin) {
        s_w[idx] = vec4<f32>(weight[((ic_off + ic) * blocks + ob) * $T4 + q]);
      }
    }
    workgroupBarrier();

    let nch = min(32, cin - ic0);
    if (p1 < hw) {
      for (var ch = 0; ch < nch; ch++) {
        let base = (ic0 + ch) * hw;
        let v0 = vec4<f32>(f32(x[base + p0]));
        let v1 = vec4<f32>(f32(x[base + p1]));
        let wp = ch * $T4;
        for (var q = 0; q < $T4; q++) {
          let wv = s_w[wp + q];
          acc0[q] = mac(acc0[q], wv, v0);
          acc1[q] = mac(acc1[q], wv, v1);
        }
      }
    } else if (p0 < hw) {
      for (var ch = 0; ch < nch; ch++) {
        let v0 = vec4<f32>(f32(x[(ic0 + ch) * hw + p0]));
        let wp = ch * $T4;
        for (var q = 0; q < $T4; q++) {
          acc0[q] = mac(acc0[q], s_w[wp + q], v0);
        }
      }
    }
    workgroupBarrier();
  }

  if (p0 < hw) {
    for (var t = 0; t < $T; t++) {
      if (oc0 + t < cout) {
        let at = (oc0 + t) * hw + p0;
        var v = acc0[t / 4][t % 4];
        if (has_add != 0) { v += f32(add[at]); }
        out[at] = $O(activate(v, act));
      }
    }
  }
  if (p1 < hw) {
    for (var t = 0; t < $T; t++) {
      if (oc0 + t < cout) {
        let at = (oc0 + t) * hw + p1;
        var v = acc1[t / 4][t % 4];
        if (has_add != 0) { v += f32(add[at]); }
        out[at] = $O(activate(v, act));
      }
    }
  }
}

//@kernel k_deform_sample
// One thread per (kernel tap, pixel): samples every input channel at the offset position.
// col[(ic * 9 + tap) * hw + pixel].
@group(0) @binding(1) var<storage, read> x: array<real>;
@group(0) @binding(2) var<storage, read> off: array<real>;
@group(0) @binding(3) var<storage, read_write> col: array<real>;
fn run(i: i32) {
  let cin = pi(0u);
  let h = pi(1u);
  let w = pi(2u);
  let max_offset = pf(3u);
  let hw = h * w;
  if (i >= 9 * hw) { return; }
  let k = i / hw;
  let pix = i % hw;
  let y = pix / w;
  let xo = pix % w;
  let off_y = f32(off[2 * k * hw + pix]);
  let off_x = f32(off[(2 * k + 1) * hw + pix]);
  let py = f32(y - 1 + k / 3) + clampf(off_y, -max_offset, max_offset);
  let px = f32(xo - 1 + k % 3) + clampf(off_x, -max_offset, max_offset);
  var b = bilinear_zero();
  if (py > -1.0 && py < f32(h) && px > -1.0 && px < f32(w)) { b = bilinear_setup(px, py, w, h); }
  for (var ic = 0; ic < cin; ic++) {
    let base = ic * hw;
    let v = b.wt[0] * f32(x[base + b.idx[0]]) + b.wt[1] * f32(x[base + b.idx[1]]) +
            b.wt[2] * f32(x[base + b.idx[2]]) + b.wt[3] * f32(x[base + b.idx[3]]);
    col[(ic * 9 + k) * hw + pix] = real(v);
  }
}

//@kernel k_deform_sum_tile
// Weighted sum over the sampled columns, T output channels per thread; weights tap-major,
// tap = ic * 9 + kernel tap.
@group(0) @binding(1) var<storage, read> col: array<real>;
@group(0) @binding(2) var<storage, read> weight: array<vec4<real>>;
@group(0) @binding(3) var<storage, read> bias: array<real>;
@group(0) @binding(4) var<storage, read_write> out: array<real>;
fn run(i: i32) {
  let taps = pi(0u);
  let cout = pi(1u);
  let hw = pi(2u);
  let act = pi(3u);
  let blocks = (cout + $T - 1) / $T;
  if (i >= blocks * hw) { return; }
  let ob = i / hw;
  let pix = i % hw;
  let oc0 = ob * $T;
  var acc: array<vec4<f32>, $T4>;
  for (var t = 0; t < $T; t++) {
    var b = 0.0;
    if (oc0 + t < cout) { b = f32(bias[oc0 + t]); }
    acc[t / 4][t % 4] = b;
  }
  for (var j = 0; j < taps; j++) {
    let v = vec4<f32>(f32(col[j * hw + pix]));
    let wp = (j * blocks + ob) * $T4;
    for (var q = 0; q < $T4; q++) { acc[q] = mac(acc[q], vec4<f32>(weight[wp + q]), v); }
  }
  for (var t = 0; t < $T; t++) {
    if (oc0 + t < cout) { out[(oc0 + t) * hw + pix] = real(activate(acc[t / 4][t % 4], act)); }
  }
}

//@kernel k_add
@group(0) @binding(1) var<storage, read> a: array<real>;
@group(0) @binding(2) var<storage, read> b: array<real>;
@group(0) @binding(3) var<storage, read_write> out: array<real>;
fn run(i: i32) {
  let n = pi(0u);
  let act = pi(1u);
  if (i >= n) { return; }
  out[i] = real(activate(f32(a[i]) + f32(b[i]), act));
}

//@kernel k_avg_pool
@group(0) @binding(1) var<storage, read> x: array<real>;
@group(0) @binding(2) var<storage, read_write> out: array<real>;
fn run(i: i32) {
  let c = pi(0u);
  let w = pi(1u);
  let oh = pi(2u);
  let ow = pi(3u);
  let k = pi(4u);
  let ohw = oh * ow;
  if (i >= c * ohw) { return; }
  let ch = i / ohw;
  let y = (i % ohw) / ow;
  let xo = i % ow;
  let base = ch * (oh * k) * w;
  var sum = 0.0;
  for (var j = 0; j < k; j++) {
    for (var q = 0; q < k; q++) { sum += f32(x[base + (y * k + j) * w + xo * k + q]); }
  }
  out[i] = real(sum / f32(k * k));
}

//@kernel k_upsample
// Bilinear, align_corners = true: source position = dst * (in - 1) / (out - 1); sx, sy are those ratios.
// Writes at element offset dst_off of `out` (a part of a concatenation).
@group(0) @binding(1) var<storage, read> x: array<real>;
@group(0) @binding(2) var<storage, read_write> out: array<real>;
fn run(i: i32) {
  let c = pi(0u);
  let h = pi(1u);
  let w = pi(2u);
  let oh = pi(3u);
  let ow = pi(4u);
  let sx = pf(5u);
  let sy = pf(6u);
  let dst_off = pi(7u);
  let ohw = oh * ow;
  if (i >= c * ohw) { return; }
  let ch = i / ohw;
  let y = (i % ohw) / ow;
  let xo = i % ow;
  let src_x = sx * f32(xo);
  let src_y = sy * f32(y);
  let x0 = min(i32(src_x), w - 1);
  let y0 = min(i32(src_y), h - 1);
  let x1 = x0 + select(0, 1, x0 < w - 1);
  let y1 = y0 + select(0, 1, y0 < h - 1);
  let w1 = src_x - f32(x0);
  let w0 = 1.0 - w1;
  let h1 = src_y - f32(y0);
  let h0 = 1.0 - h1;
  let r0 = (ch * h + y0) * w;
  let r1 = (ch * h + y1) * w;
  out[dst_off + i] = real(h0 * (w0 * f32(x[r0 + x0]) + w1 * f32(x[r0 + x1])) +
                          h1 * (w0 * f32(x[r1 + x0]) + w1 * f32(x[r1 + x1])));
}

//@kernel k_copy
@group(0) @binding(1) var<storage, read> src: array<real>;
@group(0) @binding(2) var<storage, read_write> dst: array<real>;
fn run(i: i32) {
  let n = pi(0u);
  let dst_off = pi(1u);
  if (i >= n) { return; }
  dst[dst_off + i] = src[i];
}

//@kernel k_l2_normalize
// One thread per pixel.
@group(0) @binding(1) var<storage, read> x: array<real>;
@group(0) @binding(2) var<storage, read_write> out: array<real>;
fn run(i: i32) {
  let c = pi(0u);
  let hw = pi(1u);
  if (i >= hw) { return; }
  var norm = 0.0;
  for (var ch = 0; ch < c; ch++) {
    let v = f32(x[ch * hw + i]);
    norm += v * v;
  }
  norm = max(sqrt(norm), 1e-12);
  for (var ch = 0; ch < c; ch++) { out[ch * hw + i] = real(f32(x[ch * hw + i]) / norm); }
}

//@kernel k_l2_normalize_crop
// L2 normalization across channels of the cropped region of x (c x h x w) at (left, top); out is
// c x oh x ow. One thread per output pixel.
@group(0) @binding(1) var<storage, read> x: array<real>;
@group(0) @binding(2) var<storage, read_write> out: array<real>;
fn run(i: i32) {
  let c = pi(0u);
  let h = pi(1u);
  let w = pi(2u);
  let left = pi(3u);
  let top = pi(4u);
  let oh = pi(5u);
  let ow = pi(6u);
  let ohw = oh * ow;
  if (i >= ohw) { return; }
  let hw = h * w;
  let src = (i / ow + top) * w + i % ow + left;
  var norm = 0.0;
  for (var ch = 0; ch < c; ch++) {
    let v = f32(x[ch * hw + src]);
    norm += v * v;
  }
  norm = max(sqrt(norm), 1e-12);
  for (var ch = 0; ch < c; ch++) { out[ch * ohw + i] = real(f32(x[ch * hw + src]) / norm); }
}

// ---------------------------------------------------------------------------------------------
// Pyramid: the concatenation of up to four maps, each upsampled to the full resolution (k_upsample's
// arithmetic, or as is for scale 1). These kernels compute its values where they are needed instead of
// storing it. Parameters 0-27 are PyramidArgs (webgpu_ops.cpp); a kernel's own scalars follow at 28.
// The four parts bind to 1-4 (an unused part binds part 0 again and has c = 0).
// ---------------------------------------------------------------------------------------------

//@helpers pyramid
@group(0) @binding(1) var<storage, read> p0: array<real>;
@group(0) @binding(2) var<storage, read> p1: array<real>;
@group(0) @binding(3) var<storage, read> p2: array<real>;
@group(0) @binding(4) var<storage, read> p3: array<real>;

fn pa_c(p: i32) -> i32 { return pi(u32(p)); }
fn pa_h(p: i32) -> i32 { return pi(4u + u32(p)); }
fn pa_w(p: i32) -> i32 { return pi(8u + u32(p)); }
fn pa_scale(p: i32) -> i32 { return pi(12u + u32(p)); }
fn pa_sx(p: i32) -> f32 { return pf(16u + u32(p)); }
fn pa_sy(p: i32) -> f32 { return pf(20u + u32(p)); }
fn pa_H() -> i32 { return pi(24u); }
fn pa_W() -> i32 { return pi(25u); }
fn pa_left() -> i32 { return pi(26u); }
fn pa_top() -> i32 { return pi(27u); }
fn pa_channels() -> i32 { return pa_c(0) + pa_c(1) + pa_c(2) + pa_c(3); }

fn part_load(p: i32, idx: i32) -> f32 {
  switch p {
    case 0: { return f32(p0[idx]); }
    case 1: { return f32(p1[idx]); }
    case 2: { return f32(p2[idx]); }
    default: { return f32(p3[idx]); }
  }
}

// Where one part is read for a full-resolution pixel.
struct Taps {
  i00: i32, i01: i32, i10: i32, i11: i32,
  w0: f32, w1: f32, h0: f32, h1: f32,
  direct: bool,
}

fn part_taps(p: i32, X: i32, Y: i32) -> Taps {
  var t: Taps;
  let w = pa_w(p);
  let h = pa_h(p);
  t.direct = pa_scale(p) == 1;
  if (t.direct) {
    t.i00 = Y * w + X;
    t.i01 = t.i00;
    t.i10 = t.i00;
    t.i11 = t.i00;
    t.w0 = 1.0;
    t.h0 = 1.0;
    t.w1 = 0.0;
    t.h1 = 0.0;
    return t;
  }
  let src_x = pa_sx(p) * f32(X);
  let src_y = pa_sy(p) * f32(Y);
  let x0 = min(i32(src_x), w - 1);
  let y0 = min(i32(src_y), h - 1);
  let x1 = x0 + select(0, 1, x0 < w - 1);
  let y1 = y0 + select(0, 1, y0 < h - 1);
  t.w1 = src_x - f32(x0);
  t.w0 = 1.0 - t.w1;
  t.h1 = src_y - f32(y0);
  t.h0 = 1.0 - t.h1;
  t.i00 = y0 * w + x0;
  t.i01 = y0 * w + x1;
  t.i10 = y1 * w + x0;
  t.i11 = y1 * w + x1;
  return t;
}

// Channel `ch` of part p at those taps.
fn part_value(p: i32, ch: i32, t: Taps) -> f32 {
  let plane = ch * (pa_h(p) * pa_w(p));
  if (t.direct) { return part_load(p, plane + t.i00); }
  return t.h0 * (t.w0 * part_load(p, plane + t.i00) + t.w1 * part_load(p, plane + t.i01)) +
         t.h1 * (t.w0 * part_load(p, plane + t.i10) + t.w1 * part_load(p, plane + t.i11));
}

// L2 norm across the channels of the pyramid at one pixel, as k_l2_normalize computes it.
fn pyramid_norm(X: i32, Y: i32) -> f32 {
  var norm = 0.0;
  for (var p = 0; p < 4; p++) {
    let t = part_taps(p, X, Y);
    for (var ch = 0; ch < pa_c(p); ch++) {
      let v = part_value(p, ch, t);
      norm += v * v;
    }
  }
  return max(sqrt(norm), 1e-12);
}

//@kernel k_conv1x1_pyramid
// 1x1 convolution on a pyramid, T output channels per thread; same accumulation order as
// k_conv2d_tile (K = 1) on the stored pyramid, tap-major weights. Grid: ceil(cout / T) * H * W.
//@use pyramid
@group(0) @binding(5) var<storage, read> weight: array<vec4<real>>;
@group(0) @binding(6) var<storage, read> bias: array<real>;
@group(0) @binding(7) var<storage, read_write> out: array<$O>;
fn run(i: i32) {
  let has_bias = pi(28u);
  let cout = pi(29u);
  let act = pi(30u);
  let hw = pa_H() * pa_W();
  let blocks = (cout + $T - 1) / $T;
  if (i >= blocks * hw) { return; }
  let ob = i / hw;
  let pix = i % hw;
  let Y = pix / pa_W();
  let X = pix % pa_W();
  let oc0 = ob * $T;
  var acc: array<vec4<f32>, $T4>;
  for (var t = 0; t < $T; t++) {
    var b = 0.0;
    if (has_bias != 0 && oc0 + t < cout) { b = f32(bias[oc0 + t]); }
    acc[t / 4][t % 4] = b;
  }
  var base = 0;
  for (var p = 0; p < 4; p++) {
    if (pa_c(p) == 0) { continue; }
    let taps = part_taps(p, X, Y);
    for (var ch = 0; ch < pa_c(p); ch++) {
      let v = vec4<f32>(part_value(p, ch, taps));
      let wp = ((base + ch) * blocks + ob) * $T4;
      for (var q = 0; q < $T4; q++) { acc[q] = mac(acc[q], vec4<f32>(weight[wp + q]), v); }
    }
    base += pa_c(p);
  }
  for (var t = 0; t < $T; t++) {
    if (oc0 + t < cout) { out[(oc0 + t) * hw + pix] = $O(activate(acc[t / 4][t % 4], act)); }
  }
}

//@kernel k_conv1x1_pyramid_fuse
//@entry
// 1x1 convolution on a pyramid whose first part has the full resolution (<= 64 channels). Parts 1..3 were
// already convolved at their own resolution to `cout` channels without bias (q1..q3, k_conv1x1_smem), which
// is far less work: here they are only upsampled and added. 64x8 pixels per workgroup, 2 per thread.
// p1..p3 of the pyramid are those convolved maps. Workgroup storage: 64 * $T4 * 16 <= 4,096 bytes.
//@use pyramid
@group(0) @binding(5) var<storage, read> weight: array<vec4<real>>;
@group(0) @binding(6) var<storage, read> bias: array<real>;
@group(0) @binding(7) var<storage, read_write> out: array<$O>;
var<workgroup> s_w: array<vec4<f32>, 64 * $T4>;
@compute @workgroup_size(32, 8, 1)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let has_bias = pi(28u);
  let cout = pi(29u);
  let act = pi(30u);
  let H = pa_H();
  let W = pa_W();
  let hw = H * W;
  let blocks = (cout + $T - 1) / $T;
  let ob = i32(wg.z);
  let oc0 = ob * $T;
  let tx = i32(lid.x);
  let ty = i32(lid.y);
  let tid = ty * 32 + tx;
  let c0 = pa_c(0);

  let w_total = c0 * $T4;
  for (var idx = tid; idx < w_total; idx += 256) {
    s_w[idx] = vec4<f32>(weight[((idx / $T4) * blocks + ob) * $T4 + idx % $T4]);
  }
  workgroupBarrier();

  let Y = i32(wg.y) * 8 + ty;
  if (Y >= H) { return; }
  for (var side = 0; side < 2; side++) {
    let X = i32(wg.x) * 64 + tx + side * 32;
    if (X >= W) { return; }
    let pix = Y * W + X;
    var acc = array<vec4<f32>, $T4>();
    for (var ch = 0; ch < c0; ch++) {
      let v = vec4<f32>(f32(p0[ch * hw + pix]));
      for (var q = 0; q < $T4; q++) { acc[q] = mac(acc[q], s_w[ch * $T4 + q], v); }
    }
    for (var p = 1; p < 4; p++) {
      if (pa_c(p) == 0) { continue; }
      let taps = part_taps(p, X, Y);
      for (var t = 0; t < $T; t++) {
        if (oc0 + t < cout) { acc[t / 4][t % 4] += part_value(p, oc0 + t, taps); }
      }
    }
    for (var t = 0; t < $T; t++) {
      let oc = oc0 + t;
      if (oc < cout) {
        var v = acc[t / 4][t % 4];
        if (has_bias != 0) { v += f32(bias[oc]); }
        out[oc * hw + pix] = $O(activate(v, act));
      }
    }
  }
}

//@kernel k_conv1x1_pyramid_smem
//@entry
// Shared-weight 1x1 convolution on a pyramid (<= 128 total input channels), 64x8 spatial tile
// (2 pixels/thread, 32x8 workgroup), unrolled parts 0..3 without dynamic switch.
// Workgroup storage: 128 * $T4 * 16 <= 8,192 bytes.
//@use pyramid
@group(0) @binding(5) var<storage, read> weight: array<vec4<real>>;
@group(0) @binding(6) var<storage, read> bias: array<real>;
@group(0) @binding(7) var<storage, read_write> out: array<$O>;
var<workgroup> s_w: array<vec4<f32>, 128 * $T4>;
@compute @workgroup_size(32, 8, 1)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let has_bias = pi(28u);
  let cout = pi(29u);
  let act = pi(30u);
  let H = pa_H();
  let W = pa_W();
  let hw = H * W;
  let cin = pa_channels();
  let blocks = (cout + $T - 1) / $T;
  let ob = i32(wg.z);
  let oc0 = ob * $T;
  let tx = i32(lid.x);
  let ty = i32(lid.y);
  let tid = ty * 32 + tx;

  let w_total = cin * $T4;
  for (var idx = tid; idx < w_total; idx += 256) {
    let ch = idx / $T4;
    let q = idx % $T4;
    s_w[idx] = vec4<f32>(weight[(ch * blocks + ob) * $T4 + q]);
  }
  workgroupBarrier();

  let Y = i32(wg.y) * 8 + ty;
  let X0 = i32(wg.x) * 64 + tx;
  let X1 = X0 + 32;
  if (Y >= H || X0 >= W) { return; }
  let has1 = X1 < W;

  var acc0: array<vec4<f32>, $T4>;
  var acc1: array<vec4<f32>, $T4>;
  for (var t = 0; t < $T; t++) {
    var b = 0.0;
    if (has_bias != 0 && oc0 + t < cout) { b = f32(bias[oc0 + t]); }
    acc0[t / 4][t % 4] = b;
    acc1[t / 4][t % 4] = b;
  }

  var base = 0;
  let c0 = pa_c(0);
  if (c0 > 0) {
    let hw0 = pa_h(0) * pa_w(0);
    let t0 = part_taps(0, X0, Y);
    let t1 = part_taps(0, select(X0, X1, has1), Y);
    if (t0.direct) {
      for (var ch = 0; ch < c0; ch++) {
        let pl = ch * hw0;
        let v0 = vec4<f32>(f32(p0[pl + t0.i00]));
        let v1 = vec4<f32>(f32(p0[pl + t1.i00]));
        let wp = (base + ch) * $T4;
        for (var q = 0; q < $T4; q++) {
          let wv = s_w[wp + q];
          acc0[q] = mac(acc0[q], wv, v0);
          acc1[q] = mac(acc1[q], wv, v1);
        }
      }
    } else {
      for (var ch = 0; ch < c0; ch++) {
        let pl = ch * hw0;
        let v0 = vec4<f32>(t0.h0 * (t0.w0 * f32(p0[pl + t0.i00]) + t0.w1 * f32(p0[pl + t0.i01])) +
                           t0.h1 * (t0.w0 * f32(p0[pl + t0.i10]) + t0.w1 * f32(p0[pl + t0.i11])));
        let v1 = vec4<f32>(t1.h0 * (t1.w0 * f32(p0[pl + t1.i00]) + t1.w1 * f32(p0[pl + t1.i01])) +
                           t1.h1 * (t1.w0 * f32(p0[pl + t1.i10]) + t1.w1 * f32(p0[pl + t1.i11])));
        let wp = (base + ch) * $T4;
        for (var q = 0; q < $T4; q++) {
          let wv = s_w[wp + q];
          acc0[q] = mac(acc0[q], wv, v0);
          acc1[q] = mac(acc1[q], wv, v1);
        }
      }
    }
    base += c0;
  }
  let c1 = pa_c(1);
  if (c1 > 0) {
    let hw1 = pa_h(1) * pa_w(1);
    let t0 = part_taps(1, X0, Y);
    let t1 = part_taps(1, select(X0, X1, has1), Y);
    if (t0.direct) {
      for (var ch = 0; ch < c1; ch++) {
        let pl = ch * hw1;
        let v0 = vec4<f32>(f32(p1[pl + t0.i00]));
        let v1 = vec4<f32>(f32(p1[pl + t1.i00]));
        let wp = (base + ch) * $T4;
        for (var q = 0; q < $T4; q++) {
          let wv = s_w[wp + q];
          acc0[q] = mac(acc0[q], wv, v0);
          acc1[q] = mac(acc1[q], wv, v1);
        }
      }
    } else {
      for (var ch = 0; ch < c1; ch++) {
        let pl = ch * hw1;
        let v0 = vec4<f32>(t0.h0 * (t0.w0 * f32(p1[pl + t0.i00]) + t0.w1 * f32(p1[pl + t0.i01])) +
                           t0.h1 * (t0.w0 * f32(p1[pl + t0.i10]) + t0.w1 * f32(p1[pl + t0.i11])));
        let v1 = vec4<f32>(t1.h0 * (t1.w0 * f32(p1[pl + t1.i00]) + t1.w1 * f32(p1[pl + t1.i01])) +
                           t1.h1 * (t1.w0 * f32(p1[pl + t1.i10]) + t1.w1 * f32(p1[pl + t1.i11])));
        let wp = (base + ch) * $T4;
        for (var q = 0; q < $T4; q++) {
          let wv = s_w[wp + q];
          acc0[q] = mac(acc0[q], wv, v0);
          acc1[q] = mac(acc1[q], wv, v1);
        }
      }
    }
    base += c1;
  }
  let c2 = pa_c(2);
  if (c2 > 0) {
    let hw2 = pa_h(2) * pa_w(2);
    let t0 = part_taps(2, X0, Y);
    let t1 = part_taps(2, select(X0, X1, has1), Y);
    if (t0.direct) {
      for (var ch = 0; ch < c2; ch++) {
        let pl = ch * hw2;
        let v0 = vec4<f32>(f32(p2[pl + t0.i00]));
        let v1 = vec4<f32>(f32(p2[pl + t1.i00]));
        let wp = (base + ch) * $T4;
        for (var q = 0; q < $T4; q++) {
          let wv = s_w[wp + q];
          acc0[q] = mac(acc0[q], wv, v0);
          acc1[q] = mac(acc1[q], wv, v1);
        }
      }
    } else {
      for (var ch = 0; ch < c2; ch++) {
        let pl = ch * hw2;
        let v0 = vec4<f32>(t0.h0 * (t0.w0 * f32(p2[pl + t0.i00]) + t0.w1 * f32(p2[pl + t0.i01])) +
                           t0.h1 * (t0.w0 * f32(p2[pl + t0.i10]) + t0.w1 * f32(p2[pl + t0.i11])));
        let v1 = vec4<f32>(t1.h0 * (t1.w0 * f32(p2[pl + t1.i00]) + t1.w1 * f32(p2[pl + t1.i01])) +
                           t1.h1 * (t1.w0 * f32(p2[pl + t1.i10]) + t1.w1 * f32(p2[pl + t1.i11])));
        let wp = (base + ch) * $T4;
        for (var q = 0; q < $T4; q++) {
          let wv = s_w[wp + q];
          acc0[q] = mac(acc0[q], wv, v0);
          acc1[q] = mac(acc1[q], wv, v1);
        }
      }
    }
    base += c2;
  }
  let c3 = pa_c(3);
  if (c3 > 0) {
    let hw3 = pa_h(3) * pa_w(3);
    let t0 = part_taps(3, X0, Y);
    let t1 = part_taps(3, select(X0, X1, has1), Y);
    if (t0.direct) {
      for (var ch = 0; ch < c3; ch++) {
        let pl = ch * hw3;
        let v0 = vec4<f32>(f32(p3[pl + t0.i00]));
        let v1 = vec4<f32>(f32(p3[pl + t1.i00]));
        let wp = (base + ch) * $T4;
        for (var q = 0; q < $T4; q++) {
          let wv = s_w[wp + q];
          acc0[q] = mac(acc0[q], wv, v0);
          acc1[q] = mac(acc1[q], wv, v1);
        }
      }
    } else {
      for (var ch = 0; ch < c3; ch++) {
        let pl = ch * hw3;
        let v0 = vec4<f32>(t0.h0 * (t0.w0 * f32(p3[pl + t0.i00]) + t0.w1 * f32(p3[pl + t0.i01])) +
                           t0.h1 * (t0.w0 * f32(p3[pl + t0.i10]) + t0.w1 * f32(p3[pl + t0.i11])));
        let v1 = vec4<f32>(t1.h0 * (t1.w0 * f32(p3[pl + t1.i00]) + t1.w1 * f32(p3[pl + t1.i01])) +
                           t1.h1 * (t1.w0 * f32(p3[pl + t1.i10]) + t1.w1 * f32(p3[pl + t1.i11])));
        let wp = (base + ch) * $T4;
        for (var q = 0; q < $T4; q++) {
          let wv = s_w[wp + q];
          acc0[q] = mac(acc0[q], wv, v0);
          acc1[q] = mac(acc1[q], wv, v1);
        }
      }
    }
  }

  let pix0 = Y * W + X0;
  for (var t = 0; t < $T; t++) {
    if (oc0 + t < cout) { out[(oc0 + t) * hw + pix0] = $O(activate(acc0[t / 4][t % 4], act)); }
  }
  if (has1) {
    let pix1 = Y * W + X1;
    for (var t = 0; t < $T; t++) {
      if (oc0 + t < cout) { out[(oc0 + t) * hw + pix1] = $O(activate(acc1[t / 4][t % 4], act)); }
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Detection kernels (float score map)
// ---------------------------------------------------------------------------------------------

//@kernel k_max_filter
// Separable (2r+1) max filter, window clipped at the borders. dir 0 = along x, 1 = along y.
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
fn run(i: i32) {
  let w = pi(0u);
  let h = pi(1u);
  let r = pi(2u);
  let dir = pi(3u);
  if (i >= w * h) { return; }
  let y = i / w;
  let x = i % w;
  var m = src[i];
  if (dir == 0) {
    for (var k = max(0, x - r); k <= min(w - 1, x + r); k++) { m = max(m, src[y * w + k]); }
  } else {
    for (var k = max(0, y - r); k <= min(h - 1, y + r); k++) { m = max(m, src[k * w + x]); }
  }
  dst[i] = m;
}

//@kernel k_max_filter_2d
//@entry
// Single-pass 2D (2r+1)x(2r+1) max filter in workgroup shared memory (r <= 4), 32x8 output tile.
// Eliminates the intermediate horizontal-pass buffer and cuts DRAM traffic in half.
// Workgroup storage: (40*16 + 32*16)*4 = 4,608 bytes.
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
var<workgroup> s_tile: array<f32, 640>;
var<workgroup> s_row: array<f32, 512>;
@compute @workgroup_size(32, 8, 1)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let w = pi(0u);
  let h = pi(1u);
  let r = pi(2u);
  let tx = i32(lid.x);
  let ty = i32(lid.y);
  let tid = ty * 32 + tx;
  let x0 = i32(wg.x) * 32;
  let y0 = i32(wg.y) * 8;
  let tw = 32 + 2 * r;
  let th = 8 + 2 * r;
  let total = tw * th;
  for (var idx = tid; idx < total; idx += 256) {
    let ly = idx / tw;
    let lx = idx - ly * tw;
    let sy = min(max(y0 + ly - r, 0), h - 1);
    let sx = min(max(x0 + lx - r, 0), w - 1);
    s_tile[idx] = src[sy * w + sx];
  }
  workgroupBarrier();
  let win = 2 * r + 1;
  for (var ly = ty; ly < th; ly += 8) {
    let base = ly * tw + tx;
    var m = s_tile[base];
    for (var dx = 1; dx < win; dx++) { m = max(m, s_tile[base + dx]); }
    s_row[ly * 32 + tx] = m;
  }
  workgroupBarrier();
  let y = y0 + ty;
  let x = x0 + tx;
  if (y < h && x < w) {
    var m = s_row[ty * 32 + tx];
    for (var dy = 1; dy < win; dy++) { m = max(m, s_row[(ty + dy) * 32 + tx]); }
    dst[y * w + x] = m;
  }
}

//@kernel k_nms_init
// mask = 1 where the score is the maximum of its window.
@group(0) @binding(1) var<storage, read> s: array<f32>;
@group(0) @binding(2) var<storage, read> pooled: array<f32>;
@group(0) @binding(3) var<storage, read_write> mask: array<f32>;
fn run(i: i32) {
  let n = pi(0u);
  if (i >= n) { return; }
  mask[i] = select(0.0, 1.0, s[i] == pooled[i]);
}

//@kernel k_nms_suppress
// Scores with everything near a current maximum (pooled_mask > 0) set to zero.
@group(0) @binding(1) var<storage, read> s: array<f32>;
@group(0) @binding(2) var<storage, read> pooled_mask: array<f32>;
@group(0) @binding(3) var<storage, read_write> supp: array<f32>;
fn run(i: i32) {
  let n = pi(0u);
  if (i >= n) { return; }
  supp[i] = select(s[i], 0.0, pooled_mask[i] > 0.0);
}

//@kernel k_nms_update
// Adds the maxima of the suppressed scores to the mask.
@group(0) @binding(1) var<storage, read> supp: array<f32>;
@group(0) @binding(2) var<storage, read> pooled_supp: array<f32>;
@group(0) @binding(3) var<storage, read> pooled_mask: array<f32>;
@group(0) @binding(4) var<storage, read_write> mask: array<f32>;
fn run(i: i32) {
  let n = pi(0u);
  if (i >= n) { return; }
  let suppressed = pooled_mask[i] > 0.0;
  if (supp[i] == pooled_supp[i] && !suppressed) { mask[i] = 1.0; }
}

//@kernel k_nms_final
// nms = score at maxima away from the border, zero elsewhere.
@group(0) @binding(1) var<storage, read> s: array<f32>;
@group(0) @binding(2) var<storage, read> mask: array<f32>;
@group(0) @binding(3) var<storage, read_write> nms: array<f32>;
fn run(i: i32) {
  let w = pi(0u);
  let h = pi(1u);
  let r = pi(2u);
  if (i >= w * h) { return; }
  let y = i / w;
  let x = i % w;
  let border = x < r || y < r || x >= w - r || y >= h - r;
  nms[i] = select(0.0, s[i], mask[i] > 0.0 && !border);
}

//@kernel k_sum_sequential
// Sequential float32 sum in one thread: the mean-score fallback threshold must not depend on the
// summation order. Only runs when no score passes the configured threshold.
@group(0) @binding(1) var<storage, read> v: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
fn run(i: i32) {
  let n = pi(0u);
  if (i != 0) { return; }
  var sum = 0.0;
  for (var k = 0; k < n; k++) { sum += v[k]; }
  out[0] = sum;
}

//@kernel k_select_count
// Ordered compaction of {i : selected(v[i])}, three steps (as on CUDA, all on the device).
// 1. One thread per block of kScanBlock elements counts the selected elements.
@group(0) @binding(1) var<storage, read> v: array<f32>;
@group(0) @binding(2) var<storage, read_write> counts: array<u32>;
fn run(b: i32) {
  let n = pi(0u);
  let mode = pi(1u);
  let th = pf(2u);
  let begin = b * kScanBlock;
  if (begin >= n) { return; }
  let end = min(n, begin + kScanBlock);
  var count = 0u;
  for (var i = begin; i < end; i++) {
    let sel = select(v[i] == th, v[i] > th, mode == kGreater);
    count += select(0u, 1u, sel);
  }
  counts[b] = count;
}

//@kernel k_select_scan
// 2. Exclusive prefix sum over the block counts, in place, in one thread; counts[blocks] gets the total.
@group(0) @binding(1) var<storage, read_write> counts: array<u32>;
fn run(i: i32) {
  let blocks = pi(0u);
  if (i != 0) { return; }
  var sum = 0u;
  for (var b = 0; b < blocks; b++) {
    let c = counts[b];
    counts[b] = sum;
    sum += c;
  }
  counts[blocks] = sum;
}

//@kernel k_select_write
// 3. One thread per block writes its indices at the block offset (plus out_off); only the first `limit`.
@group(0) @binding(1) var<storage, read> v: array<f32>;
@group(0) @binding(2) var<storage, read> offsets: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<i32>;
fn run(b: i32) {
  let n = pi(0u);
  let mode = pi(1u);
  let th = pf(2u);
  let limit = pu(3u);
  let out_off = pi(4u);
  let begin = b * kScanBlock;
  if (begin >= n) { return; }
  let end = min(n, begin + kScanBlock);
  var pos = offsets[b];
  for (var i = begin; i < end && pos < limit; i++) {
    let sel = select(v[i] == th, v[i] > th, mode == kGreater);
    if (sel) {
      out[out_off + i32(pos)] = i;
      pos++;
    }
  }
}

//@kernel k_select_count_blk
//@entry
// Coalesced per-block selection count: one 256-thread workgroup per kScanBlock elements.
@group(0) @binding(1) var<storage, read> v: array<f32>;
@group(0) @binding(2) var<storage, read_write> counts: array<u32>;
var<workgroup> s_cnt: array<u32, 256>;
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let n = pi(0u);
  let mode = pi(1u);
  let th = pf(2u);
  let b = i32(wg.x);
  let idx = b * kScanBlock + i32(li);
  var hit = 0u;
  if (idx < n) {
    let sel = select(v[idx] == th, v[idx] > th, mode == kGreater);
    hit = select(0u, 1u, sel);
  }
  s_cnt[li] = hit;
  workgroupBarrier();
  for (var off = 128u; off > 0u; off >>= 1u) {
    if (li < off) { s_cnt[li] += s_cnt[li + off]; }
    workgroupBarrier();
  }
  if (li == 0u) { counts[b] = s_cnt[0]; }
}

//@kernel k_select_write_blk
//@entry
// Coalesced ordered compaction write: one 256-thread workgroup per kScanBlock elements.
@group(0) @binding(1) var<storage, read> v: array<f32>;
@group(0) @binding(2) var<storage, read> offsets: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<i32>;
var<workgroup> s_scan: array<u32, 256>;
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let n = pi(0u);
  let mode = pi(1u);
  let th = pf(2u);
  let limit = pu(3u);
  let out_off = pi(4u);
  let b = i32(wg.x);
  let idx = b * kScanBlock + i32(li);
  var sel = false;
  if (idx < n) {
    sel = select(v[idx] == th, v[idx] > th, mode == kGreater);
  }
  let flag = select(0u, 1u, sel);
  s_scan[li] = flag;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    var prev = 0u;
    if (li >= off) { prev = s_scan[li - off]; }
    workgroupBarrier();
    s_scan[li] += prev;
    workgroupBarrier();
  }
  if (sel) {
    let pos = offsets[b] + (s_scan[li] - 1u);
    if (pos < limit) { out[out_off + i32(pos)] = idx; }
  }
}

//@kernel k_select_scan_wg
//@entry
// Parallel exclusive prefix sum over `blocks` counts in one 256-thread workgroup; counts[blocks] = total.
@group(0) @binding(1) var<storage, read_write> counts: array<u32>;
var<workgroup> s_tot: array<u32, 256>;
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(local_invocation_index) li: u32) {
  let blocks = pi(0u);
  let chunk = (blocks + 255) / 256;
  let start = i32(li) * chunk;
  let end = min(blocks, start + chunk);
  var local_sum = 0u;
  for (var b = start; b < end; b++) { local_sum += counts[b]; }
  s_tot[li] = local_sum;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    var prev = 0u;
    if (li >= off) { prev = s_tot[li - off]; }
    workgroupBarrier();
    s_tot[li] += prev;
    workgroupBarrier();
  }
  var run_sum = s_tot[li] - local_sum;
  for (var b = start; b < end; b++) {
    let c = counts[b];
    counts[b] = run_sum;
    run_sum += c;
  }
  if (li == 255u) { counts[blocks] = s_tot[255]; }
}

//@kernel k_radix_init
// Initializes 4-word device radix state: [prefix=0, mask=0, remaining=best, above=0].
@group(0) @binding(1) var<storage, read_write> state: array<u32>;
fn run(i: i32) {
  if (i != 0) { return; }
  state[0] = 0u;
  state[1] = 0u;
  state[2] = pu(0u);
  state[3] = 0u;
}

//@kernel k_histogram_dev
//@entry
// Device-driven radix histogram: reads prefix = state[0], mask = state[1] from device buffer.
@group(0) @binding(1) var<storage, read> v: array<f32>;
@group(0) @binding(2) var<storage, read_write> hist: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read> state: array<u32>;
var<workgroup> s_zero: atomic<u32>;
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let n = pi(0u);
  let shift = pu(1u);
  if (li == 0u) { atomicStore(&s_zero, 0u); }
  workgroupBarrier();
  let prefix = state[0];
  let mask = state[1];
  let base = i32(wg.x) * 1024 + i32(li);
  for (var k = 0; k < 4; k++) {
    let idx = base + k * 256;
    if (idx < n) {
      let bits = bitcast<u32>(v[idx]);
      if ((bits & mask) == prefix) {
        let bin = (bits >> shift) & 65535u;
        if (bin == 0u) {
          atomicAdd(&s_zero, 1u);
        } else {
          atomicAdd(&hist[bin], 1u);
        }
      }
    }
  }
  workgroupBarrier();
  if (li == 0u) {
    let z = atomicLoad(&s_zero);
    if (z > 0u) { atomicAdd(&hist[0], z); }
  }
}

//@kernel k_radix_step
//@entry
// Device-side 65536-bin descending radix selection step (eliminates 256 KB host readback & sync).
@group(0) @binding(1) var<storage, read> hist: array<u32>;
@group(0) @binding(2) var<storage, read_write> state: array<u32>;
var<workgroup> s_blk: array<u32, 256>;
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(local_invocation_index) li: u32) {
  let shift = pu(0u);
  let best = pu(1u);
  let grp = 255u - li;
  var sum = 0u;
  let b0 = grp * 256u;
  for (var k = 0u; k < 256u; k++) { sum += hist[b0 + k]; }
  s_blk[li] = sum;
  workgroupBarrier();
  if (li == 0u) {
    var rem = state[2];
    var g = 0u;
    while (g < 255u && s_blk[g] < rem) {
      rem -= s_blk[g];
      g++;
    }
    let tgrp = 255u - g;
    let lo = tgrp * 256u;
    var bin = lo + 255u;
    while (bin > lo && hist[bin] < rem) {
      rem -= hist[bin];
      bin--;
    }
    state[0] = state[0] | (bin << shift);
    state[1] = state[1] | (65535u << shift);
    state[2] = rem;
    state[3] = best - rem;
  }
}

//@kernel k_select_count_blk_dev
//@entry
// Coalesced per-block selection count reading threshold from device radix state[0].
@group(0) @binding(1) var<storage, read> v: array<f32>;
@group(0) @binding(2) var<storage, read_write> counts: array<u32>;
@group(0) @binding(3) var<storage, read> state: array<u32>;
var<workgroup> s_cnt: array<u32, 256>;
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let n = pi(0u);
  let mode = pi(1u);
  let th = bitcast<f32>(state[0]);
  let b = i32(wg.x);
  let idx = b * kScanBlock + i32(li);
  var hit = 0u;
  if (idx < n) {
    let sel = select(v[idx] == th, v[idx] > th, mode == kGreater);
    hit = select(0u, 1u, sel);
  }
  s_cnt[li] = hit;
  workgroupBarrier();
  for (var off = 128u; off > 0u; off >>= 1u) {
    if (li < off) { s_cnt[li] += s_cnt[li + off]; }
    workgroupBarrier();
  }
  if (li == 0u) { counts[b] = s_cnt[0]; }
}

//@kernel k_select_write_blk_dev
//@entry
// Coalesced ordered compaction write reading threshold, limit and out_off from device radix state.
@group(0) @binding(1) var<storage, read> v: array<f32>;
@group(0) @binding(2) var<storage, read> offsets: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<i32>;
@group(0) @binding(4) var<storage, read> state: array<u32>;
var<workgroup> s_scan: array<u32, 256>;
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let n = pi(0u);
  let mode = pi(1u);
  let th = bitcast<f32>(state[0]);
  let limit = select(state[2], state[3], mode == kGreater);
  let out_off = select(i32(state[3]), 0, mode == kGreater);
  let b = i32(wg.x);
  let idx = b * kScanBlock + i32(li);
  var sel = false;
  if (idx < n) {
    sel = select(v[idx] == th, v[idx] > th, mode == kGreater);
  }
  let flag = select(0u, 1u, sel);
  s_scan[li] = flag;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    var prev = 0u;
    if (li >= off) { prev = s_scan[li - off]; }
    workgroupBarrier();
    s_scan[li] += prev;
    workgroupBarrier();
  }
  if (sel) {
    let pos = offsets[b] + (s_scan[li] - 1u);
    if (pos < limit) { out[out_off + i32(pos)] = idx; }
  }
}

//@kernel k_fill_u32
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
fn run(i: i32) {
  let n = pi(0u);
  let value = pu(1u);
  if (i >= n) { return; }
  dst[i] = value;
}

//@kernel k_histogram
//@entry
// Radix select histogram with workgroup-aggregated bin-0 counter (avoids global atomic contention on zeros).
// Each 256-thread workgroup scans 1024 elements coalesced.
@group(0) @binding(1) var<storage, read> v: array<f32>;
@group(0) @binding(2) var<storage, read_write> hist: array<atomic<u32>>;
var<workgroup> s_zero: atomic<u32>;
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let n = pi(0u);
  let mask = pu(1u);
  let prefix = pu(2u);
  let shift = pu(3u);
  if (li == 0u) { atomicStore(&s_zero, 0u); }
  workgroupBarrier();
  let base = i32(wg.x) * 1024 + i32(li);
  for (var k = 0; k < 4; k++) {
    let idx = base + k * 256;
    if (idx < n) {
      let bits = bitcast<u32>(v[idx]);
      if ((bits & mask) == prefix) {
        let bin = (bits >> shift) & 65535u;
        if (bin == 0u) {
          atomicAdd(&s_zero, 1u);
        } else {
          atomicAdd(&hist[bin], 1u);
        }
      }
    }
  }
  workgroupBarrier();
  if (li == 0u) {
    let z = atomicLoad(&s_zero);
    if (z > 0u) { atomicAdd(&hist[0], z); }
  }
}

//@kernel k_rank_sort
// Rank sort of k indices by (value descending, index ascending). One thread per element counts the
// elements that come before it; the keys are distinct, so every rank is used exactly once.
@group(0) @binding(1) var<storage, read> v: array<f32>;
@group(0) @binding(2) var<storage, read> idx: array<i32>;
@group(0) @binding(3) var<storage, read_write> sorted: array<i32>;
fn run(i: i32) {
  let k = pi(0u);
  if (i >= k) { return; }
  let id = idx[i];
  let vi = v[id];
  var rank = 0;
  for (var j = 0; j < k; j++) {
    let jd = idx[j];
    let vj = v[jd];
    rank += select(0, 1, vj > vi || (vj == vi && jd < id));
  }
  sorted[rank] = id;
}

//@kernel k_refine
// Soft-argmax refinement in a 5x5 window (temperature 0.1); outside the map counts as score 0.
// One thread per keypoint.
@group(0) @binding(1) var<storage, read> s: array<f32>;
@group(0) @binding(2) var<storage, read> idx: array<i32>;
@group(0) @binding(3) var<storage, read_write> xy_norm: array<f32>;
@group(0) @binding(4) var<storage, read_write> score: array<f32>;
fn run(i: i32) {
  let w = pi(0u);
  let h = pi(1u);
  let n = pi(2u);
  if (i >= n) { return; }
  let temperature = 0.1;
  let wh = array<f32, 2>(f32(w - 1), f32(h - 1));
  let x = idx[i] % w;
  let y = idx[i] / w;
  var patches: array<f32, 25>;
  var max_v = kLowest;
  for (var dy = -kRadius; dy <= kRadius; dy++) {
    for (var dx = -kRadius; dx <= kRadius; dx++) {
      let px = x + dx;
      let py = y + dy;
      var v = 0.0;
      if (px >= 0 && px < w && py >= 0 && py < h) { v = s[py * w + px]; }
      patches[(dy + kRadius) * 5 + dx + kRadius] = v;
      max_v = max(max_v, v);
    }
  }
  var sum = 0.0;
  var sx = 0.0;
  var sy = 0.0;
  for (var j = 0; j < 25; j++) {
    let e = exp((patches[j] - max_v) / temperature);
    sum += e;
    sx += e * f32(j % 5 - kRadius);
    sy += e * f32(j / 5 - kRadius);
  }
  // Normalized to [-1, 1]; the descriptor head truncates the pixel position recovered from this value,
  // so the divisions are rounded as on the CPU (div_rn).
  let xy = array<f32, 2>(f32(x) + div_rn(sx, sum), f32(y) + div_rn(sy, sum));
  let kn0 = div_rn(xy[0], wh[0]) * 2.0 - 1.0;
  let kn1 = div_rn(xy[1], wh[1]) * 2.0 - 1.0;
  xy_norm[2 * i] = kn0;
  xy_norm[2 * i + 1] = kn1;

  // Score: bilinear sample of the score map at the refined position.
  let gx = ((kn0 + 1.0) / 2.0) * wh[0];
  let gy = ((kn1 + 1.0) / 2.0) * wh[1];
  let b = bilinear_setup(gx, gy, w, h);
  score[i] = b.wt[0] * s[b.idx[0]] + b.wt[1] * s[b.idx[1]] + b.wt[2] * s[b.idx[2]] + b.wt[3] * s[b.idx[3]];
}

// ---------------------------------------------------------------------------------------------
// Descriptor head (SDDH) kernels. n keypoints, C channels, KxK patches, M sample positions.
// Only the feature map `f` is `real`; the head's weights and buffers are f32 in both modes.
// ---------------------------------------------------------------------------------------------

//@kernel k_sddh_offset0
// Offsets, first layer: KxK convolution on the patches centred on the truncated keypoint (zeros outside
// the map), then SELU. One thread per (keypoint, output channel); o0[n][2M].
@group(0) @binding(1) var<storage, read> f: array<real>;
@group(0) @binding(2) var<storage, read> xy_norm: array<f32>;
@group(0) @binding(3) var<storage, read> weight: array<f32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<storage, read_write> o0: array<f32>;
fn run(t: i32) {
  let c = pi(0u);
  let h = pi(1u);
  let w = pi(2u);
  let n = pi(3u);
  let K = pi(4u);
  let m2 = pi(5u);
  if (t >= n * m2) { return; }
  let i = t / m2;
  let j = t % m2;
  let hw = h * w;
  let lo = (K - 1) / 2;
  let kx = (xy_norm[2 * i] / 2.0 + 0.5) * f32(w - 1);
  let ky = (xy_norm[2 * i + 1] / 2.0 + 0.5) * f32(h - 1);
  let ix = i32(kx);  // truncation
  let iy = i32(ky);
  let wk = j * c * K * K;
  var acc = 0.0;
  for (var ch = 0; ch < c; ch++) {
    let plane = ch * hw;
    for (var a = 0; a < K; a++) {
      for (var b = 0; b < K; b++) {
        let py = iy - lo + a;
        let px = ix - lo + b;
        if (px >= 0 && px < w && py >= 0 && py < h) {
          acc += weight[wk + (ch * K + a) * K + b] * f32(f[plane + py * w + px]);
        }
      }
    }
  }
  o0[t] = selu(acc + bias[j]);
}

//@kernel k_sddh_offset1
// Offsets, second layer: 1x1 convolution, clamped. o1[n][2M] (x offsets first, then y).
@group(0) @binding(1) var<storage, read> o0: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> o1: array<f32>;
fn run(t: i32) {
  let n = pi(0u);
  let m2 = pi(1u);
  let max_offset = pf(2u);
  if (t >= n * m2) { return; }
  let i = t / m2;
  let j = t % m2;
  let wk = j * m2;
  let inp = i * m2;
  var acc = 0.0;
  for (var q = 0; q < m2; q++) { acc += weight[wk + q] * o0[inp + q]; }
  o1[t] = clampf(acc + bias[j], -max_offset, max_offset);
}

//@kernel k_sddh_sample
// Bilinear samples of the feature map at keypoint + offset. One thread per (keypoint, position);
// sampled[n][M][C].
@group(0) @binding(1) var<storage, read> f: array<real>;
@group(0) @binding(2) var<storage, read> xy_norm: array<f32>;
@group(0) @binding(3) var<storage, read> o1: array<f32>;
@group(0) @binding(4) var<storage, read_write> sampled: array<f32>;
fn run(t: i32) {
  let c = pi(0u);
  let h = pi(1u);
  let w = pi(2u);
  let n = pi(3u);
  let M = pi(4u);
  if (t >= n * M) { return; }
  let i = t / M;
  let m = t % M;
  let hw = h * w;
  let wh = array<f32, 2>(f32(w - 1), f32(h - 1));
  let kx = (xy_norm[2 * i] / 2.0 + 0.5) * wh[0];
  let ky = (xy_norm[2 * i + 1] / 2.0 + 0.5) * wh[1];
  let off = i * 2 * M;
  var gx = 2.0 * (kx + o1[off + m]) / wh[0] - 1.0;
  var gy = 2.0 * (ky + o1[off + M + m]) / wh[1] - 1.0;
  gx = ((gx + 1.0) / 2.0) * wh[0];
  gy = ((gy + 1.0) / 2.0) * wh[1];
  let b = bilinear_setup(gx, gy, w, h);
  let out = t * c;
  for (var ch = 0; ch < c; ch++) {
    let plane = ch * hw;
    sampled[out + ch] = b.wt[0] * f32(f[plane + b.idx[0]]) + b.wt[1] * f32(f[plane + b.idx[1]]) +
                        b.wt[2] * f32(f[plane + b.idx[2]]) + b.wt[3] * f32(f[plane + b.idx[3]]);
  }
}

//@kernel k_sddh_sf_tile
// 1x1 convolution + SELU on the samples, T output channels per thread; weights tap-major (input channel
// major). One thread per (keypoint, position, block of T output channels).
@group(0) @binding(1) var<storage, read> sampled: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> feat: array<f32>;
fn run(i: i32) {
  let total = pi(0u);
  let c = pi(1u);
  let blocks = (c + $T - 1) / $T;
  if (i >= total / c * blocks) { return; }
  let s = i / blocks;
  let ob = i % blocks;
  let oc0 = ob * $T;
  let inp = s * c;
  var acc: array<vec4<f32>, $T4>;
  for (var q = 0; q < $T4; q++) { acc[q] = vec4<f32>(0.0); }
  for (var ch = 0; ch < c; ch++) {
    let v = vec4<f32>(sampled[inp + ch]);
    let wp = (ch * blocks + ob) * $T4;
    for (var q = 0; q < $T4; q++) { acc[q] = mac(acc[q], weight[wp + q], v); }
  }
  for (var t = 0; t < $T; t++) {
    if (oc0 + t < c) { feat[s * c + oc0 + t] = selu(acc[t / 4][t % 4]); }
  }
}

//@kernel k_sddh_aggregate
// Aggregation with one CxD matrix per position. One thread per (keypoint, descriptor element).
@group(0) @binding(1) var<storage, read> feat: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> desc: array<f32>;
fn run(t: i32) {
  let n = pi(0u);
  let mc = pi(1u);
  let dim = pi(2u);
  if (t >= n * dim) { return; }
  let i = t / dim;
  let j = t % dim;
  let inp = i * mc;
  var d = 0.0;
  for (var q = 0; q < mc; q++) { d += feat[inp + q] * weight[q * dim + j]; }
  desc[t] = d;
}

//@kernel k_sddh_aggregate_tile
// k_sddh_aggregate, T descriptor elements per thread (dim is a multiple of T); weight[M*C][dim] as it is.
@group(0) @binding(1) var<storage, read> feat: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> desc: array<f32>;
fn run(t: i32) {
  let n = pi(0u);
  let mc = pi(1u);
  let dim = pi(2u);
  let blocks = dim / $T;
  if (t >= n * blocks) { return; }
  let i = t / blocks;
  let j0 = (t % blocks) * $T;
  let inp = i * mc;
  var acc: array<vec4<f32>, $T4>;
  for (var q = 0; q < $T4; q++) { acc[q] = vec4<f32>(0.0); }
  for (var k = 0; k < mc; k++) {
    let v = vec4<f32>(feat[inp + k]);
    let wp = (k * dim + j0) / 4;
    for (var q = 0; q < $T4; q++) { acc[q] = mac(acc[q], v, weight[wp + q]); }
  }
  for (var q = 0; q < $T; q++) { desc[i * dim + j0 + q] = acc[q / 4][q % 4]; }
}

//@kernel k_normalize_rows
// L2 normalization of each descriptor. One thread per keypoint.
@group(0) @binding(1) var<storage, read_write> desc: array<f32>;
fn run(i: i32) {
  let n = pi(0u);
  let dim = pi(1u);
  if (i >= n) { return; }
  let d = i * dim;
  var norm = 0.0;
  for (var j = 0; j < dim; j++) { norm += desc[d + j] * desc[d + j]; }
  norm = max(sqrt(norm), 1e-12);
  for (var j = 0; j < dim; j++) { desc[d + j] = desc[d + j] / norm; }
}

//@kernel k_normalize_rows_wg
//@entry
// Coalesced row L2 normalization: 8 rows per workgroup, 32 threads per row.
@group(0) @binding(1) var<storage, read_write> desc: array<f32>;
var<workgroup> s_norm: array<f32, 256>;
@compute @workgroup_size(32, 8, 1)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let n = pi(0u);
  let dim = pi(1u);
  let tx = i32(lid.x);
  let ty = i32(lid.y);
  let row = i32(wg.x) * 8 + ty;
  var sum = 0.0;
  if (row < n) {
    let base = row * dim;
    for (var j = tx; j < dim; j += 32) {
      let v = desc[base + j];
      sum += v * v;
    }
  }
  s_norm[ty * 32 + tx] = sum;
  workgroupBarrier();
  for (var off = 16; off > 0; off >>= 1) {
    if (tx < off) { s_norm[ty * 32 + tx] += s_norm[ty * 32 + tx + off]; }
    workgroupBarrier();
  }
  if (row < n) {
    let norm = max(sqrt(s_norm[ty * 32]), 1e-12);
    let base = row * dim;
    for (var j = tx; j < dim; j += 32) {
      desc[base + j] = desc[base + j] / norm;
    }
  }
}

//@kernel k_sddh_gemm
//@entry
// Tiled shared-memory GEMM: C[M, N] = A[M, K] * B[K, N], optional SELU ($S = 1).
// 32x32 output tile per 16x16 workgroup (2x2 outputs/thread), BK = 16.
// Workgroup storage: (32*17 + 16*33)*4 = 4,288 bytes.
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;
var<workgroup> sA: array<f32, 544>;
var<workgroup> sB: array<f32, 528>;
@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let M = pi(0u);
  let N = pi(1u);
  let K = pi(2u);
  let tx = i32(lid.x);
  let ty = i32(lid.y);
  let row0 = i32(wg.y) * 32;
  let col0 = i32(wg.x) * 32;

  var c00 = 0.0;
  var c01 = 0.0;
  var c10 = 0.0;
  var c11 = 0.0;

  let r0 = row0 + ty;
  let r1 = r0 + 16;
  let col_a = col0 + tx;
  let col_b = col_a + 16;

  for (var k0 = 0; k0 < K; k0 += 16) {
    let ka = k0 + tx;
    sA[ty * 17 + tx] = select(0.0, A[r0 * K + ka], r0 < M && ka < K);
    sA[(ty + 16) * 17 + tx] = select(0.0, A[r1 * K + ka], r1 < M && ka < K);
    let kb = k0 + ty;
    sB[ty * 33 + tx] = select(0.0, B[kb * N + col_a], kb < K && col_a < N);
    sB[ty * 33 + tx + 16] = select(0.0, B[kb * N + col_b], kb < K && col_b < N);
    workgroupBarrier();

    for (var k = 0; k < 16; k++) {
      let a0 = sA[ty * 17 + k];
      let a1 = sA[(ty + 16) * 17 + k];
      let b0 = sB[k * 33 + tx];
      let b1 = sB[k * 33 + tx + 16];
      c00 += a0 * b0;
      c01 += a0 * b1;
      c10 += a1 * b0;
      c11 += a1 * b1;
    }
    workgroupBarrier();
  }

  if ($S == 1) {
    c00 = selu(c00);
    c01 = selu(c01);
    c10 = selu(c10);
    c11 = selu(c11);
  }
  if (r0 < M && col_a < N) { C[r0 * N + col_a] = c00; }
  if (r0 < M && col_b < N) { C[r0 * N + col_b] = c01; }
  if (r1 < M && col_a < N) { C[r1 * N + col_a] = c10; }
  if (r1 < M && col_b < N) { C[r1 * N + col_b] = c11; }
}

//@kernel k_chw_to_hwc
//@entry
// Coalesced tiled transpose: C x HW -> HW x C (32x32 tile per 32x8 workgroup).
// Grid: (gx, gy) for spatial blocks of 32 pixels, gz for channel blocks of 32.
@group(0) @binding(1) var<storage, read> src: array<real>;
@group(0) @binding(2) var<storage, read_write> dst: array<real>;
var<workgroup> tile: array<real, 1056>;
@compute @workgroup_size(32, 8, 1)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(num_workgroups) nw: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let c = pi(0u);
  let hw = pi(1u);
  let tx = i32(lid.x);
  let ty = i32(lid.y);
  let bx = i32(wg.y * nw.x + wg.x) * 32;
  let bc = i32(wg.z) * 32;
  for (var j = 0; j < 32; j += 8) {
    let ch = bc + ty + j;
    let pix = bx + tx;
    if (ch < c && pix < hw) {
      tile[(ty + j) * 33 + tx] = src[ch * hw + pix];
    }
  }
  workgroupBarrier();
  for (var j = 0; j < 32; j += 8) {
    let pix = bx + ty + j;
    let ch = bc + tx;
    if (pix < hw && ch < c) {
      dst[pix * c + ch] = tile[tx * 33 + (ty + j)];
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Descriptor head on a pyramid: the feature map is the L2-normalized pyramid, cropped to w x h at
// (left, top). These kernels normalize only the pixels the keypoints touch; they replace k_sddh_offset0
// and k_sddh_sample and give the same values as those do on the stored feature map.
// ---------------------------------------------------------------------------------------------

//@kernel k_sddh_patch_pyramid
// Normalized KxK patches around the truncated keypoint. One thread per (keypoint, patches pixel);
// patches[n][K*K][C], left untouched (and unused) for pixels outside the map.
//@use pyramid
@group(0) @binding(5) var<storage, read> xy_norm: array<f32>;
@group(0) @binding(6) var<storage, read_write> patches: array<f32>;
fn run(t: i32) {
  let h = pi(28u);
  let w = pi(29u);
  let n = pi(30u);
  let K = pi(31u);
  let kk = K * K;
  if (t >= n * kk) { return; }
  let i = t / kk;
  let q = t % kk;
  let lo = (K - 1) / 2;
  let kx = (xy_norm[2 * i] / 2.0 + 0.5) * f32(w - 1);
  let ky = (xy_norm[2 * i + 1] / 2.0 + 0.5) * f32(h - 1);
  let px = i32(kx) - lo + q % K;  // truncation
  let py = i32(ky) - lo + q / K;
  if (px < 0 || px >= w || py < 0 || py >= h) { return; }
  let X = px + pa_left();
  let Y = py + pa_top();
  let norm = pyramid_norm(X, Y);
  var out = t * pa_channels();
  for (var p = 0; p < 4; p++) {
    let taps = part_taps(p, X, Y);
    for (var ch = 0; ch < pa_c(p); ch++) {
      patches[out] = part_value(p, ch, taps) / norm;
      out++;
    }
  }
}

//@kernel k_sddh_offset0_patch
// k_sddh_offset0 on the patches of k_sddh_patch_pyramid.
@group(0) @binding(1) var<storage, read> patches: array<f32>;
@group(0) @binding(2) var<storage, read> xy_norm: array<f32>;
@group(0) @binding(3) var<storage, read> weight: array<f32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<storage, read_write> o0: array<f32>;
fn run(t: i32) {
  let c = pi(0u);
  let h = pi(1u);
  let w = pi(2u);
  let n = pi(3u);
  let K = pi(4u);
  let m2 = pi(5u);
  if (t >= n * m2) { return; }
  let i = t / m2;
  let j = t % m2;
  let lo = (K - 1) / 2;
  let kx = (xy_norm[2 * i] / 2.0 + 0.5) * f32(w - 1);
  let ky = (xy_norm[2 * i + 1] / 2.0 + 0.5) * f32(h - 1);
  let ix = i32(kx);  // truncation
  let iy = i32(ky);
  let wk = j * c * K * K;
  let inp = i * K * K * c;
  var acc = 0.0;
  for (var ch = 0; ch < c; ch++) {
    for (var a = 0; a < K; a++) {
      for (var b = 0; b < K; b++) {
        let py = iy - lo + a;
        let px = ix - lo + b;
        if (px >= 0 && px < w && py >= 0 && py < h) {
          acc += weight[wk + (ch * K + a) * K + b] * patches[inp + (a * K + b) * c + ch];
        }
      }
    }
  }
  o0[t] = selu(acc + bias[j]);
}

//@kernel k_sddh_sample_pyramid
// k_sddh_sample on the pyramid: the four pixels around each sample position are normalized here.
// One thread per (keypoint, position); sampled[n][M][C], C <= 128.
//@use pyramid
@group(0) @binding(5) var<storage, read> xy_norm: array<f32>;
@group(0) @binding(6) var<storage, read> o1: array<f32>;
@group(0) @binding(7) var<storage, read_write> sampled: array<f32>;
const kMaxPyramidC = 128;
fn run(t: i32) {
  let h = pi(28u);
  let w = pi(29u);
  let n = pi(30u);
  let M = pi(31u);
  if (t >= n * M) { return; }
  let i = t / M;
  let m = t % M;
  let wh = array<f32, 2>(f32(w - 1), f32(h - 1));
  let kx = (xy_norm[2 * i] / 2.0 + 0.5) * wh[0];
  let ky = (xy_norm[2 * i + 1] / 2.0 + 0.5) * wh[1];
  let off = i * 2 * M;
  var gx = 2.0 * (kx + o1[off + m]) / wh[0] - 1.0;
  var gy = 2.0 * (ky + o1[off + M + m]) / wh[1] - 1.0;
  gx = ((gx + 1.0) / 2.0) * wh[0];
  gy = ((gy + 1.0) / 2.0) * wh[1];
  let b = bilinear_setup(gx, gy, w, h);
  let c = pa_channels();
  var vals: array<f32, kMaxPyramidC>;
  var acc: array<f32, kMaxPyramidC>;
  // A corner outside the map has weight 0 and index 0, as in bilinear_apply: it adds 0 * (pixel 0).
  for (var k = 0; k < 4; k++) {
    let X = b.idx[k] % w + pa_left();
    let Y = b.idx[k] / w + pa_top();
    var pos = 0;
    var norm = 0.0;
    for (var p = 0; p < 4; p++) {
      let taps = part_taps(p, X, Y);
      for (var ch = 0; ch < pa_c(p); ch++) {
        let v = part_value(p, ch, taps);
        vals[pos] = v;
        pos++;
        norm += v * v;
      }
    }
    norm = max(sqrt(norm), 1e-12);
    for (var ch = 0; ch < c; ch++) {
      let v = b.wt[k] * (vals[ch] / norm);
      acc[ch] = select(acc[ch] + v, v, k == 0);
    }
  }
  let out = t * c;
  for (var ch = 0; ch < c; ch++) { sampled[out + ch] = acc[ch]; }
}

//@kernel k_sddh_patch_pyramid_hwc32
//@entry
// Specialized 4x32-channel HWC pyramid patch extraction: 8 patch pixels per 32x8 workgroup,
// 32 coalesced lanes per pixel (pure registers + 1 KB norm reduction).
//@use pyramid
@group(0) @binding(5) var<storage, read> xy_norm: array<f32>;
@group(0) @binding(6) var<storage, read_write> patches: array<f32>;
var<workgroup> s_norm: array<f32, 256>;
@compute @workgroup_size(32, 8, 1)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let h = pi(28u);
  let w = pi(29u);
  let n = pi(30u);
  let K = pi(31u);
  let kk = K * K;
  let tx = i32(lid.x);
  let ty = i32(lid.y);
  let t = i32(wg.x) * 8 + ty;

  var in_bounds = false;
  var v0 = 0.0;
  var v1 = 0.0;
  var v2 = 0.0;
  var v3 = 0.0;
  if (t < n * kk) {
    let i = t / kk;
    let q = t % kk;
    let lo = (K - 1) / 2;
    let kx = (xy_norm[2 * i] / 2.0 + 0.5) * f32(w - 1);
    let ky = (xy_norm[2 * i + 1] / 2.0 + 0.5) * f32(h - 1);
    let px = i32(kx) - lo + q % K;
    let py = i32(ky) - lo + q / K;
    if (px >= 0 && px < w && py >= 0 && py < h) {
      in_bounds = true;
      let X = px + pa_left();
      let Y = py + pa_top();
      let t0 = part_taps(0, X, Y);
      if (t0.direct) { v0 = f32(p0[t0.i00 * 32 + tx]); }
      else {
        v0 = t0.h0 * (t0.w0 * f32(p0[t0.i00 * 32 + tx]) + t0.w1 * f32(p0[t0.i01 * 32 + tx])) +
             t0.h1 * (t0.w0 * f32(p0[t0.i10 * 32 + tx]) + t0.w1 * f32(p0[t0.i11 * 32 + tx]));
      }
      let t1 = part_taps(1, X, Y);
      if (t1.direct) { v1 = f32(p1[t1.i00 * 32 + tx]); }
      else {
        v1 = t1.h0 * (t1.w0 * f32(p1[t1.i00 * 32 + tx]) + t1.w1 * f32(p1[t1.i01 * 32 + tx])) +
             t1.h1 * (t1.w0 * f32(p1[t1.i10 * 32 + tx]) + t1.w1 * f32(p1[t1.i11 * 32 + tx]));
      }
      let t2 = part_taps(2, X, Y);
      if (t2.direct) { v2 = f32(p2[t2.i00 * 32 + tx]); }
      else {
        v2 = t2.h0 * (t2.w0 * f32(p2[t2.i00 * 32 + tx]) + t2.w1 * f32(p2[t2.i01 * 32 + tx])) +
             t2.h1 * (t2.w0 * f32(p2[t2.i10 * 32 + tx]) + t2.w1 * f32(p2[t2.i11 * 32 + tx]));
      }
      let t3 = part_taps(3, X, Y);
      if (t3.direct) { v3 = f32(p3[t3.i00 * 32 + tx]); }
      else {
        v3 = t3.h0 * (t3.w0 * f32(p3[t3.i00 * 32 + tx]) + t3.w1 * f32(p3[t3.i01 * 32 + tx])) +
             t3.h1 * (t3.w0 * f32(p3[t3.i10 * 32 + tx]) + t3.w1 * f32(p3[t3.i11 * 32 + tx]));
      }
    }
  }
  s_norm[ty * 32 + tx] = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
  workgroupBarrier();
  for (var off = 16; off > 0; off >>= 1) {
    if (tx < off) { s_norm[ty * 32 + tx] += s_norm[ty * 32 + tx + off]; }
    workgroupBarrier();
  }
  if (in_bounds) {
    let norm = max(sqrt(s_norm[ty * 32]), 1e-12);
    let out = t * 128 + tx;
    patches[out] = v0 / norm;
    patches[out + 32] = v1 / norm;
    patches[out + 64] = v2 / norm;
    patches[out + 96] = v3 / norm;
  }
}

//@kernel k_sddh_offset0_patch_t
// k_sddh_offset0_patch with tap-major weights weight[(ch*K*K + q) * m2 + j] for coalesced reads.
@group(0) @binding(1) var<storage, read> patches: array<f32>;
@group(0) @binding(2) var<storage, read> xy_norm: array<f32>;
@group(0) @binding(3) var<storage, read> weight: array<f32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<storage, read_write> o0: array<f32>;
fn run(t: i32) {
  let c = pi(0u);
  let h = pi(1u);
  let w = pi(2u);
  let n = pi(3u);
  let K = pi(4u);
  let m2 = pi(5u);
  if (t >= n * m2) { return; }
  let i = t / m2;
  let j = t % m2;
  let lo = (K - 1) / 2;
  let kx = (xy_norm[2 * i] / 2.0 + 0.5) * f32(w - 1);
  let ky = (xy_norm[2 * i + 1] / 2.0 + 0.5) * f32(h - 1);
  let ix = i32(kx);
  let iy = i32(ky);
  let inp = i * K * K * c;
  var acc = 0.0;
  for (var ch = 0; ch < c; ch++) {
    for (var a = 0; a < K; a++) {
      let py = iy - lo + a;
      if (py < 0 || py >= h) { continue; }
      for (var b = 0; b < K; b++) {
        let px = ix - lo + b;
        if (px >= 0 && px < w) {
          let tap = (ch * K + a) * K + b;
          acc += weight[tap * m2 + j] * patches[inp + (a * K + b) * c + ch];
        }
      }
    }
  }
  o0[t] = selu(acc + bias[j]);
}

//@kernel k_sddh_sample_pyramid_hwc32
//@entry
// Specialized 4x32-channel HWC pyramid bilinear sampling: 8 samples per 32x8 workgroup,
// 32 coalesced lanes per sample (pure registers + 1 KB norm reduction).
//@use pyramid
@group(0) @binding(5) var<storage, read> xy_norm: array<f32>;
@group(0) @binding(6) var<storage, read> o1: array<f32>;
@group(0) @binding(7) var<storage, read_write> sampled: array<f32>;
var<workgroup> s_norm: array<f32, 256>;
@compute @workgroup_size(32, 8, 1)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let h = pi(28u);
  let w = pi(29u);
  let n = pi(30u);
  let M = pi(31u);
  let tx = i32(lid.x);
  let ty = i32(lid.y);
  let t = i32(wg.x) * 8 + ty;
  let valid = t < n * M;

  var b = bilinear_zero();
  if (valid) {
    let i = t / M;
    let m = t % M;
    let wh0 = f32(w - 1);
    let wh1 = f32(h - 1);
    let kx = (xy_norm[2 * i] / 2.0 + 0.5) * wh0;
    let ky = (xy_norm[2 * i + 1] / 2.0 + 0.5) * wh1;
    let off = i * 2 * M;
    var gx = 2.0 * (kx + o1[off + m]) / wh0 - 1.0;
    var gy = 2.0 * (ky + o1[off + M + m]) / wh1 - 1.0;
    gx = ((gx + 1.0) / 2.0) * wh0;
    gy = ((gy + 1.0) / 2.0) * wh1;
    b = bilinear_setup(gx, gy, w, h);
  }

  var a0 = 0.0;
  var a1 = 0.0;
  var a2 = 0.0;
  var a3 = 0.0;
  for (var k = 0; k < 4; k++) {
    let X = b.idx[k] % w + pa_left();
    let Y = b.idx[k] / w + pa_top();
    var v0 = 0.0;
    var v1 = 0.0;
    var v2 = 0.0;
    var v3 = 0.0;
    if (valid) {
      let t0 = part_taps(0, X, Y);
      if (t0.direct) { v0 = f32(p0[t0.i00 * 32 + tx]); }
      else {
        v0 = t0.h0 * (t0.w0 * f32(p0[t0.i00 * 32 + tx]) + t0.w1 * f32(p0[t0.i01 * 32 + tx])) +
             t0.h1 * (t0.w0 * f32(p0[t0.i10 * 32 + tx]) + t0.w1 * f32(p0[t0.i11 * 32 + tx]));
      }
      let t1 = part_taps(1, X, Y);
      if (t1.direct) { v1 = f32(p1[t1.i00 * 32 + tx]); }
      else {
        v1 = t1.h0 * (t1.w0 * f32(p1[t1.i00 * 32 + tx]) + t1.w1 * f32(p1[t1.i01 * 32 + tx])) +
             t1.h1 * (t1.w0 * f32(p1[t1.i10 * 32 + tx]) + t1.w1 * f32(p1[t1.i11 * 32 + tx]));
      }
      let t2 = part_taps(2, X, Y);
      if (t2.direct) { v2 = f32(p2[t2.i00 * 32 + tx]); }
      else {
        v2 = t2.h0 * (t2.w0 * f32(p2[t2.i00 * 32 + tx]) + t2.w1 * f32(p2[t2.i01 * 32 + tx])) +
             t2.h1 * (t2.w0 * f32(p2[t2.i10 * 32 + tx]) + t2.w1 * f32(p2[t2.i11 * 32 + tx]));
      }
      let t3 = part_taps(3, X, Y);
      if (t3.direct) { v3 = f32(p3[t3.i00 * 32 + tx]); }
      else {
        v3 = t3.h0 * (t3.w0 * f32(p3[t3.i00 * 32 + tx]) + t3.w1 * f32(p3[t3.i01 * 32 + tx])) +
             t3.h1 * (t3.w0 * f32(p3[t3.i10 * 32 + tx]) + t3.w1 * f32(p3[t3.i11 * 32 + tx]));
      }
    }
    s_norm[ty * 32 + tx] = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    workgroupBarrier();
    for (var off = 16; off > 0; off >>= 1) {
      if (tx < off) { s_norm[ty * 32 + tx] += s_norm[ty * 32 + tx + off]; }
      workgroupBarrier();
    }
    let scale = b.wt[k] / max(sqrt(s_norm[ty * 32]), 1e-12);
    a0 += scale * v0;
    a1 += scale * v1;
    a2 += scale * v2;
    a3 += scale * v3;
    workgroupBarrier();
  }
  if (valid) {
    let out = t * 128 + tx;
    sampled[out] = a0;
    sampled[out + 32] = a1;
    sampled[out + 64] = a2;
    sampled[out + 96] = a3;
  }
}

//@kernel k_sddh_patch_pyramid_chw32
//@entry
// Specialized 4x32-channel CHW pyramid patch extraction (zero full-frame transpose):
// 8 patch pixels per 32x8 workgroup, 32 lanes per pixel (pure registers + 1 KB norm reduction).
//@use pyramid
@group(0) @binding(5) var<storage, read> xy_norm: array<f32>;
@group(0) @binding(6) var<storage, read_write> patches: array<f32>;
var<workgroup> s_norm: array<f32, 256>;
@compute @workgroup_size(32, 8, 1)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let h = pi(28u);
  let w = pi(29u);
  let n = pi(30u);
  let K = pi(31u);
  let kk = K * K;
  let tx = i32(lid.x);
  let ty = i32(lid.y);
  let t = i32(wg.x) * 8 + ty;
  let pl0 = tx * (pa_h(0) * pa_w(0));
  let pl1 = tx * (pa_h(1) * pa_w(1));
  let pl2 = tx * (pa_h(2) * pa_w(2));
  let pl3 = tx * (pa_h(3) * pa_w(3));

  var in_bounds = false;
  var v0 = 0.0;
  var v1 = 0.0;
  var v2 = 0.0;
  var v3 = 0.0;
  if (t < n * kk) {
    let i = t / kk;
    let q = t % kk;
    let lo = (K - 1) / 2;
    let kx = (xy_norm[2 * i] / 2.0 + 0.5) * f32(w - 1);
    let ky = (xy_norm[2 * i + 1] / 2.0 + 0.5) * f32(h - 1);
    let px = i32(kx) - lo + q % K;
    let py = i32(ky) - lo + q / K;
    if (px >= 0 && px < w && py >= 0 && py < h) {
      in_bounds = true;
      let X = px + pa_left();
      let Y = py + pa_top();
      let t0 = part_taps(0, X, Y);
      if (t0.direct) { v0 = f32(p0[pl0 + t0.i00]); }
      else {
        v0 = t0.h0 * (t0.w0 * f32(p0[pl0 + t0.i00]) + t0.w1 * f32(p0[pl0 + t0.i01])) +
             t0.h1 * (t0.w0 * f32(p0[pl0 + t0.i10]) + t0.w1 * f32(p0[pl0 + t0.i11]));
      }
      let t1 = part_taps(1, X, Y);
      if (t1.direct) { v1 = f32(p1[pl1 + t1.i00]); }
      else {
        v1 = t1.h0 * (t1.w0 * f32(p1[pl1 + t1.i00]) + t1.w1 * f32(p1[pl1 + t1.i01])) +
             t1.h1 * (t1.w0 * f32(p1[pl1 + t1.i10]) + t1.w1 * f32(p1[pl1 + t1.i11]));
      }
      let t2 = part_taps(2, X, Y);
      if (t2.direct) { v2 = f32(p2[pl2 + t2.i00]); }
      else {
        v2 = t2.h0 * (t2.w0 * f32(p2[pl2 + t2.i00]) + t2.w1 * f32(p2[pl2 + t2.i01])) +
             t2.h1 * (t2.w0 * f32(p2[pl2 + t2.i10]) + t2.w1 * f32(p2[pl2 + t2.i11]));
      }
      let t3 = part_taps(3, X, Y);
      if (t3.direct) { v3 = f32(p3[pl3 + t3.i00]); }
      else {
        v3 = t3.h0 * (t3.w0 * f32(p3[pl3 + t3.i00]) + t3.w1 * f32(p3[pl3 + t3.i01])) +
             t3.h1 * (t3.w0 * f32(p3[pl3 + t3.i10]) + t3.w1 * f32(p3[pl3 + t3.i11]));
      }
    }
  }
  s_norm[ty * 32 + tx] = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
  workgroupBarrier();
  for (var off = 16; off > 0; off >>= 1) {
    if (tx < off) { s_norm[ty * 32 + tx] += s_norm[ty * 32 + tx + off]; }
    workgroupBarrier();
  }
  if (in_bounds) {
    let norm = max(sqrt(s_norm[ty * 32]), 1e-12);
    let out = t * 128 + tx;
    patches[out] = v0 / norm;
    patches[out + 32] = v1 / norm;
    patches[out + 64] = v2 / norm;
    patches[out + 96] = v3 / norm;
  }
}

//@kernel k_sddh_sample_pyramid_chw32
//@entry
// Specialized 4x32-channel CHW pyramid bilinear sampling (zero full-frame transpose):
// 8 samples per 32x8 workgroup, 32 lanes per sample (pure registers + 1 KB norm reduction).
//@use pyramid
@group(0) @binding(5) var<storage, read> xy_norm: array<f32>;
@group(0) @binding(6) var<storage, read> o1: array<f32>;
@group(0) @binding(7) var<storage, read_write> sampled: array<f32>;
var<workgroup> s_norm: array<f32, 256>;
@compute @workgroup_size(32, 8, 1)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let h = pi(28u);
  let w = pi(29u);
  let n = pi(30u);
  let M = pi(31u);
  let tx = i32(lid.x);
  let ty = i32(lid.y);
  let t = i32(wg.x) * 8 + ty;
  let valid = t < n * M;
  let pl0 = tx * (pa_h(0) * pa_w(0));
  let pl1 = tx * (pa_h(1) * pa_w(1));
  let pl2 = tx * (pa_h(2) * pa_w(2));
  let pl3 = tx * (pa_h(3) * pa_w(3));

  var b = bilinear_zero();
  if (valid) {
    let i = t / M;
    let m = t % M;
    let wh0 = f32(w - 1);
    let wh1 = f32(h - 1);
    let kx = (xy_norm[2 * i] / 2.0 + 0.5) * wh0;
    let ky = (xy_norm[2 * i + 1] / 2.0 + 0.5) * wh1;
    let off = i * 2 * M;
    var gx = 2.0 * (kx + o1[off + m]) / wh0 - 1.0;
    var gy = 2.0 * (ky + o1[off + M + m]) / wh1 - 1.0;
    gx = ((gx + 1.0) / 2.0) * wh0;
    gy = ((gy + 1.0) / 2.0) * wh1;
    b = bilinear_setup(gx, gy, w, h);
  }

  var a0 = 0.0;
  var a1 = 0.0;
  var a2 = 0.0;
  var a3 = 0.0;
  for (var k = 0; k < 4; k++) {
    let X = b.idx[k] % w + pa_left();
    let Y = b.idx[k] / w + pa_top();
    var v0 = 0.0;
    var v1 = 0.0;
    var v2 = 0.0;
    var v3 = 0.0;
    if (valid) {
      let t0 = part_taps(0, X, Y);
      if (t0.direct) { v0 = f32(p0[pl0 + t0.i00]); }
      else {
        v0 = t0.h0 * (t0.w0 * f32(p0[pl0 + t0.i00]) + t0.w1 * f32(p0[pl0 + t0.i01])) +
             t0.h1 * (t0.w0 * f32(p0[pl0 + t0.i10]) + t0.w1 * f32(p0[pl0 + t0.i11]));
      }
      let t1 = part_taps(1, X, Y);
      if (t1.direct) { v1 = f32(p1[pl1 + t1.i00]); }
      else {
        v1 = t1.h0 * (t1.w0 * f32(p1[pl1 + t1.i00]) + t1.w1 * f32(p1[pl1 + t1.i01])) +
             t1.h1 * (t1.w0 * f32(p1[pl1 + t1.i10]) + t1.w1 * f32(p1[pl1 + t1.i11]));
      }
      let t2 = part_taps(2, X, Y);
      if (t2.direct) { v2 = f32(p2[pl2 + t2.i00]); }
      else {
        v2 = t2.h0 * (t2.w0 * f32(p2[pl2 + t2.i00]) + t2.w1 * f32(p2[pl2 + t2.i01])) +
             t2.h1 * (t2.w0 * f32(p2[pl2 + t2.i10]) + t2.w1 * f32(p2[pl2 + t2.i11]));
      }
      let t3 = part_taps(3, X, Y);
      if (t3.direct) { v3 = f32(p3[pl3 + t3.i00]); }
      else {
        v3 = t3.h0 * (t3.w0 * f32(p3[pl3 + t3.i00]) + t3.w1 * f32(p3[pl3 + t3.i01])) +
             t3.h1 * (t3.w0 * f32(p3[pl3 + t3.i10]) + t3.w1 * f32(p3[pl3 + t3.i11]));
      }
    }
    s_norm[ty * 32 + tx] = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    workgroupBarrier();
    for (var off = 16; off > 0; off >>= 1) {
      if (tx < off) { s_norm[ty * 32 + tx] += s_norm[ty * 32 + tx + off]; }
      workgroupBarrier();
    }
    let scale = b.wt[k] / max(sqrt(s_norm[ty * 32]), 1e-12);
    a0 += scale * v0;
    a1 += scale * v1;
    a2 += scale * v2;
    a3 += scale * v3;
    workgroupBarrier();
  }
  if (valid) {
    let out = t * 128 + tx;
    sampled[out] = a0;
    sampled[out + 32] = a1;
    sampled[out + 64] = a2;
    sampled[out + 96] = a3;
  }
}

// ---------------------------------------------------------------------------------------------
// RaCo kernels (normalize, pad_reflect, detect_raco), ported from the Metal backend. Same float32 steps
// as the CPU backend, except that the softmax sum is a compensated float sum in blocks instead of a double
// sum in raster order, and softplus is computed without log1p (WGSL has none).
// ---------------------------------------------------------------------------------------------

//@kernel k_normalize
// (x - mean[c]) / std[c]; ms holds the c means, then the c standard deviations.
@group(0) @binding(1) var<storage, read> x: array<real>;
@group(0) @binding(2) var<storage, read> ms: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<real>;
fn run(i: i32) {
  let c = pi(0u);
  let hw = pi(1u);
  if (i >= c * hw) { return; }
  let ch = i / hw;
  out[i] = real((f32(x[i]) - ms[ch]) / ms[c + ch]);
}

//@kernel k_normalize_u
// Channel normalization for c <= 4 with mean/std passed in uniforms (avoids buffer write + flush).
@group(0) @binding(1) var<storage, read> x: array<real>;
@group(0) @binding(2) var<storage, read_write> out: array<real>;
fn run(i: i32) {
  let c = pi(0u);
  let hw = pi(1u);
  if (i >= c * hw) { return; }
  let ch = u32(i / hw);
  out[i] = real((f32(x[i]) - pf(2u + ch)) / pf(6u + ch));
}

//@kernel k_pad_reflect
// Mirror padding by p on every side, without repeating the border pixel (PyTorch "reflect").
@group(0) @binding(1) var<storage, read> src: array<real>;
@group(0) @binding(2) var<storage, read_write> dst: array<real>;
fn mirror(i: i32, n: i32) -> i32 {
  if (i < 0) { return -i; }
  if (i >= n) { return 2 * (n - 1) - i; }
  return i;
}
fn run(i: i32) {
  let c = pi(0u);
  let h = pi(1u);
  let w = pi(2u);
  let p = pi(3u);
  let oh = h + 2 * p;
  let ow = w + 2 * p;
  let ohw = oh * ow;
  if (i >= c * ohw) { return; }
  let ch = i / ohw;
  let y = (i % ohw) / ow;
  let x = i % ow;
  dst[i] = src[(ch * h + mirror(y - p, h)) * w + mirror(x - p, w)];
}

//@kernel k_softmax_block_max
// Softmax over the whole map, in five steps: block maxima, the maximum (stats[0]), block sums of
// exp(l - max), the sum (stats[1]); then the probabilities. One thread per block of kScanBlock elements
// for the block steps, one thread for the reductions.
@group(0) @binding(1) var<storage, read> l: array<real>;
@group(0) @binding(2) var<storage, read_write> partial: array<f32>;
fn run(b: i32) {
  let n = pi(0u);
  let begin = b * kScanBlock;
  if (begin >= n) { return; }
  let end = min(n, begin + kScanBlock);
  var m = f32(l[begin]);
  for (var i = begin + 1; i < end; i++) { m = max(m, f32(l[i])); }
  partial[b] = m;
}

//@kernel k_softmax_max
@group(0) @binding(1) var<storage, read> partial: array<f32>;
@group(0) @binding(2) var<storage, read_write> stats: array<f32>;
fn run(i: i32) {
  let blocks = pi(0u);
  if (i != 0) { return; }
  var m = partial[0];
  for (var b = 1; b < blocks; b++) { m = max(m, partial[b]); }
  stats[0] = m;
}

//@kernel k_softmax_block_sum
// Kahan summation, so the result stays close to the CPU backend's double sum.
@group(0) @binding(1) var<storage, read> l: array<real>;
@group(0) @binding(2) var<storage, read> stats: array<f32>;
@group(0) @binding(3) var<storage, read_write> partial: array<f32>;
fn run(b: i32) {
  let n = pi(0u);
  let begin = b * kScanBlock;
  if (begin >= n) { return; }
  let end = min(n, begin + kScanBlock);
  let m = stats[0];
  var sum = 0.0;
  var comp = 0.0;
  for (var i = begin; i < end; i++) {
    let y = exp(f32(l[i]) - m) - comp;
    let t = sum + y;
    comp = (t - sum) - y;
    sum = t;
  }
  partial[b] = sum;
}

//@kernel k_softmax_sum
@group(0) @binding(1) var<storage, read> partial: array<f32>;
@group(0) @binding(2) var<storage, read_write> stats: array<f32>;
fn run(i: i32) {
  let blocks = pi(0u);
  if (i != 0) { return; }
  var sum = 0.0;
  var comp = 0.0;
  for (var b = 0; b < blocks; b++) {
    let y = partial[b] - comp;
    let t = sum + y;
    comp = (t - sum) - y;
    sum = t;
  }
  stats[1] = sum;
}

//@kernel k_softmax_block_max_blk
//@entry
// Coalesced workgroup max over 1024 elements per block.
@group(0) @binding(1) var<storage, read> l: array<real>;
@group(0) @binding(2) var<storage, read_write> partial: array<f32>;
var<workgroup> s_max: array<f32, 256>;
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let n = pi(0u);
  let b = i32(wg.x);
  let base = b * 1024 + i32(li);
  var m = kLowest;
  for (var k = 0; k < 4; k++) {
    let idx = base + k * 256;
    if (idx < n) { m = max(m, f32(l[idx])); }
  }
  s_max[li] = m;
  workgroupBarrier();
  for (var off = 128u; off > 0u; off >>= 1u) {
    if (li < off) { s_max[li] = max(s_max[li], s_max[li + off]); }
    workgroupBarrier();
  }
  if (li == 0u) { partial[b] = s_max[0]; }
}

//@kernel k_softmax_block_sum_blk
//@entry
// Coalesced workgroup sum of exp(l - max) over 1024 elements per block.
@group(0) @binding(1) var<storage, read> l: array<real>;
@group(0) @binding(2) var<storage, read> stats: array<f32>;
@group(0) @binding(3) var<storage, read_write> partial: array<f32>;
var<workgroup> s_sum: array<f32, 256>;
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let n = pi(0u);
  let b = i32(wg.x);
  let base = b * 1024 + i32(li);
  let m = stats[0];
  var sum = 0.0;
  for (var k = 0; k < 4; k++) {
    let idx = base + k * 256;
    if (idx < n) { sum += exp(f32(l[idx]) - m); }
  }
  s_sum[li] = sum;
  workgroupBarrier();
  for (var off = 128u; off > 0u; off >>= 1u) {
    if (li < off) { s_sum[li] += s_sum[li + off]; }
    workgroupBarrier();
  }
  if (li == 0u) { partial[b] = s_sum[0]; }
}

//@kernel k_softmax_prob
@group(0) @binding(1) var<storage, read> l: array<real>;
@group(0) @binding(2) var<storage, read> stats: array<f32>;
@group(0) @binding(3) var<storage, read_write> prob: array<f32>;
fn run(i: i32) {
  let n = pi(0u);
  if (i >= n) { return; }
  prob[i] = exp(f32(l[i]) - stats[0]) / stats[1];
}

//@kernel k_raco_nms
// nms = probability where it equals the maximum of its window, zero elsewhere (no border exclusion).
// Probabilities below the smallest normal float are not maxima, as on the CPU: the GPU may flush them to zero.
@group(0) @binding(1) var<storage, read> prob: array<f32>;
@group(0) @binding(2) var<storage, read> pooled: array<f32>;
@group(0) @binding(3) var<storage, read_write> nms: array<f32>;
fn run(i: i32) {
  let n = pi(0u);
  if (i >= n) { return; }
  let p = prob[i];
  nms[i] = select(0.0, p, p == pooled[i] && p >= 1.17549435e-38);
}

//@kernel k_raco_refine
// Subpixel refinement and sampling, one thread per keypoint: softmax of logit / temperature in the k x k
// window (outside the map counts as logit 0), expected offset; then bilinear samples at the refined
// position, clamped to the map, of the probabilities, the ranker map and the Cholesky map (softplus on
// channels 0 and 2 at each of the four neighbours).
// One output buffer (WebGPU guarantees only eight storage buffers per kernel): xy [2n], score [n], then
// rank [n] with a ranker map, then the Cholesky elements [3n] with a Cholesky map.
@group(0) @binding(1) var<storage, read> logits: array<real>;
@group(0) @binding(2) var<storage, read> prob: array<f32>;
@group(0) @binding(3) var<storage, read> ranker: array<real>;
@group(0) @binding(4) var<storage, read> chol: array<real>;
@group(0) @binding(5) var<storage, read> idx: array<i32>;
@group(0) @binding(6) var<storage, read_write> res: array<f32>;
// log(1 + exp(x)), linear above 20 as in PyTorch; accurate to a few ulp without log1p.
fn softplus(x: f32) -> f32 {
  if (x > 20.0) { return x; }
  let u = exp(x);
  let y = 1.0 + u;
  let z = y - 1.0;
  if (z == 0.0) { return u; }
  return log(y) * (u / z);
}
fn run(i: i32) {
  let has_ranker = pi(0u);
  let has_chol = pi(1u);
  let w = pi(2u);
  let h = pi(3u);
  let n = pi(4u);
  let k = pi(5u);
  let temperature = pf(6u);
  if (i >= n) { return; }
  let r = k / 2;
  let x = idx[i] % w;
  let y = idx[i] / w;
  var win: array<f32, 81>;
  var max_v = kLowest;
  for (var dy = -r; dy <= r; dy++) {
    for (var dx = -r; dx <= r; dx++) {
      let px = x + dx;
      let py = y + dy;
      var v = 0.0;
      if (px >= 0 && px < w && py >= 0 && py < h) { v = f32(logits[py * w + px]); }
      v = v / temperature;
      win[(dy + r) * k + dx + r] = v;
      max_v = max(max_v, v);
    }
  }
  var psum = 0.0;
  var sx = 0.0;
  var sy = 0.0;
  for (var j = 0; j < k * k; j++) {
    win[j] = exp(win[j] - max_v);
    psum += win[j];
  }
  for (var j = 0; j < k * k; j++) {
    let p = win[j] / psum;
    sx += p * f32(j % k - r);
    sy += p * f32(j / k - r);
  }
  let xy = array<f32, 2>(f32(x) + sx, f32(y) + sy);
  res[2 * i] = xy[0];
  res[2 * i + 1] = xy[1];

  // grid_sample, padding_mode = border, align_corners = true: normalize to [-1, 1], map back, clamp.
  let wh = array<f32, 2>(f32(w - 1), f32(h - 1));
  var g: array<f32, 2>;
  for (var a = 0; a < 2; a++) {
    var v = 0.0;
    if (wh[a] > 0.0) { v = ((2.0 * xy[a] / wh[a] - 1.0) + 1.0) / 2.0 * wh[a]; }
    g[a] = min(wh[a], max(v, 0.0));
  }
  let b = bilinear_setup(g[0], g[1], w, h);
  res[2 * n + i] = b.wt[0] * prob[b.idx[0]] + b.wt[1] * prob[b.idx[1]] + b.wt[2] * prob[b.idx[2]] +
                   b.wt[3] * prob[b.idx[3]];
  var at = 3 * n;
  if (has_ranker != 0) {
    res[at + i] = b.wt[0] * f32(ranker[b.idx[0]]) + b.wt[1] * f32(ranker[b.idx[1]]) +
                  b.wt[2] * f32(ranker[b.idx[2]]) + b.wt[3] * f32(ranker[b.idx[3]]);
    at += n;
  }
  if (has_chol != 0) {
    let hw = w * h;
    for (var c = 0; c < 3; c++) {
      var v: array<f32, 4>;
      for (var j = 0; j < 4; j++) {
        let raw = f32(chol[c * hw + b.idx[j]]);
        v[j] = select(softplus(raw), raw, c == 1);
      }
      res[at + 3 * i + c] = b.wt[0] * v[0] + b.wt[1] * v[1] + b.wt[2] * v[2] + b.wt[3] * v[3];
    }
  }
}

// ---------------------------------------------------------------------------------------------
// XFeat (ported from kernels.metal; see tools/xfeat_folded.py)
// ---------------------------------------------------------------------------------------------

//@helpers xfeat
// XFeat's sampling positions: pixel p of a `full`-wide image, normalized as 2 * (p / (full - 1)) - 1 and read
// with align_corners = false from a map `size` wide. The division is rounded correctly: at p = full - 1 it
// must give exactly 1, which puts the nearest heatmap pixel outside the map, as on the other backends.
fn xfeat_source(p: i32, full: i32, size: i32) -> f32 {
  let g = 2.0 * div_rn(f32(p), f32(full - 1)) - 1.0;
  return ((g + 1.0) * f32(size) - 1.0) * 0.5;
}

//@kernel k_resize
// Bilinear, align_corners = false: source = max((dst + 0.5) * scale - 0.5, 0); sx, sy = in / out.
@group(0) @binding(1) var<storage, read> x: array<real>;
@group(0) @binding(2) var<storage, read_write> out: array<real>;
fn run(i: i32) {
  let c = pi(0u);
  let h = pi(1u);
  let w = pi(2u);
  let oh = pi(3u);
  let ow = pi(4u);
  let sx = pf(5u);
  let sy = pf(6u);
  let ohw = oh * ow;
  if (i >= c * ohw) { return; }
  let ch = i / ohw;
  let y = (i % ohw) / ow;
  let xo = i % ow;
  let src_x = max(sx * (f32(xo) + 0.5) - 0.5, 0.0);
  let src_y = max(sy * (f32(y) + 0.5) - 0.5, 0.0);
  let x0 = min(i32(src_x), w - 1);
  let y0 = min(i32(src_y), h - 1);
  let x1 = x0 + select(0, 1, x0 < w - 1);
  let y1 = y0 + select(0, 1, y0 < h - 1);
  let w1 = clampf(src_x - f32(x0), 0.0, 1.0);
  let w0 = 1.0 - w1;
  let h1 = clampf(src_y - f32(y0), 0.0, 1.0);
  let h0 = 1.0 - h1;
  let r0 = (ch * h + y0) * w;
  let r1 = (ch * h + y1) * w;
  out[i] = real(h0 * (w0 * f32(x[r0 + x0]) + w1 * f32(x[r0 + x1])) + h1 * (w0 * f32(x[r1 + x0]) + w1 * f32(x[r1 + x1])));
}

//@kernel k_gray
// Mean of the channels (sum, then times 1 / c).
@group(0) @binding(1) var<storage, read> x: array<real>;
@group(0) @binding(2) var<storage, read_write> g: array<f32>;
fn run(i: i32) {
  let c = pi(0u);
  let hw = pi(1u);
  if (i >= hw) { return; }
  var sum = 0.0;
  for (var ch = 0; ch < c; ch++) { sum += f32(x[ch * hw + i]); }
  g[i] = sum * (1.0 / f32(c));
}

//@kernel k_moments_block
// Kahan sums in blocks of kScanBlock: mode 0 sums v, mode 1 sums (v - mean)^2 with mean = stats[0] / n.
@group(0) @binding(1) var<storage, read> v: array<f32>;
@group(0) @binding(2) var<storage, read> stats: array<f32>;
@group(0) @binding(3) var<storage, read_write> partial: array<f32>;
fn run(b: i32) {
  let n = pi(0u);
  let mode = pi(1u);
  let begin = b * kScanBlock;
  if (begin >= n) { return; }
  let end = min(n, begin + kScanBlock);
  var mean = 0.0;
  if (mode != 0) { mean = div_rn(stats[0], f32(n)); }
  var sum = 0.0;
  var comp = 0.0;
  for (var i = begin; i < end; i++) {
    let d = v[i] - mean;
    let y = select(v[i], d * d, mode != 0) - comp;
    let t = sum + y;
    comp = (t - sum) - y;
    sum = t;
  }
  partial[b] = sum;
}

//@kernel k_moments_block_blk
//@entry
// Coalesced workgroup reduction over 1024 elements per block: mode 0 sums v, mode 1 sums (v - mean)^2.
@group(0) @binding(1) var<storage, read> v: array<f32>;
@group(0) @binding(2) var<storage, read> stats: array<f32>;
@group(0) @binding(3) var<storage, read_write> partial: array<f32>;
var<workgroup> s_sum: array<f32, 256>;
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let n = pi(0u);
  let mode = pi(1u);
  let b = i32(wg.x);
  let base = b * 1024 + i32(li);
  var mean = 0.0;
  if (mode != 0) { mean = div_rn(stats[0], f32(n)); }
  var sum = 0.0;
  for (var k = 0; k < 4; k++) {
    let idx = base + k * 256;
    if (idx < n) {
      let x = v[idx];
      let d = x - mean;
      sum += select(x, d * d, mode != 0);
    }
  }
  s_sum[li] = sum;
  workgroupBarrier();
  for (var off = 128u; off > 0u; off >>= 1u) {
    if (li < off) { s_sum[li] += s_sum[li + off]; }
    workgroupBarrier();
  }
  if (li == 0u) { partial[b] = s_sum[0]; }
}

//@kernel k_moments_total
@group(0) @binding(1) var<storage, read> partial: array<f32>;
@group(0) @binding(2) var<storage, read_write> stats: array<f32>;
fn run(i: i32) {
  let blocks = pi(0u);
  let slot = pi(1u);
  if (i != 0) { return; }
  var sum = 0.0;
  var comp = 0.0;
  for (var b = 0; b < blocks; b++) {
    let y = partial[b] - comp;
    let t = sum + y;
    comp = (t - sum) - y;
    sum = t;
  }
  stats[slot] = sum;
}

//@kernel k_instance_norm
// g * invstd - mean * invstd, invstd = 1 / sqrt(var + 1e-5) (biased variance), as PyTorch's batch norm.
@group(0) @binding(1) var<storage, read> g: array<f32>;
@group(0) @binding(2) var<storage, read> stats: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<real>;
fn run(i: i32) {
  let n = pi(0u);
  if (i >= n) { return; }
  let mean = div_rn(stats[0], f32(n));
  let invstd = div_rn(1.0, sqrt(div_rn(stats[1], f32(n)) + 1e-5));
  out[i] = real(g[i] * invstd + (-mean * invstd));
}

//@kernel k_conv2d_s2_tile
// Stride-2 convolution, T output channels per thread for one output pixel, zero padding K / 2; weights as
// k_conv2d_tile. Grid: ceil(cout / T) * oh * ow.
@group(0) @binding(1) var<storage, read> x: array<real>;
@group(0) @binding(2) var<storage, read> weight: array<vec4<real>>;
@group(0) @binding(3) var<storage, read> bias: array<real>;
@group(0) @binding(4) var<storage, read_write> out: array<real>;
fn run(i: i32) {
  let has_bias = pi(0u);
  let cin = pi(1u);
  let cout = pi(2u);
  let h = pi(3u);
  let w = pi(4u);
  let oh = pi(5u);
  let ow = pi(6u);
  let act = pi(7u);
  let ohw = oh * ow;
  let blocks = (cout + $T - 1) / $T;
  if (i >= blocks * ohw) { return; }
  let ob = i / ohw;
  let pix = i % ohw;
  let y = pix / ow;
  let xo = pix % ow;
  let pad = $K / 2;
  let oc0 = ob * $T;
  var acc: array<vec4<f32>, $T4>;
  for (var t = 0; t < $T; t++) {
    var b = 0.0;
    if (has_bias != 0 && oc0 + t < cout) { b = f32(bias[oc0 + t]); }
    acc[t / 4][t % 4] = b;
  }
  for (var ic = 0; ic < cin; ic++) {
    let base = ic * h * w;
    let wic = ic * $K * $K;
    for (var ky = 0; ky < $K; ky++) {
      let sy = 2 * y + ky - pad;
      if (sy < 0 || sy >= h) { continue; }
      for (var kx = 0; kx < $K; kx++) {
        let sx = 2 * xo + kx - pad;
        if (sx < 0 || sx >= w) { continue; }
        let v = vec4<f32>(f32(x[base + sy * w + sx]));
        let wp = ((wic + ky * $K + kx) * blocks + ob) * $T4;
        for (var q = 0; q < $T4; q++) { acc[q] = mac(acc[q], vec4<f32>(weight[wp + q]), v); }
      }
    }
  }
  for (var t = 0; t < $T; t++) {
    if (oc0 + t < cout) { out[(oc0 + t) * ohw + pix] = real(activate(acc[t / 4][t % 4], act)); }
  }
}

//@kernel k_conv3x3_s2_smem
//@entry
// Shared-memory tiled stride-2 3x3 convolution: 16x16 output tile (16x16 workgroup),
// 2 input channels per tile, T output channels per thread ($T in {4, 8, 12, 16}).
// Workgroup storage: 2*33*33*4 + 18*4*16 = 9,864 bytes (< 16 KB).
@group(0) @binding(1) var<storage, read> x: array<real>;
@group(0) @binding(2) var<storage, read> weight: array<vec4<real>>;
@group(0) @binding(3) var<storage, read> bias: array<real>;
@group(0) @binding(4) var<storage, read_write> out: array<real>;
var<workgroup> s_in: array<f32, 2178>;
var<workgroup> s_w: array<vec4<f32>, 18 * $T4>;
@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let has_bias = pi(0u);
  let cin = pi(1u);
  let cout = pi(2u);
  let h = pi(3u);
  let w = pi(4u);
  let oh = pi(5u);
  let ow = pi(6u);
  let act = pi(7u);
  let ohw = oh * ow;
  let blocks = (cout + $T - 1) / $T;
  let ob = i32(wg.z);
  let oc0 = ob * $T;
  let tx = i32(lid.x);
  let ty = i32(lid.y);
  let tid = ty * 16 + tx;
  let ox0 = i32(wg.x) * 16;
  let oy0 = i32(wg.y) * 16;

  var acc: array<vec4<f32>, $T4>;
  for (var t = 0; t < $T; t++) {
    var b = 0.0;
    if (has_bias != 0 && oc0 + t < cout) { b = f32(bias[oc0 + t]); }
    acc[t / 4][t % 4] = b;
  }

  for (var ic0 = 0; ic0 < cin; ic0 += 2) {
    let nch = min(2, cin - ic0);
    let in_total = nch * 1089;
    for (var idx = tid; idx < in_total; idx += 256) {
      let ch = idx / 1089;
      let rem = idx - ch * 1089;
      let ly = rem / 33;
      let lx = rem - ly * 33;
      let ic = ic0 + ch;
      let sy = 2 * oy0 - 1 + ly;
      let sx = 2 * ox0 - 1 + lx;
      var v = 0.0;
      if (sy >= 0 && sy < h && sx >= 0 && sx < w) {
        v = f32(x[(ic * h + sy) * w + sx]);
      }
      s_in[idx] = v;
    }
    let w_total = nch * 9 * $T4;
    for (var idx = tid; idx < w_total; idx += 256) {
      let tap = idx / $T4;
      let q = idx % $T4;
      let ic = ic0 + tap / 9;
      s_w[idx] = vec4<f32>(weight[((ic * 9 + tap % 9) * blocks + ob) * $T4 + q]);
    }
    workgroupBarrier();

    for (var ch = 0; ch < nch; ch++) {
      let base = ch * 1089;
      let wbase = ch * 9 * $T4;
      for (var ky = 0; ky < 3; ky++) {
        let row = base + (2 * ty + ky) * 33 + 2 * tx;
        for (var kx = 0; kx < 3; kx++) {
          let v = vec4<f32>(s_in[row + kx]);
          let wp = wbase + (ky * 3 + kx) * $T4;
          for (var q = 0; q < $T4; q++) { acc[q] = mac(acc[q], s_w[wp + q], v); }
        }
      }
    }
    workgroupBarrier();
  }

  let oy = oy0 + ty;
  let ox = ox0 + tx;
  if (oy < oh && ox < ow) {
    let pix = oy * ow + ox;
    for (var t = 0; t < $T; t++) {
      if (oc0 + t < cout) { out[(oc0 + t) * ohw + pix] = real(activate(acc[t / 4][t % 4], act)); }
    }
  }
}

//@kernel k_space_to_depth
// 1xHxW -> (b*b)x(H/b)x(W/b); channel ky * b + kx holds pixel (b y + ky, b x + kx).
@group(0) @binding(1) var<storage, read> x: array<real>;
@group(0) @binding(2) var<storage, read_write> out: array<real>;
fn run(i: i32) {
  let h = pi(0u);
  let w = pi(1u);
  let b = pi(2u);
  let oh = h / b;
  let ow = w / b;
  let ohw = oh * ow;
  if (i >= h * w) { return; }
  let ch = i / ohw;
  let y = (i % ohw) / ow;
  let xo = i % ow;
  out[i] = x[(y * b + ch / b) * w + xo * b + ch % b];
}

//@kernel k_xfeat_heat
// Softmax over the 65 logits of each cell; the first 64 go to their pixels of the full-resolution heatmap.
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> heat: array<f32>;
fn run(i: i32) {
  let h8 = pi(0u);
  let w8 = pi(1u);
  let plane = h8 * w8;
  if (i >= plane) { return; }
  let y = i / w8;
  let x = i % w8;
  let W = 8 * w8;
  var m = kLowest;
  for (var c = 0; c < 65; c++) { m = max(m, logits[c * plane + i]); }
  var e: array<f32, 65>;
  var sum = 0.0;
  for (var c = 0; c < 65; c++) {
    e[c] = exp(logits[c * plane + i] - m);
    sum += e[c];
  }
  for (var c = 0; c < 64; c++) { heat[(8 * y + c / 8) * W + 8 * x + c % 8] = e[c] / sum; }
}

//@kernel k_xfeat_score
// For each local maximum above the threshold, the nearest heatmap value (round half to even, 0 outside)
// times the bilinear reliability; 0 elsewhere and at pixel (0, 0).
//@use xfeat
@group(0) @binding(1) var<storage, read> heat: array<f32>;
@group(0) @binding(2) var<storage, read> pooled: array<f32>;
@group(0) @binding(3) var<storage, read> rel: array<f32>;
@group(0) @binding(4) var<storage, read_write> score: array<f32>;
fn run(i: i32) {
  let H = pi(0u);
  let W = pi(1u);
  let th = pf(2u);
  if (i >= H * W) { return; }
  let px = i % W;
  let py = i / W;
  let h8 = H / 8;
  let w8 = W / 8;
  var s = 0.0;
  if (heat[i] == pooled[i] && heat[i] > th && (px != 0 || py != 0)) {
    let nx = i32(round(xfeat_source(px, W, W)));
    let ny = i32(round(xfeat_source(py, H, H)));
    var hv = 0.0;
    if (nx >= 0 && nx < W && ny >= 0 && ny < H) { hv = heat[ny * W + nx]; }
    let b = bilinear_setup(xfeat_source(px, W, w8), xfeat_source(py, H, h8), w8, h8);
    s = hv * (b.wt[0] * rel[b.idx[0]] + b.wt[1] * rel[b.idx[1]] + b.wt[2] * rel[b.idx[2]] + b.wt[3] * rel[b.idx[3]]);
  }
  score[i] = s;
}

//@kernel k_xfeat_describe
// Descriptors (before row normalization), scores and pixels of the selected keypoints. One thread per
// (keypoint, channel): bicubic sample (A = -0.75) of the normalized features, zeros outside.
//@use xfeat
@group(0) @binding(1) var<storage, read> f: array<real>;
@group(0) @binding(2) var<storage, read> score: array<f32>;
@group(0) @binding(3) var<storage, read> idx: array<i32>;
@group(0) @binding(4) var<storage, read_write> desc: array<f32>;
@group(0) @binding(5) var<storage, read_write> score_out: array<f32>;
@group(0) @binding(6) var<storage, read_write> pix: array<i32>;
fn cubic_coeffs(t: f32) -> array<f32, 4> {
  let a = -0.75;
  let x0 = t + 1.0;
  let x2 = 1.0 - t;
  let x3 = 2.0 - t;
  return array<f32, 4>(((a * x0 - 5.0 * a) * x0 + 8.0 * a) * x0 - 4.0 * a, ((a + 2.0) * t - (a + 3.0)) * t * t + 1.0,
                       ((a + 2.0) * x2 - (a + 3.0)) * x2 * x2 + 1.0, ((a * x3 - 5.0 * a) * x3 + 8.0 * a) * x3 - 4.0 * a);
}
fn run(t: i32) {
  let dim = pi(0u);
  let h8 = pi(1u);
  let w8 = pi(2u);
  let n = pi(3u);
  if (t >= n * dim) { return; }
  let i = t / dim;
  let ch = t % dim;
  let H = 8 * h8;
  let W = 8 * w8;
  let px = idx[i] % W;
  let py = idx[i] / W;
  if (ch == 0) {
    score_out[i] = score[idx[i]];
    pix[2 * i] = px;
    pix[2 * i + 1] = py;
  }
  let sx = xfeat_source(px, W, w8);
  let sy = xfeat_source(py, H, h8);
  let fx = floor(sx);
  let fy = floor(sy);
  let x0 = i32(fx) - 1;
  let y0 = i32(fy) - 1;
  let cx = cubic_coeffs(sx - fx);
  let cy = cubic_coeffs(sy - fy);
  let base = ch * h8 * w8;
  var v = 0.0;
  for (var a = 0; a < 4; a++) {
    let yy = y0 + a;
    var tap: array<f32, 4>;
    for (var b = 0; b < 4; b++) {
      let xx = x0 + b;
      tap[b] = 0.0;
      if (xx >= 0 && xx < w8 && yy >= 0 && yy < h8) { tap[b] = f32(f[base + yy * w8 + xx]); }
    }
    let row = tap[0] * cx[0] + tap[1] * cx[1] + tap[2] * cx[2] + tap[3] * cx[3];
    v += row * cy[a];
  }
  desc[i * dim + ch] = v;
}
