// CPU backend: thread pool, buffer pool, lazy pyramid, packed-weight blocked convolutions with
// runtime-dispatched AVX2 (keeping non-FMA float32 operation order so results match the reference
// bit for bit).
#include <algorithm>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define JKP_CPU_AVX2 1
#else
#define JKP_CPU_AVX2 0
#endif

#include "core/ops.h"

namespace jkp {
namespace {

#if JKP_CPU_AVX2
inline bool cpu_has_avx2() {
  static const bool has = [] {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") != 0;
  }();
  return has;
}
#else
inline bool cpu_has_avx2() { return false; }
#endif

// ---------------------------------------------------------------------------------------------
// Optional per-op profiler (JKP_CPU_PROFILE=1)
// ---------------------------------------------------------------------------------------------

struct CpuProfiler {
  bool on = false;
  long frames = 0;
  std::map<std::string, std::pair<double, long>> stats;

  CpuProfiler() {
    const char* env = std::getenv("JKP_CPU_PROFILE");
    on = env && *env && std::string(env) != "0";
  }
  void record(const std::string& label, double ms) {
    auto& st = stats[label];
    st.first += ms;
    ++st.second;
  }
  void report() {
    if (!on || stats.empty()) return;
    const double per = static_cast<double>(std::max(1L, frames));
    double total = 0;
    std::vector<std::pair<std::string, std::pair<double, long>>> rows(stats.begin(), stats.end());
    for (const auto& r : rows) total += r.second.first;
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.first > b.second.first; });
    std::fprintf(stderr, "\njkp cpu profile: %ld frames, op time %.2f ms/frame\n\n%-44s %10s %7s %6s\n", frames,
                 total / per, "operation", "ms/frame", "share", "calls");
    for (const auto& r : rows)
      std::fprintf(stderr, "%-44s %10.3f %6.1f%% %6.1f\n", r.first.c_str(), r.second.first / per,
                   100.0 * r.second.first / total, r.second.second / per);
    stats.clear();
  }
};

struct ProfileScope {
  CpuProfiler* prof = nullptr;
  std::string label;
  std::chrono::steady_clock::time_point t0;
  ProfileScope(CpuProfiler& p, const char* fmt, ...) {
    if (!p.on) return;
    prof = &p;
    char buf[128];
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    label = buf;
    t0 = std::chrono::steady_clock::now();
  }
  ~ProfileScope() {
    if (prof) {
      double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      prof->record(label, ms);
    }
  }
};

// ---------------------------------------------------------------------------------------------
// Persistent thread pool (avoids std::thread create/join per op)
// ---------------------------------------------------------------------------------------------

thread_local bool g_in_worker = false;

class ThreadPool {
 public:
  explicit ThreadPool(int num_threads) : threads_(std::max(1, num_threads)) {
#if !defined(__EMSCRIPTEN__) || defined(__EMSCRIPTEN_PTHREADS__)
    workers_.reserve(static_cast<size_t>(threads_ - 1));
    for (int t = 1; t < threads_; ++t) {
      workers_.emplace_back([this, t] { worker_loop(t); });
    }
#else
    threads_ = 1;
#endif
  }

  ~ThreadPool() {
#if !defined(__EMSCRIPTEN__) || defined(__EMSCRIPTEN_PTHREADS__)
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_ = true;
      ++epoch_;
    }
    cv_.notify_all();
    for (auto& w : workers_) w.join();
#endif
  }

  int threads() const { return threads_; }

  void parallel_for(int n, const std::function<void(int, int)>& fn) {
    if (n <= 0) return;
    const int parts = std::min(threads_, n);
    if (parts <= 1 || g_in_worker) {
      fn(0, n);
      return;
    }
#if !defined(__EMSCRIPTEN__) || defined(__EMSCRIPTEN_PTHREADS__)
    {
      std::lock_guard<std::mutex> lock(mu_);
      task_ = &fn;
      total_ = n;
      parts_ = parts;
      done_.store(0, std::memory_order_relaxed);
      epoch_.fetch_add(1, std::memory_order_release);
    }
    cv_.notify_all();

    g_in_worker = true;
    fn(0, static_cast<int>(static_cast<long long>(n) / parts));
    g_in_worker = false;

    const int expected = threads_ - 1;
    // Spin briefly before waiting on condition variable; chunks are balanced so workers finish together.
    int spins = 0;
    while (done_.load(std::memory_order_acquire) < expected) {
      if (++spins < 2000) {
#if JKP_CPU_AVX2
        _mm_pause();
#endif
      } else {
        std::unique_lock<std::mutex> lock(done_mu_);
        done_cv_.wait(lock, [&] { return done_.load(std::memory_order_acquire) >= expected; });
      }
    }
    task_ = nullptr;
#else
    fn(0, n);
#endif
  }

 private:
#if !defined(__EMSCRIPTEN__) || defined(__EMSCRIPTEN_PTHREADS__)
  void worker_loop(int tid) {
    uint64_t seen = 0;
    for (;;) {
      uint64_t cur = epoch_.load(std::memory_order_acquire);
      if (cur == seen) {
        // Brief spin for back-to-back ops within a frame.
        for (int s = 0; s < 1000 && cur == seen; ++s) {
#if JKP_CPU_AVX2
          _mm_pause();
#endif
          cur = epoch_.load(std::memory_order_acquire);
        }
        if (cur == seen) {
          std::unique_lock<std::mutex> lock(mu_);
          cv_.wait(lock, [&] { return epoch_.load(std::memory_order_acquire) != seen; });
          cur = epoch_.load(std::memory_order_acquire);
        }
      }
      seen = cur;
      if (stop_) return;
      if (tid < parts_) {
        const int begin = static_cast<int>(static_cast<long long>(total_) * tid / parts_);
        const int end = static_cast<int>(static_cast<long long>(total_) * (tid + 1) / parts_);
        g_in_worker = true;
        (*task_)(begin, end);
        g_in_worker = false;
      }
      if (done_.fetch_add(1, std::memory_order_release) + 1 == threads_ - 1) {
        std::lock_guard<std::mutex> lock(done_mu_);
        done_cv_.notify_one();
      }
    }
  }

  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::mutex done_mu_;
  std::condition_variable done_cv_;
  std::atomic<uint64_t> epoch_{0};
  std::atomic<int> done_{0};
  const std::function<void(int, int)>* task_ = nullptr;
  int total_ = 0;
  int parts_ = 0;
  bool stop_ = false;
#endif
  int threads_;
};

// ---------------------------------------------------------------------------------------------
// Aligned float buffer pool (avoids OS mmap/munmap + zero-page faults every frame)
// ---------------------------------------------------------------------------------------------

class CpuPool {
 public:
  static constexpr size_t kAlign = 64;
  static constexpr size_t kMaxCachedBytes = 512ULL << 20;

  ~CpuPool() { trim(); }

  float* alloc(size_t count) {
    const size_t n = std::max<size_t>(count, 1);
    {
      std::lock_guard<std::mutex> lock(mu_);
      auto it = free_.find(n);
      if (it != free_.end()) {
        float* p = it->second;
        free_.erase(it);
        cached_bytes_ -= n * sizeof(float);
        return p;
      }
    }
    return static_cast<float*>(::operator new[](n * sizeof(float), std::align_val_t{kAlign}));
  }

  void release(float* p, size_t count) {
    if (!p) return;
    const size_t n = std::max<size_t>(count, 1);
    const size_t bytes = n * sizeof(float);
    std::lock_guard<std::mutex> lock(mu_);
    if (cached_bytes_ + bytes <= kMaxCachedBytes) {
      free_.emplace(n, p);
      cached_bytes_ += bytes;
      return;
    }
    ::operator delete[](p, std::align_val_t{kAlign});
  }

  void trim() {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto& kv : free_) ::operator delete[](kv.second, std::align_val_t{kAlign});
    free_.clear();
    cached_bytes_ = 0;
  }

 private:
  std::mutex mu_;
  std::multimap<size_t, float*> free_;
  size_t cached_bytes_ = 0;
};
using CpuPoolPtr = std::shared_ptr<CpuPool>;

struct CpuTensor;
using CpuPtr = std::shared_ptr<CpuTensor>;

struct CpuPyramid {
  std::shared_ptr<ThreadPool> tp;
  std::vector<CpuPtr> parts;
  std::vector<int> scales;
  int height = 0, width = 0;
  bool normalized = false;
  int left = 0, top = 0;
  void (*store)(const CpuTensor&, float* dst) = nullptr;
};

struct CpuTensor : Tensor {
  CpuPoolPtr pool;
  size_t n = 0;
  std::shared_ptr<const CpuPyramid> pyramid;

  CpuTensor(const CpuPoolPtr& pool_, int c_, int h_, int w_, std::shared_ptr<const CpuPyramid> pyr = {})
      : pool(pool_), n(static_cast<size_t>(c_) * h_ * w_), pyramid(std::move(pyr)) {
    c = c_, h = h_, w = w_;
    if (!pyramid) data_ = pool->alloc(n);
  }
  ~CpuTensor() override {
    if (data_) pool->release(data_, n);
  }
  CpuTensor(const CpuTensor&) = delete;
  CpuTensor& operator=(const CpuTensor&) = delete;

  float* data() const {
    if (!data_) {
      float* p = pool->alloc(n);
      pyramid->store(*this, p);
      data_ = p;
    }
    return data_;
  }
  void read(float* dst) const override {
    if (n) std::memcpy(dst, data(), n * sizeof(float));
  }
  float* plane(int ch) { return data() + static_cast<size_t>(ch) * h * w; }
  const float* plane(int ch) const { return data() + static_cast<size_t>(ch) * h * w; }

 private:
  mutable float* data_ = nullptr;
};

const CpuTensor& cpu(const TensorPtr& t) { return static_cast<const CpuTensor&>(*t); }

// ---------------------------------------------------------------------------------------------
// Math & activation helpers
// ---------------------------------------------------------------------------------------------

inline int mirror(int i, int n) { return i < 0 ? -i : (i >= n ? 2 * (n - 1) - i : i); }

inline float selu(float x) {
  const float alpha = 1.6732632423543772848170429916717f, scale = 1.0507009873554804934193349852946f;
  return x > 0 ? scale * x : scale * (alpha * (std::exp(x) - 1.0f));
}

inline void activate_scalar(float* v, int n, Act act) {
  if (act == Act::Selu) {
    for (int i = 0; i < n; ++i) v[i] = selu(v[i]);
  } else if (act == Act::Sigmoid) {
    for (int i = 0; i < n; ++i) v[i] = 1.0f / (1.0f + std::exp(-v[i]));
  } else if (act == Act::LeakyRelu) {
    for (int i = 0; i < n; ++i) v[i] = v[i] > 0 ? v[i] : 0.01f * v[i];
  } else if (act == Act::Relu) {
    for (int i = 0; i < n; ++i) v[i] = v[i] > 0 ? v[i] : 0.0f;
  }
}

#if JKP_CPU_AVX2
// Accurate float32 exp(x) in AVX2 (Cody-Waite reduction + Cephes degree-5 polynomial, < 2 ULP).
__attribute__((target("avx2"))) static inline __m256 expf_avx2(__m256 x) {
  const __m256 lo = _mm256_set1_ps(-87.33654475f);
  const __m256 hi = _mm256_set1_ps(88.37626266f);
  const __m256 zero = _mm256_setzero_ps();
  const __m256 under = _mm256_cmp_ps(x, lo, _CMP_LT_OQ);
  x = _mm256_max_ps(_mm256_min_ps(x, hi), lo);
  const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
  const __m256 half = _mm256_set1_ps(0.5f);
  const __m256 one = _mm256_set1_ps(1.0f);
  __m256 fx = _mm256_floor_ps(_mm256_add_ps(_mm256_mul_ps(x, log2e), half));
  const __m256 c1 = _mm256_set1_ps(0.693359375f);
  const __m256 c2 = _mm256_set1_ps(-2.12194440e-4f);
  __m256 r = _mm256_sub_ps(_mm256_sub_ps(x, _mm256_mul_ps(fx, c1)), _mm256_mul_ps(fx, c2));
  __m256 p = _mm256_set1_ps(1.9875691500e-4f);
  p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(1.3981999507e-3f));
  p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(8.3334519073e-3f));
  p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(4.1665795894e-2f));
  p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(1.6666665459e-1f));
  p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(5.0000001201e-1f));
  __m256 r2 = _mm256_mul_ps(r, r);
  p = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(p, r2), r), one);
  __m256i emm0 = _mm256_cvttps_epi32(fx);
  emm0 = _mm256_add_epi32(emm0, _mm256_set1_epi32(0x7f));
  emm0 = _mm256_slli_epi32(emm0, 23);
  __m256 res = _mm256_mul_ps(p, _mm256_castsi256_ps(emm0));
  return _mm256_blendv_ps(res, zero, under);
}

__attribute__((target("avx2"))) void activate_avx2(float* v, int n, Act act) {
  if (act == Act::None) return;
  int i = 0;
  if (act == Act::Relu) {
    const __m256 zero = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(v + i, _mm256_max_ps(_mm256_loadu_ps(v + i), zero));
  } else if (act == Act::LeakyRelu) {
    const __m256 zero = _mm256_setzero_ps();
    const __m256 slope = _mm256_set1_ps(0.01f);
    for (; i + 8 <= n; i += 8) {
      __m256 x = _mm256_loadu_ps(v + i);
      __m256 mask = _mm256_cmp_ps(x, zero, _CMP_GT_OQ);
      _mm256_storeu_ps(v + i, _mm256_blendv_ps(_mm256_mul_ps(x, slope), x, mask));
    }
  } else if (act == Act::Selu) {
    const __m256 zero = _mm256_setzero_ps();
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 valpha = _mm256_set1_ps(1.6732632423543772848170429916717f);
    const __m256 vscale = _mm256_set1_ps(1.0507009873554804934193349852946f);
    for (; i + 8 <= n; i += 8) {
      __m256 x = _mm256_loadu_ps(v + i);
      __m256 gt = _mm256_cmp_ps(x, zero, _CMP_GT_OQ);
      __m256 pos = _mm256_mul_ps(vscale, x);
      int mask = _mm256_movemask_ps(gt);
      if (mask == 0xff) {
        _mm256_storeu_ps(v + i, pos);
      } else {
        __m256 neg = _mm256_mul_ps(vscale, _mm256_mul_ps(valpha, _mm256_sub_ps(expf_avx2(_mm256_min_ps(x, zero)), one)));
        _mm256_storeu_ps(v + i, _mm256_blendv_ps(neg, pos, gt));
      }
    }
  } else if (act == Act::Sigmoid) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
      __m256 x = _mm256_loadu_ps(v + i);
      __m256 ex = expf_avx2(_mm256_sub_ps(zero, x));
      _mm256_storeu_ps(v + i, _mm256_div_ps(one, _mm256_add_ps(one, ex)));
    }
  }
  activate_scalar(v + i, n - i, act);
}
#endif

inline void activate(float* v, int n, Act act) {
  if (act == Act::None) return;
#if JKP_CPU_AVX2
  if (cpu_has_avx2()) {
    activate_avx2(v, n, act);
    return;
  }
#endif
  activate_scalar(v, n, act);
}

inline void axpy_scalar(float a, const float* x, float* y, int n) {
  for (int i = 0; i < n; ++i) y[i] += a * x[i];
}

// Bilinear sample with zeros outside the map (PyTorch grid_sample, padding_mode = zeros).
inline void bilinear_setup(float x, float y, int w, int h, int idx[4], float wt[4]) {
  float x0f = std::floor(x), y0f = std::floor(y);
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
inline float bilinear_apply(const float* plane, const int idx[4], const float wt[4]) {
  return wt[0] * plane[idx[0]] + wt[1] * plane[idx[1]] + wt[2] * plane[idx[2]] + wt[3] * plane[idx[3]];
}

inline void cubic_coeffs(float t, float c[4]) {
  const float a = -0.75f;
  auto near = [a](float x) { return ((a + 2) * x - (a + 3)) * x * x + 1; };
  auto far = [a](float x) { return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a; };
  c[0] = far(t + 1.0f), c[1] = near(t), c[2] = near(1.0f - t), c[3] = far(2.0f - t);
}

inline float xfeat_source(int p, int full, int size) {
  const float g = 2.0f * (static_cast<float>(p) / static_cast<float>(full - 1)) - 1.0f;
  return ((g + 1.0f) * static_cast<float>(size) - 1.0f) / 2.0f;
}

inline float softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

inline float upsample_ratio(int in, int out) {
  return out > 1 ? static_cast<float>(in - 1) / static_cast<float>(out - 1) : 0.0f;
}

// ---------------------------------------------------------------------------------------------
// Blocked convolution kernels (packed weights [ob][tap][8] -> 0.0 ULP vs reference)
// ---------------------------------------------------------------------------------------------

constexpr int kStripW = 64;

// 1x1 GEMM strip: acc[M][len] += w_packed[ic0..ic1][M] * in[ic][xs..xe] (row-major planes).
// w_ob points to &packed[(ob * cin + 0) * 8] (stride 8 per ic).
#if JKP_CPU_AVX2
constexpr int kIcBlk = 32;
__attribute__((target("avx2"))) void gemm1x1_strip8_avx2(const float* const* in_rows, int cin, int xs, int len,
                                                         const float* w_ob, const float* bias8, float* out_ptrs[8],
                                                         int rem, Act act) {
  alignas(32) float acc[8][kStripW];
  for (int t = 0; t < rem; ++t) {
    const float b = bias8 ? bias8[t] : 0.0f;
    for (int i = 0; i < len; ++i) acc[t][i] = b;
  }
  const int len8 = len & ~7;
  for (int ic0 = 0; ic0 < cin; ic0 += kIcBlk) {
    const int ic1 = std::min(ic0 + kIcBlk, cin);
    for (int xi = 0; xi < len8; xi += 8) {
      __m256 a0 = _mm256_load_ps(&acc[0][xi]);
      __m256 a1 = _mm256_load_ps(&acc[1][xi]);
      __m256 a2 = _mm256_load_ps(&acc[2][xi]);
      __m256 a3 = _mm256_load_ps(&acc[3][xi]);
      __m256 a4 = _mm256_load_ps(&acc[4][xi]);
      __m256 a5 = _mm256_load_ps(&acc[5][xi]);
      __m256 a6 = _mm256_load_ps(&acc[6][xi]);
      __m256 a7 = _mm256_load_ps(&acc[7][xi]);
      const float* wp = w_ob + static_cast<size_t>(ic0) * 8;
      for (int ic = ic0; ic < ic1; ++ic, wp += 8) {
        const __m256 v = _mm256_loadu_ps(in_rows[ic] + xs + xi);
        a0 = _mm256_add_ps(a0, _mm256_mul_ps(_mm256_set1_ps(wp[0]), v));
        a1 = _mm256_add_ps(a1, _mm256_mul_ps(_mm256_set1_ps(wp[1]), v));
        a2 = _mm256_add_ps(a2, _mm256_mul_ps(_mm256_set1_ps(wp[2]), v));
        a3 = _mm256_add_ps(a3, _mm256_mul_ps(_mm256_set1_ps(wp[3]), v));
        a4 = _mm256_add_ps(a4, _mm256_mul_ps(_mm256_set1_ps(wp[4]), v));
        a5 = _mm256_add_ps(a5, _mm256_mul_ps(_mm256_set1_ps(wp[5]), v));
        a6 = _mm256_add_ps(a6, _mm256_mul_ps(_mm256_set1_ps(wp[6]), v));
        a7 = _mm256_add_ps(a7, _mm256_mul_ps(_mm256_set1_ps(wp[7]), v));
      }
      _mm256_store_ps(&acc[0][xi], a0);
      _mm256_store_ps(&acc[1][xi], a1);
      _mm256_store_ps(&acc[2][xi], a2);
      _mm256_store_ps(&acc[3][xi], a3);
      _mm256_store_ps(&acc[4][xi], a4);
      _mm256_store_ps(&acc[5][xi], a5);
      _mm256_store_ps(&acc[6][xi], a6);
      _mm256_store_ps(&acc[7][xi], a7);
    }
    if (len8 < len) {
      const float* wp = w_ob + static_cast<size_t>(ic0) * 8;
      for (int ic = ic0; ic < ic1; ++ic, wp += 8) {
        const float* in = in_rows[ic] + xs;
        for (int xi = len8; xi < len; ++xi) {
          const float v = in[xi];
          for (int t = 0; t < rem; ++t) acc[t][xi] += wp[t] * v;
        }
      }
    }
  }
  for (int t = 0; t < rem; ++t) {
    activate_avx2(acc[t], len, act);
    std::memcpy(out_ptrs[t] + xs, acc[t], static_cast<size_t>(len) * sizeof(float));
  }
}

__attribute__((target("avx2"))) void gemm1x1_strip4_avx2(const float* const* in_rows, int cin, int xs, int len,
                                                         const float* w_ob, const float* bias4, float* out_ptrs[4],
                                                         int rem, Act act) {
  alignas(32) float acc[4][kStripW];
  for (int t = 0; t < rem; ++t) {
    const float b = bias4 ? bias4[t] : 0.0f;
    for (int i = 0; i < len; ++i) acc[t][i] = b;
  }
  const int len16 = len & ~15;
  const int len8 = len & ~7;
  for (int ic0 = 0; ic0 < cin; ic0 += kIcBlk) {
    const int ic1 = std::min(ic0 + kIcBlk, cin);
    for (int xi = 0; xi < len16; xi += 16) {
      __m256 a00 = _mm256_load_ps(&acc[0][xi]), a01 = _mm256_load_ps(&acc[0][xi + 8]);
      __m256 a10 = _mm256_load_ps(&acc[1][xi]), a11 = _mm256_load_ps(&acc[1][xi + 8]);
      __m256 a20 = _mm256_load_ps(&acc[2][xi]), a21 = _mm256_load_ps(&acc[2][xi + 8]);
      __m256 a30 = _mm256_load_ps(&acc[3][xi]), a31 = _mm256_load_ps(&acc[3][xi + 8]);
      const float* wp = w_ob + static_cast<size_t>(ic0) * 8;
      for (int ic = ic0; ic < ic1; ++ic, wp += 8) {
        const __m256 v0 = _mm256_loadu_ps(in_rows[ic] + xs + xi);
        const __m256 v1 = _mm256_loadu_ps(in_rows[ic] + xs + xi + 8);
        const __m256 w0 = _mm256_set1_ps(wp[0]);
        a00 = _mm256_add_ps(a00, _mm256_mul_ps(w0, v0));
        a01 = _mm256_add_ps(a01, _mm256_mul_ps(w0, v1));
        const __m256 w1 = _mm256_set1_ps(wp[1]);
        a10 = _mm256_add_ps(a10, _mm256_mul_ps(w1, v0));
        a11 = _mm256_add_ps(a11, _mm256_mul_ps(w1, v1));
        const __m256 w2 = _mm256_set1_ps(wp[2]);
        a20 = _mm256_add_ps(a20, _mm256_mul_ps(w2, v0));
        a21 = _mm256_add_ps(a21, _mm256_mul_ps(w2, v1));
        const __m256 w3 = _mm256_set1_ps(wp[3]);
        a30 = _mm256_add_ps(a30, _mm256_mul_ps(w3, v0));
        a31 = _mm256_add_ps(a31, _mm256_mul_ps(w3, v1));
      }
      _mm256_store_ps(&acc[0][xi], a00), _mm256_store_ps(&acc[0][xi + 8], a01);
      _mm256_store_ps(&acc[1][xi], a10), _mm256_store_ps(&acc[1][xi + 8], a11);
      _mm256_store_ps(&acc[2][xi], a20), _mm256_store_ps(&acc[2][xi + 8], a21);
      _mm256_store_ps(&acc[3][xi], a30), _mm256_store_ps(&acc[3][xi + 8], a31);
    }
    if (len8 > len16) {
      const int xi = len16;
      __m256 a0 = _mm256_load_ps(&acc[0][xi]), a1 = _mm256_load_ps(&acc[1][xi]);
      __m256 a2 = _mm256_load_ps(&acc[2][xi]), a3 = _mm256_load_ps(&acc[3][xi]);
      const float* wp = w_ob + static_cast<size_t>(ic0) * 8;
      for (int ic = ic0; ic < ic1; ++ic, wp += 8) {
        const __m256 v = _mm256_loadu_ps(in_rows[ic] + xs + xi);
        a0 = _mm256_add_ps(a0, _mm256_mul_ps(_mm256_set1_ps(wp[0]), v));
        a1 = _mm256_add_ps(a1, _mm256_mul_ps(_mm256_set1_ps(wp[1]), v));
        a2 = _mm256_add_ps(a2, _mm256_mul_ps(_mm256_set1_ps(wp[2]), v));
        a3 = _mm256_add_ps(a3, _mm256_mul_ps(_mm256_set1_ps(wp[3]), v));
      }
      _mm256_store_ps(&acc[0][xi], a0), _mm256_store_ps(&acc[1][xi], a1);
      _mm256_store_ps(&acc[2][xi], a2), _mm256_store_ps(&acc[3][xi], a3);
    }
    if (len8 < len) {
      const float* wp = w_ob + static_cast<size_t>(ic0) * 8;
      for (int ic = ic0; ic < ic1; ++ic, wp += 8) {
        const float* in = in_rows[ic] + xs;
        for (int xi = len8; xi < len; ++xi) {
          const float v = in[xi];
          for (int t = 0; t < rem; ++t) acc[t][xi] += wp[t] * v;
        }
      }
    }
  }
  for (int t = 0; t < rem; ++t) {
    activate_avx2(acc[t], len, act);
    std::memcpy(out_ptrs[t] + xs, acc[t], static_cast<size_t>(len) * sizeof(float));
  }
}

// KxK (K = 3 or 5) interior strip [xs, xs + len) where xs >= pad and xs + len <= w - pad.
// y_rows[ky] is the source row index in [0, h - 1], or -1 for out-of-bounds zero padding.
template <int K>
__attribute__((target("avx2"))) void conv_kxk_strip8_avx2(const float* x_data, size_t plane, int cin, int w,
                                                          const int y_rows[K], int xs, int len, const float* w_ob,
                                                          const float* bias8, float* out_ptrs[8], int rem, Act act) {
  constexpr int pad = K / 2;
  constexpr int kk = K * K;
  alignas(32) float acc[8][kStripW];
  for (int t = 0; t < rem; ++t) {
    const float b = bias8 ? bias8[t] : 0.0f;
    for (int i = 0; i < len; ++i) acc[t][i] = b;
  }
  const int len8 = len & ~7;
  for (int ic0 = 0; ic0 < cin; ic0 += kIcBlk) {
    const int ic1 = std::min(ic0 + kIcBlk, cin);
    for (int xi = 0; xi < len8; xi += 8) {
      __m256 a0 = _mm256_load_ps(&acc[0][xi]);
      __m256 a1 = _mm256_load_ps(&acc[1][xi]);
      __m256 a2 = _mm256_load_ps(&acc[2][xi]);
      __m256 a3 = _mm256_load_ps(&acc[3][xi]);
      __m256 a4 = _mm256_load_ps(&acc[4][xi]);
      __m256 a5 = _mm256_load_ps(&acc[5][xi]);
      __m256 a6 = _mm256_load_ps(&acc[6][xi]);
      __m256 a7 = _mm256_load_ps(&acc[7][xi]);
      const int base_x = xs + xi - pad;
      for (int ic = ic0; ic < ic1; ++ic) {
        const float* in_plane = x_data + static_cast<size_t>(ic) * plane;
        const float* wic = w_ob + static_cast<size_t>(ic) * kk * 8;
        for (int ky = 0; ky < K; ++ky) {
          const int sy = y_rows[ky];
          if (sy < 0) continue;
          const float* row = in_plane + static_cast<size_t>(sy) * w + base_x;
          const float* wp = wic + static_cast<size_t>(ky) * K * 8;
          for (int kx = 0; kx < K; ++kx, wp += 8) {
            const __m256 v = _mm256_loadu_ps(row + kx);
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(_mm256_set1_ps(wp[0]), v));
            a1 = _mm256_add_ps(a1, _mm256_mul_ps(_mm256_set1_ps(wp[1]), v));
            a2 = _mm256_add_ps(a2, _mm256_mul_ps(_mm256_set1_ps(wp[2]), v));
            a3 = _mm256_add_ps(a3, _mm256_mul_ps(_mm256_set1_ps(wp[3]), v));
            a4 = _mm256_add_ps(a4, _mm256_mul_ps(_mm256_set1_ps(wp[4]), v));
            a5 = _mm256_add_ps(a5, _mm256_mul_ps(_mm256_set1_ps(wp[5]), v));
            a6 = _mm256_add_ps(a6, _mm256_mul_ps(_mm256_set1_ps(wp[6]), v));
            a7 = _mm256_add_ps(a7, _mm256_mul_ps(_mm256_set1_ps(wp[7]), v));
          }
        }
      }
      _mm256_store_ps(&acc[0][xi], a0);
      _mm256_store_ps(&acc[1][xi], a1);
      _mm256_store_ps(&acc[2][xi], a2);
      _mm256_store_ps(&acc[3][xi], a3);
      _mm256_store_ps(&acc[4][xi], a4);
      _mm256_store_ps(&acc[5][xi], a5);
      _mm256_store_ps(&acc[6][xi], a6);
      _mm256_store_ps(&acc[7][xi], a7);
    }
    if (len8 < len) {
      for (int ic = ic0; ic < ic1; ++ic) {
        const float* in_plane = x_data + static_cast<size_t>(ic) * plane;
        const float* wic = w_ob + static_cast<size_t>(ic) * kk * 8;
        for (int ky = 0; ky < K; ++ky) {
          const int sy = y_rows[ky];
          if (sy < 0) continue;
          const float* row = in_plane + static_cast<size_t>(sy) * w + xs - pad;
          const float* wp = wic + static_cast<size_t>(ky) * K * 8;
          for (int kx = 0; kx < K; ++kx, wp += 8) {
            for (int xi = len8; xi < len; ++xi) {
              const float v = row[xi + kx];
              for (int t = 0; t < rem; ++t) acc[t][xi] += wp[t] * v;
            }
          }
        }
      }
    }
  }
  for (int t = 0; t < rem; ++t) {
    activate_avx2(acc[t], len, act);
    std::memcpy(out_ptrs[t] + xs, acc[t], static_cast<size_t>(len) * sizeof(float));
  }
}

template <int K>
__attribute__((target("avx2"))) void conv_kxk_strip4_avx2(const float* x_data, size_t plane, int cin, int w,
                                                          const int y_rows[K], int xs, int len, const float* w_ob,
                                                          const float* bias4, float* out_ptrs[4], int rem, Act act) {
  constexpr int pad = K / 2;
  constexpr int kk = K * K;
  alignas(32) float acc[4][kStripW];
  for (int t = 0; t < rem; ++t) {
    const float b = bias4 ? bias4[t] : 0.0f;
    for (int i = 0; i < len; ++i) acc[t][i] = b;
  }
  const int len16 = len & ~15;
  const int len8 = len & ~7;
  for (int ic0 = 0; ic0 < cin; ic0 += kIcBlk) {
    const int ic1 = std::min(ic0 + kIcBlk, cin);
    for (int xi = 0; xi < len16; xi += 16) {
      __m256 a00 = _mm256_load_ps(&acc[0][xi]), a01 = _mm256_load_ps(&acc[0][xi + 8]);
      __m256 a10 = _mm256_load_ps(&acc[1][xi]), a11 = _mm256_load_ps(&acc[1][xi + 8]);
      __m256 a20 = _mm256_load_ps(&acc[2][xi]), a21 = _mm256_load_ps(&acc[2][xi + 8]);
      __m256 a30 = _mm256_load_ps(&acc[3][xi]), a31 = _mm256_load_ps(&acc[3][xi + 8]);
      const int base_x = xs + xi - pad;
      for (int ic = ic0; ic < ic1; ++ic) {
        const float* in_plane = x_data + static_cast<size_t>(ic) * plane;
        const float* wic = w_ob + static_cast<size_t>(ic) * kk * 8;
        for (int ky = 0; ky < K; ++ky) {
          const int sy = y_rows[ky];
          if (sy < 0) continue;
          const float* row = in_plane + static_cast<size_t>(sy) * w + base_x;
          const float* wp = wic + static_cast<size_t>(ky) * K * 8;
          for (int kx = 0; kx < K; ++kx, wp += 8) {
            const __m256 v0 = _mm256_loadu_ps(row + kx);
            const __m256 v1 = _mm256_loadu_ps(row + kx + 8);
            const __m256 w0 = _mm256_set1_ps(wp[0]);
            a00 = _mm256_add_ps(a00, _mm256_mul_ps(w0, v0));
            a01 = _mm256_add_ps(a01, _mm256_mul_ps(w0, v1));
            const __m256 w1 = _mm256_set1_ps(wp[1]);
            a10 = _mm256_add_ps(a10, _mm256_mul_ps(w1, v0));
            a11 = _mm256_add_ps(a11, _mm256_mul_ps(w1, v1));
            const __m256 w2 = _mm256_set1_ps(wp[2]);
            a20 = _mm256_add_ps(a20, _mm256_mul_ps(w2, v0));
            a21 = _mm256_add_ps(a21, _mm256_mul_ps(w2, v1));
            const __m256 w3 = _mm256_set1_ps(wp[3]);
            a30 = _mm256_add_ps(a30, _mm256_mul_ps(w3, v0));
            a31 = _mm256_add_ps(a31, _mm256_mul_ps(w3, v1));
          }
        }
      }
      _mm256_store_ps(&acc[0][xi], a00), _mm256_store_ps(&acc[0][xi + 8], a01);
      _mm256_store_ps(&acc[1][xi], a10), _mm256_store_ps(&acc[1][xi + 8], a11);
      _mm256_store_ps(&acc[2][xi], a20), _mm256_store_ps(&acc[2][xi + 8], a21);
      _mm256_store_ps(&acc[3][xi], a30), _mm256_store_ps(&acc[3][xi + 8], a31);
    }
    if (len8 > len16) {
      const int xi = len16;
      __m256 a0 = _mm256_load_ps(&acc[0][xi]), a1 = _mm256_load_ps(&acc[1][xi]);
      __m256 a2 = _mm256_load_ps(&acc[2][xi]), a3 = _mm256_load_ps(&acc[3][xi]);
      const int base_x = xs + xi - pad;
      for (int ic = ic0; ic < ic1; ++ic) {
        const float* in_plane = x_data + static_cast<size_t>(ic) * plane;
        const float* wic = w_ob + static_cast<size_t>(ic) * kk * 8;
        for (int ky = 0; ky < K; ++ky) {
          const int sy = y_rows[ky];
          if (sy < 0) continue;
          const float* row = in_plane + static_cast<size_t>(sy) * w + base_x;
          const float* wp = wic + static_cast<size_t>(ky) * K * 8;
          for (int kx = 0; kx < K; ++kx, wp += 8) {
            const __m256 v = _mm256_loadu_ps(row + kx);
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(_mm256_set1_ps(wp[0]), v));
            a1 = _mm256_add_ps(a1, _mm256_mul_ps(_mm256_set1_ps(wp[1]), v));
            a2 = _mm256_add_ps(a2, _mm256_mul_ps(_mm256_set1_ps(wp[2]), v));
            a3 = _mm256_add_ps(a3, _mm256_mul_ps(_mm256_set1_ps(wp[3]), v));
          }
        }
      }
      _mm256_store_ps(&acc[0][xi], a0), _mm256_store_ps(&acc[1][xi], a1);
      _mm256_store_ps(&acc[2][xi], a2), _mm256_store_ps(&acc[3][xi], a3);
    }
    if (len8 < len) {
      for (int ic = ic0; ic < ic1; ++ic) {
        const float* in_plane = x_data + static_cast<size_t>(ic) * plane;
        const float* wic = w_ob + static_cast<size_t>(ic) * kk * 8;
        for (int ky = 0; ky < K; ++ky) {
          const int sy = y_rows[ky];
          if (sy < 0) continue;
          const float* row = in_plane + static_cast<size_t>(sy) * w + xs - pad;
          const float* wp = wic + static_cast<size_t>(ky) * K * 8;
          for (int kx = 0; kx < K; ++kx, wp += 8) {
            for (int xi = len8; xi < len; ++xi) {
              const float v = row[xi + kx];
              for (int t = 0; t < rem; ++t) acc[t][xi] += wp[t] * v;
            }
          }
        }
      }
    }
  }
  for (int t = 0; t < rem; ++t) {
    activate_avx2(acc[t], len, act);
    std::memcpy(out_ptrs[t] + xs, acc[t], static_cast<size_t>(len) * sizeof(float));
  }
}

// Stride-2 3x3 interior strip [xs, xs + len) where 2*xs - 1 >= 0 and 2*(xs + len - 1) + 1 < w.
__attribute__((target("avx2"))) void conv3x3_s2_strip8_avx2(const float* x_data, size_t plane, int cin, int w,
                                                            const int y_rows[3], int xs, int len, const float* w_ob,
                                                            const float* bias8, float* out_ptrs[8], int rem, Act act) {
  alignas(32) float acc[8][kStripW];
  for (int t = 0; t < rem; ++t) {
    const float b = bias8 ? bias8[t] : 0.0f;
    for (int i = 0; i < len; ++i) acc[t][i] = b;
  }
  const int len8 = len & ~7;
  for (int ic0 = 0; ic0 < cin; ic0 += kIcBlk) {
    const int ic1 = std::min(ic0 + kIcBlk, cin);
    for (int xi = 0; xi < len8; xi += 8) {
      __m256 a0 = _mm256_load_ps(&acc[0][xi]);
      __m256 a1 = _mm256_load_ps(&acc[1][xi]);
      __m256 a2 = _mm256_load_ps(&acc[2][xi]);
      __m256 a3 = _mm256_load_ps(&acc[3][xi]);
      __m256 a4 = _mm256_load_ps(&acc[4][xi]);
      __m256 a5 = _mm256_load_ps(&acc[5][xi]);
      __m256 a6 = _mm256_load_ps(&acc[6][xi]);
      __m256 a7 = _mm256_load_ps(&acc[7][xi]);
      const int base_x = 2 * (xs + xi) - 1;
      for (int ic = ic0; ic < ic1; ++ic) {
        const float* in_plane = x_data + static_cast<size_t>(ic) * plane;
        const float* wic = w_ob + static_cast<size_t>(ic) * 9 * 8;
        for (int ky = 0; ky < 3; ++ky) {
          const int sy = y_rows[ky];
          if (sy < 0) continue;
          const float* row = in_plane + static_cast<size_t>(sy) * w + base_x;
          const __m256 p0 = _mm256_loadu_ps(row);
          const __m256 p1 = _mm256_loadu_ps(row + 8);
          const __m256 p2 = _mm256_loadu_ps(row + 2);
          const __m256 p3 = _mm256_loadu_ps(row + 10);
          // Even elements of [p0, p1] -> kx=0; odd elements -> kx=1; even elements of [p2, p3] -> kx=2.
          const __m256 v0 =
              _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(p0, p1, 0x88)), 0xD8));
          const __m256 v1 =
              _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(p0, p1, 0xDD)), 0xD8));
          const __m256 v2 =
              _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(p2, p3, 0x88)), 0xD8));
          const __m256 vs[3] = {v0, v1, v2};
          const float* wp = wic + static_cast<size_t>(ky) * 3 * 8;
          for (int kx = 0; kx < 3; ++kx, wp += 8) {
            const __m256 v = vs[kx];
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(_mm256_set1_ps(wp[0]), v));
            a1 = _mm256_add_ps(a1, _mm256_mul_ps(_mm256_set1_ps(wp[1]), v));
            a2 = _mm256_add_ps(a2, _mm256_mul_ps(_mm256_set1_ps(wp[2]), v));
            a3 = _mm256_add_ps(a3, _mm256_mul_ps(_mm256_set1_ps(wp[3]), v));
            a4 = _mm256_add_ps(a4, _mm256_mul_ps(_mm256_set1_ps(wp[4]), v));
            a5 = _mm256_add_ps(a5, _mm256_mul_ps(_mm256_set1_ps(wp[5]), v));
            a6 = _mm256_add_ps(a6, _mm256_mul_ps(_mm256_set1_ps(wp[6]), v));
            a7 = _mm256_add_ps(a7, _mm256_mul_ps(_mm256_set1_ps(wp[7]), v));
          }
        }
      }
      _mm256_store_ps(&acc[0][xi], a0);
      _mm256_store_ps(&acc[1][xi], a1);
      _mm256_store_ps(&acc[2][xi], a2);
      _mm256_store_ps(&acc[3][xi], a3);
      _mm256_store_ps(&acc[4][xi], a4);
      _mm256_store_ps(&acc[5][xi], a5);
      _mm256_store_ps(&acc[6][xi], a6);
      _mm256_store_ps(&acc[7][xi], a7);
    }
    if (len8 < len) {
      for (int ic = ic0; ic < ic1; ++ic) {
        const float* in_plane = x_data + static_cast<size_t>(ic) * plane;
        const float* wic = w_ob + static_cast<size_t>(ic) * 9 * 8;
        for (int ky = 0; ky < 3; ++ky) {
          const int sy = y_rows[ky];
          if (sy < 0) continue;
          const float* row = in_plane + static_cast<size_t>(sy) * w;
          const float* wp = wic + static_cast<size_t>(ky) * 3 * 8;
          for (int kx = 0; kx < 3; ++kx, wp += 8) {
            for (int xi = len8; xi < len; ++xi) {
              const float v = row[2 * (xs + xi) + kx - 1];
              for (int t = 0; t < rem; ++t) acc[t][xi] += wp[t] * v;
            }
          }
        }
      }
    }
  }
  for (int t = 0; t < rem; ++t) {
    activate_avx2(acc[t], len, act);
    std::memcpy(out_ptrs[t] + xs, acc[t], static_cast<size_t>(len) * sizeof(float));
  }
}

// AVX2 packed-input multi-block 3x3 strip: packs 16 input channels x 3 rows into L1 once,
// then reuses that L1 tile across up to 8 output blocks (64 output channels), eliminating DRAM
// re-reads and L1 dTLB thrashing on wide convolutions (e.g., 128->64, 64->32, 32->32, 64->64).
__attribute__((target("avx2"))) void conv3x3_strip_multiblock_avx2(
    const float* x_data, size_t plane, int cin, int cout, int w, const int y_rows[3], int xs, int len,
    const float* w_packed, const float* bias, float* const* out_row_ptrs, int ob0, int nblocks, Act act) {
  constexpr int kIcTile = 16;
  constexpr int kRowPitch = kStripW + 4;  // >= len + 2, multiple of 4
  alignas(32) float acc[8][8][kStripW];   // up to 8 blocks x 8 channels x 64 pixels = 16 KB
  alignas(32) float in_buf[kIcTile][3][kRowPitch];

  for (int b = 0; b < nblocks; ++b) {
    const int oc0 = (ob0 + b) * 8;
    const int rem = std::min(8, cout - oc0);
    for (int t = 0; t < rem; ++t) {
      const float bv = bias ? bias[oc0 + t] : 0.0f;
      for (int i = 0; i < len; ++i) acc[b][t][i] = bv;
    }
  }

  const int len8 = len & ~7;
  const int copy_n = len + 2;
  for (int ic0 = 0; ic0 < cin; ic0 += kIcTile) {
    const int ic_cnt = std::min(kIcTile, cin - ic0);
    // Cooperative L1 pack of [ic_cnt][3][len + 2]
    for (int ic = 0; ic < ic_cnt; ++ic) {
      const float* in_plane = x_data + static_cast<size_t>(ic0 + ic) * plane;
      for (int ky = 0; ky < 3; ++ky) {
        const int sy = y_rows[ky];
        if (sy >= 0)
          std::memcpy(in_buf[ic][ky], in_plane + static_cast<size_t>(sy) * w + xs - 1,
                      static_cast<size_t>(copy_n) * sizeof(float));
      }
    }

    for (int b = 0; b < nblocks; ++b) {
      const int oc0 = (ob0 + b) * 8;
      const int rem = std::min(8, cout - oc0);
      const float* w_ob = w_packed + (static_cast<size_t>(ob0 + b) * cin + ic0) * 9 * 8;
      for (int xi = 0; xi < len8; xi += 8) {
        __m256 a0 = _mm256_load_ps(&acc[b][0][xi]);
        __m256 a1 = _mm256_load_ps(&acc[b][1][xi]);
        __m256 a2 = _mm256_load_ps(&acc[b][2][xi]);
        __m256 a3 = _mm256_load_ps(&acc[b][3][xi]);
        __m256 a4 = _mm256_load_ps(&acc[b][4][xi]);
        __m256 a5 = _mm256_load_ps(&acc[b][5][xi]);
        __m256 a6 = _mm256_load_ps(&acc[b][6][xi]);
        __m256 a7 = _mm256_load_ps(&acc[b][7][xi]);
        const float* wic = w_ob;
        for (int ic = 0; ic < ic_cnt; ++ic, wic += 72) {
          for (int ky = 0; ky < 3; ++ky) {
            if (y_rows[ky] < 0) continue;
            const float* row = in_buf[ic][ky] + xi;
            const float* wp = wic + ky * 24;
            for (int kx = 0; kx < 3; ++kx, wp += 8) {
              const __m256 v = _mm256_loadu_ps(row + kx);
              a0 = _mm256_add_ps(a0, _mm256_mul_ps(_mm256_set1_ps(wp[0]), v));
              a1 = _mm256_add_ps(a1, _mm256_mul_ps(_mm256_set1_ps(wp[1]), v));
              a2 = _mm256_add_ps(a2, _mm256_mul_ps(_mm256_set1_ps(wp[2]), v));
              a3 = _mm256_add_ps(a3, _mm256_mul_ps(_mm256_set1_ps(wp[3]), v));
              a4 = _mm256_add_ps(a4, _mm256_mul_ps(_mm256_set1_ps(wp[4]), v));
              a5 = _mm256_add_ps(a5, _mm256_mul_ps(_mm256_set1_ps(wp[5]), v));
              a6 = _mm256_add_ps(a6, _mm256_mul_ps(_mm256_set1_ps(wp[6]), v));
              a7 = _mm256_add_ps(a7, _mm256_mul_ps(_mm256_set1_ps(wp[7]), v));
            }
          }
        }
        _mm256_store_ps(&acc[b][0][xi], a0);
        _mm256_store_ps(&acc[b][1][xi], a1);
        _mm256_store_ps(&acc[b][2][xi], a2);
        _mm256_store_ps(&acc[b][3][xi], a3);
        _mm256_store_ps(&acc[b][4][xi], a4);
        _mm256_store_ps(&acc[b][5][xi], a5);
        _mm256_store_ps(&acc[b][6][xi], a6);
        _mm256_store_ps(&acc[b][7][xi], a7);
      }
      if (len8 < len) {
        const float* wic = w_ob;
        for (int ic = 0; ic < ic_cnt; ++ic, wic += 72) {
          for (int ky = 0; ky < 3; ++ky) {
            if (y_rows[ky] < 0) continue;
            const float* row = in_buf[ic][ky];
            const float* wp = wic + ky * 24;
            for (int kx = 0; kx < 3; ++kx, wp += 8) {
              for (int xi = len8; xi < len; ++xi) {
                const float v = row[xi + kx];
                for (int t = 0; t < rem; ++t) acc[b][t][xi] += wp[t] * v;
              }
            }
          }
        }
      }
    }
  }

  for (int b = 0; b < nblocks; ++b) {
    const int oc0 = (ob0 + b) * 8;
    const int rem = std::min(8, cout - oc0);
    for (int t = 0; t < rem; ++t) {
      activate_avx2(acc[b][t], len, act);
      std::memcpy(out_row_ptrs[oc0 + t] + xs, acc[b][t], static_cast<size_t>(len) * sizeof(float));
    }
  }
}

// AVX2 matrix-vector multiply using packed weights [blocks][taps][8]: out[0..cout) = W * x + bias.
__attribute__((target("avx2"))) void matvec_packed8_avx2(const float* x, int taps, const float* w_packed,
                                                         const float* bias, int cout, float* out) {
  const int blocks = (cout + 7) / 8;
  for (int ob = 0; ob < blocks; ++ob) {
    const int oc0 = ob * 8, rem = std::min(8, cout - oc0);
    __m256 acc = _mm256_setzero_ps();
    const float* wp = w_packed + static_cast<size_t>(ob) * taps * 8;
    for (int t = 0; t < taps; ++t, wp += 8)
      acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(wp), _mm256_set1_ps(x[t])));
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, acc);
    for (int q = 0; q < rem; ++q) out[oc0 + q] = tmp[q] + (bias ? bias[oc0 + q] : 0.0f);
  }
}

// AVX2 descriptor aggregation: d[0..dim) += sum_{k=0..mc-1} feat_k * agg_w[k * dim .. (k+1)*dim),
// keeping chunks of 64 floats in 8 YMM registers across all k.
__attribute__((target("avx2"))) void aggregate_avx2(const float* feat_t, int M, int c, const float* agg_w, int dim,
                                                    float* d) {
  int j = 0;
  for (; j + 64 <= dim; j += 64) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps(), a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
    for (int m = 0; m < M; ++m) {
      for (int ch = 0; ch < c; ++ch) {
        const __m256 vf = _mm256_set1_ps(feat_t[static_cast<size_t>(ch) * M + m]);
        const float* wp = agg_w + (static_cast<size_t>(m) * c + ch) * dim + j;
        a0 = _mm256_add_ps(a0, _mm256_mul_ps(vf, _mm256_loadu_ps(wp)));
        a1 = _mm256_add_ps(a1, _mm256_mul_ps(vf, _mm256_loadu_ps(wp + 8)));
        a2 = _mm256_add_ps(a2, _mm256_mul_ps(vf, _mm256_loadu_ps(wp + 16)));
        a3 = _mm256_add_ps(a3, _mm256_mul_ps(vf, _mm256_loadu_ps(wp + 24)));
        a4 = _mm256_add_ps(a4, _mm256_mul_ps(vf, _mm256_loadu_ps(wp + 32)));
        a5 = _mm256_add_ps(a5, _mm256_mul_ps(vf, _mm256_loadu_ps(wp + 40)));
        a6 = _mm256_add_ps(a6, _mm256_mul_ps(vf, _mm256_loadu_ps(wp + 48)));
        a7 = _mm256_add_ps(a7, _mm256_mul_ps(vf, _mm256_loadu_ps(wp + 56)));
      }
    }
    _mm256_storeu_ps(d + j, a0);
    _mm256_storeu_ps(d + j + 8, a1);
    _mm256_storeu_ps(d + j + 16, a2);
    _mm256_storeu_ps(d + j + 24, a3);
    _mm256_storeu_ps(d + j + 32, a4);
    _mm256_storeu_ps(d + j + 40, a5);
    _mm256_storeu_ps(d + j + 48, a6);
    _mm256_storeu_ps(d + j + 56, a7);
  }
  for (; j < dim; ++j) {
    float acc = 0;
    for (int m = 0; m < M; ++m)
      for (int ch = 0; ch < c; ++ch)
        acc += feat_t[static_cast<size_t>(ch) * M + m] * agg_w[(static_cast<size_t>(m) * c + ch) * dim + j];
    d[j] = acc;
  }
}

// AVX2 axpy for descriptor aggregation (y[0..n) += a * x[0..n)).
__attribute__((target("avx2"))) void axpy_avx2(float a, const float* x, float* y, int n) {
  const __m256 va = _mm256_set1_ps(a);
  int i = 0;
  for (; i + 32 <= n; i += 32) {
    _mm256_storeu_ps(y + i, _mm256_add_ps(_mm256_loadu_ps(y + i), _mm256_mul_ps(va, _mm256_loadu_ps(x + i))));
    _mm256_storeu_ps(y + i + 8, _mm256_add_ps(_mm256_loadu_ps(y + i + 8), _mm256_mul_ps(va, _mm256_loadu_ps(x + i + 8))));
    _mm256_storeu_ps(y + i + 16, _mm256_add_ps(_mm256_loadu_ps(y + i + 16), _mm256_mul_ps(va, _mm256_loadu_ps(x + i + 16))));
    _mm256_storeu_ps(y + i + 24, _mm256_add_ps(_mm256_loadu_ps(y + i + 24), _mm256_mul_ps(va, _mm256_loadu_ps(x + i + 24))));
  }
  for (; i + 8 <= n; i += 8)
    _mm256_storeu_ps(y + i, _mm256_add_ps(_mm256_loadu_ps(y + i), _mm256_mul_ps(va, _mm256_loadu_ps(x + i))));
  for (; i < n; ++i) y[i] += a * x[i];
}
#endif

// Portable fallback blocked strip kernels (4-wide/8-wide unrolled for auto-vectorization on ARM/SSE/WASM).
void gemm1x1_strip_portable(const float* const* in_rows, int cin, int xs, int len, const float* w_ob,
                            const float* bias8, float* out_ptrs[8], int rem, Act act) {
  alignas(32) float acc[8][kStripW];
  for (int t = 0; t < rem; ++t) {
    const float b = bias8 ? bias8[t] : 0.0f;
    for (int i = 0; i < len; ++i) acc[t][i] = b;
  }
  for (int ic = 0; ic < cin; ++ic) {
    const float* in = in_rows[ic] + xs;
    const float* wp = w_ob + static_cast<size_t>(ic) * 8;
    for (int t = 0; t < rem; ++t) {
      const float wv = wp[t];
      float* a = acc[t];
      for (int i = 0; i < len; ++i) a[i] += wv * in[i];
    }
  }
  for (int t = 0; t < rem; ++t) {
    activate_scalar(acc[t], len, act);
    std::memcpy(out_ptrs[t] + xs, acc[t], static_cast<size_t>(len) * sizeof(float));
  }
}

template <int K>
void conv_kxk_strip_portable(const float* x_data, size_t plane, int cin, int w, const int y_rows[K], int xs, int len,
                             const float* w_ob, const float* bias8, float* out_ptrs[8], int rem, Act act) {
  constexpr int pad = K / 2;
  constexpr int kk = K * K;
  alignas(32) float acc[8][kStripW];
  for (int t = 0; t < rem; ++t) {
    const float b = bias8 ? bias8[t] : 0.0f;
    for (int i = 0; i < len; ++i) acc[t][i] = b;
  }
  for (int ic = 0; ic < cin; ++ic) {
    const float* in_plane = x_data + static_cast<size_t>(ic) * plane;
    const float* wic = w_ob + static_cast<size_t>(ic) * kk * 8;
    for (int ky = 0; ky < K; ++ky) {
      const int sy = y_rows[ky];
      if (sy < 0) continue;
      const float* row = in_plane + static_cast<size_t>(sy) * w + xs - pad;
      const float* wp = wic + static_cast<size_t>(ky) * K * 8;
      for (int kx = 0; kx < K; ++kx, wp += 8) {
        const float* in = row + kx;
        for (int t = 0; t < rem; ++t) {
          const float wv = wp[t];
          float* a = acc[t];
          for (int i = 0; i < len; ++i) a[i] += wv * in[i];
        }
      }
    }
  }
  for (int t = 0; t < rem; ++t) {
    activate_scalar(acc[t], len, act);
    std::memcpy(out_ptrs[t] + xs, acc[t], static_cast<size_t>(len) * sizeof(float));
  }
}

// Single border pixel for KxK (zero-pad or reflect).
template <int K, bool Reflect>
inline void conv_kxk_pixel(const float* x_data, size_t plane, int cin, int w, const int y_rows[K], int x,
                           const float* w_ob, const float* bias8, float* out_ptrs[8], int rem, Act act) {
  constexpr int pad = K / 2;
  constexpr int kk = K * K;
  float acc[8];
  for (int t = 0; t < rem; ++t) acc[t] = bias8 ? bias8[t] : 0.0f;
  int sx_lut[K];
  for (int kx = 0; kx < K; ++kx) {
    int sx = x + kx - pad;
    if constexpr (Reflect) sx_lut[kx] = mirror(sx, w);
    else sx_lut[kx] = (sx >= 0 && sx < w) ? sx : -1;
  }
  for (int ic = 0; ic < cin; ++ic) {
    const float* in_plane = x_data + static_cast<size_t>(ic) * plane;
    const float* wic = w_ob + static_cast<size_t>(ic) * kk * 8;
    for (int ky = 0; ky < K; ++ky) {
      const int sy = y_rows[ky];
      if (sy < 0) continue;
      const float* row = in_plane + static_cast<size_t>(sy) * w;
      const float* wp = wic + static_cast<size_t>(ky) * K * 8;
      for (int kx = 0; kx < K; ++kx, wp += 8) {
        const int sx = sx_lut[kx];
        if (sx < 0) continue;
        const float v = row[sx];
        for (int t = 0; t < rem; ++t) acc[t] += wp[t] * v;
      }
    }
  }
  activate_scalar(acc, rem, act);
  for (int t = 0; t < rem; ++t) out_ptrs[t][x] = acc[t];
}

inline void axpy(float a, const float* x, float* y, int n) {
#if JKP_CPU_AVX2
  if (cpu_has_avx2()) {
    axpy_avx2(a, x, y, n);
    return;
  }
#endif
  axpy_scalar(a, x, y, n);
}

// Parallel (2r+1)x(2r+1) max filter, window clipped at borders.
void max_filter(ThreadPool& pool, const float* src, float* tmp, float* dst, int w, int h, int r) {
  // Horizontal pass
  pool.parallel_for(h, [&](int y0, int y1) {
    for (int y = y0; y < y1; ++y) {
      const float* s = src + static_cast<size_t>(y) * w;
      float* d = tmp + static_cast<size_t>(y) * w;
      const int x_mid0 = std::min(r, w);
      const int x_mid1 = std::max(x_mid0, w - r);
      for (int x = 0; x < x_mid0; ++x) {
        float m = s[x];
        for (int k = std::max(0, x - r); k <= std::min(w - 1, x + r); ++k) m = std::max(m, s[k]);
        d[x] = m;
      }
      for (int x = x_mid0; x < x_mid1; ++x) {
        float m = s[x - r];
        for (int k = -r + 1; k <= r; ++k) m = std::max(m, s[x + k]);
        d[x] = m;
      }
      for (int x = x_mid1; x < w; ++x) {
        float m = s[x];
        for (int k = std::max(0, x - r); k <= std::min(w - 1, x + r); ++k) m = std::max(m, s[k]);
        d[x] = m;
      }
    }
  });
  // Vertical pass
  pool.parallel_for(h, [&](int y0, int y1) {
    for (int y = y0; y < y1; ++y) {
      float* d = dst + static_cast<size_t>(y) * w;
      const int k0 = std::max(0, y - r), k1 = std::min(h - 1, y + r);
      std::memcpy(d, tmp + static_cast<size_t>(k0) * w, static_cast<size_t>(w) * sizeof(float));
      for (int k = k0 + 1; k <= k1; ++k) {
        const float* row = tmp + static_cast<size_t>(k) * w;
        for (int x = 0; x < w; ++x) d[x] = std::max(d[x], row[x]);
      }
    }
  });
}

// ---------------------------------------------------------------------------------------------
// CpuOps implementation
// ---------------------------------------------------------------------------------------------

class CpuOps : public Ops {
 public:
  explicit CpuOps(int num_threads)
      : tp_(std::make_shared<ThreadPool>(
            num_threads > 0 ? num_threads : std::max(1, static_cast<int>(std::thread::hardware_concurrency())))),
        pool_(std::make_shared<CpuPool>()) {}

  ~CpuOps() override { prof_.report(); }

  TensorPtr image(const uint8_t* data, int width, int height, int stride, int channels) override {
    ++prof_.frames;
    ProfileScope ps(prof_, "image %dx%d", width, height);
    if (channels != 1 && channels != 3 && channels != 4) throw std::runtime_error("unsupported pixel format");
    if (stride == 0) stride = width * channels;
    CpuPtr out = make(3, height, width);
    const float inv255 = 1.0f / 255.0f;
    tp_->parallel_for(height, [&](int y0, int y1) {
      float* o0 = out->plane(0);
      float* o1 = out->plane(1);
      float* o2 = out->plane(2);
      if (channels == 3) {
        for (int y = y0; y < y1; ++y) {
          const uint8_t* row = data + static_cast<size_t>(y) * stride;
          float* r0 = o0 + static_cast<size_t>(y) * width;
          float* r1 = o1 + static_cast<size_t>(y) * width;
          float* r2 = o2 + static_cast<size_t>(y) * width;
          for (int x = 0; x < width; ++x) {
            r0[x] = static_cast<float>(row[3 * x]) / 255.0f;
            r1[x] = static_cast<float>(row[3 * x + 1]) / 255.0f;
            r2[x] = static_cast<float>(row[3 * x + 2]) / 255.0f;
          }
        }
      } else if (channels == 4) {
        for (int y = y0; y < y1; ++y) {
          const uint8_t* row = data + static_cast<size_t>(y) * stride;
          float* r0 = o0 + static_cast<size_t>(y) * width;
          float* r1 = o1 + static_cast<size_t>(y) * width;
          float* r2 = o2 + static_cast<size_t>(y) * width;
          for (int x = 0; x < width; ++x) {
            r0[x] = static_cast<float>(row[4 * x]) / 255.0f;
            r1[x] = static_cast<float>(row[4 * x + 1]) / 255.0f;
            r2[x] = static_cast<float>(row[4 * x + 2]) / 255.0f;
          }
        }
      } else {
        (void)inv255;
        for (int y = y0; y < y1; ++y) {
          const uint8_t* row = data + static_cast<size_t>(y) * stride;
          float* r0 = o0 + static_cast<size_t>(y) * width;
          float* r1 = o1 + static_cast<size_t>(y) * width;
          float* r2 = o2 + static_cast<size_t>(y) * width;
          for (int x = 0; x < width; ++x) {
            float v = static_cast<float>(row[x]) / 255.0f;
            r0[x] = r1[x] = r2[x] = v;
          }
        }
      }
    });
    return out;
  }

  TensorPtr pad_replicate(const TensorPtr& xp, int left, int right, int top, int bottom) override {
    const CpuTensor& x = cpu(xp);
    if (left == 0 && right == 0 && top == 0 && bottom == 0) return xp;
    ProfileScope ps(prof_, "pad_replicate c%d %dx%d", x.c, x.w + left + right, x.h + top + bottom);
    CpuPtr out = make(x.c, x.h + top + bottom, x.w + left + right);
    tp_->parallel_for(out->h, [&](int y0, int y1) {
      for (int c = 0; c < x.c; ++c) {
        const float* xp_c = x.plane(c);
        float* op_c = out->plane(c);
        for (int y = y0; y < y1; ++y) {
          const float* src = xp_c + static_cast<size_t>(std::clamp(y - top, 0, x.h - 1)) * x.w;
          float* dst = op_c + static_cast<size_t>(y) * out->w;
          for (int i = 0; i < left; ++i) dst[i] = src[0];
          std::memcpy(dst + left, src, static_cast<size_t>(x.w) * sizeof(float));
          for (int i = 0; i < right; ++i) dst[left + x.w + i] = src[x.w - 1];
        }
      }
    });
    return out;
  }

  TensorPtr crop(const TensorPtr& xp, int left, int top, int width, int height) override {
    const CpuTensor& x = cpu(xp);
    if (left == 0 && top == 0 && width == x.w && height == x.h) return xp;
    ProfileScope ps(prof_, "crop c%d %dx%d", x.c, width, height);
    CpuPtr out = make(x.c, height, width);
    tp_->parallel_for(height, [&](int y0, int y1) {
      for (int c = 0; c < x.c; ++c) {
        const float* src = x.plane(c);
        float* dst = out->plane(c);
        for (int y = y0; y < y1; ++y)
          std::memcpy(dst + static_cast<size_t>(y) * width,
                      src + static_cast<size_t>(y + top) * x.w + left, static_cast<size_t>(width) * sizeof(float));
      }
    });
    return out;
  }

  TensorPtr conv2d(const TensorPtr& xp, const Param& weight, const Param* bias, Act act) override {
    const CpuTensor& x = cpu(xp);
    const int cout = weight.shape[0], cin = weight.shape[1], k = weight.shape[2];
    if (cin != x.c || weight.shape[3] != k || k % 2 == 0) throw std::runtime_error("conv2d: shape mismatch");
    if (k == 1 && x.pyramid && !x.pyramid->normalized) {
      ProfileScope ps(prof_, "conv1x1 %3d->%-3d %4dx%-4d pyramid", cin, cout, x.w, x.h);
      return conv1x1_pyramid(x, weight, bias, act);
    }
    ProfileScope ps(prof_, "conv%dx%d %3d->%-3d %4dx%-4d", k, k, cin, cout, x.w, x.h);
    return conv2d_impl<false>(x, weight, bias, act);
  }

  TensorPtr conv2d_reflect(const TensorPtr& xp, const Param& weight, const Param* bias, Act act) override {
    const CpuTensor& x = cpu(xp);
    const int cout = weight.shape[0], cin = weight.shape[1], k = weight.shape[2], p = k / 2;
    if (cin != x.c || weight.shape[3] != k || k % 2 == 0) throw std::runtime_error("conv2d_reflect: shape mismatch");
    if (p >= x.h || p >= x.w) throw std::runtime_error("conv2d_reflect: padding does not fit the tensor");
    ProfileScope ps(prof_, "conv%dx%d_ref %3d->%-3d %4dx%-4d", k, k, cin, cout, x.w, x.h);
    return conv2d_impl<true>(x, weight, bias, act);
  }

  TensorPtr deform_conv2d(const TensorPtr& xp, const Param& offset_weight, const Param& offset_bias,
                          const Param& weight, const Param& bias, Act act) override {
    const CpuTensor& x = cpu(xp);
    const int cout = weight.shape[0], cin = weight.shape[1], h = x.h, w = x.w;
    if (cin != x.c || weight.shape[2] != 3 || weight.shape[3] != 3 || offset_weight.shape[0] != 18)
      throw std::runtime_error("deform_conv2d: shape mismatch");
    TensorPtr offset_t = conv2d(xp, offset_weight, &offset_bias, Act::None);
    ProfileScope ps(prof_, "deform %3d->%-3d %4dx%-4d", cin, cout, w, h);
    const CpuTensor& off = cpu(offset_t);
    const float max_offset = static_cast<float>(std::max(h, w)) / 4.0f;
    CpuPtr out = make(cout, h, w);
    const float* w_packed = pack_weight(weight);
    const int taps = cin * 9;
    const int blocks = (cout + 7) / 8;
    const bool avx2 = cpu_has_avx2();
    (void)avx2;

    tp_->parallel_for(h, [&](int y_begin, int y_end) {
      std::vector<float> col(static_cast<size_t>(taps) * w);
      std::vector<const float*> col_rows(static_cast<size_t>(taps));
      for (int j = 0; j < taps; ++j) col_rows[j] = col.data() + static_cast<size_t>(j) * w;
      std::vector<int> bi0(w), bi1(w), bi2(w), bi3(w);
      std::vector<float> bw0(w), bw1(w), bw2(w), bw3(w);

      for (int y = y_begin; y < y_end; ++y) {
        // Sample all 9 taps: compute bilinear indices per tap across the row, then stream each channel plane.
        for (int k = 0; k < 9; ++k) {
          const float* off_y = off.plane(2 * k) + static_cast<size_t>(y) * w;
          const float* off_x = off.plane(2 * k + 1) + static_cast<size_t>(y) * w;
          const float base_y = static_cast<float>(y - 1 + k / 3);
          const int dk_x = k % 3 - 1;
          for (int xo = 0; xo < w; ++xo) {
            const float py = base_y + std::clamp(off_y[xo], -max_offset, max_offset);
            const float px = static_cast<float>(xo + dk_x) + std::clamp(off_x[xo], -max_offset, max_offset);
            int idx[4] = {0, 0, 0, 0};
            float wt[4] = {0, 0, 0, 0};
            if (py > -1.0f && py < h && px > -1.0f && px < w) bilinear_setup(px, py, w, h, idx, wt);
            bi0[xo] = idx[0], bi1[xo] = idx[1], bi2[xo] = idx[2], bi3[xo] = idx[3];
            bw0[xo] = wt[0], bw1[xo] = wt[1], bw2[xo] = wt[2], bw3[xo] = wt[3];
          }
          for (int ic = 0; ic < cin; ++ic) {
            const float* plane = x.plane(ic);
            float* dst = col.data() + (static_cast<size_t>(ic) * 9 + k) * w;
            for (int xo = 0; xo < w; ++xo) {
              dst[xo] = bw0[xo] * plane[bi0[xo]] + bw1[xo] * plane[bi1[xo]] +
                        bw2[xo] * plane[bi2[xo]] + bw3[xo] * plane[bi3[xo]];
            }
          }
        }
        // Blocked 1x1 GEMM over col[taps][w].
        for (int ob = 0; ob < blocks; ++ob) {
          const int oc0 = ob * 8, rem = std::min(8, cout - oc0);
          float* out_ptrs[8];
          for (int t = 0; t < rem; ++t) out_ptrs[t] = out->plane(oc0 + t) + static_cast<size_t>(y) * w;
          const float* w_ob = w_packed + static_cast<size_t>(ob) * taps * 8;
          const float* b_ob = bias.data + oc0;
          for (int xs = 0; xs < w; xs += kStripW) {
            const int len = std::min(kStripW, w - xs);
#if JKP_CPU_AVX2
            if (avx2) {
              if (rem > 4) gemm1x1_strip8_avx2(col_rows.data(), taps, xs, len, w_ob, b_ob, out_ptrs, rem, act);
              else gemm1x1_strip4_avx2(col_rows.data(), taps, xs, len, w_ob, b_ob, out_ptrs, rem, act);
            } else
#endif
            {
              gemm1x1_strip_portable(col_rows.data(), taps, xs, len, w_ob, b_ob, out_ptrs, rem, act);
            }
          }
        }
      }
    });
    return out;
  }

  TensorPtr add(const TensorPtr& ap, const TensorPtr& bp, Act act) override {
    const CpuTensor &a = cpu(ap), &b = cpu(bp);
    if (a.n != b.n) throw std::runtime_error("add: shape mismatch");
    ProfileScope ps(prof_, "add c%d %dx%d", a.c, a.w, a.h);
    CpuPtr out = make(a.c, a.h, a.w);
    const float *ad = a.data(), *bd = b.data();
    float* od = out->data();
    const size_t plane = static_cast<size_t>(a.h) * a.w;
    tp_->parallel_for(a.c, [&](int c0, int c1) {
      const size_t begin = static_cast<size_t>(c0) * plane, end = static_cast<size_t>(c1) * plane;
      for (size_t i = begin; i < end; ++i) od[i] = ad[i] + bd[i];
      activate(od + begin, static_cast<int>(end - begin), act);
    });
    return out;
  }

  TensorPtr avg_pool(const TensorPtr& xp, int k) override {
    const CpuTensor& x = cpu(xp);
    ProfileScope ps(prof_, "avg_pool%d c%d %dx%d", k, x.c, x.w, x.h);
    CpuPtr out = make(x.c, x.h / k, x.w / k);
    const float area = static_cast<float>(k * k);
    const int oh = out->h, ow = out->w;
    tp_->parallel_for(x.c * oh, [&](int t0, int t1) {
      for (int t = t0; t < t1; ++t) {
        const int c = t / oh, y = t % oh;
        const float* in_c = x.plane(c);
        float* o = out->plane(c) + static_cast<size_t>(y) * ow;
        if (k == 2) {
          const float* r0 = in_c + static_cast<size_t>(2 * y) * x.w;
          const float* r1 = r0 + x.w;
          for (int xo = 0; xo < ow; ++xo)
            o[xo] = ((r0[2 * xo] + r0[2 * xo + 1]) + (r1[2 * xo] + r1[2 * xo + 1])) / 4.0f;
        } else {
          for (int xo = 0; xo < ow; ++xo) {
            float sum = 0;
            for (int j = 0; j < k; ++j) {
              const float* r = in_c + static_cast<size_t>(y * k + j) * x.w + xo * k;
              for (int i = 0; i < k; ++i) sum += r[i];
            }
            o[xo] = sum / area;
          }
        }
      }
    });
    return out;
  }

  TensorPtr upsample(const TensorPtr& xp, int scale) override {
    const CpuTensor& x = cpu(xp);
    const int oh = x.h * scale, ow = x.w * scale;
    ProfileScope ps(prof_, "upsample%d c%d -> %dx%d", scale, x.c, ow, oh);
    CpuPtr out = make(x.c, oh, ow);
    upsample_into(*tp_, x, scale, out->data());
    return out;
  }

  TensorPtr concat(const std::vector<TensorPtr>& xs) override {
    int c = 0;
    for (const auto& t : xs) {
      if (t->h != xs[0]->h || t->w != xs[0]->w) throw std::runtime_error("concat: shape mismatch");
      c += t->c;
    }
    ProfileScope ps(prof_, "concat c%d %dx%d", c, xs[0]->w, xs[0]->h);
    CpuPtr out = make(c, xs[0]->h, xs[0]->w);
    size_t pos = 0;
    for (const auto& t : xs) {
      const CpuTensor& x = cpu(t);
      std::memcpy(out->data() + pos, x.data(), x.n * sizeof(float));
      pos += x.n;
    }
    return out;
  }

  TensorPtr upsample_concat(const std::vector<TensorPtr>& xs, const std::vector<int>& scales) override {
    if (xs.empty() || xs.size() != scales.size()) throw std::runtime_error("upsample_concat: bad arguments");
    if (xs.size() > 4) return Ops::upsample_concat(xs, scales);
    auto p = std::make_shared<CpuPyramid>();
    p->tp = tp_;
    p->height = xs[0]->h * scales[0], p->width = xs[0]->w * scales[0];
    p->store = &CpuOps::store_pyramid;
    int c = 0;
    for (size_t i = 0; i < xs.size(); ++i) {
      if (xs[i]->h * scales[i] != p->height || xs[i]->w * scales[i] != p->width)
        throw std::runtime_error("concat: shape mismatch");
      c += xs[i]->c;
      p->parts.push_back(std::static_pointer_cast<CpuTensor>(xs[i]));
      p->scales.push_back(scales[i]);
    }
    return std::make_shared<CpuTensor>(pool_, c, p->height, p->width, p);
  }

  TensorPtr l2_normalize(const TensorPtr& xp) override { return l2_normalize_crop(xp, 0, 0, xp->w, xp->h); }

  TensorPtr l2_normalize_crop(const TensorPtr& xp, int left, int top, int width, int height) override {
    const CpuTensor& x = cpu(xp);
    if (x.pyramid && !x.pyramid->normalized) {
      auto p = std::make_shared<CpuPyramid>(*x.pyramid);
      p->normalized = true, p->left = left, p->top = top;
      return std::make_shared<CpuTensor>(pool_, x.c, height, width, p);
    }
    ProfileScope ps(prof_, "l2_normalize_crop c%d %dx%d", x.c, width, height);
    CpuPtr out = make(x.c, height, width);
    l2_normalize_crop_into(*tp_, x.data(), x.c, x.h, x.w, left, top, width, height, out->data());
    return out;
  }

  void detect(const TensorPtr& score_map, const DetectParams& params, Keypoints* out) override {
    const CpuTensor& sm = cpu(score_map);
    const int w = sm.w, h = sm.h, n = w * h, radius = 2;
    ProfileScope ps(prof_, "detect %dx%d", w, h);
    const float* s = sm.data();

    // Non-maximum suppression (simple_nms from SuperGlue, two refinement rounds).
    std::vector<float> pooled(n), tmp(n), scratch(n), nms(n);
    std::vector<uint8_t> is_max(n), suppressed(n);
    max_filter(*tp_, s, scratch.data(), pooled.data(), w, h, radius);
    tp_->parallel_for(h, [&](int y0, int y1) {
      for (int i = y0 * w; i < y1 * w; ++i) is_max[i] = s[i] == pooled[i];
    });
    for (int round = 0; round < 2; ++round) {
      tp_->parallel_for(h, [&](int y0, int y1) {
        for (int i = y0 * w; i < y1 * w; ++i) tmp[i] = is_max[i] ? 1.0f : 0.0f;
      });
      max_filter(*tp_, tmp.data(), scratch.data(), pooled.data(), w, h, radius);
      tp_->parallel_for(h, [&](int y0, int y1) {
        for (int i = y0 * w; i < y1 * w; ++i) {
          suppressed[i] = pooled[i] > 0;
          tmp[i] = suppressed[i] ? 0.0f : s[i];
        }
      });
      max_filter(*tp_, tmp.data(), scratch.data(), pooled.data(), w, h, radius);
      tp_->parallel_for(h, [&](int y0, int y1) {
        for (int i = y0 * w; i < y1 * w; ++i) is_max[i] = is_max[i] || (tmp[i] == pooled[i] && !suppressed[i]);
      });
    }
    tp_->parallel_for(h, [&](int y0, int y1) {
      for (int y = y0; y < y1; ++y) {
        const bool by = y < radius || y >= h - radius;
        float* nr = nms.data() + static_cast<size_t>(y) * w;
        if (by) {
          std::fill(nr, nr + w, 0.0f);
        } else {
          for (int x = 0; x < radius && x < w; ++x) nr[x] = 0.0f;
          for (int x = radius; x < w - radius; ++x) nr[x] = is_max[y * w + x] ? s[y * w + x] : 0.0f;
          for (int x = std::max(radius, w - radius); x < w; ++x) nr[x] = 0.0f;
        }
      }
    });

    // Selection: collect only non-zero maxima before sorting (50-100x fewer elements).
    std::vector<int> idx;
    if (params.top_k > 0) {
      const int k = std::min(params.top_k, n);
      idx.reserve(static_cast<size_t>(std::min(n, std::max(k * 4, 4096))));
      for (int i = 0; i < n; ++i)
        if (nms[i] > 0.0f) idx.push_back(i);
      const int nz = static_cast<int>(idx.size());
      if (nz >= k) {
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                          [&](int a, int b) { return nms[a] != nms[b] ? nms[a] > nms[b] : a < b; });
        idx.resize(k);
      } else {
        std::sort(idx.begin(), idx.end(),
                  [&](int a, int b) { return nms[a] != nms[b] ? nms[a] > nms[b] : a < b; });
        for (int i = 0; i < n && static_cast<int>(idx.size()) < k; ++i)
          if (!(nms[i] > 0.0f)) idx.push_back(i);
      }
    } else {
      auto select = [&](float th) {
        idx.clear();
        for (int i = 0; i < n; ++i)
          if (nms[i] > th) idx.push_back(i);
      };
      if (params.scores_th > 0) select(params.scores_th);
      if (idx.empty()) {
        float sum = 0;
        for (int i = 0; i < n; ++i) sum += s[i];
        select(sum / static_cast<float>(n));
      }
      if (static_cast<int>(idx.size()) > params.n_limit) {
        std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return s[a] > s[b]; });
        idx.resize(std::max(0, params.n_limit));
      }
    }

    // Soft-argmax refinement in a 5x5 window (temperature 0.1).
    const float temperature = 0.1f;
    const float wh[2] = {static_cast<float>(w - 1), static_cast<float>(h - 1)};
    out->xy_norm.resize(2 * idx.size());
    out->score.resize(idx.size());
    tp_->parallel_for(static_cast<int>(idx.size()), [&](int begin, int end) {
      for (int i = begin; i < end; ++i) {
        const int x = idx[i] % w, y = idx[i] / w;
        float patch[25], max_v = -INFINITY;
        for (int dy = -radius; dy <= radius; ++dy)
          for (int dx = -radius; dx <= radius; ++dx) {
            int px = x + dx, py = y + dy;
            float v = (px >= 0 && px < w && py >= 0 && py < h) ? s[py * w + px] : 0.0f;
            patch[(dy + radius) * 5 + dx + radius] = v;
            max_v = std::max(max_v, v);
          }
        float sum = 0, sx = 0, sy = 0;
        for (int j = 0; j < 25; ++j) {
          float e = std::exp((patch[j] - max_v) / temperature);
          sum += e;
          sx += e * static_cast<float>(j % 5 - radius);
          sy += e * static_cast<float>(j / 5 - radius);
        }
        const float xy[2] = {static_cast<float>(x) + sx / sum, static_cast<float>(y) + sy / sum};
        float* kn = &out->xy_norm[2 * static_cast<size_t>(i)];
        for (int a = 0; a < 2; ++a) kn[a] = xy[a] / wh[a] * 2.0f - 1.0f;

        float gx = ((kn[0] + 1.0f) / 2.0f) * wh[0], gy = ((kn[1] + 1.0f) / 2.0f) * wh[1];
        int bi[4];
        float bw[4];
        bilinear_setup(gx, gy, w, h, bi, bw);
        out->score[i] = bilinear_apply(s, bi, bw);
      }
    });
  }

  TensorPtr normalize(const TensorPtr& xp, const float* mean, const float* std) override {
    const CpuTensor& x = cpu(xp);
    ProfileScope ps(prof_, "normalize c%d %dx%d", x.c, x.w, x.h);
    CpuPtr out = make(x.c, x.h, x.w);
    const size_t plane = static_cast<size_t>(x.h) * x.w;
    tp_->parallel_for(x.h, [&](int y0, int y1) {
      for (int c = 0; c < x.c; ++c) {
        const float m = mean[c], s = std[c];
        const float* in = x.plane(c) + static_cast<size_t>(y0) * x.w;
        float* o = out->plane(c) + static_cast<size_t>(y0) * x.w;
        const size_t cnt = static_cast<size_t>(y1 - y0) * x.w;
        for (size_t i = 0; i < cnt; ++i) o[i] = (in[i] - m) / s;
      }
    });
    (void)plane;
    return out;
  }

  TensorPtr pad_reflect(const TensorPtr& xp, int p) override {
    const CpuTensor& x = cpu(xp);
    if (p < 0 || p >= x.h || p >= x.w) throw std::runtime_error("pad_reflect: padding does not fit the tensor");
    ProfileScope ps(prof_, "pad_reflect c%d %dx%d", x.c, x.w + 2 * p, x.h + 2 * p);
    CpuPtr out = make(x.c, x.h + 2 * p, x.w + 2 * p);
    tp_->parallel_for(out->h, [&](int y0, int y1) {
      for (int c = 0; c < x.c; ++c) {
        const float* in_c = x.plane(c);
        float* out_c = out->plane(c);
        for (int y = y0; y < y1; ++y) {
          const float* src = in_c + static_cast<size_t>(mirror(y - p, x.h)) * x.w;
          float* dst = out_c + static_cast<size_t>(y) * out->w;
          for (int i = 0; i < p; ++i) dst[i] = src[mirror(i - p, x.w)];
          std::memcpy(dst + p, src, static_cast<size_t>(x.w) * sizeof(float));
          for (int i = 0; i < p; ++i) dst[p + x.w + i] = src[mirror(x.w + i, x.w)];
        }
      }
    });
    return out;
  }

  void detect_raco(const TensorPtr& logits_p, const TensorPtr& ranker_map, const TensorPtr& cholesky_raw,
                   const RacoDetectParams& params, RacoKeypoints* out) override {
    const CpuTensor& lm = cpu(logits_p);
    const int w = lm.w, h = lm.h, n = w * h, k = params.window, r = k / 2;
    if (lm.c != 1 || k < 1 || k % 2 == 0 || k > 9) throw std::runtime_error("detect_raco: bad arguments");
    if ((ranker_map && ranker_map->c != 1) || (cholesky_raw && cholesky_raw->c != 3))
      throw std::runtime_error("detect_raco: bad arguments");
    for (const TensorPtr& t : {ranker_map, cholesky_raw})
      if (t && (t->w != w || t->h != h)) throw std::runtime_error("detect_raco: map size mismatch");
    ProfileScope ps(prof_, "detect_raco %dx%d", w, h);
    const float* logit = lm.data();

    // Probabilities: softmax over the whole image.
    std::vector<float> prob(n), pooled(n), scratch(n);
    float max_logit = logit[0];
    for (int i = 1; i < n; ++i) max_logit = std::max(max_logit, logit[i]);
    std::vector<double> row_sums(h, 0.0);
    tp_->parallel_for(h, [&](int y0, int y1) {
      for (int y = y0; y < y1; ++y) {
        double s = 0.0;
        const int base = y * w;
        for (int x = 0; x < w; ++x) {
          float e = std::exp(logit[base + x] - max_logit);
          prob[base + x] = e;
          s += e;
        }
        row_sums[y] = s;
      }
    });
    double sum = 0.0;
    for (int y = 0; y < h; ++y) sum += row_sums[y];
    const float total = static_cast<float>(sum);
    tp_->parallel_for(h, [&](int y0, int y1) {
      for (int i = y0 * w; i < y1 * w; ++i) prob[i] /= total;
    });

    max_filter(*tp_, prob.data(), scratch.data(), pooled.data(), w, h, r);
    std::vector<int> idx;
    idx.reserve(static_cast<size_t>(std::min(n, std::max(params.top_k * 4, 4096))));
    for (int i = 0; i < n; ++i)
      if (prob[i] == pooled[i] && prob[i] >= FLT_MIN) idx.push_back(i);
    if (!params.all) {
      int count = std::min(std::max(params.top_k, 0), static_cast<int>(idx.size()));
      std::partial_sort(idx.begin(), idx.begin() + count, idx.end(),
                        [&](int a, int b) { return prob[a] != prob[b] ? prob[a] > prob[b] : a < b; });
      idx.resize(count);
    }

    out->xy.resize(2 * idx.size());
    out->score.resize(idx.size());
    out->rank.resize(ranker_map ? idx.size() : 0);
    out->cholesky.resize(cholesky_raw ? 3 * idx.size() : 0);
    const float wh[2] = {static_cast<float>(w - 1), static_cast<float>(h - 1)};
    const float* ranker_d = ranker_map ? cpu(ranker_map).data() : nullptr;
    const CpuTensor* ch_t = cholesky_raw ? &cpu(cholesky_raw) : nullptr;
    tp_->parallel_for(static_cast<int>(idx.size()), [&](int begin, int end) {
      float patch[81];
      for (int i = begin; i < end; ++i) {
        const int x = idx[i] % w, y = idx[i] / w;
        float max_v = -INFINITY;
        for (int dy = -r; dy <= r; ++dy)
          for (int dx = -r; dx <= r; ++dx) {
            int px = x + dx, py = y + dy;
            float v = ((px >= 0 && px < w && py >= 0 && py < h) ? logit[py * w + px] : 0.0f) / params.temperature;
            patch[(dy + r) * k + dx + r] = v;
            max_v = std::max(max_v, v);
          }
        float psum = 0, sx = 0, sy = 0;
        for (int j = 0; j < k * k; ++j) psum += patch[j] = std::exp(patch[j] - max_v);
        for (int j = 0; j < k * k; ++j) {
          const float p = patch[j] / psum;
          sx += p * static_cast<float>(j % k - r);
          sy += p * static_cast<float>(j / k - r);
        }
        float* xy = &out->xy[2 * static_cast<size_t>(i)];
        xy[0] = static_cast<float>(x) + sx;
        xy[1] = static_cast<float>(y) + sy;

        float g[2];
        for (int a = 0; a < 2; ++a) {
          g[a] = wh[a] > 0 ? ((2.0f * xy[a] / wh[a] - 1.0f) + 1.0f) / 2.0f * wh[a] : 0.0f;
          g[a] = std::min(wh[a], std::max(g[a], 0.0f));
        }
        int bi[4];
        float bw[4];
        bilinear_setup(g[0], g[1], w, h, bi, bw);
        out->score[i] = bilinear_apply(prob.data(), bi, bw);
        if (ranker_d) out->rank[i] = bilinear_apply(ranker_d, bi, bw);
        if (ch_t) {
          for (int c = 0; c < 3; ++c) {
            const float* plane = ch_t->plane(c);
            float v[4];
            for (int j = 0; j < 4; ++j) v[j] = c == 1 ? plane[bi[j]] : softplus(plane[bi[j]]);
            out->cholesky[3 * static_cast<size_t>(i) + c] =
                bw[0] * v[0] + bw[1] * v[1] + bw[2] * v[2] + bw[3] * v[3];
          }
        }
      }
    });
  }

  TensorPtr resize(const TensorPtr& xp, int oh, int ow) override {
    const CpuTensor& x = cpu(xp);
    if (oh < 1 || ow < 1) throw std::runtime_error("resize: empty output");
    ProfileScope ps(prof_, "resize c%d %dx%d -> %dx%d", x.c, x.w, x.h, ow, oh);
    CpuPtr out = make(x.c, oh, ow);
    auto taps = [](int in, int outn, std::vector<int>& i0, std::vector<int>& i1, std::vector<float>& l1) {
      const float scale = static_cast<float>(in) / static_cast<float>(outn);
      i0.resize(outn), i1.resize(outn), l1.resize(outn);
      for (int d = 0; d < outn; ++d) {
        const float src = std::max(scale * (static_cast<float>(d) + 0.5f) - 0.5f, 0.0f);
        i0[d] = std::min(static_cast<int>(src), in - 1);
        i1[d] = i0[d] + (i0[d] < in - 1 ? 1 : 0);
        l1[d] = std::min(std::max(src - static_cast<float>(i0[d]), 0.0f), 1.0f);
      }
    };
    std::vector<int> x0, x1, y0, y1;
    std::vector<float> lx, ly;
    taps(x.w, ow, x0, x1, lx);
    taps(x.h, oh, y0, y1, ly);
    tp_->parallel_for(oh, [&](int y_begin, int y_end) {
      for (int c = 0; c < x.c; ++c) {
        const float* in_c = x.plane(c);
        float* out_c = out->plane(c);
        for (int y = y_begin; y < y_end; ++y) {
          const float* r0 = in_c + static_cast<size_t>(y0[y]) * x.w;
          const float* r1 = in_c + static_cast<size_t>(y1[y]) * x.w;
          float* o = out_c + static_cast<size_t>(y) * ow;
          const float h1 = ly[y], h0 = 1.0f - h1;
          for (int i = 0; i < ow; ++i) {
            const float w1 = lx[i], w0 = 1.0f - w1;
            o[i] = h0 * (w0 * r0[x0[i]] + w1 * r0[x1[i]]) + h1 * (w0 * r1[x0[i]] + w1 * r1[x1[i]]);
          }
        }
      }
    });
    return out;
  }

  TensorPtr gray_instance_norm(const TensorPtr& xp) override {
    const CpuTensor& x = cpu(xp);
    const int h = x.h, w = x.w;
    const size_t n = static_cast<size_t>(h) * w;
    ProfileScope ps(prof_, "gray_instance_norm %dx%d", w, h);
    CpuPtr out = make(1, h, w);
    float* od = out->data();
    const float inv_c = 1.0f / static_cast<float>(x.c);
    std::vector<double> row_sum(h, 0.0);
    tp_->parallel_for(h, [&](int y0, int y1) {
      for (int y = y0; y < y1; ++y) {
        const size_t base = static_cast<size_t>(y) * w;
        double s = 0.0;
        if (x.c == 3) {
          const float *p0 = x.plane(0) + base, *p1 = x.plane(1) + base, *p2 = x.plane(2) + base;
          for (int i = 0; i < w; ++i) {
            float g = ((p0[i] + p1[i]) + p2[i]) * inv_c;
            od[base + i] = g;
            s += g;
          }
        } else {
          for (int i = 0; i < w; ++i) {
            float sum = 0;
            for (int c = 0; c < x.c; ++c) sum += x.plane(c)[base + i];
            float g = sum * inv_c;
            od[base + i] = g;
            s += g;
          }
        }
        row_sum[y] = s;
      }
    });
    double sum = 0.0;
    for (int y = 0; y < h; ++y) sum += row_sum[y];
    const double mean = sum / static_cast<double>(n);
    std::vector<double> row_var(h, 0.0);
    tp_->parallel_for(h, [&](int y0, int y1) {
      for (int y = y0; y < y1; ++y) {
        const size_t base = static_cast<size_t>(y) * w;
        double v = 0.0;
        for (int i = 0; i < w; ++i) {
          double d = od[base + i] - mean;
          v += d * d;
        }
        row_var[y] = v;
      }
    });
    double var = 0.0;
    for (int y = 0; y < h; ++y) var += row_var[y];
    const double invstd = 1.0 / std::sqrt(var / static_cast<double>(n) + 1e-5);
    const float alpha = static_cast<float>(invstd), beta = static_cast<float>(-mean * invstd);
    tp_->parallel_for(h, [&](int y0, int y1) {
      const size_t b = static_cast<size_t>(y0) * w, e = static_cast<size_t>(y1) * w;
      for (size_t i = b; i < e; ++i) od[i] = od[i] * alpha + beta;
    });
    return out;
  }

  TensorPtr conv2d_stride2(const TensorPtr& xp, const Param& weight, const Param* bias, Act act) override {
    const CpuTensor& x = cpu(xp);
    const int cout = weight.shape[0], cin = weight.shape[1], k = weight.shape[2], pad = k / 2;
    if (cin != x.c || weight.shape[3] != k || k % 2 == 0) throw std::runtime_error("conv2d_stride2: shape mismatch");
    const int oh = (x.h + 1) / 2, ow = (x.w + 1) / 2;
    ProfileScope ps(prof_, "conv%dx%d/2 %3d->%-3d %4dx%-4d", k, k, cin, cout, x.w, x.h);
    CpuPtr out = make(cout, oh, ow);

    if (k == 3) {
      const float* w_packed = pack_weight(weight);
      const int blocks = (cout + 7) / 8;
      const size_t in_plane = static_cast<size_t>(x.h) * x.w;
      const float* x_data = x.data();
      const bool avx2 = cpu_has_avx2();
      (void)avx2;
      // Interior output x: 2*xo - 1 >= 0 (xo >= 1) and 2*xo + 1 < x.w (xo <= (x.w - 2) / 2).
      const int x_in0 = std::min(1, ow);
      const int x_in1 = std::max(x_in0, std::min(ow, x.w / 2));
      const bool split_blocks = oh < tp_->threads() * 2 && blocks > 1;
      const int total_tasks = split_blocks ? oh * blocks : oh;

      tp_->parallel_for(total_tasks, [&](int t0, int t1) {
        auto run_row_block = [&](int y, int ob) {
          const int oc0 = ob * 8, rem = std::min(8, cout - oc0);
          float* out_ptrs[8];
          for (int t = 0; t < rem; ++t) out_ptrs[t] = out->plane(oc0 + t) + static_cast<size_t>(y) * ow;
          const float* w_ob = w_packed + static_cast<size_t>(ob) * cin * 9 * 8;
          const float* b_ob = bias ? bias->data + oc0 : nullptr;
          int y_rows[3];
          for (int ky = 0; ky < 3; ++ky) {
            int sy = 2 * y + ky - 1;
            y_rows[ky] = (sy >= 0 && sy < x.h) ? sy : -1;
          }
          auto border_pixel = [&](int xo) {
            float acc[8];
            for (int t = 0; t < rem; ++t) acc[t] = b_ob ? b_ob[t] : 0.0f;
            int sx_lut[3];
            for (int kx = 0; kx < 3; ++kx) {
              int sx = 2 * xo + kx - 1;
              sx_lut[kx] = (sx >= 0 && sx < x.w) ? sx : -1;
            }
            for (int ic = 0; ic < cin; ++ic) {
              const float* ip = x_data + static_cast<size_t>(ic) * in_plane;
              const float* wic = w_ob + static_cast<size_t>(ic) * 9 * 8;
              for (int ky = 0; ky < 3; ++ky) {
                if (y_rows[ky] < 0) continue;
                const float* row = ip + static_cast<size_t>(y_rows[ky]) * x.w;
                const float* wp = wic + static_cast<size_t>(ky) * 3 * 8;
                for (int kx = 0; kx < 3; ++kx, wp += 8) {
                  if (sx_lut[kx] < 0) continue;
                  const float v = row[sx_lut[kx]];
                  for (int t = 0; t < rem; ++t) acc[t] += wp[t] * v;
                }
              }
            }
            activate_scalar(acc, rem, act);
            for (int t = 0; t < rem; ++t) out_ptrs[t][xo] = acc[t];
          };

          for (int xo = 0; xo < x_in0; ++xo) border_pixel(xo);
          for (int xs = x_in0; xs < x_in1; xs += kStripW) {
            const int len = std::min(kStripW, x_in1 - xs);
#if JKP_CPU_AVX2
            if (avx2) {
              conv3x3_s2_strip8_avx2(x_data, in_plane, cin, x.w, y_rows, xs, len, w_ob, b_ob, out_ptrs, rem, act);
            } else
#endif
            {
              for (int xo = xs; xo < xs + len; ++xo) border_pixel(xo);
            }
          }
          for (int xo = x_in1; xo < ow; ++xo) border_pixel(xo);
        };

        if (split_blocks) {
          for (int task = t0; task < t1; ++task) run_row_block(task / blocks, task % blocks);
        } else {
          for (int y = t0; y < t1; ++y)
            for (int ob = 0; ob < blocks; ++ob) run_row_block(y, ob);
        }
      });
      return out;
    }

    // Fallback for odd kernel sizes other than 3.
    tp_->parallel_for(oh, [&](int y_begin, int y_end) {
      for (int y = y_begin; y < y_end; ++y)
        for (int oc = 0; oc < cout; ++oc) {
          float* o = out->plane(oc) + static_cast<size_t>(y) * ow;
          std::fill(o, o + ow, bias ? bias->data[oc] : 0.0f);
          for (int ic = 0; ic < cin; ++ic) {
            const float* wk = weight.data + (static_cast<size_t>(oc) * cin + ic) * k * k;
            for (int ky = 0; ky < k; ++ky) {
              const int sy = 2 * y + ky - pad;
              if (sy < 0 || sy >= x.h) continue;
              const float* in = x.plane(ic) + static_cast<size_t>(sy) * x.w;
              for (int kx = 0; kx < k; ++kx) {
                const float wv = wk[ky * k + kx];
                for (int i = 0; i < ow; ++i) {
                  const int sx = 2 * i + kx - pad;
                  if (sx >= 0 && sx < x.w) o[i] += wv * in[sx];
                }
              }
            }
          }
          activate(o, ow, act);
        }
    });
    return out;
  }

  TensorPtr space_to_depth(const TensorPtr& xp, int b) override {
    const CpuTensor& x = cpu(xp);
    if (x.h % b || x.w % b) throw std::runtime_error("space_to_depth: size not a multiple of the block");
    const int oh = x.h / b, ow = x.w / b;
    ProfileScope ps(prof_, "space_to_depth %dx%d", x.w, x.h);
    CpuPtr out = make(x.c * b * b, oh, ow);
    tp_->parallel_for(x.c * b * b, [&](int ch0, int ch1) {
      for (int ch = ch0; ch < ch1; ++ch) {
        const int c = ch / (b * b), rem = ch % (b * b), ky = rem / b, kx = rem % b;
        const float* in_c = x.plane(c);
        float* o = out->plane(ch);
        for (int y = 0; y < oh; ++y) {
          const float* row = in_c + static_cast<size_t>(y * b + ky) * x.w + kx;
          float* dst = o + static_cast<size_t>(y) * ow;
          for (int i = 0; i < ow; ++i) dst[i] = row[i * b];
        }
      }
    });
    return out;
  }

  void detect_xfeat(const TensorPtr& logits_p, const TensorPtr& reliability_p, const TensorPtr& feats_p,
                    const XfeatDetectParams& params, XfeatKeypoints* out) override {
    const CpuTensor &lg = cpu(logits_p), &rel = cpu(reliability_p), &f = cpu(feats_p);
    const int h8 = lg.h, w8 = lg.w, H = 8 * h8, W = 8 * w8, r = params.window / 2;
    if (lg.c != 65 || rel.c != 1 || rel.h != h8 || rel.w != w8 || f.h != h8 || f.w != w8 || params.window % 2 == 0)
      throw std::runtime_error("detect_xfeat: bad arguments");
    ProfileScope ps(prof_, "detect_xfeat %dx%d", W, H);

    const float* lg_d = lg.data();
    const float* rel_d = rel.data();
    std::vector<float> heat(static_cast<size_t>(H) * W), pooled(static_cast<size_t>(H) * W),
        scratch(static_cast<size_t>(H) * W);
    tp_->parallel_for(h8, [&](int y_begin, int y_end) {
      float e[65];
      const size_t plane = static_cast<size_t>(h8) * w8;
      for (int y = y_begin; y < y_end; ++y)
        for (int x = 0; x < w8; ++x) {
          const size_t at = static_cast<size_t>(y) * w8 + x;
          float m = -INFINITY;
          for (int c = 0; c < 65; ++c) m = std::max(m, lg_d[c * plane + at]);
          float sum = 0;
          for (int c = 0; c < 65; ++c) sum += e[c] = std::exp(lg_d[c * plane + at] - m);
          for (int c = 0; c < 64; ++c)
            heat[static_cast<size_t>(8 * y + c / 8) * W + 8 * x + c % 8] = e[c] / sum;
        }
    });

    max_filter(*tp_, heat.data(), scratch.data(), pooled.data(), W, H, r);
    std::vector<int> cand;
    for (int i = 0; i < H * W; ++i)
      if (heat[i] == pooled[i] && heat[i] > params.threshold) cand.push_back(i);

    std::vector<float> score(cand.size());
    for (size_t j = 0; j < cand.size(); ++j) {
      const int px = cand[j] % W, py = cand[j] / W;
      const int nx = static_cast<int>(std::nearbyint(xfeat_source(px, W, W)));
      const int ny = static_cast<int>(std::nearbyint(xfeat_source(py, H, H)));
      const float hv = nx >= 0 && nx < W && ny >= 0 && ny < H ? heat[static_cast<size_t>(ny) * W + nx] : 0.0f;
      int bi[4];
      float bw[4];
      bilinear_setup(xfeat_source(px, W, w8), xfeat_source(py, H, h8), w8, h8, bi, bw);
      score[j] = px == 0 && py == 0 ? -1.0f : hv * bilinear_apply(rel_d, bi, bw);
    }
    std::vector<int> order;
    int count = 0;
    if (params.all) {
      for (int j = 0; j < static_cast<int>(cand.size()); ++j)
        if (score[j] > 0) order.push_back(j);
      count = static_cast<int>(order.size());
    } else {
      order.resize(cand.size());
      std::iota(order.begin(), order.end(), 0);
      std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return score[a] > score[b]; });
      count = std::min(static_cast<int>(order.size()), std::max(params.top_k, 0));
      while (count > 0 && !(score[order[count - 1]] > 0)) --count;
      order.resize(count);
    }

    const int dim = f.c;
    out->dim = dim;
    out->pix.resize(2 * static_cast<size_t>(count));
    out->score.resize(count);
    out->desc.assign(static_cast<size_t>(count) * dim, 0.0f);
    tp_->parallel_for(count, [&](int begin, int end) {
      for (int i = begin; i < end; ++i) {
        const int px = cand[order[i]] % W, py = cand[order[i]] / W;
        out->pix[2 * i] = px, out->pix[2 * i + 1] = py;
        out->score[i] = score[order[i]];
        const float sx = xfeat_source(px, W, w8), sy = xfeat_source(py, H, h8);
        const float fx = std::floor(sx), fy = std::floor(sy);
        const int x0 = static_cast<int>(fx) - 1, y0 = static_cast<int>(fy) - 1;
        float cx[4], cy[4];
        cubic_coeffs(sx - fx, cx);
        cubic_coeffs(sy - fy, cy);
        float* d = out->desc.data() + static_cast<size_t>(i) * dim;
        for (int c = 0; c < dim; ++c) {
          const float* plane = f.plane(c);
          auto at = [&](int x, int y) { return x >= 0 && x < w8 && y >= 0 && y < h8 ? plane[y * w8 + x] : 0.0f; };
          float v = 0;
          for (int a = 0; a < 4; ++a) {
            const float row = at(x0, y0 + a) * cx[0] + at(x0 + 1, y0 + a) * cx[1] + at(x0 + 2, y0 + a) * cx[2] +
                              at(x0 + 3, y0 + a) * cx[3];
            v += row * cy[a];
          }
          d[c] = v;
        }
        float norm = 0;
        for (int c = 0; c < dim; ++c) norm += d[c] * d[c];
        norm = std::max(std::sqrt(norm), 1e-12f);
        for (int c = 0; c < dim; ++c) d[c] /= norm;
      }
    });
  }

  void describe(const TensorPtr& feature_map, const Keypoints& kpts, const SddhParams& p,
                std::vector<float>* desc) override {
    const CpuTensor& f = cpu(feature_map);
    const int c = f.c, h = f.h, w = f.w, n = kpts.n(), K = p.kernel, M = p.positions;
    const int dim = p.agg_w->shape[2], lo = (K - 1) / 2;
    if (p.offset0_w->shape[1] != c || p.agg_w->shape[1] != c || p.sf_w->shape[0] != c)
      throw std::runtime_error("describe: shape mismatch");
    ProfileScope ps(prof_, "describe n%d c%d", n, c);
    const float wh[2] = {static_cast<float>(w - 1), static_cast<float>(h - 1)};
    const float max_offset = static_cast<float>(std::max(h, w)) / 4.0f;
    desc->assign(static_cast<size_t>(n) * dim, 0.0f);
    if (n == 0) return;

    const bool lazy = f.pyramid && f.pyramid->normalized;
    const CpuPyramid* pyr = lazy ? f.pyramid.get() : nullptr;
    float sx_p[4] = {}, sy_p[4] = {};
    if (lazy) {
      for (size_t i = 0; i < pyr->parts.size(); ++i) {
        sx_p[i] = upsample_ratio(pyr->parts[i]->w, pyr->width);
        sy_p[i] = upsample_ratio(pyr->parts[i]->h, pyr->height);
      }
    }

    auto sample_pyramid_pixel = [&](int px, int py, float* vals) {
      const int X = px + pyr->left, Y = py + pyr->top;
      float norm = 0.0f;
      int pos = 0;
      for (size_t pi = 0; pi < pyr->parts.size(); ++pi) {
        const CpuTensor& pt = *pyr->parts[pi];
        const size_t pplane = static_cast<size_t>(pt.h) * pt.w;
        const float* pdata = pt.data();
        if (pyr->scales[pi] == 1) {
          const size_t idx = static_cast<size_t>(Y) * pt.w + X;
          for (int ch = 0; ch < pt.c; ++ch) {
            const float v = pdata[static_cast<size_t>(ch) * pplane + idx];
            vals[pos++] = v;
            norm += v * v;
          }
        } else {
          const float src_x = sx_p[pi] * static_cast<float>(X);
          const float src_y = sy_p[pi] * static_cast<float>(Y);
          const int x0 = std::min(static_cast<int>(src_x), pt.w - 1);
          const int y0 = std::min(static_cast<int>(src_y), pt.h - 1);
          const int x1 = x0 + (x0 < pt.w - 1 ? 1 : 0);
          const int y1 = y0 + (y0 < pt.h - 1 ? 1 : 0);
          const float w1 = src_x - static_cast<float>(x0), w0 = 1.0f - w1;
          const float h1 = src_y - static_cast<float>(y0), h0 = 1.0f - h1;
          const size_t i00 = static_cast<size_t>(y0) * pt.w + x0;
          const size_t i01 = static_cast<size_t>(y0) * pt.w + x1;
          const size_t i10 = static_cast<size_t>(y1) * pt.w + x0;
          const size_t i11 = static_cast<size_t>(y1) * pt.w + x1;
          for (int ch = 0; ch < pt.c; ++ch) {
            const float* pl = pdata + static_cast<size_t>(ch) * pplane;
            const float v = h0 * (w0 * pl[i00] + w1 * pl[i01]) + h1 * (w0 * pl[i10] + w1 * pl[i11]);
            vals[pos++] = v;
            norm += v * v;
          }
        }
      }
      norm = std::max(std::sqrt(norm), 1e-12f);
      for (int ch = 0; ch < c; ++ch) vals[ch] /= norm;
    };

    // Pack offset0_w, offset1_w, sf_w as [ob][taps][8] for fast AVX2 matvec / blocked matmul!
    const float* off0_packed = pack_weight(*p.offset0_w);
    const float* off1_packed = pack_weight(*p.offset1_w);
    const float* sf_packed = pack_weight(*p.sf_w);
    const int sf_blocks = (c + 7) / 8;
    const bool avx2 = cpu_has_avx2();
    (void)off0_packed;
    (void)off1_packed;
    (void)avx2;

    tp_->parallel_for(n, [&](int begin, int end) {
      std::vector<float> patch(static_cast<size_t>(c) * K * K), o0(2 * M), o1(2 * M);
      std::vector<float> sampled_t(static_cast<size_t>(c) * M);  // [c][M] for blocked 1x1 sf_w!
      std::vector<float> feat_t(static_cast<size_t>(c) * M);     // [c][M]
      std::vector<const float*> sampled_rows(static_cast<size_t>(c));
      for (int ch = 0; ch < c; ++ch) sampled_rows[ch] = sampled_t.data() + static_cast<size_t>(ch) * M;
      std::vector<float> tmp_vals(static_cast<size_t>(c));

      for (int i = begin; i < end; ++i) {
        const float kx = (kpts.xy_norm[2 * i] / 2.0f + 0.5f) * wh[0];
        const float ky = (kpts.xy_norm[2 * i + 1] / 2.0f + 0.5f) * wh[1];
        const int ix = static_cast<int>(kx), iy = static_cast<int>(ky);

        // KxK patch centred on truncated keypoint, zeros outside the map.
        if (lazy) {
          std::fill(patch.begin(), patch.end(), 0.0f);
          for (int a = 0; a < K; ++a)
            for (int b = 0; b < K; ++b) {
              const int py = iy - lo + a, px = ix - lo + b;
              if (px >= 0 && px < w && py >= 0 && py < h) {
                sample_pyramid_pixel(px, py, tmp_vals.data());
                for (int ch = 0; ch < c; ++ch) patch[(ch * K + a) * K + b] = tmp_vals[ch];
              }
            }
        } else {
          for (int ch = 0; ch < c; ++ch) {
            const float* plane = f.plane(ch);
            for (int a = 0; a < K; ++a)
              for (int b = 0; b < K; ++b) {
                const int py = iy - lo + a, px = ix - lo + b;
                patch[(ch * K + a) * K + b] = (px >= 0 && px < w && py >= 0 && py < h) ? plane[py * w + px] : 0.0f;
              }
          }
        }

        // Offsets: KxK valid conv -> SELU -> 1x1 conv, clamped.
        const int taps = c * K * K;
#if JKP_CPU_AVX2
        if (avx2) {
          matvec_packed8_avx2(patch.data(), taps, off0_packed, p.offset0_b->data, 2 * M, o0.data());
          activate_avx2(o0.data(), 2 * M, Act::Selu);
          matvec_packed8_avx2(o0.data(), 2 * M, off1_packed, p.offset1_b->data, 2 * M, o1.data());
          for (int j = 0; j < 2 * M; ++j) o1[j] = std::clamp(o1[j], -max_offset, max_offset);
        } else
#endif
        {
          for (int j = 0; j < 2 * M; ++j) {
            const float* wk = p.offset0_w->data + static_cast<size_t>(j) * taps;
            float acc = 0;
            for (int t = 0; t < taps; ++t) acc += wk[t] * patch[t];
            o0[j] = selu(acc + p.offset0_b->data[j]);
          }
          for (int j = 0; j < 2 * M; ++j) {
            const float* wk = p.offset1_w->data + static_cast<size_t>(j) * 2 * M;
            float acc = 0;
            for (int t = 0; t < 2 * M; ++t) acc += wk[t] * o0[t];
            o1[j] = std::clamp(acc + p.offset1_b->data[j], -max_offset, max_offset);
          }
        }

        // Bilinear samples at keypoint + offset -> stored as sampled_t[ch][m].
        for (int m = 0; m < M; ++m) {
          float gx = 2.0f * (kx + o1[m]) / wh[0] - 1.0f, gy = 2.0f * (ky + o1[M + m]) / wh[1] - 1.0f;
          gx = ((gx + 1.0f) / 2.0f) * wh[0], gy = ((gy + 1.0f) / 2.0f) * wh[1];
          int bi[4];
          float bw[4];
          bilinear_setup(gx, gy, w, h, bi, bw);
          if (lazy) {
            for (int ch = 0; ch < c; ++ch) sampled_t[static_cast<size_t>(ch) * M + m] = 0.0f;
            for (int k = 0; k < 4; ++k) {
              const float w_k = bw[k];
              if (w_k == 0.0f) continue;
              sample_pyramid_pixel(bi[k] % w, bi[k] / w, tmp_vals.data());
              for (int ch = 0; ch < c; ++ch) sampled_t[static_cast<size_t>(ch) * M + m] += w_k * tmp_vals[ch];
            }
          } else {
            for (int ch = 0; ch < c; ++ch)
              sampled_t[static_cast<size_t>(ch) * M + m] = bilinear_apply(f.plane(ch), bi, bw);
          }
        }

        // 1x1 conv + SELU on the M samples: feat_t[c][M] = selu(sf_w[c][c] * sampled_t[c][M]).
        for (int ob = 0; ob < sf_blocks; ++ob) {
          const int oc0 = ob * 8, rem = std::min(8, c - oc0);
          float* out_ptrs[8];
          for (int t = 0; t < rem; ++t) out_ptrs[t] = feat_t.data() + static_cast<size_t>(oc0 + t) * M;
          const float* w_ob = sf_packed + static_cast<size_t>(ob) * c * 8;
          for (int ms = 0; ms < M; ms += kStripW) {
            const int len = std::min(kStripW, M - ms);
#if JKP_CPU_AVX2
            if (avx2) {
              if (rem > 4) gemm1x1_strip8_avx2(sampled_rows.data(), c, ms, len, w_ob, nullptr, out_ptrs, rem, Act::Selu);
              else gemm1x1_strip4_avx2(sampled_rows.data(), c, ms, len, w_ob, nullptr, out_ptrs, rem, Act::Selu);
            } else
#endif
            {
              gemm1x1_strip_portable(sampled_rows.data(), c, ms, len, w_ob, nullptr, out_ptrs, rem, Act::Selu);
            }
          }
        }

        // Aggregate with agg_w[M][c][dim].
        float* d = desc->data() + static_cast<size_t>(i) * dim;
#if JKP_CPU_AVX2
        if (avx2) {
          aggregate_avx2(feat_t.data(), M, c, p.agg_w->data, dim, d);
        } else
#endif
        {
          for (int m = 0; m < M; ++m)
            for (int ch = 0; ch < c; ++ch)
              axpy(feat_t[static_cast<size_t>(ch) * M + m],
                   p.agg_w->data + (static_cast<size_t>(m) * c + ch) * dim, d, dim);
        }
        float norm = 0;
        for (int j = 0; j < dim; ++j) norm += d[j] * d[j];
        norm = std::max(std::sqrt(norm), 1e-12f);
        for (int j = 0; j < dim; ++j) d[j] /= norm;
      }
    });
  }

 private:
  CpuPtr make(int c, int h, int w) { return std::make_shared<CpuTensor>(pool_, c, h, w); }

  // Packs weight [cout, taps] into [blocks][taps][8] (cached per Param::data pointer).
  const float* pack_weight(const Param& weight) {
    auto it = packed_weights_.find(weight.data);
    if (it != packed_weights_.end()) return it->second.data();
    const size_t cout = static_cast<size_t>(weight.shape[0]);
    const size_t taps = cout ? weight.size() / cout : 0;
    const size_t blocks = (cout + 7) / 8;
    std::vector<float> buf(blocks * taps * 8, 0.0f);
    for (size_t ob = 0; ob < blocks; ++ob) {
      for (size_t t = 0; t < taps; ++t) {
        float* dst = buf.data() + (ob * taps + t) * 8;
        for (size_t q = 0; q < 8; ++q) {
          const size_t oc = ob * 8 + q;
          if (oc < cout) dst[q] = weight.data[oc * taps + t];
        }
      }
    }
    auto res = packed_weights_.emplace(weight.data, std::move(buf));
    return res.first->second.data();
  }

  template <bool Reflect>
  CpuPtr conv2d_impl(const CpuTensor& x, const Param& weight, const Param* bias, Act act) {
    const int cout = weight.shape[0], cin = weight.shape[1], k = weight.shape[2], pad = k / 2;
    const int h = x.h, w = x.w;
    CpuPtr out = make(cout, h, w);
    const float* x_data = x.data();
    const size_t plane = static_cast<size_t>(h) * w;

    if (k == 1 || k == 3 || k == 5) {
      const float* w_packed = pack_weight(weight);
      const int blocks = (cout + 7) / 8;
      const bool avx2 = cpu_has_avx2();
      const bool split_blocks = h < tp_->threads() * 2 && blocks > 1;
      const int total_tasks = split_blocks ? h * blocks : h;

      tp_->parallel_for(total_tasks, [&](int t0, int t1) {
        std::vector<const float*> in_rows_1x1;
        if (k == 1) in_rows_1x1.resize(static_cast<size_t>(cin));

        auto run_row_block = [&](int y, int ob) {
          const int oc0 = ob * 8, rem = std::min(8, cout - oc0);
          float* out_ptrs[8];
          for (int t = 0; t < rem; ++t) out_ptrs[t] = out->plane(oc0 + t) + static_cast<size_t>(y) * w;
          const float* b_ob = bias ? bias->data + oc0 : nullptr;

          if (k == 1) {
            const float* w_ob = w_packed + static_cast<size_t>(ob) * cin * 8;
            for (int ic = 0; ic < cin; ++ic) in_rows_1x1[ic] = x_data + static_cast<size_t>(ic) * plane + static_cast<size_t>(y) * w;
            for (int xs = 0; xs < w; xs += kStripW) {
              const int len = std::min(kStripW, w - xs);
#if JKP_CPU_AVX2
              if (avx2) {
                if (rem > 4) gemm1x1_strip8_avx2(in_rows_1x1.data(), cin, xs, len, w_ob, b_ob, out_ptrs, rem, act);
                else gemm1x1_strip4_avx2(in_rows_1x1.data(), cin, xs, len, w_ob, b_ob, out_ptrs, rem, act);
              } else
#endif
              {
                gemm1x1_strip_portable(in_rows_1x1.data(), cin, xs, len, w_ob, b_ob, out_ptrs, rem, act);
              }
            }
          } else if (k == 3) {
            const float* w_ob = w_packed + static_cast<size_t>(ob) * cin * 9 * 8;
            int y_rows[3];
            for (int ky = 0; ky < 3; ++ky) {
              int sy = y + ky - 1;
              if constexpr (Reflect) y_rows[ky] = mirror(sy, h);
              else y_rows[ky] = (sy >= 0 && sy < h) ? sy : -1;
            }
            const int x_in0 = std::min(1, w);
            const int x_in1 = std::max(x_in0, w - 1);
            for (int xo = 0; xo < x_in0; ++xo)
              conv_kxk_pixel<3, Reflect>(x_data, plane, cin, w, y_rows, xo, w_ob, b_ob, out_ptrs, rem, act);
            for (int xs = x_in0; xs < x_in1; xs += kStripW) {
              const int len = std::min(kStripW, x_in1 - xs);
#if JKP_CPU_AVX2
              if (avx2) {
                if (rem > 4) conv_kxk_strip8_avx2<3>(x_data, plane, cin, w, y_rows, xs, len, w_ob, b_ob, out_ptrs, rem, act);
                else conv_kxk_strip4_avx2<3>(x_data, plane, cin, w, y_rows, xs, len, w_ob, b_ob, out_ptrs, rem, act);
              } else
#endif
              {
                conv_kxk_strip_portable<3>(x_data, plane, cin, w, y_rows, xs, len, w_ob, b_ob, out_ptrs, rem, act);
              }
            }
            for (int xo = x_in1; xo < w; ++xo)
              conv_kxk_pixel<3, Reflect>(x_data, plane, cin, w, y_rows, xo, w_ob, b_ob, out_ptrs, rem, act);
          } else {  // k == 5
            const float* w_ob = w_packed + static_cast<size_t>(ob) * cin * 25 * 8;
            int y_rows[5];
            for (int ky = 0; ky < 5; ++ky) {
              int sy = y + ky - 2;
              if constexpr (Reflect) y_rows[ky] = mirror(sy, h);
              else y_rows[ky] = (sy >= 0 && sy < h) ? sy : -1;
            }
            const int x_in0 = std::min(2, w);
            const int x_in1 = std::max(x_in0, w - 2);
            for (int xo = 0; xo < x_in0; ++xo)
              conv_kxk_pixel<5, Reflect>(x_data, plane, cin, w, y_rows, xo, w_ob, b_ob, out_ptrs, rem, act);
            for (int xs = x_in0; xs < x_in1; xs += kStripW) {
              const int len = std::min(kStripW, x_in1 - xs);
#if JKP_CPU_AVX2
              if (avx2) {
                if (rem > 4) conv_kxk_strip8_avx2<5>(x_data, plane, cin, w, y_rows, xs, len, w_ob, b_ob, out_ptrs, rem, act);
                else conv_kxk_strip4_avx2<5>(x_data, plane, cin, w, y_rows, xs, len, w_ob, b_ob, out_ptrs, rem, act);
              } else
#endif
              {
                conv_kxk_strip_portable<5>(x_data, plane, cin, w, y_rows, xs, len, w_ob, b_ob, out_ptrs, rem, act);
              }
            }
            for (int xo = x_in1; xo < w; ++xo)
              conv_kxk_pixel<5, Reflect>(x_data, plane, cin, w, y_rows, xo, w_ob, b_ob, out_ptrs, rem, act);
          }
        };

        if (split_blocks) {
          for (int task = t0; task < t1; ++task) run_row_block(task / blocks, task % blocks);
        } else if (k == 3 && avx2 && blocks >= 2 && cin >= 16) {
#if JKP_CPU_AVX2
          std::vector<float*> out_row_ptrs(static_cast<size_t>(cout));
          const float* bias_ptr = bias ? bias->data : nullptr;
          for (int y = t0; y < t1; ++y) {
            for (int oc = 0; oc < cout; ++oc) out_row_ptrs[oc] = out->plane(oc) + static_cast<size_t>(y) * w;
            int y_rows[3];
            for (int ky = 0; ky < 3; ++ky) {
              int sy = y + ky - 1;
              if constexpr (Reflect) y_rows[ky] = mirror(sy, h);
              else y_rows[ky] = (sy >= 0 && sy < h) ? sy : -1;
            }
            const int x_in0 = std::min(1, w);
            const int x_in1 = std::max(x_in0, w - 1);
            for (int ob = 0; ob < blocks; ++ob) {
              const int oc0 = ob * 8, rem = std::min(8, cout - oc0);
              float* op[8];
              for (int t = 0; t < rem; ++t) op[t] = out_row_ptrs[oc0 + t];
              const float* w_ob = w_packed + static_cast<size_t>(ob) * cin * 9 * 8;
              const float* b_ob = bias_ptr ? bias_ptr + oc0 : nullptr;
              for (int xo = 0; xo < x_in0; ++xo)
                conv_kxk_pixel<3, Reflect>(x_data, plane, cin, w, y_rows, xo, w_ob, b_ob, op, rem, act);
              for (int xo = x_in1; xo < w; ++xo)
                conv_kxk_pixel<3, Reflect>(x_data, plane, cin, w, y_rows, xo, w_ob, b_ob, op, rem, act);
            }
            for (int xs = x_in0; xs < x_in1; xs += kStripW) {
              const int len = std::min(kStripW, x_in1 - xs);
              for (int ob0 = 0; ob0 < blocks; ob0 += 8) {
                const int nb = std::min(8, blocks - ob0);
                conv3x3_strip_multiblock_avx2(x_data, plane, cin, cout, w, y_rows, xs, len, w_packed, bias_ptr,
                                              out_row_ptrs.data(), ob0, nb, act);
              }
            }
          }
#endif
        } else {
          for (int y = t0; y < t1; ++y)
            for (int ob = 0; ob < blocks; ++ob) run_row_block(y, ob);
        }
      });
      return out;
    }

    // General odd kernel fallback.
    tp_->parallel_for(h, [&](int y_begin, int y_end) {
      for (int y = y_begin; y < y_end; ++y)
        for (int oc = 0; oc < cout; ++oc) {
          float* o = out->plane(oc) + static_cast<size_t>(y) * w;
          std::fill(o, o + w, bias ? bias->data[oc] : 0.0f);
          for (int ic = 0; ic < cin; ++ic) {
            const float* wk = weight.data + (static_cast<size_t>(oc) * cin + ic) * k * k;
            for (int ky = 0; ky < k; ++ky) {
              int sy = y + ky - pad;
              if constexpr (Reflect) sy = mirror(sy, h);
              else if (sy < 0 || sy >= h) continue;
              const float* in = x_data + static_cast<size_t>(ic) * plane + static_cast<size_t>(sy) * w;
              for (int kx = 0; kx < k; ++kx) {
                const float wv = wk[ky * k + kx];
                if constexpr (Reflect) {
                  for (int xo = 0; xo < w; ++xo) o[xo] += wv * in[mirror(xo + kx - pad, w)];
                } else {
                  int dx = kx - pad, x0 = std::max(0, -dx), x1 = std::min(w, w - dx);
                  if (x1 > x0) axpy(wv, in + x0 + dx, o + x0, x1 - x0);
                }
              }
            }
          }
          activate(o, w, act);
        }
    });
    return out;
  }

  // Fused 1x1 conv on an unnormalized lazy pyramid: upsamples one L1-resident strip at a time.
  CpuPtr conv1x1_pyramid(const CpuTensor& x, const Param& weight, const Param* bias, Act act) {
    const CpuPyramid& p = *x.pyramid;
    const int cout = weight.shape[0], cin = weight.shape[1], H = p.height, W = p.width;
    CpuPtr out = make(cout, H, W);
    const float* w_packed = pack_weight(weight);
    const int blocks = (cout + 7) / 8;
    const bool avx2 = cpu_has_avx2();
    (void)avx2;

    // Precompute bilinear taps per part.
    struct PartTaps {
      std::vector<int> x0, x1, y0, y1;
      std::vector<float> lx, ly;
    };
    const size_t nparts = p.parts.size();
    std::vector<PartTaps> ptaps(nparts);
    auto make_taps = [](int in, int outn, std::vector<int>& i0, std::vector<int>& i1, std::vector<float>& l1) {
      float s = upsample_ratio(in, outn);
      i0.resize(outn), i1.resize(outn), l1.resize(outn);
      for (int d = 0; d < outn; ++d) {
        float src = s * static_cast<float>(d);
        i0[d] = std::min(static_cast<int>(src), in - 1);
        i1[d] = i0[d] + (i0[d] < in - 1 ? 1 : 0);
        l1[d] = src - static_cast<float>(i0[d]);
      }
    };
    for (size_t i = 0; i < nparts; ++i) {
      if (p.scales[i] != 1) {
        make_taps(p.parts[i]->w, W, ptaps[i].x0, ptaps[i].x1, ptaps[i].lx);
        make_taps(p.parts[i]->h, H, ptaps[i].y0, ptaps[i].y1, ptaps[i].ly);
      }
    }

    tp_->parallel_for(H, [&](int y0, int y1) {
      // Scratch strip for all cin channels x kStripW floats (128 * 64 * 4 = 32 KB -> L1/L2).
      std::vector<float> strip(static_cast<size_t>(cin) * kStripW);
      std::vector<const float*> strip_rows(static_cast<size_t>(cin));
      for (int y = y0; y < y1; ++y) {
        for (int xs = 0; xs < W; xs += kStripW) {
          const int len = std::min(kStripW, W - xs);
          int ch_off = 0;
          for (size_t pi = 0; pi < nparts; ++pi) {
            const CpuTensor& pt = *p.parts[pi];
            if (p.scales[pi] == 1) {
              for (int ch = 0; ch < pt.c; ++ch)
                strip_rows[ch_off + ch] = pt.plane(ch) + static_cast<size_t>(y) * W;  // direct pointer (offset xs added in gemm)
            } else {
              const auto& tp_i = ptaps[pi];
              const int ry0 = tp_i.y0[y], ry1 = tp_i.y1[y];
              const float h1 = tp_i.ly[y], h0 = 1.0f - h1;
              const int* tx0 = tp_i.x0.data() + xs;
              const int* tx1 = tp_i.x1.data() + xs;
              const float* tlx = tp_i.lx.data() + xs;
              for (int ch = 0; ch < pt.c; ++ch) {
                const float* r0 = pt.plane(ch) + static_cast<size_t>(ry0) * pt.w;
                const float* r1 = pt.plane(ch) + static_cast<size_t>(ry1) * pt.w;
                float* dst = strip.data() + static_cast<size_t>(ch_off + ch) * kStripW;
                for (int i = 0; i < len; ++i) {
                  const float w1 = tlx[i], w0 = 1.0f - w1;
                  dst[i] = h0 * (w0 * r0[tx0[i]] + w1 * r0[tx1[i]]) + h1 * (w0 * r1[tx0[i]] + w1 * r1[tx1[i]]);
                }
                strip_rows[ch_off + ch] = dst - xs;  // so strip_rows[c] + xs == dst!
              }
            }
            ch_off += pt.c;
          }
          for (int ob = 0; ob < blocks; ++ob) {
            const int oc0 = ob * 8, rem = std::min(8, cout - oc0);
            float* out_ptrs[8];
            for (int t = 0; t < rem; ++t) out_ptrs[t] = out->plane(oc0 + t) + static_cast<size_t>(y) * W;
            const float* w_ob = w_packed + static_cast<size_t>(ob) * cin * 8;
            const float* b_ob = bias ? bias->data + oc0 : nullptr;
#if JKP_CPU_AVX2
            if (avx2) {
              if (rem > 4) gemm1x1_strip8_avx2(strip_rows.data(), cin, xs, len, w_ob, b_ob, out_ptrs, rem, act);
              else gemm1x1_strip4_avx2(strip_rows.data(), cin, xs, len, w_ob, b_ob, out_ptrs, rem, act);
            } else
#endif
            {
              gemm1x1_strip_portable(strip_rows.data(), cin, xs, len, w_ob, b_ob, out_ptrs, rem, act);
            }
          }
        }
      }
    });
    return out;
  }

  static void upsample_into(ThreadPool& tp, const CpuTensor& x, int scale, float* dst) {
    const int oh = x.h * scale, ow = x.w * scale;
    auto taps = [](int in, int outn, std::vector<int>& i0, std::vector<int>& i1, std::vector<float>& l1) {
      float s = upsample_ratio(in, outn);
      i0.resize(outn), i1.resize(outn), l1.resize(outn);
      for (int d = 0; d < outn; ++d) {
        float src = s * static_cast<float>(d);
        i0[d] = std::min(static_cast<int>(src), in - 1);
        i1[d] = i0[d] + (i0[d] < in - 1 ? 1 : 0);
        l1[d] = src - static_cast<float>(i0[d]);
      }
    };
    std::vector<int> x0, x1, y0, y1;
    std::vector<float> lx, ly;
    taps(x.w, ow, x0, x1, lx);
    taps(x.h, oh, y0, y1, ly);
    const size_t oplane = static_cast<size_t>(oh) * ow;
    tp.parallel_for(oh, [&](int y_begin, int y_end) {
      for (int c = 0; c < x.c; ++c) {
        const float* in_c = x.plane(c);
        float* out_c = dst + static_cast<size_t>(c) * oplane;
        for (int y = y_begin; y < y_end; ++y) {
          const float* r0 = in_c + static_cast<size_t>(y0[y]) * x.w;
          const float* r1 = in_c + static_cast<size_t>(y1[y]) * x.w;
          float* o = out_c + static_cast<size_t>(y) * ow;
          const float h1 = ly[y], h0 = 1.0f - h1;
          for (int i = 0; i < ow; ++i) {
            const float w1 = lx[i], w0 = 1.0f - w1;
            o[i] = h0 * (w0 * r0[x0[i]] + w1 * r0[x1[i]]) + h1 * (w0 * r1[x0[i]] + w1 * r1[x1[i]]);
          }
        }
      }
    });
  }

  static void l2_normalize_crop_into(ThreadPool& tp, const float* src, int c, int h, int w, int left, int top,
                                     int ow, int oh, float* dst) {
    const size_t splane = static_cast<size_t>(h) * w;
    const size_t oplane = static_cast<size_t>(oh) * ow;
    tp.parallel_for(oh, [&](int y0, int y1) {
      std::vector<float> norm(ow);
      for (int y = y0; y < y1; ++y) {
        std::fill(norm.begin(), norm.end(), 0.0f);
        const size_t srow = static_cast<size_t>(y + top) * w + left;
        const size_t orow = static_cast<size_t>(y) * ow;
        for (int ch = 0; ch < c; ++ch) {
          const float* in = src + static_cast<size_t>(ch) * splane + srow;
          for (int i = 0; i < ow; ++i) norm[i] += in[i] * in[i];
        }
        for (int i = 0; i < ow; ++i) norm[i] = std::max(std::sqrt(norm[i]), 1e-12f);
        for (int ch = 0; ch < c; ++ch) {
          const float* in = src + static_cast<size_t>(ch) * splane + srow;
          float* o = dst + static_cast<size_t>(ch) * oplane + orow;
          for (int i = 0; i < ow; ++i) o[i] = in[i] / norm[i];
        }
      }
    });
  }

  static void store_pyramid(const CpuTensor& t, float* dst) {
    const CpuPyramid& p = *t.pyramid;
    ThreadPool* tp = p.tp.get();
    int channels = 0;
    for (const auto& x : p.parts) channels += x->c;
    const size_t plane = static_cast<size_t>(p.height) * p.width;
    float* cat = dst;
    float* full = nullptr;
    if (p.normalized) {
      full = t.pool->alloc(static_cast<size_t>(channels) * plane);
      cat = full;
    }
    size_t pos = 0;
    for (size_t i = 0; i < p.parts.size(); ++i) {
      const CpuTensor& x = *p.parts[i];
      const size_t values = static_cast<size_t>(x.c) * plane;
      if (p.scales[i] == 1) {
        std::memcpy(cat + pos, x.data(), values * sizeof(float));
      } else {
        upsample_into(*tp, x, p.scales[i], cat + pos);
      }
      pos += values;
    }
    if (p.normalized) {
      l2_normalize_crop_into(*tp, cat, t.c, p.height, p.width, p.left, p.top, t.w, t.h, dst);
      t.pool->release(full, static_cast<size_t>(channels) * plane);
    }
  }

  std::shared_ptr<ThreadPool> tp_;
  CpuPoolPtr pool_;
  std::map<const float*, std::vector<float>> packed_weights_;
  CpuProfiler prof_;
};

}  // namespace

std::unique_ptr<Ops> make_cpu_ops(int num_threads) { return std::make_unique<CpuOps>(num_threads); }

}  // namespace jkp
