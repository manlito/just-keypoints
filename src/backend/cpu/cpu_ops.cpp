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
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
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

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <sys/mman.h>
#endif

#include "backend/cpu/cpu_kernels.h"
#include "core/ops.h"

namespace jkp {
namespace {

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

inline void prefetch(const float* p) {
#if defined(__x86_64__) || defined(_M_X64)
  _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0);
#elif defined(__GNUC__)
  __builtin_prefetch(p);
#else
  (void)p;
#endif
}

[[maybe_unused]] inline void spin_pause() {
#if defined(__x86_64__) || defined(_M_X64)
  _mm_pause();
#elif defined(__aarch64__) && !defined(_MSC_VER)
  __asm__ __volatile__("isb");  // "yield" does nothing on most cores
#endif
}

class ThreadPool {
 public:
  explicit ThreadPool(int num_threads) : threads_(std::max(1, num_threads)) {
#if !defined(__EMSCRIPTEN__) || defined(__EMSCRIPTEN_PTHREADS__)
    workers_.reserve(static_cast<size_t>(threads_ - 1));
    for (int t = 1; t < threads_; ++t) workers_.emplace_back([this] { worker_loop(); });
#else
    threads_ = 1;
#endif
  }

  ~ThreadPool() {
#if !defined(__EMSCRIPTEN__) || defined(__EMSCRIPTEN_PTHREADS__)
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_ = true;
      epoch_.fetch_add(1, std::memory_order_release);
    }
    cv_.notify_all();
    for (auto& w : workers_) w.join();
#endif
  }

  int threads() const { return threads_; }

  // Runs fn on ranges that cover [0, n). A thread takes a new range when it is done with the last one, large
  // ranges first, so that slower cores (efficiency cores, a busy machine) do not hold up the others.
  void parallel_for(int n, const std::function<void(int, int)>& fn) {
    if (n <= 0) return;
    if (threads_ <= 1 || n == 1 || g_in_worker) {
      fn(0, n);
      return;
    }
#if !defined(__EMSCRIPTEN__) || defined(__EMSCRIPTEN_PTHREADS__)
    {
      std::lock_guard<std::mutex> lock(mu_);
      task_ = &fn;
      total_ = n;
      next_.store(0, std::memory_order_relaxed);
      epoch_.fetch_add(1, std::memory_order_release);
    }
    cv_.notify_all();
    run(fn, n);
    // Everything is handed out: workers that have not joined by now need not, only wait for those that have.
    {
      std::lock_guard<std::mutex> lock(mu_);
      task_ = nullptr;
    }
    for (int spins = 0; active_.load(std::memory_order_acquire) > 0; ++spins) {
      if (spins < 4000) {
        spin_pause();
      } else {
        std::unique_lock<std::mutex> lock(mu_);
        done_cv_.wait(lock, [&] { return active_.load(std::memory_order_acquire) == 0; });
      }
    }
    if (error_) {
      std::exception_ptr e = error_;
      error_ = nullptr;
      std::rethrow_exception(e);
    }
#else
    fn(0, n);
#endif
  }

 private:
#if !defined(__EMSCRIPTEN__) || defined(__EMSCRIPTEN_PTHREADS__)
  void run(const std::function<void(int, int)>& fn, int n) {
    g_in_worker = true;
    try {
      int begin = next_.load(std::memory_order_relaxed);
      while (begin < n) {
        const int end = begin + std::max(1, (n - begin) / (2 * threads_));
        if (!next_.compare_exchange_weak(begin, end, std::memory_order_relaxed)) continue;
        fn(begin, end);
        begin = next_.load(std::memory_order_relaxed);
      }
    } catch (...) {
      next_.store(n, std::memory_order_relaxed);
      std::lock_guard<std::mutex> lock(mu_);
      if (!error_) error_ = std::current_exception();
    }
    g_in_worker = false;
  }

  void worker_loop() {
    uint64_t seen = 0;
    for (;;) {
      // Brief spin for back-to-back ops within a frame.
      for (int s = 0; s < 2000 && epoch_.load(std::memory_order_acquire) == seen; ++s) spin_pause();
      const std::function<void(int, int)>* task;
      int n;
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [&] { return epoch_.load(std::memory_order_relaxed) != seen; });
        seen = epoch_.load(std::memory_order_relaxed);
        if (stop_) return;
        task = task_;
        n = total_;
        if (task) active_.fetch_add(1, std::memory_order_relaxed);
      }
      if (!task) continue;
      run(*task, n);
      if (active_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        std::lock_guard<std::mutex> lock(mu_);
        done_cv_.notify_one();
      }
    }
  }

  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable cv_, done_cv_;
  std::atomic<uint64_t> epoch_{0};
  std::atomic<int> next_{0};    // first item not handed out
  std::atomic<int> active_{0};  // workers inside the current task
  const std::function<void(int, int)>* task_ = nullptr;
  int total_ = 0;
  std::exception_ptr error_;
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
    // Room for the kernels to read whole vectors at the end of the last row.
    const size_t bytes = (n + kOverread) * sizeof(float);
    float* p = static_cast<float*>(::operator new[](bytes, std::align_val_t{kAlign}));
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    // Feature maps are walked across many planes at once: one TLB entry per plane and row with 4 KB pages.
    constexpr uintptr_t kHuge = uintptr_t{1} << 21;
    const uintptr_t a = (reinterpret_cast<uintptr_t>(p) + 4095) & ~uintptr_t{4095};
    const uintptr_t b = (reinterpret_cast<uintptr_t>(p) + bytes) & ~uintptr_t{4095};
    if (b > a && b - a >= 2 * kHuge) madvise(reinterpret_cast<void*>(a), b - a, MADV_HUGEPAGE);
#endif
    return p;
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

// Uninitialized scratch from the pool.
class Scratch {
 public:
  Scratch(CpuPool& pool, size_t n) : pool_(pool), n_(n), p_(pool.alloc(n)) {}
  ~Scratch() { pool_.release(p_, n_); }
  Scratch(const Scratch&) = delete;
  Scratch& operator=(const Scratch&) = delete;
  float* data() const { return p_; }
  float& operator[](size_t i) const { return p_[i]; }

 private:
  CpuPool& pool_;
  size_t n_;
  float* p_;
};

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

// Taps of a bilinear resampling along one axis: out[d] = (1 - l[d]) * in[i0[d]] + l[d] * in[i1[d]].
struct AxisTaps {
  std::vector<int> i0, i1;
  std::vector<float> l;
};

// align_corners = true.
inline AxisTaps upsample_taps(int in, int out) {
  AxisTaps t;
  t.i0.resize(out), t.i1.resize(out), t.l.resize(out);
  const float s = upsample_ratio(in, out);
  for (int d = 0; d < out; ++d) {
    const float src = s * static_cast<float>(d);
    t.i0[d] = std::min(static_cast<int>(src), in - 1);
    t.i1[d] = t.i0[d] + (t.i0[d] < in - 1 ? 1 : 0);
    t.l[d] = src - static_cast<float>(t.i0[d]);
  }
  return t;
}

// align_corners = false.
inline AxisTaps resize_taps(int in, int out) {
  AxisTaps t;
  t.i0.resize(out), t.i1.resize(out), t.l.resize(out);
  const float scale = static_cast<float>(in) / static_cast<float>(out);
  for (int d = 0; d < out; ++d) {
    const float src = std::max(scale * (static_cast<float>(d) + 0.5f) - 0.5f, 0.0f);
    t.i0[d] = std::min(static_cast<int>(src), in - 1);
    t.i1[d] = t.i0[d] + (t.i0[d] < in - 1 ? 1 : 0);
    t.l[d] = std::min(std::max(src - static_cast<float>(t.i0[d]), 0.0f), 1.0f);
  }
  return t;
}

// Rows of a set of planes resampled along x, for output rows visited in order: each input row is resampled
// once and kept while the output rows between it and the next one are made.
class ResampledRows {
 public:
  ResampledRows(const CpuKernels& k, const float* planes, int c, int h, int w, const AxisTaps& tx, const AxisTaps& ty)
      : k_(k), planes_(planes), c_(c), h_(h), w_(w), ow_(static_cast<int>(tx.l.size())), tx_(tx), ty_(ty) {
    for (auto& b : buf_) b.resize(static_cast<size_t>(c) * ow_ + kOverread);
  }
  // Selects output row y.
  void seek(int y) {
    const int a = ty_.i0[y], b = ty_.i1[y];
    if (at_[1] == a) std::swap(at_[0], at_[1]), buf_[0].swap(buf_[1]);
    if (at_[0] != a) fill(0, a);
    if (b != a && at_[1] != b) fill(1, b);
    second_ = b != a ? 1 : 0;
    h1_ = ty_.l[y], h0_ = 1.0f - h1_;
  }
  // dst[0..n) = (or += ) columns [x, x + n) of channel c in the selected row.
  void row(int c, int x, int n, float* dst, bool accumulate) const {
    const size_t at = static_cast<size_t>(c) * ow_ + x;
    k_.lerp_y(dst, buf_[0].data() + at, buf_[second_].data() + at, h0_, h1_, n, accumulate);
  }

 private:
  void fill(int slot, int y) {
    for (int c = 0; c < c_; ++c)
      k_.lerp_x(buf_[slot].data() + static_cast<size_t>(c) * ow_,
                planes_ + (static_cast<size_t>(c) * h_ + y) * w_, tx_.i0.data(), tx_.i1.data(), tx_.l.data(), ow_);
    at_[slot] = y;
  }

  const CpuKernels& k_;
  const float* planes_;
  int c_, h_, w_, ow_;
  const AxisTaps &tx_, &ty_;
  std::vector<float> buf_[2];
  int at_[2] = {-1, -1};
  int second_ = 0;
  float h0_ = 1, h1_ = 0;
};

// Parallel (2r+1)x(2r+1) max filter, window clipped at borders.
void max_filter(const CpuKernels& k, ThreadPool& pool, const float* src, float* tmp, float* dst, int w, int h, int r) {
  pool.parallel_for(h, [&](int y0, int y1) {
    for (int y = y0; y < y1; ++y) k.max_row(tmp + static_cast<size_t>(y) * w, src + static_cast<size_t>(y) * w, w, r);
  });
  pool.parallel_for(h, [&](int y0, int y1) {
    std::vector<const float*> rows(static_cast<size_t>(2 * r + 1));
    for (int y = y0; y < y1; ++y) {
      const int a = std::max(0, y - r), b = std::min(h - 1, y + r);
      for (int j = a; j <= b; ++j) rows[j - a] = tmp + static_cast<size_t>(j) * w;
      k.max_rows(dst + static_cast<size_t>(y) * w, rows.data(), b - a + 1, w);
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
    return conv(xp, weight, bias, nullptr, act, false);
  }

  TensorPtr conv2d_reflect(const TensorPtr& xp, const Param& weight, const Param* bias, Act act) override {
    const int p = weight.shape[2] / 2;
    if (p >= xp->h || p >= xp->w) throw std::runtime_error("conv2d_reflect: padding does not fit the tensor");
    return conv(xp, weight, bias, nullptr, act, true);
  }

  TensorPtr conv2d_add(const TensorPtr& xp, const Param& weight, const Param* bias, const TensorPtr& residual,
                       Act act) override {
    if (residual->c != weight.shape[0] || residual->h != xp->h || residual->w != xp->w)
      throw std::runtime_error("conv2d_add: shape mismatch");
    return conv(xp, weight, bias, &cpu(residual), act, false);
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

    tp_->parallel_for(h, [&](int y_begin, int y_end) {
      std::vector<float> col(static_cast<size_t>(taps) * w + kOverread);
      std::vector<const float*> col_rows(static_cast<size_t>(taps));
      for (int j = 0; j < taps; ++j) col_rows[j] = col.data() + static_cast<size_t>(j) * w;
      std::vector<int> bi[4];
      std::vector<float> bw[4];
      for (int j = 0; j < 4; ++j) bi[j].resize(w), bw[j].resize(w);
      const int* const at[4] = {bi[0].data(), bi[1].data(), bi[2].data(), bi[3].data()};
      const float* const wt[4] = {bw[0].data(), bw[1].data(), bw[2].data(), bw[3].data()};

      for (int y = y_begin; y < y_end; ++y) {
        // Sample all 9 taps: bilinear indices per tap across the row, then every channel plane with them.
        for (int k = 0; k < 9; ++k) {
          const float* off_y = off.plane(2 * k) + static_cast<size_t>(y) * w;
          const float* off_x = off.plane(2 * k + 1) + static_cast<size_t>(y) * w;
          const float base_y = static_cast<float>(y - 1 + k / 3);
          const int dk_x = k % 3 - 1;
          for (int xo = 0; xo < w; ++xo) {
            const float py = base_y + std::clamp(off_y[xo], -max_offset, max_offset);
            const float px = static_cast<float>(xo + dk_x) + std::clamp(off_x[xo], -max_offset, max_offset);
            int i4[4] = {0, 0, 0, 0};
            float w4[4] = {0, 0, 0, 0};
            if (py > -1.0f && py < h && px > -1.0f && px < w) bilinear_setup(px, py, w, h, i4, w4);
            for (int j = 0; j < 4; ++j) bi[j][xo] = i4[j], bw[j][xo] = w4[j];
          }
          for (int ic = 0; ic < cin; ++ic)
            k_.gather4(col.data() + (static_cast<size_t>(ic) * 9 + k) * w, x.plane(ic), at, wt, w);
        }
        linear_row(col_rows.data(), taps, w_packed, &bias, nullptr, act, *out, y, 0, w);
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
    tp_->parallel_for(a.c * a.h, [&](int t0, int t1) {
      for (int t = t0; t < t1; ++t) {
        const size_t at = static_cast<size_t>(t) * a.w;
        k_.finish(od + at, bd + at, ad + at, a.w, act);
      }
    });
    return out;
  }

  TensorPtr avg_pool(const TensorPtr& xp, int k) override {
    const CpuTensor& x = cpu(xp);
    ProfileScope ps(prof_, "avg_pool%d c%d %dx%d", k, x.c, x.w, x.h);
    CpuPtr out = make(x.c, x.h / k, x.w / k);
    const int oh = out->h, ow = out->w;
    tp_->parallel_for(x.c * oh, [&](int t0, int t1) {
      std::vector<const float*> rows(static_cast<size_t>(k));
      for (int t = t0; t < t1; ++t) {
        const int c = t / oh, y = t % oh;
        for (int j = 0; j < k; ++j) rows[j] = x.plane(c) + static_cast<size_t>(y * k + j) * x.w;
        k_.avg_pool(out->plane(c) + static_cast<size_t>(y) * ow, rows.data(), k, ow);
      }
    });
    return out;
  }

  TensorPtr upsample(const TensorPtr& xp, int scale) override {
    const CpuTensor& x = cpu(xp);
    const int oh = x.h * scale, ow = x.w * scale;
    ProfileScope ps(prof_, "upsample%d c%d -> %dx%d", scale, x.c, ow, oh);
    CpuPtr out = make(x.c, oh, ow);
    upsample_into(k_, *tp_, x, scale, out->data());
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
    Scratch pooled(*pool_, n), rest(*pool_, n), scratch(*pool_, n), nms(*pool_, n), mask(*pool_, n),
        suppressed(*pool_, n);
    auto each_row = [&](const std::function<void(size_t)>& f) {
      tp_->parallel_for(h, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) f(static_cast<size_t>(y) * w);
      });
    };
    max_filter(k_, *tp_, s, scratch.data(), pooled.data(), w, h, radius);
    each_row([&](size_t at) { k_.nms_equal(&mask[at], s + at, &pooled[at], w); });
    for (int round = 0; round < 2; ++round) {
      max_filter(k_, *tp_, mask.data(), scratch.data(), pooled.data(), w, h, radius);
      each_row([&](size_t at) { k_.nms_suppress(&suppressed[at], &rest[at], s + at, &pooled[at], w); });
      max_filter(k_, *tp_, rest.data(), scratch.data(), pooled.data(), w, h, radius);
      each_row([&](size_t at) { k_.nms_restore(&mask[at], &rest[at], &pooled[at], &suppressed[at], w); });
    }
    each_row([&](size_t at) {
      const int y = static_cast<int>(at / w);
      float* row = &nms[at];
      std::fill(row, row + w, 0.0f);
      if (y < radius || y >= h - radius) return;
      for (int x = radius; x < w - radius; ++x) row[x] = mask[at + x] != 0.0f ? s[at + x] : 0.0f;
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
    Scratch prob(*pool_, n), pooled(*pool_, n), scratch(*pool_, n);
    float max_logit = logit[0];
    for (int i = 1; i < n; ++i) max_logit = std::max(max_logit, logit[i]);
    std::vector<double> row_sums(h, 0.0);
    tp_->parallel_for(h, [&](int y0, int y1) {
      for (int y = y0; y < y1; ++y) {
        double s = 0.0;
        const int base = y * w;
        k_.exp_minus(&prob[base], logit + base, max_logit, w);
        for (int x = 0; x < w; ++x) s += prob[base + x];
        row_sums[y] = s;
      }
    });
    double sum = 0.0;
    for (int y = 0; y < h; ++y) sum += row_sums[y];
    const float total = static_cast<float>(sum);
    tp_->parallel_for(h, [&](int y0, int y1) {
      for (int i = y0 * w; i < y1 * w; ++i) prob[i] /= total;
    });

    max_filter(k_, *tp_, prob.data(), scratch.data(), pooled.data(), w, h, r);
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
    const AxisTaps tx = resize_taps(x.w, ow), ty = resize_taps(x.h, oh);
    resample(k_, *tp_, x, tx, ty, out->data());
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
      ConvPlan plan = conv_plan(weight, bias, nullptr, act, *out, false);
      const float* x_data = x.data();
      const size_t in_plane = static_cast<size_t>(x.h) * x.w;
      run_rows(plan, [&](int y, int g0, int g1) {
        const float* rows[3];
        // Columns 2 xo - 1 .. 2 xo + 1 of the input for kx = 0, 1, 2: odd columns, even ones, odd ones.
        conv_row(plan, y, g0, g1, [&](int ic, int xs, int len, float* buf, int pitch) {
          for (int ky = 0; ky < 3; ++ky) {
            const int sy = 2 * y + ky - 1;
            rows[ky] = sy >= 0 && sy < x.h ? x_data + static_cast<size_t>(ic) * in_plane + static_cast<size_t>(sy) * x.w
                                           : nullptr;
            float *even = buf + (2 * ky) * pitch, *odd = buf + (2 * ky + 1) * pitch;
            if (!rows[ky]) {
              std::fill(even, even + 2 * pitch, 0.0f);
              continue;
            }
            // even[i] = column 2 (xs + i); odd[i] = column 2 (xs + i) - 1, for i <= len.
            const float* src = rows[ky] + 2 * xs;
            const int whole = std::min(len, (x.w - 2 * xs) / 2);  // pairs (even, odd) inside the row
            odd[0] = xs > 0 ? src[-1] : 0.0f;
            k_.deinterleave(even, odd + 1, src, whole);
            if (whole < len) even[whole] = src[2 * whole], odd[whole + 1] = 0.0f;
          }
        }, 2, [](int ky, int kx, int pitch) { return kx == 1 ? 2 * ky * pitch : (2 * ky + 1) * pitch + kx / 2; });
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
          k_.finish(o, o, nullptr, ow, act);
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
    Scratch heat(*pool_, static_cast<size_t>(H) * W), pooled(*pool_, static_cast<size_t>(H) * W),
        scratch(*pool_, static_cast<size_t>(H) * W);
    tp_->parallel_for(h8, [&](int y_begin, int y_end) {
      std::vector<float> e(static_cast<size_t>(65) * w8);
      float* rows[65];
      for (int c = 0; c < 65; ++c) rows[c] = e.data() + static_cast<size_t>(c) * w8;
      for (int y = y_begin; y < y_end; ++y) {
        for (int c = 0; c < 65; ++c)
          std::memcpy(rows[c], lg_d + (static_cast<size_t>(c) * h8 + y) * w8, static_cast<size_t>(w8) * sizeof(float));
        k_.softmax_rows(rows, 65, w8);
        for (int c = 0; c < 64; ++c) {
          float* o = &heat[static_cast<size_t>(8 * y + c / 8) * W + c % 8];
          for (int x = 0; x < w8; ++x) o[8 * x] = rows[c][x];
        }
      }
    });

    max_filter(k_, *tp_, heat.data(), scratch.data(), pooled.data(), W, H, r);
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

    // Reads the C values of a pixel of the feature map, times `weight`, into (or added to) dst.
    const PixelReader reader(k_, *tp_, *pool_, f, n * (K * K + 4 * M));
    const float* off0_packed = pack_weight(*p.offset0_w);
    const float* off1_packed = pack_weight(*p.offset1_w);
    const float* sf_packed = pack_weight(*p.sf_w);

    // Keypoints go through the head in batches whose samples fill one strip (6 x 16), so that both matrix
    // products below run on full tiles and pass over their weights once per batch.
    const int batch = std::max(1, kStrip / M), S = batch * M, rows_agg = M * c;
    if (S > kStrip) throw std::runtime_error("describe: too many sample positions");
    // Keypoints are taken in the order of their place in the image: neighbours read the same cache lines.
    std::vector<int> order(static_cast<size_t>(n));
    std::iota(order.begin(), order.end(), 0);
    auto place = [&](int i) {
      const int x = static_cast<int>((kpts.xy_norm[2 * i] / 2.0f + 0.5f) * wh[0]);
      const int y = static_cast<int>((kpts.xy_norm[2 * i + 1] / 2.0f + 0.5f) * wh[1]);
      return static_cast<long long>(y / 8) * w + x;
    };
    std::sort(order.begin(), order.end(), [&](int a, int b) {
      const long long pa = place(a), pb = place(b);
      return pa != pb ? pa < pb : a < b;
    });
    tp_->parallel_for((n + batch - 1) / batch, [&](int b_begin, int b_end) {
      std::vector<float> patch(static_cast<size_t>(c) * K * K), o0(2 * M), o1(2 * M);
      std::vector<float> value(static_cast<size_t>(c) + kOverread), sum(static_cast<size_t>(c) + kOverread);
      std::vector<float> sampled(static_cast<size_t>(c) * S + kOverread);  // [c][S]
      std::vector<const float*> sampled_rows(static_cast<size_t>(c));
      for (int ch = 0; ch < c; ++ch) sampled_rows[ch] = sampled.data() + static_cast<size_t>(ch) * S;
      std::vector<float> feat(static_cast<size_t>(batch) * rows_agg);  // [keypoint][M][c]
      std::vector<float> d_batch(static_cast<size_t>(batch) * dim);
      alignas(64) float acc[8 * kStrip];

      for (int bi0 = b_begin; bi0 < b_end; ++bi0) {
        const int first = bi0 * batch, count = std::min(batch, n - first), samples = count * M;
        // The surroundings of the next batch's keypoints: far apart in memory, one cache line per channel and row.
        for (int j = first + batch; j < std::min(n, first + 2 * batch); ++j) {
          const int i = order[j];
          reader.prefetch(static_cast<int>((kpts.xy_norm[2 * i] / 2.0f + 0.5f) * wh[0]),
                          static_cast<int>((kpts.xy_norm[2 * i + 1] / 2.0f + 0.5f) * wh[1]), lo + 1);
        }
        for (int q = 0; q < count; ++q) {
          const int i = order[first + q];
          const float kx = (kpts.xy_norm[2 * i] / 2.0f + 0.5f) * wh[0];
          const float ky = (kpts.xy_norm[2 * i + 1] / 2.0f + 0.5f) * wh[1];
          const int ix = static_cast<int>(kx), iy = static_cast<int>(ky);

          // KxK patch centred on the truncated keypoint, zeros outside the map.
          std::fill(patch.begin(), patch.end(), 0.0f);
          for (int a = 0; a < K; ++a)
            for (int b = 0; b < K; ++b) {
              const int py = iy - lo + a, px = ix - lo + b;
              if (px < 0 || px >= w || py < 0 || py >= h) continue;
              const float s = reader.read(px, py, value.data());
              for (int ch = 0; ch < c; ++ch) patch[(ch * K + a) * K + b] = value[ch] * s;
            }

          // Offsets: KxK valid conv -> SELU -> 1x1 conv, clamped.
          k_.matvec(o0.data(), patch.data(), off0_packed, p.offset0_b->data, c * K * K, 2 * M);
          k_.finish(o0.data(), o0.data(), nullptr, 2 * M, Act::Selu);
          k_.matvec(o1.data(), o0.data(), off1_packed, p.offset1_b->data, 2 * M, 2 * M);
          for (int j = 0; j < 2 * M; ++j) o1[j] = std::clamp(o1[j], -max_offset, max_offset);

          // Bilinear samples at keypoint + offset.
          for (int m = 0; m < M; ++m) {
            float gx = 2.0f * (kx + o1[m]) / wh[0] - 1.0f, gy = 2.0f * (ky + o1[M + m]) / wh[1] - 1.0f;
            gx = ((gx + 1.0f) / 2.0f) * wh[0], gy = ((gy + 1.0f) / 2.0f) * wh[1];
            int at[4];
            float bw[4];
            bilinear_setup(gx, gy, w, h, at, bw);
            std::fill(sum.begin(), sum.end(), 0.0f);
            for (int j = 0; j < 4; ++j) {
              if (bw[j] == 0.0f) continue;
              const float s = reader.read(at[j] % w, at[j] / w, value.data());
              k_.axpy(bw[j] * s, value.data(), sum.data(), c);
            }
            float* dst = sampled.data() + q * M + m;
            for (int ch = 0; ch < c; ++ch) dst[static_cast<size_t>(ch) * S] = sum[ch];
          }
        }

        // 1x1 conv + SELU on the samples.
        for (int ob = 0; ob < (c + 7) / 8; ++ob) {
          const int outs = std::min(8, c - ob * 8);
          std::fill(acc, acc + 8 * kStrip, 0.0f);
          k_.accumulate(acc, sampled_rows.data(), sf_packed + static_cast<size_t>(ob) * c * 8, c, samples, outs);
          for (int o = 0; o < outs; ++o) {
            float* a = acc + o * kStrip;
            k_.finish(a, a, nullptr, samples, Act::Selu);
            for (int j = 0; j < samples; ++j) feat[static_cast<size_t>(j) * c + ob * 8 + o] = a[j];
          }
        }

        // Aggregate with agg_w[M * c][dim] and normalize.
        std::fill(d_batch.begin(), d_batch.end(), 0.0f);
        k_.gemm(d_batch.data(), feat.data(), rows_agg, p.agg_w->data, rows_agg, dim, count);
        for (int q = 0; q < count; ++q) {
          const float* v = d_batch.data() + static_cast<size_t>(q) * dim;
          float* d = desc->data() + static_cast<size_t>(order[first + q]) * dim;
          const float norm = std::max(std::sqrt(k_.sum_squares(v, dim)), 1e-12f);
          for (int j = 0; j < dim; ++j) d[j] = v[j] / norm;
        }
      }
    });
  }

 private:
  // Pixels of a feature map, stored or a normalized lazy pyramid.
  class PixelReader {
   public:
    // reads: about how many pixels will be read. Upsampled parts that are not large against that are copied with
    // their channels together, so that a pixel is one run of memory instead of one cache miss per channel.
    PixelReader(const CpuKernels& k, ThreadPool& tp, CpuPool& pool, const CpuTensor& f, int reads) : k_(k), f_(f) {
      if (!f.pyramid || !f.pyramid->normalized) {
        f.data();
        return;
      }
      pyr_ = f.pyramid.get();
      for (size_t i = 0; i < pyr_->parts.size(); ++i) {
        const CpuTensor& t = *pyr_->parts[i];
        Part part;
        part.t = &t;
        part.data = t.data();
        part.scale = pyr_->scales[i];
        part.sx = upsample_ratio(t.w, pyr_->width), part.sy = upsample_ratio(t.h, pyr_->height);
        if (part.scale != 1 && static_cast<long long>(t.h) * t.w <= 2LL * reads) {
          part.packed = std::make_unique<Scratch>(pool, t.n);
          float* dst = part.packed->data();
          tp.parallel_for(t.h, [&](int y0, int y1) {
            constexpr int kBlock = 16;
            for (int y = y0; y < y1; ++y)
              for (int x0 = 0; x0 < t.w; x0 += kBlock)
                for (int c = 0; c < t.c; ++c) {
                  const float* s = t.plane(c) + static_cast<size_t>(y) * t.w;
                  float* o = dst + static_cast<size_t>(y) * t.w * t.c + c;
                  for (int x = x0; x < std::min(x0 + kBlock, t.w); ++x) o[static_cast<size_t>(x) * t.c] = s[x];
                }
          });
        }
        parts_.push_back(std::move(part));
      }
    }

    // Asks for the rows within r of pixel (px, py) in the full-resolution part.
    void prefetch(int px, int py, int r) const {
      for (const Part& p : parts_) {
        if (p.scale != 1) continue;
        const CpuTensor& t = *p.t;
        const int X = std::clamp(px + pyr_->left, 0, t.w - 1), Y = py + pyr_->top;
        for (int y = std::max(0, Y - r); y <= std::min(t.h - 1, Y + r); ++y)
          for (int c = 0; c < t.c; ++c) jkp::prefetch(t.plane(c) + static_cast<size_t>(y) * t.w + X);
      }
    }

    // Writes the pixel's channels to v and returns the factor they still have to be multiplied with.
    float read(int px, int py, float* v) const {
      if (!pyr_) {
        const size_t plane = static_cast<size_t>(f_.h) * f_.w, at = static_cast<size_t>(py) * f_.w + px;
        const float* d = f_.data();
        for (int c = 0; c < f_.c; ++c) v[c] = d[static_cast<size_t>(c) * plane + at];
        return 1.0f;
      }
      const int X = px + pyr_->left, Y = py + pyr_->top;
      float* o = v;
      for (const Part& p : parts_) {
        const CpuTensor& t = *p.t;
        const size_t plane = static_cast<size_t>(t.h) * t.w;
        if (p.scale == 1) {
          const float* s = p.data + static_cast<size_t>(Y) * t.w + X;
          for (int c = 0; c < t.c; ++c) o[c] = s[static_cast<size_t>(c) * plane];
        } else {
          const float src_x = p.sx * static_cast<float>(X), src_y = p.sy * static_cast<float>(Y);
          const int x0 = std::min(static_cast<int>(src_x), t.w - 1), y0 = std::min(static_cast<int>(src_y), t.h - 1);
          const int x1 = x0 + (x0 < t.w - 1 ? 1 : 0), y1 = y0 + (y0 < t.h - 1 ? 1 : 0);
          const float w1 = src_x - static_cast<float>(x0), w0 = 1.0f - w1;
          const float h1 = src_y - static_cast<float>(y0), h0 = 1.0f - h1;
          const size_t at[4] = {static_cast<size_t>(y0) * t.w + x0, static_cast<size_t>(y0) * t.w + x1,
                                static_cast<size_t>(y1) * t.w + x0, static_cast<size_t>(y1) * t.w + x1};
          if (p.packed) {
            const float* d = p.packed->data();
            const float* const q[4] = {d + at[0] * t.c, d + at[1] * t.c, d + at[2] * t.c, d + at[3] * t.c};
            k_.bilinear4(o, q, w0, w1, h0, h1, t.c);
          } else {
            for (int c = 0; c < t.c; ++c) {
              const float* s = p.data + static_cast<size_t>(c) * plane;
              o[c] = h0 * (w0 * s[at[0]] + w1 * s[at[1]]) + h1 * (w0 * s[at[2]] + w1 * s[at[3]]);
            }
          }
        }
        o += t.c;
      }
      return 1.0f / std::max(std::sqrt(k_.sum_squares(v, f_.c)), 1e-12f);
    }

   private:
    struct Part {
      const CpuTensor* t = nullptr;
      const float* data = nullptr;
      int scale = 1;
      float sx = 0, sy = 0;
      std::unique_ptr<Scratch> packed;  // [h][w][c]
    };
    const CpuKernels& k_;
    const CpuTensor& f_;
    const CpuPyramid* pyr_ = nullptr;
    std::vector<Part> parts_;
  };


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

  // Transformed 3x3 weights G w G^T for wino_rows: [blocks][16][cin][8].
  const float* pack_winograd(const Param& weight) {
    auto it = winograd_weights_.find(weight.data);
    if (it != winograd_weights_.end()) return it->second.data();
    static const float G[4][3] = {{1.0f, 0.0f, 0.0f}, {0.5f, 0.5f, 0.5f}, {0.5f, -0.5f, 0.5f}, {0.0f, 0.0f, 1.0f}};
    const size_t cout = static_cast<size_t>(weight.shape[0]), cin = static_cast<size_t>(weight.shape[1]);
    std::vector<float> buf((cout + 7) / 8 * 16 * cin * 8, 0.0f);
    for (size_t oc = 0; oc < cout; ++oc)
      for (size_t ic = 0; ic < cin; ++ic) {
        const float* w = weight.data + (oc * cin + ic) * 9;
        for (size_t f = 0; f < 16; ++f) {
          float v = 0;
          for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) v += G[f / 4][i] * G[f % 4][j] * w[i * 3 + j];
          buf[((oc / 8 * 16 + f) * cin + ic) * 8 + oc % 8] = v;
        }
      }
    return winograd_weights_.emplace(weight.data, std::move(buf)).first->second.data();
  }

  // One convolution into `out`: its packed weights, and how its work is cut up.
  struct ConvPlan {
    const float* w = nullptr;     // [blocks][cin * k * k][8]; winograd: [blocks][16][cin][8]
    const Param* bias = nullptr;
    const CpuTensor* add = nullptr;  // added before the activation
    Act act = Act::None;
    CpuTensor* out = nullptr;
    int cin = 0, k = 0;
    int groups = 0;         // of kGroup blocks of 8 output channels
    bool by_group = false;  // short maps: split the output channels over the threads as well
    bool wino = false;      // conv2d by wino_rows, two rows at a time
    int steps() const { return wino ? (out->h + 1) / 2 : out->h; }
  };
  static constexpr int kGroup = 4;

  ConvPlan conv_plan(const Param& weight, const Param* bias, const CpuTensor* add, Act act, CpuTensor& out,
                     bool stride1) {
    ConvPlan p;
    p.bias = bias, p.add = add, p.act = act, p.out = &out;
    p.cin = weight.shape[1], p.k = weight.shape[2];
    // Winograd pays off where the multiplications dominate: both sides wide, and rows of several vectors.
    p.wino = stride1 && p.k == 3 && p.cin >= 32 && out.c >= 32 && out.h >= 4 && out.w >= 64;
    p.w = p.wino ? pack_winograd(weight) : pack_weight(weight);
    p.groups = ((out.c + 7) / 8 + kGroup - 1) / kGroup;
    p.by_group = p.steps() < 4 * tp_->threads() && p.groups > 1;
    return p;
  }

  // Calls f(step, first group, last group) over all rows (pairs of rows with Winograd) and groups, in parallel.
  void run_rows(const ConvPlan& p, const std::function<void(int, int, int)>& f) {
    tp_->parallel_for(p.by_group ? p.steps() * p.groups : p.steps(), [&](int t0, int t1) {
      for (int t = t0; t < t1; ++t) {
        if (p.by_group) f(t / p.groups, t % p.groups, t % p.groups + 1);
        else f(t, 0, p.groups);
      }
    });
  }

  // Output channels [oc, oc + n), row y, pixels [xs, xs + len): bias in, activation out.
  void begin_block(const ConvPlan& p, int block, float* acc) const {
    const int oc = block * 8, n = std::min(8, p.out->c - oc);
    for (int o = 0; o < n; ++o) std::fill(acc + o * kStrip, acc + (o + 1) * kStrip, p.bias ? p.bias->data[oc + o] : 0.0f);
  }
  void end_block(const ConvPlan& p, int block, int y, int xs, int len, const float* acc) const {
    const int oc = block * 8, n = std::min(8, p.out->c - oc);
    for (int o = 0; o < n; ++o) {
      const size_t at = static_cast<size_t>(y) * p.out->w + xs;
      k_.finish(p.out->plane(oc + o) + at, acc + o * kStrip, p.add ? p.add->plane(oc + o) + at : nullptr, len, p.act);
    }
  }

  // One output row of a k x k convolution (k > 1), for groups [g0, g1). Input channels are taken a few at a time
  // and copied to a buffer that fits the L1 cache, together with the padding, then used for every output block.
  // pack(ic, xs, len, buf, pitch) writes the k * lines rows of channel ic needed for pixels [xs, xs + len);
  // place(ky, kx, pitch) is where in them the values for tap (ky, kx) start.
  template <class Pack, class Place>
  void conv_row(const ConvPlan& p, int y, int g0, int g1, const Pack& pack, int lines, const Place& place) const {
    constexpr int kPitch = kStrip + 16 + kOverread;
    const int k = p.k, kk = k * k, per_channel = k * lines * kPitch, W = p.out->w;
    const int tile = std::max(1, 72 / kk), blocks = (p.out->c + 7) / 8;
    alignas(64) float acc[kGroup][8 * kStrip];
    thread_local std::vector<float> buf;
    thread_local std::vector<const float*> rows;
    if (buf.size() < static_cast<size_t>(tile) * per_channel) buf.resize(static_cast<size_t>(tile) * per_channel);
    if (rows.size() < static_cast<size_t>(tile) * kk) rows.resize(static_cast<size_t>(tile) * kk);
    for (int ic = 0, t = 0; ic < tile; ++ic)
      for (int ky = 0; ky < k; ++ky)
        for (int kx = 0; kx < k; ++kx) rows[t++] = buf.data() + ic * per_channel + place(ky, kx, kPitch);

    for (int xs = 0; xs < W; xs += kStrip) {
      const int len = std::min(kStrip, W - xs);
      for (int g = g0; g < g1; ++g) {
        const int b0 = g * kGroup, nb = std::min(kGroup, blocks - b0);
        for (int b = 0; b < nb; ++b) begin_block(p, b0 + b, acc[b]);
        for (int ic0 = 0; ic0 < p.cin; ic0 += tile) {
          const int nc = std::min(tile, p.cin - ic0);
          for (int ic = 0; ic < nc; ++ic) pack(ic0 + ic, xs, len, buf.data() + ic * per_channel, kPitch);
          for (int b = 0; b < nb; ++b)
            k_.accumulate(acc[b], rows.data(), p.w + (static_cast<size_t>(b0 + b) * p.cin + ic0) * kk * 8, nc * kk, len,
                          std::min(8, p.out->c - (b0 + b) * 8));
        }
        for (int b = 0; b < nb; ++b) end_block(p, b0 + b, y, xs, len, acc[b]);
      }
    }
  }

  // Output rows y and y + 1 of a 3x3 convolution by Winograd F(2x2, 3x3), for groups [g0, g1).
  // A 2x2 block of outputs comes from a 4x4 block d of the input as A^T ((G w G^T) * (B^T d B)) A: 16
  // multiplications instead of 36, and the direct convolution's result up to rounding.
  // The 16 frequencies are independent linear maps of the transformed input channels, so each one is a 1x1
  // convolution on a map of half the size: 2.25x fewer multiplications in all.
  // pack(ic, xs, len, buf, pitch) writes input rows y - 1 .. y + 2 of channel ic, columns [xs - 1, xs + len + 1).
  template <class Pack>
  void wino_rows(const ConvPlan& p, int y, int g0, int g1, const Pack& pack) const {
    constexpr int kTile = 32;  // input channels at a time: their 16 maps stay in the L2 cache
    constexpr int kIn = 2 * kStrip + 2 + kOverread, kV = kStrip + kOverread, kAcc = 16 * 8 * kStrip;
    const int W = p.out->w, H = p.out->h, b0 = g0 * kGroup, b1 = std::min(g1 * kGroup, (p.out->c + 7) / 8);
    thread_local std::vector<float> v(static_cast<size_t>(kTile) * 16 * kV), acc_store;
    if (acc_store.size() < static_cast<size_t>(b1 - b0) * kAcc + 16) acc_store.resize(static_cast<size_t>(b1 - b0) * kAcc + 16);
    float* acc = acc_store.data();
    while (reinterpret_cast<uintptr_t>(acc) % 64) ++acc;
    float in[4 * kIn];
    const float* const in_rows[4] = {in, in + kIn, in + 2 * kIn, in + 3 * kIn};
    float out_rows[2][2 * kStrip];
    float* const outs[2] = {out_rows[0], out_rows[1]};

    for (int xs = 0; xs < W; xs += 2 * kStrip) {
      const int len = std::min(2 * kStrip, W - xs), n = (len + 1) / 2;
      std::fill(acc, acc + static_cast<size_t>(b1 - b0) * kAcc, 0.0f);
      if (p.bias)  // frequency (1, 1) reaches the four outputs with weight 1
        for (int oc = b0 * 8; oc < std::min(b1 * 8, p.out->c); ++oc) {
          float* a = acc + static_cast<size_t>(oc / 8 - b0) * kAcc + (5 * 8 + oc % 8) * kStrip;
          std::fill(a, a + kStrip, p.bias->data[oc]);
        }
      for (int ic0 = 0; ic0 < p.cin; ic0 += kTile) {
        const int nc = std::min(kTile, p.cin - ic0);
        for (int ic = 0; ic < nc; ++ic) {
          pack(ic0 + ic, xs, 2 * n, in, kIn);
          k_.wino_input(&v[static_cast<size_t>(ic) * kV], kTile * kV, in_rows, n);
        }
        for (int f = 0; f < 16; ++f) {
          const float* rows[kTile];
          for (int ic = 0; ic < nc; ++ic) rows[ic] = &v[static_cast<size_t>(f * kTile + ic) * kV];
          for (int b = b0; b < b1; ++b)
            k_.accumulate(acc + static_cast<size_t>(b - b0) * kAcc + f * 8 * kStrip, rows,
                          p.w + (static_cast<size_t>(b * 16 + f) * p.cin + ic0) * 8, nc, n, std::min(8, p.out->c - b * 8));
        }
      }
      for (int oc = b0 * 8; oc < std::min(b1 * 8, p.out->c); ++oc) {
        k_.wino_output(outs, acc + static_cast<size_t>(oc / 8 - b0) * kAcc + (oc % 8) * kStrip, 8 * kStrip, n);
        for (int j = 0; j < 2 && y + j < H; ++j) {
          const size_t at = static_cast<size_t>(y + j) * W + xs;
          k_.finish(p.out->plane(oc) + at, outs[j], p.add ? p.add->plane(oc) + at : nullptr, len, p.act);
        }
      }
    }
  }

  // One output row as a linear map of `taps` input rows (a 1x1 convolution), pixels [x0, x1).
  void linear_row(const float* const* rows, int taps, const float* w, const Param* bias, const CpuTensor* add, Act act,
                  CpuTensor& out, int y, int x0, int x1) const {
    ConvPlan p;
    p.w = w, p.bias = bias, p.add = add, p.act = act, p.out = &out, p.cin = taps, p.k = 1;
    linear_row(p, rows, y, 0, ((out.c + 7) / 8 + kGroup - 1) / kGroup, x0, x1, nullptr);
  }
  // extra(block, xs, len, acc): adds to a block's sums, may be null.
  void linear_row(const ConvPlan& p, const float* const* rows, int y, int g0, int g1, int x0, int x1,
                  const std::function<void(int, int, int, float*)>& extra) const {
    constexpr int kTaps = 48;
    const int blocks = (p.out->c + 7) / 8;
    alignas(64) float acc[kGroup][8 * kStrip];
    const float* at[kTaps];
    for (int xs = x0; xs < x1; xs += kStrip) {
      const int len = std::min(kStrip, x1 - xs);
      for (int g = g0; g < g1; ++g) {
        const int b0 = g * kGroup, nb = std::min(kGroup, blocks - b0);
        for (int b = 0; b < nb; ++b) begin_block(p, b0 + b, acc[b]);
        for (int t0 = 0; t0 < p.cin; t0 += kTaps) {
          const int nt = std::min(kTaps, p.cin - t0);
          for (int t = 0; t < nt; ++t) at[t] = rows[t0 + t] + xs;
          for (int b = 0; b < nb; ++b)
            k_.accumulate(acc[b], at, p.w + (static_cast<size_t>(b0 + b) * p.cin + t0) * 8, nt, len,
                          std::min(8, p.out->c - (b0 + b) * 8));
        }
        for (int b = 0; b < nb; ++b) {
          if (extra) extra(b0 + b, xs, len, acc[b]);
          end_block(p, b0 + b, y, xs, len, acc[b]);
        }
      }
    }
  }

  // Convolution with stride 1 and "same" padding, zeros or mirrored; `add` is added before the activation.
  TensorPtr conv(const TensorPtr& xp, const Param& weight, const Param* bias, const CpuTensor* add, Act act,
                 bool reflect) {
    const CpuTensor& x = cpu(xp);
    const int cout = weight.shape[0], cin = weight.shape[1], k = weight.shape[2], pad = k / 2, h = x.h, w = x.w;
    if (cin != x.c || weight.shape[3] != k || k % 2 == 0) throw std::runtime_error("conv2d: shape mismatch");
    if (k > 17) throw std::runtime_error("conv2d: kernel too large");
    const bool lazy = x.pyramid && !x.pyramid->normalized;
    ProfileScope ps(prof_, "conv%dx%d%s %3d->%-3d %4dx%-4d%s", k, k, reflect && k > 1 ? "_ref" : "", cin, cout, w, h,
                    lazy ? " pyramid" : "");
    if (k == 1 && lazy) return conv1x1_pyramid(x, weight, bias, add, act);
    if (k > 1 && lazy) return conv_pyramid(x, weight, bias, add, act, reflect);

    CpuPtr out = make(cout, h, w);
    ConvPlan plan = conv_plan(weight, bias, add, act, *out, true);
    const float* x_data = x.data();
    const size_t plane = static_cast<size_t>(h) * w;
    if (k == 1) {
      run_rows(plan, [&](int y, int g0, int g1) {
        thread_local std::vector<const float*> rows;
        rows.resize(static_cast<size_t>(cin));
        for (int ic = 0; ic < cin; ++ic) rows[ic] = x_data + static_cast<size_t>(ic) * plane + static_cast<size_t>(y) * w;
        linear_row(plan, rows.data(), y, g0, g1, 0, w, nullptr);
      });
      return out;
    }
    run_rows(plan, [&](int step, int g0, int g1) {
      const int y = plan.wino ? 2 * step : step, lines = plan.wino ? 4 : k;
      auto pack = [&](int ic, int xs, int len, float* buf, int pitch) {
        const float* in = x_data + static_cast<size_t>(ic) * plane;
        for (int ky = 0; ky < lines; ++ky, buf += pitch) {
          int sy = y + ky - pad;
          if (reflect) sy = mirror(sy, h);
          if (sy < 0 || sy >= h) {
            std::fill(buf, buf + pitch, 0.0f);
            continue;
          }
          const float* row = in + static_cast<size_t>(sy) * w;
          const int a = std::max(xs - pad, 0), b = std::min(xs + len + pad, w);
          for (int i = xs - pad; i < a; ++i) buf[i - (xs - pad)] = reflect ? row[mirror(i, w)] : 0.0f;
          std::memcpy(buf + (a - (xs - pad)), row + a, static_cast<size_t>(b - a) * sizeof(float));
          for (int i = b; i < xs + len + pad; ++i) buf[i - (xs - pad)] = reflect ? row[mirror(i, w)] : 0.0f;
        }
      };
      if (plan.wino) wino_rows(plan, y, g0, g1, pack);
      else conv_row(plan, y, g0, g1, pack, 1, [](int ky, int kx, int pitch) { return ky * pitch + kx; });
    });
    return out;
  }

  // 1x1 convolution of an unnormalized lazy pyramid. Both the convolution and the upsampling are linear, so the
  // upsampled parts are convolved at their own resolution and the few results are upsampled instead.
  CpuPtr conv1x1_pyramid(const CpuTensor& x, const Param& weight, const Param* bias, const CpuTensor* add, Act act) {
    const CpuPyramid& p = *x.pyramid;
    const int cout = weight.shape[0], H = p.height, W = p.width;
    CpuPtr out = make(cout, H, W);
    struct Part {
      CpuPtr low;  // convolved, at the part's resolution
      AxisTaps tx, ty;
    };
    std::vector<Part> parts;
    std::vector<const float*> direct;  // planes of the full-resolution parts
    std::vector<float> w_direct;       // their weights, packed [blocks][taps][8]
    std::vector<int> taps;             // channels of x they are
    const float* w_all = pack_weight(weight);
    const int blocks = (cout + 7) / 8;
    int c0 = 0;
    for (size_t i = 0; i < p.parts.size(); ++i) {
      const CpuTensor& t = *p.parts[i];
      if (p.scales[i] == 1) {
        for (int c = 0; c < t.c; ++c) direct.push_back(t.plane(c)), taps.push_back(c0 + c);
      } else {
        std::vector<float> w_part(static_cast<size_t>(blocks) * t.c * 8);
        for (int b = 0; b < blocks; ++b)
          std::memcpy(w_part.data() + static_cast<size_t>(b) * t.c * 8, w_all + (static_cast<size_t>(b) * x.c + c0) * 8,
                      static_cast<size_t>(t.c) * 8 * sizeof(float));
        CpuPtr low = make(cout, t.h, t.w);
        tp_->parallel_for(t.h, [&](int y0, int y1) {
          std::vector<const float*> rows(static_cast<size_t>(t.c));
          for (int y = y0; y < y1; ++y) {
            for (int c = 0; c < t.c; ++c) rows[c] = t.plane(c) + static_cast<size_t>(y) * t.w;
            linear_row(rows.data(), t.c, w_part.data(), nullptr, nullptr, Act::None, *low, y, 0, t.w);
          }
        });
        parts.push_back({low, upsample_taps(t.w, W), upsample_taps(t.h, H)});
      }
      c0 += t.c;
    }
    w_direct.resize(static_cast<size_t>(blocks) * taps.size() * 8);
    for (int b = 0; b < blocks; ++b)
      for (size_t t = 0; t < taps.size(); ++t)
        std::memcpy(&w_direct[(b * taps.size() + t) * 8], w_all + (static_cast<size_t>(b) * x.c + taps[t]) * 8,
                    8 * sizeof(float));

    ConvPlan plan;
    plan.w = w_direct.data(), plan.bias = bias, plan.add = add, plan.act = act, plan.out = out.get();
    plan.cin = static_cast<int>(taps.size()), plan.k = 1, plan.groups = (blocks + kGroup - 1) / kGroup;
    tp_->parallel_for(H, [&](int y0, int y1) {
      std::vector<ResampledRows> up;
      up.reserve(parts.size());
      for (const Part& part : parts)
        up.emplace_back(k_, part.low->data(), cout, part.low->h, part.low->w, part.tx, part.ty);
      std::vector<const float*> rows(direct.size() + 1);
      for (int y = y0; y < y1; ++y) {
        for (size_t c = 0; c < direct.size(); ++c) rows[c] = direct[c] + static_cast<size_t>(y) * W;
        for (ResampledRows& u : up) u.seek(y);
        linear_row(plan, rows.data(), y, 0, plan.groups, 0, W, [&](int block, int xs, int len, float* acc) {
          for (const ResampledRows& u : up)
            for (int o = 0; o < std::min(8, cout - block * 8); ++o)
              u.row(block * 8 + o, xs, len, acc + o * kStrip, true);
        });
      }
    });
    return out;
  }

  // k x k convolution of an unnormalized lazy pyramid: the upsampled rows are made where they are packed, so the
  // full-resolution map (0.5 GB for 128 channels at 1 MP) is never stored.
  CpuPtr conv_pyramid(const CpuTensor& x, const Param& weight, const Param* bias, const CpuTensor* add, Act act,
                      bool reflect) {
    const CpuPyramid& p = *x.pyramid;
    const int k = weight.shape[2], pad = k / 2, H = p.height, W = p.width;
    CpuPtr out = make(weight.shape[0], H, W);
    ConvPlan plan = conv_plan(weight, bias, add, act, *out, true);
    const size_t nparts = p.parts.size();
    std::vector<AxisTaps> tx(nparts), ty(nparts);
    std::vector<std::pair<int, int>> where;  // channel of x -> part, channel of the part
    for (size_t i = 0; i < nparts; ++i) {
      const CpuTensor& t = *p.parts[i];
      t.data();
      if (p.scales[i] != 1) tx[i] = upsample_taps(t.w, W), ty[i] = upsample_taps(t.h, H);
      for (int c = 0; c < t.c; ++c) where.push_back({static_cast<int>(i), c});
    }
    const int lines = plan.wino ? 4 : k;  // input rows per step
    tp_->parallel_for(plan.steps(), [&](int s0, int s1) {
      std::vector<std::vector<ResampledRows>> up(nparts);  // [part][row mod lines]
      for (size_t i = 0; i < nparts; ++i) {
        const CpuTensor& t = *p.parts[i];
        if (p.scales[i] == 1) continue;
        up[i].reserve(static_cast<size_t>(lines));
        for (int j = 0; j < lines; ++j) up[i].emplace_back(k_, t.data(), t.c, t.h, t.w, tx[i], ty[i]);
      }
      for (int step = s0; step < s1; ++step) {
        const int y = plan.wino ? 2 * step : step;
        int sy[17];
        for (int ky = 0; ky < lines; ++ky) {
          sy[ky] = reflect ? mirror(y + ky - pad, H) : y + ky - pad;
          if (sy[ky] < 0 || sy[ky] >= H) sy[ky] = -1;
          else
            for (auto& u : up)
              if (!u.empty()) u[static_cast<size_t>(sy[ky] % lines)].seek(sy[ky]);
        }
        auto pack = [&](int ic, int xs, int len, float* buf, int pitch) {
          const int part = where[ic].first, c = where[ic].second;
          const CpuTensor& t = *p.parts[part];
          const int a = std::max(xs - pad, 0), b = std::min(xs + len + pad, W);
          for (int ky = 0; ky < lines; ++ky, buf += pitch) {
            if (sy[ky] < 0) {
              std::fill(buf, buf + pitch, 0.0f);
              continue;
            }
            float* dst = buf - (xs - pad);  // dst[column]
            const float* row = nullptr;
            const ResampledRows* u = nullptr;
            if (p.scales[part] == 1) row = t.plane(c) + static_cast<size_t>(sy[ky]) * W;
            else u = &up[part][static_cast<size_t>(sy[ky] % lines)];
            auto edge = [&](int i) {
              if (!reflect) dst[i] = 0.0f;
              else if (row) dst[i] = row[mirror(i, W)];
              else u->row(c, mirror(i, W), 1, dst + i, false);
            };
            for (int i = xs - pad; i < a; ++i) edge(i);
            if (row) std::memcpy(dst + a, row + a, static_cast<size_t>(b - a) * sizeof(float));
            else u->row(c, a, b - a, dst + a, false);
            for (int i = b; i < xs + len + pad; ++i) edge(i);
          }
        };
        if (plan.wino) wino_rows(plan, y, 0, plan.groups, pack);
        else conv_row(plan, y, 0, plan.groups, pack, 1, [](int ky, int kx, int pitch) { return ky * pitch + kx; });
      }
    });
    return out;
  }

  static void resample(const CpuKernels& k, ThreadPool& tp, const CpuTensor& x, const AxisTaps& tx, const AxisTaps& ty,
                       float* dst) {
    const int oh = static_cast<int>(ty.l.size()), ow = static_cast<int>(tx.l.size());
    const float* src = x.data();
    // Ranges of rows of one channel, so that each thread's resampled rows stay in its cache.
    const int per = std::max(1, (oh + 3) / 4), pieces = (oh + per - 1) / per;
    tp.parallel_for(x.c * pieces, [&](int t0, int t1) {
      for (int t = t0; t < t1; ++t) {
        const int c = t / pieces, y0 = t % pieces * per, y1 = std::min(oh, y0 + per);
        ResampledRows r(k, src + static_cast<size_t>(c) * x.h * x.w, 1, x.h, x.w, tx, ty);
        for (int y = y0; y < y1; ++y) {
          r.seek(y);
          r.row(0, 0, ow, dst + (static_cast<size_t>(c) * oh + y) * ow, false);
        }
      }
    });
  }

  static void upsample_into(const CpuKernels& k, ThreadPool& tp, const CpuTensor& x, int scale, float* dst) {
    resample(k, tp, x, upsample_taps(x.w, x.w * scale), upsample_taps(x.h, x.h * scale), dst);
  }

  static void l2_normalize_crop_into(ThreadPool& tp, const float* src, int c, int h, int w,
                                     int left, int top, int ow, int oh, float* dst) {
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
        upsample_into(cpu_kernels(), *tp, x, p.scales[i], cat + pos);
      }
      pos += values;
    }
    if (p.normalized) {
      l2_normalize_crop_into(*tp, cat, t.c, p.height, p.width, p.left, p.top, t.w, t.h, dst);
      t.pool->release(full, static_cast<size_t>(channels) * plane);
    }
  }

  const CpuKernels& k_ = cpu_kernels();
  std::shared_ptr<ThreadPool> tp_;
  CpuPoolPtr pool_;
  std::map<const float*, std::vector<float>> packed_weights_, winograd_weights_;
  CpuProfiler prof_;
};

}  // namespace

std::unique_ptr<Ops> make_cpu_ops(int num_threads) { return std::make_unique<CpuOps>(num_threads); }

}  // namespace jkp
