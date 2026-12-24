// Grid mode (jkp_config.grid_cols, grid_rows): grid_select on hand-made points, then each model on each
// backend of the build through the C API, on a generated picture.
//   grid_test WEIGHTS_DIR
// Through the API, grid mode must keep exactly the keypoints that grid_select picks from every candidate,
// with the same coordinates, scores, descriptors, ranks and covariances.
#include <algorithm>
#include <climits>
#include <cmath>
#include <limits>
#include <cstdio>
#include <string>
#include <vector>

#include "core/grid.h"
#include "jkp/jkp.h"
#include "test_picture.h"

namespace {

int g_failed = 0;

void check(bool ok, const char* what) {
  if (!ok) std::printf("  FAIL %s\n", what);
  g_failed += !ok;
}

void unit() {
  std::printf("grid_select\n");
  // 2 x 1 grid on a 100 x 10 image: six strong points on the left, two weak ones on the right.
  const float xy[] = {10, 5, 20, 5, 30, 5, 40, 5, 45, 5, 5, 5, 60, 5, 99.4f, 9.4f};
  const float score[] = {0.9f, 0.8f, 0.7f, 0.6f, 0.5f, 0.6f, 0.1f, 0.2f};
  const jkp::Grid grid{2, 1};
  // Rounds: {0, 7}, {1, 6}, {2}, {3}, {5} (ties with 3: the lower index first), {4}.
  const std::vector<int> want = {0, 7, 1, 6, 2, 3, 5, 4};
  check(jkp::grid_select(xy, score, 8, 100, 10, grid, 8) == want, "round order");
  check(jkp::grid_select(xy, score, 8, 100, 10, grid, 4) == std::vector<int>(want.begin(), want.begin() + 4),
        "k = 4 is the first four");
  check(jkp::grid_select(xy, score, 8, 100, 10, grid, 100).size() == 8, "k > n keeps all");
  check(jkp::grid_select(xy, score, 8, 100, 10, jkp::Grid{}, 4).empty(), "grid off selects nothing");
  check(jkp::grid_select(xy, score, 0, 100, 10, grid, 4).empty(), "no points");
  // Edges: -0.5 and width - 0.5 bound the image; points outside are clamped into the border cells.
  const float edge[] = {-0.5f, 0, 49.49f, 0, 49.5f, 0, 200, 0};
  const float s4[] = {1, 1, 1, 1};
  check(jkp::grid_select(edge, s4, 4, 100, 10, grid, 2) == std::vector<int>({0, 2}), "cell boundaries");
}

struct Model {
  const char* name;
  const char* file;
  int k;  // keypoints to keep
};

const char* backend_name(jkp_backend b) {
  return b == JKP_BACKEND_CPU ? "cpu" : b == JKP_BACKEND_CUDA ? "cuda" : b == JKP_BACKEND_METAL ? "metal" : "webgpu";
}

// Copies of the result arrays.
struct Out {
  int n = 0, dim = 0;
  std::vector<float> xy, score, desc, rank, cov;
};

bool extract(const std::string& weights, jkp_backend backend, int top_k, float th, int limit, int cols, int rows,
             const jkp_image& image, Out* out) {
  jkp_config c;
  jkp_config_default(&c);
  c.backend = backend;
  c.weights_path = weights.c_str();
  c.top_k = top_k, c.score_threshold = th, c.max_keypoints = limit;
  c.grid_cols = cols, c.grid_rows = rows;
  jkp_ctx* ctx = jkp_create(&c);
  if (!ctx) {
    std::printf("  jkp_create: %s\n", jkp_last_error());
    return false;
  }
  jkp_result r{};
  const bool ok = jkp_extract(ctx, &image, &r) == 0;
  if (ok) {
    auto copy = [](const float* p, size_t count) { return p ? std::vector<float>(p, p + count) : std::vector<float>(); };
    out->n = r.n, out->dim = r.dim;
    out->xy = copy(r.xy, 2 * static_cast<size_t>(r.n));
    out->score = copy(r.score, r.n);
    out->desc = copy(r.desc, static_cast<size_t>(r.n) * r.dim);
    out->rank = copy(r.rank, r.n);
    out->cov = copy(r.cov, 4 * static_cast<size_t>(r.n));
  } else {
    std::printf("  jkp_extract: %s\n", jkp_last_error());
  }
  jkp_destroy(ctx);
  return ok;
}

// Number of grid cells holding at least one of the keypoints.
int occupied(const Out& o, int w, int h, int cols, int rows) {
  std::vector<int> cells(static_cast<size_t>(cols) * rows);
  for (int i = 0; i < o.n; ++i) {
    int cx = std::min(cols - 1, std::max(0, static_cast<int>((o.xy[2 * i] + 0.5f) * cols / w)));
    int cy = std::min(rows - 1, std::max(0, static_cast<int>((o.xy[2 * i + 1] + 0.5f) * rows / h)));
    cells[static_cast<size_t>(cy) * cols + cx] = 1;
  }
  int n = 0;
  for (int c : cells) n += c;
  return n;
}

void run(const std::string& dir, const Model& m, jkp_backend backend) {
  const int w = 320, h = 240, cols = 8, rows = 6;
  std::vector<uint8_t> pixels = picture(w, h, 3, w * 3, 7);
  // The picture's shapes crowd into a few regions; the gradient elsewhere has weak maxima only.
  const jkp_image image{pixels.data(), w, h, 0, JKP_FORMAT_RGB8};
  const std::string weights = dir + "/" + m.file;
  const bool aliked = std::string(m.name) == "aliked-n16";
  std::printf("%s %s\n", m.name, backend_name(backend));

  // Every candidate: ALIKED in threshold mode above ~0, the others with a top_k past the pixel count.
  Out all, best, grid;
  if (!extract(weights, backend, aliked ? -1 : w * h, std::numeric_limits<float>::min(), INT_MAX, 0, 0, image, &all) ||
      !extract(weights, backend, m.k, 0.2f, 5000, 0, 0, image, &best) ||
      !extract(weights, backend, m.k, 0.2f, 5000, cols, rows, image, &grid)) {
    ++g_failed;
    return;
  }
  const std::vector<int> want =
      jkp::grid_select(all.xy.data(), all.score.data(), all.n, w, h, jkp::Grid{cols, rows}, m.k);
  std::printf("  candidates %d, kept %d; cells occupied: best %d, grid %d of %d\n", all.n, grid.n,
              occupied(best, w, h, cols, rows), occupied(grid, w, h, cols, rows), cols * rows);
  check(all.n > m.k, "more candidates than kept");
  check(grid.n == static_cast<int>(want.size()) && grid.n == std::min(m.k, all.n), "count");
  check(occupied(grid, w, h, cols, rows) > occupied(best, w, h, cols, rows), "grid covers more cells");
  if (grid.n != static_cast<int>(want.size())) return;
  // Same keypoints as grid_select on the candidates; on GPU backends the descriptors of ALIKED come from a
  // different batch, so allow float noise.
  double dxy = 0, dscore = 0, ddesc = 0, drank = 0, dcov = 0;
  auto diff = [](const std::vector<float>& a, size_t ia, const std::vector<float>& b, size_t ib, size_t count) {
    double d = 0;
    for (size_t j = 0; j < count; ++j) d = std::fmax(d, std::fabs(static_cast<double>(a[ia + j]) - b[ib + j]));
    return d;
  };
  for (int i = 0; i < grid.n; ++i) {
    const size_t j = static_cast<size_t>(want[i]);
    dxy = std::fmax(dxy, diff(grid.xy, 2 * i, all.xy, 2 * j, 2));
    dscore = std::fmax(dscore, diff(grid.score, i, all.score, j, 1));
    if (grid.dim) ddesc = std::fmax(ddesc, diff(grid.desc, i * grid.dim, all.desc, j * grid.dim, grid.dim));
    if (!grid.rank.empty()) drank = std::fmax(drank, diff(grid.rank, i, all.rank, j, 1));
    if (!grid.cov.empty()) dcov = std::fmax(dcov, diff(grid.cov, 4 * i, all.cov, 4 * j, 4));
  }
  std::printf("  max|diff| vs selected candidates: xy %.1e score %.1e desc %.1e rank %.1e cov %.1e\n", dxy, dscore,
              ddesc, drank, dcov);
  check(dxy == 0 && dscore == 0 && drank == 0 && dcov == 0, "same keypoints as grid_select");
  check(ddesc <= (backend == JKP_BACKEND_CPU ? 1e-6 : 1e-3), "same descriptors");

  // Threshold mode (ALIKED): the cap is max_keypoints, the candidates those above score_threshold.
  if (aliked) {
    Out th_all, th_grid;
    if (!extract(weights, backend, -1, 0.05f, INT_MAX, 0, 0, image, &th_all) ||
        !extract(weights, backend, -1, 0.05f, 100, cols, rows, image, &th_grid)) {
      ++g_failed;
      return;
    }
    const auto th_want =
        jkp::grid_select(th_all.xy.data(), th_all.score.data(), th_all.n, w, h, jkp::Grid{cols, rows}, 100);
    bool same = th_grid.n == static_cast<int>(th_want.size());
    for (int i = 0; same && i < th_grid.n; ++i)
      same = th_grid.xy[2 * i] == th_all.xy[2 * th_want[i]] && th_grid.xy[2 * i + 1] == th_all.xy[2 * th_want[i] + 1];
    std::printf("  threshold mode: %d above 0.05, kept %d\n", th_all.n, th_grid.n);
    check(same && th_grid.n == std::min(100, th_all.n), "threshold mode");
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: grid_test WEIGHTS_DIR\n");
    return 2;
  }
  unit();

  jkp_config c;
  jkp_config_default(&c);
  c.grid_cols = 4;
  check(jkp_create(&c) == nullptr, "grid_cols without grid_rows is refused");

  const Model models[] = {{"aliked-n16", "aliked-n16.jkpw", 300}, {"raco", "raco.jkpw", 300}, {"xfeat", "xfeat.jkpw", 300}};
  for (jkp_backend b : {JKP_BACKEND_CPU, JKP_BACKEND_CUDA, JKP_BACKEND_METAL, JKP_BACKEND_WEBGPU}) {
    if (!jkp_backend_available(b)) continue;
    for (const Model& m : models) {
      // RaCo and XFeat run on the GPU backends that have their operations; the others refuse at extract.
      if (b != JKP_BACKEND_CPU && std::string(m.name) != "aliked-n16") {
        jkp_config probe;
        jkp_config_default(&probe);
        probe.backend = b;
        const std::string weights = std::string(argv[1]) + "/" + m.file;
        probe.weights_path = weights.c_str();
        jkp_ctx* ctx = jkp_create(&probe);
        std::vector<uint8_t> px(64 * 64 * 3, 128);
        const jkp_image im{px.data(), 64, 64, 0, JKP_FORMAT_RGB8};
        jkp_result r{};
        const bool runs = ctx && jkp_extract(ctx, &im, &r) == 0;
        if (ctx) jkp_destroy(ctx);
        if (!runs) continue;
      }
      run(argv[1], m, b);
    }
  }
  std::printf(g_failed ? "%d check(s) failed\n" : "all passed\n", g_failed);
  return g_failed ? 1 : 0;
}
