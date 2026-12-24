#include "core/grid.h"

#include <algorithm>
#include <cmath>

namespace jkp {

std::vector<int> grid_select(const float* xy, const float* score, int n, int width, int height, const Grid& grid,
                             int k) {
  std::vector<int> out;
  if (n <= 0 || k <= 0 || !grid.on()) return out;
  const int cells = grid.cols * grid.rows;
  auto better = [&](int a, int b) { return score[a] != score[b] ? score[a] > score[b] : a < b; };

  // Keypoints of each cell, best first. Pixel i covers [i - 0.5, i + 0.5).
  std::vector<std::vector<int>> cell(cells);
  for (int i = 0; i < n; ++i) {
    auto bin = [](float v, int size, int count) {
      const int b = static_cast<int>(std::floor((v + 0.5f) * count / std::max(size, 1)));
      return std::min(std::max(b, 0), count - 1);
    };
    cell[bin(xy[2 * i + 1], height, grid.rows) * grid.cols + bin(xy[2 * i], width, grid.cols)].push_back(i);
  }
  // Rounds needed: the fewest R with sum over the cells of min(size, R) >= k. Only the best R of a cell can
  // be taken, so a cell is ordered only that far (an image has hundreds of thousands of candidates).
  size_t lo = 0, hi = 0;
  for (const auto& c : cell) hi = std::max(hi, c.size());
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    long long total = 0;
    for (const auto& c : cell) total += static_cast<long long>(std::min(c.size(), mid));
    if (total >= k) hi = mid;
    else lo = mid + 1;
  }
  const size_t rounds = lo;
  for (auto& c : cell) {
    if (c.size() > rounds) {
      std::nth_element(c.begin(), c.begin() + rounds, c.end(), better);
      c.resize(rounds);
    }
    std::sort(c.begin(), c.end(), better);
  }

  out.reserve(std::min(n, k));
  std::vector<int> round;
  for (size_t r = 0; r < rounds && static_cast<int>(out.size()) < k; ++r) {
    round.clear();
    for (const auto& c : cell)
      if (r < c.size()) round.push_back(c[r]);
    if (round.empty()) break;
    std::sort(round.begin(), round.end(), better);
    const size_t take = std::min(round.size(), static_cast<size_t>(k) - out.size());
    out.insert(out.end(), round.begin(), round.begin() + take);
  }
  return out;
}

namespace {
void gather(std::vector<float>* v, size_t stride, const std::vector<int>& idx) {
  if (v->empty() || stride == 0) return;
  std::vector<float> g(idx.size() * stride);
  for (size_t i = 0; i < idx.size(); ++i)
    std::copy_n(v->data() + static_cast<size_t>(idx[i]) * stride, stride, g.data() + i * stride);
  *v = std::move(g);
}
}  // namespace

void keep(Features* f, const std::vector<int>& idx) {
  gather(&f->xy, 2, idx);
  gather(&f->score, 1, idx);
  gather(&f->desc, static_cast<size_t>(f->dim), idx);
  gather(&f->rank, 1, idx);
  gather(&f->cov, 4, idx);
  f->n = static_cast<int>(idx.size());
}

}  // namespace jkp
