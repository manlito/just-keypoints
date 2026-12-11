// Grid selection: keeps keypoints spread over the image instead of the best ones overall, which crowd
// into the most textured regions.
#pragma once

#include <vector>

#include "core/features.h"

namespace jkp {

// cols x rows cells over the image; off unless both are > 0.
struct Grid {
  int cols = 0, rows = 0;
  bool on() const { return cols > 0 && rows > 0; }
};

// Indices of at most k of the n keypoints (xy in pixels, (0, 0) = centre of the top-left pixel), picked in
// rounds: each round takes the next best keypoint of every cell that has one left, best first within the
// round. A cell with few keypoints gives its share to the others, so k are kept whenever n >= k. The
// result is in round order: any prefix of it is spread as evenly as the whole. Ties go to the lower index.
std::vector<int> grid_select(const float* xy, const float* score, int n, int width, int height, const Grid& grid,
                             int k);

// Keeps the keypoints idx of f, in that order (every per-keypoint array that is not empty).
void keep(Features* f, const std::vector<int>& idx);

}  // namespace jkp
