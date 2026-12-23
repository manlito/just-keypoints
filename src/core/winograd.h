// Weights of the Winograd F(2x2, 3x3) convolutions (CPU, Metal and WebGPU backends).
//
// A 2x2 block of outputs comes from a 4x4 block d of the input as A^T ((G w G^T) * (B^T d B)) A: 16
// multiplications instead of 36. The kernels compute both transforms of the feature maps; the one of the weights
// is computed here, once, in float. In exact arithmetic the result equals the direct convolution.
#pragma once

#include <cstddef>
#include <vector>

#include "core/weights.h"

namespace jkp {

// w[((ic * 16 + f) * blocks + ob) * tile + t], f = 4 * row + column of the transformed kernel, output channel
// ob * tile + t, blocks = ceil(cout / tile), padded with zeros.
inline std::vector<float> winograd_weights(const Param& p, int tile) {
  static const float G[4][3] = {{1.0f, 0.0f, 0.0f}, {0.5f, 0.5f, 0.5f}, {0.5f, -0.5f, 0.5f}, {0.0f, 0.0f, 1.0f}};
  const size_t cout = static_cast<size_t>(p.shape[0]), cin = static_cast<size_t>(p.shape[1]);
  const size_t cpad = (cout + tile - 1) / tile * tile;
  std::vector<float> f(cin * 16 * cpad, 0.0f);
  for (size_t oc = 0; oc < cout; ++oc)
    for (size_t ic = 0; ic < cin; ++ic) {
      const float* w = p.data + (oc * cin + ic) * 9;
      for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) {
          float v = 0;
          for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) v += G[r][i] * G[c][j] * w[i * 3 + j];
          f[(ic * 16 + static_cast<size_t>(r * 4 + c)) * cpad + oc] = v;
        }
    }
  return f;
}

}  // namespace jkp
