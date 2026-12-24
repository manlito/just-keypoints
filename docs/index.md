# just-keypoints

Keypoints and descriptors from the ALIKED, RaCo and XFeat networks, with minimal dependencies, for feature
matching and bundle adjustment. No PyTorch, no ONNX Runtime, no cuDNN: one C++ library with hand-written kernels
for each backend.

:::{important}
**Use [ALIKED](https://github.com/Shiaoming/ALIKED), [RaCo](https://github.com/cvg/RaCo) and
[XFeat](https://github.com/verlab/accelerated_features).** This project is a test bed for dependency-free
inference and GPU kernels, not a replacement for them. It adds nothing to them except speed and fewer
dependencies: no new networks, training or features, and only a subset of what they offer (inference only, one
ALIKED variant, `aliked-n16`, and XFeat's sparse mode). The methods, the weights, and the credit for them are
their authors'. For real work, ALIKED, RaCo and XFeat are the projects to depend on. See
[References and acknowledgements](references.md).
:::

- **Backends**: the CPU (plain C++, the reference), CUDA on NVIDIA GPUs, Metal on Apple Silicon, and
  WebGPU, natively and in the browser through WebAssembly.
- **Same results as the original**: in FP32 every backend finds the same keypoints as the original
  PyTorch ALIKED, with positions within 3e-4 px and descriptors within 1e-8 in cosine similarity.
  FP16 is an opt-in fast mode on the GPU backends.
- **Fast**: ALIKED runs 2.6 to 5.2 times faster than the original in PyTorch on an Apple M5 Pro (Metal), and 1.5 to
  2.8 times faster on an NVIDIA RTX 2070 laptop (CUDA). A 640x480 image with 1000 keypoints takes 5.0 ms on the M5 Pro
  and 1.7 ms on an RTX 4090. See [Accuracy and speed](accuracy-and-speed.md).
- **One small C API**: give it pixels, get back keypoint positions, scores and L2-normalized
  descriptors (128-dimensional from ALIKED, also for RaCo's keypoints, 64 from XFeat).
- **Grid mode**: keypoints spread over the whole image, the best of each grid cell instead of the best
  overall, with any model and backend.
- **Not in scope**: matching. The library stops at keypoints and descriptors; the demo's matcher lives in
  the demo.

:::{admonition} Try it in your browser
<a href="demo/index.html">The live demo</a> runs the library on your GPU through WebGPU: pick two images, see the
keypoints, the matches between them and the time each step takes. <a href="bench/index.html">The benchmark page</a>
times a fixed set of images, so numbers compare across machines. Both need a browser with WebGPU and
JavaScript promise integration (Chrome or Edge 137 or later).
:::

```{toctree}
:maxdepth: 2
:caption: Guide

install
quickstart
browser
accuracy-and-speed
```

```{toctree}
:maxdepth: 2
:caption: Reference

api
weights-format
references
```
