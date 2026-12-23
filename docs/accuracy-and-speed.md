# Accuracy and speed

## Agreement with the original

Every backend is checked against the original PyTorch ALIKED (`aliked-n16`) on sample images (31 for the CPU
backend, 57 for the GPU backends), in threshold and top-k mode. In FP32:

| Backend | Keypoint sets | Position error | Score error | Descriptor cosine |
|---|---|---|---|---|
| CPU | identical | <= 1.3e-4 px | <= 5e-5 | >= 1 - 5e-10 |
| CUDA | identical | <= 2.6e-4 px | <= 7e-5 | >= 1 - 2e-9 |
| Metal | identical | <= 2.6e-4 px | <= 8e-5 | >= 1 - 4e-9 |
| WebGPU (native) | identical | <= 2.4e-4 px | <= 7.6e-5 | >= 1 - 3.6e-9 |

Every intermediate tensor of the network is also compared with a reference forward pass that matches the
original; on every backend they agree within 3.1e-5. Keypoints whose scores nearly tie can come out in another
order on the GPU backends: the same set, in a different order.

### FP16

FP16 stores feature maps and weights as 16-bit floats. Against FP32 on the same backend: 98.7-100 % of the
keypoints are found within 1 px (mean 99.6-99.9 %), those move by at most 0.002 px (median), scores differ by at
most 0.04, and descriptors by about 2e-5 in cosine similarity on average. Against the original, at least 99.3 % of
the keypoints are the same (mean 99.8 %).

## Speed

Milliseconds per image, from an 8-bit image in host memory to keypoints and descriptors in host memory, with
1000 keypoints; median of warm runs.

| Size | Metal FP32 | Metal FP16 | PyTorch MPS | CUDA FP32 | CUDA FP16 | PyTorch CUDA |
|---|---|---|---|---|---|---|
| 640x480 | 5.0 | 4.1 | 13.1 | 10.5 | 6.4 | 15.6 |
| 1241x376 | 6.5 | 5.1 | 19.2 | 13.1 | 8.0 | 22.2 |
| 1024x768 | 8.8 | 6.6 | 28.9 | 14.9 | 12.3 | 31.8 |
| 1920x1080 | 19.5 | 14.3 | 74.8 | 34.2 | 28.4 | 77.3 |

Metal and MPS on an M5 Pro (macOS 26); CUDA on an RTX 2070 Max-Q laptop (i7-9750H, CUDA 13.4, PyTorch 2.15).
PyTorch runs the original ALIKED. The CPU backend on the M5 Pro: 11.3 ms at 640x480, 16.7 ms at 1241x376, 24.9 ms at
1024x768 and 60.4 ms at 1920x1080. CPU times on the laptop, here and below, are from an earlier version and were
not measured again; the CPU backend has since become 3 to 4.5 times faster on the M5 Pro.

On an RTX 4090 (CUDA 13.2, `sm_89`):

| Size | RTX 4090 CUDA FP32 | RTX 4090 CUDA FP16 |
|---|---|---|
| 640x480 | 1.7 | 1.0 |
| 1241x376 | 1.9 | 1.1 |
| 1024x768 | 2.5 | 1.4 |
| 1920x1080 | 5.4 | 2.8 |

The RTX 2070 and RTX 4090 times on this page, for all models, are from before the latest CUDA speedups. Those were
measured on an NVIDIA L4 (a 72 W server GPU, CUDA 13.2, `sm_89`), old and new builds alternated:

| Size | FP32 before | FP32 now | FP16 before | FP16 now |
|---|---|---|---|---|
| 640x480 | 3.2 | 2.4 | 1.7 | 1.7 |
| 1241x376 | 4.7 | 3.3 | 2.5 | 2.2 |
| 1024x768 | 6.9 | 4.9 | 3.4 | 3.1 |
| 1920x1080 | 17.6 | 12.8 | 8.2 | 7.5 |

WebGPU, natively through Dawn on the same M5 Pro (Metal) and RTX 2070 Max-Q laptop (Vulkan):

| Size | M5 Metal FP32 | M5 WebGPU FP32 | M5 WebGPU FP16 | RTX 2070 WebGPU FP32 | RTX 2070 WebGPU FP16 |
|---|---|---|---|---|---|
| 640x480 | 5.0 | 6.3 | 5.9 | 12.6 | 11.3 |
| 1241x376 | 6.5 | 7.7 | 7.0 | 14.0 | 12.5 |
| 1024x768 | 8.8 | 10.3 | 9.2 | 18.4 | 16.4 |
| 1920x1080 | 19.5 | 22.9 | 20.5 | 42.2 | 37.9 |

In Chrome on the same machine: 12-13 ms at 640x480 in FP32 and 10 ms in FP16. <a href="bench/index.html">The benchmark
page</a> measures the same sizes in your browser, for ALIKED or RaCo.

For comparison, the ALIKED paper reports 12.9 ms for `aliked-n16` at 640x480 with 1000 keypoints (PyTorch,
RTX 2060).

## XFeat

Against the original `XFeat.detectAndCompute` on 59 images (320 px to 2522x818), top 4096 keypoints:

| Backend | Keypoint sets | Position error | Score error | Descriptor cosine |
|---|---|---|---|---|
| CPU | identical | 0 | <= 2.7e-5 | >= 1 - 5.4e-11 |
| CUDA | identical | 0 | <= 5.5e-6 | >= 1 - 5.3e-11 |
| Metal | identical | 0 | <= 2.7e-5 | >= 1 - 1.9e-10 |
| WebGPU (native) | identical | 0 | <= 5.3e-6 | >= 1 - 1.1e-10 |

Keypoints are pixels of the network's image, so a keypoint found by both is at exactly the same place. In FP16 on
Metal and WebGPU, 99.0 % or more of the keypoints are the same (mean 99.4 %); on CUDA 98.97 % or more (mean
99.4 %), descriptor cosine >= 1 - 2.9e-4. Milliseconds per image, top-k 1000, M5 Pro:

| Size | CPU | Metal FP32 | Metal FP16 | WebGPU FP32 | WebGPU FP16 | PyTorch MPS |
|---|---|---|---|---|---|---|
| 640x480 | 4.2 | 2.0 | 1.8 | 3.3 | 3.3 | 4.3 |
| 1241x376 | 5.5 | 2.5 | 2.1 | 3.5 | 3.5 | 4.3 |
| 1024x768 | 7.9 | 3.2 | 2.7 | 4.4 | 4.3 | 5.5 |
| 1920x1080 | 18.8 | 7.4 | 5.7 | 10.0 | 9.5 | 9.9 |

On the RTX 2070 Max-Q laptop (i7-9750H, CUDA 13.4, Dawn Vulkan, PyTorch 2.15):

| Size | CPU | CUDA FP32 | CUDA FP16 | WebGPU FP32 | WebGPU FP16 | PyTorch CUDA |
|---|---|---|---|---|---|---|
| 640x480 | 21.4 | 4.2 | 2.6 | 4.7 | 4.9 | 10.1 |
| 1241x376 | 24.7 | 4.5 | 3.2 | 4.5 | 4.3 | 9.0 |
| 1024x768 | 51.0 | 6.4 | 4.8 | 6.4 | 5.7 | 9.3 |
| 1920x1080 | 110.7 | 14.8 | 12.1 | 15.7 | 14.9 | 17.5 |

On an RTX 4090 (CUDA 13.2, `sm_89`):

| Size | RTX 4090 CUDA FP32 | RTX 4090 CUDA FP16 |
|---|---|---|
| 640x480 | 1.0 | 0.5 |
| 1241x376 | 1.0 | 0.6 |
| 1024x768 | 1.4 | 0.7 |
| 1920x1080 | 2.4 | 1.4 |

On an NVIDIA L4 (CUDA 13.2, `sm_89`), before and after the latest CUDA speedups; FP16 did not change:

| Size | FP32 before | FP32 now | FP16 |
|---|---|---|---|
| 640x480 | 1.5 | 1.2 | 0.7 |
| 1241x376 | 1.8 | 1.3 | 0.9 |
| 1024x768 | 2.5 | 2.0 | 1.2 |
| 1920x1080 | 6.0 | 4.6 | 2.7 |

Shared-memory tiled 3x3 convolutions, Apple Silicon `simdgroup_matrix` kernels on Metal, Turing+ PTX Tensor Core
`mma.sync` kernels in CUDA FP16 (with coalesced shared-memory epilogues), fused residual 1x1 convolutions, direct
lazy-pyramid 3x3 convolutions, coalesced CHW32 SDDH pyramid sampling, single-pass 2D max-pooling and device-side radix
top-k selection (zero host round trips) keep Metal, CUDA, and WebGPU ahead of PyTorch across all sizes.

## RaCo

Milliseconds per image, top-k 1000 (FP32 only; fused reflect-padded 3x3 and 5x5 convolutions and lazy pyramid
concatenation):

| Size | M5 CPU | M5 Metal FP32 | M5 WebGPU FP32 | RTX 2070 CPU | RTX 2070 CUDA FP32 | RTX 2070 WebGPU FP32 | RTX 4090 CUDA FP32 |
|---|---|---|---|---|---|---|---|
| 640x480 | 63.2 | 22.7 | 25.7 | 418.3 | 45.6 | 33.1 | 4.2 |
| 1241x376 | 101.6 | 34.2 | 38.7 | | | | |
| 1024x768 | 166.5 | 56.5 | 61.1 | 1343.5 | 111.3 | 76.3 | 10.2 |
| 1920x1080 | 453.9 | 151.0 | 159.6 | 3564.1 | 293.9 | 200.0 | 27.6 |

RaCo's time goes mostly into the 3x3 convolutions of its covariance head, so it depends on fused multiply-adds. The
RTX 2070 and RTX 4090 columns are from before the CUDA backend used them, which is why WebGPU is faster than CUDA on
the RTX 2070 there. On the CPU and on CUDA, wide 3x3 convolutions use the Winograd algorithm.

On an NVIDIA L4 (CUDA 13.2, `sm_89`), before and after the latest CUDA speedups:

| Size | FP32 before | FP32 now |
|---|---|---|
| 640x480 | 15.5 | 9.6 |
| 1241x376 | 26.4 | 15.0 |
| 1024x768 | 43.3 | 25.1 |
| 1920x1080 | 115.7 | 67.3 |
