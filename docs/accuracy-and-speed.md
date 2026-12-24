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

### XFeat

Against the original `XFeat.detectAndCompute` on 59 images (320 px to 2522x818), top 4096 keypoints:

| Backend | Keypoint sets | Position error | Score error | Descriptor cosine |
|---|---|---|---|---|
| CPU | identical | 0 | <= 2.7e-5 | >= 1 - 5.4e-11 |
| CUDA | identical | 0 | <= 5.5e-6 | >= 1 - 5.3e-11 |
| Metal | identical | 0 | <= 2.7e-5 | >= 1 - 1.9e-10 |
| WebGPU (native) | identical | 0 | <= 5.3e-6 | >= 1 - 1.1e-10 |

Keypoints are pixels of the network's image, so a keypoint found by both is at exactly the same place. In FP16 on
Metal and WebGPU, 99.0 % or more of the keypoints are the same (mean 99.4 %); on CUDA 98.97 % or more (mean
99.4 %), descriptor cosine >= 1 - 2.9e-4.

## Speed

Milliseconds per image, from an 8-bit image in host memory to keypoints and descriptors in host memory, with
1000 keypoints; median of warm runs. In parentheses, how many times faster that is than the original model in
PyTorch on the same GPU. RaCo runs in FP32 only and its original was not timed; on the M5 Pro it is compared with
this library's CPU backend.

| GPU | Machine | Library version |
|---|---|---|
| Apple M5 Pro | macOS 26 | 0.1.7 |
| NVIDIA RTX 2070 Max-Q (Turing) | laptop, i7-9750H, CUDA 13.4, PyTorch 2.15 | 0.1.4 |
| NVIDIA RTX 4090 (Ada Lovelace) | CUDA 13.2 | 0.1.6 |
| NVIDIA L4 (Ada Lovelace) | 72 W server card, CUDA 13.2 | 0.1.7 |

WebGPU runs natively, through Dawn: on Metal on the M5 Pro, on Vulkan on the RTX 2070.

### Apple M5 Pro

ALIKED:

| Size | PyTorch MPS | CPU | Metal FP32 | Metal FP16 | WebGPU FP32 | WebGPU FP16 |
|---|---|---|---|---|---|---|
| 640x480 | 13.1 | 11.3 (1.2x) | 5.0 (2.6x) | 4.1 (3.2x) | 6.3 (2.1x) | 5.9 (2.2x) |
| 1241x376 | 19.2 | 16.7 (1.1x) | 6.5 (3.0x) | 5.1 (3.8x) | 7.7 (2.5x) | 7.0 (2.7x) |
| 1024x768 | 28.9 | 24.9 (1.2x) | 8.8 (3.3x) | 6.6 (4.4x) | 10.3 (2.8x) | 9.2 (3.1x) |
| 1920x1080 | 74.8 | 60.4 (1.2x) | 19.5 (3.8x) | 14.3 (5.2x) | 22.9 (3.3x) | 20.5 (3.6x) |

XFeat:

| Size | PyTorch MPS | CPU | Metal FP32 | Metal FP16 | WebGPU FP32 | WebGPU FP16 |
|---|---|---|---|---|---|---|
| 640x480 | 4.3 | 4.2 (1.0x) | 2.0 (2.1x) | 1.8 (2.4x) | 3.3 (1.3x) | 3.3 (1.3x) |
| 1241x376 | 4.3 | 5.5 (0.8x) | 2.5 (1.7x) | 2.1 (2.0x) | 3.5 (1.2x) | 3.5 (1.2x) |
| 1024x768 | 5.5 | 7.9 (0.7x) | 3.2 (1.7x) | 2.7 (2.0x) | 4.4 (1.2x) | 4.3 (1.3x) |
| 1920x1080 | 9.9 | 18.8 (0.5x) | 7.4 (1.3x) | 5.7 (1.7x) | 10.0 (1.0x) | 9.5 (1.0x) |

RaCo, compared with the CPU backend:

| Size | CPU | Metal FP32 | WebGPU FP32 |
|---|---|---|---|
| 640x480 | 63.2 | 22.7 (2.8x) | 25.7 (2.5x) |
| 1241x376 | 101.6 | 34.2 (3.0x) | 38.7 (2.6x) |
| 1024x768 | 166.5 | 56.5 (2.9x) | 61.1 (2.7x) |
| 1920x1080 | 453.9 | 151.0 (3.0x) | 159.6 (2.8x) |

In Chrome on the same machine, ALIKED takes 12-13 ms at 640x480 in FP32 and 10 ms in FP16.
<a href="bench/index.html">The benchmark page</a> measures the same sizes in your browser, for ALIKED or RaCo.

### NVIDIA Turing: RTX 2070 Max-Q

ALIKED:

| Size | PyTorch CUDA | CUDA FP32 | CUDA FP16 | WebGPU FP32 | WebGPU FP16 |
|---|---|---|---|---|---|
| 640x480 | 15.6 | 10.5 (1.5x) | 6.4 (2.4x) | 12.6 (1.2x) | 11.3 (1.4x) |
| 1241x376 | 22.2 | 13.1 (1.7x) | 8.0 (2.8x) | 14.0 (1.6x) | 12.5 (1.8x) |
| 1024x768 | 31.8 | 14.9 (2.1x) | 12.3 (2.6x) | 18.4 (1.7x) | 16.4 (1.9x) |
| 1920x1080 | 77.3 | 34.2 (2.3x) | 28.4 (2.7x) | 42.2 (1.8x) | 37.9 (2.0x) |

For reference, the ALIKED paper reports 12.9 ms at 640x480 with 1000 keypoints (PyTorch, RTX 2060).

XFeat:

| Size | PyTorch CUDA | CUDA FP32 | CUDA FP16 | WebGPU FP32 | WebGPU FP16 |
|---|---|---|---|---|---|
| 640x480 | 10.1 | 4.2 (2.4x) | 2.6 (3.9x) | 4.7 (2.1x) | 4.9 (2.1x) |
| 1241x376 | 9.0 | 4.5 (2.0x) | 3.2 (2.8x) | 4.5 (2.0x) | 4.3 (2.1x) |
| 1024x768 | 9.3 | 6.4 (1.5x) | 4.8 (1.9x) | 6.4 (1.5x) | 5.7 (1.6x) |
| 1920x1080 | 17.5 | 14.8 (1.2x) | 12.1 (1.4x) | 15.7 (1.1x) | 14.9 (1.2x) |

RaCo:

| Size | CUDA FP32 | WebGPU FP32 |
|---|---|---|
| 640x480 | 45.6 | 33.1 |
| 1024x768 | 111.3 | 76.3 |
| 1920x1080 | 293.9 | 200.0 |

### NVIDIA Ada Lovelace: RTX 4090 and L4

CUDA backend. The original models were not timed on these two GPUs.

RTX 4090:

| Size | ALIKED FP32 | ALIKED FP16 | XFeat FP32 | XFeat FP16 | RaCo FP32 |
|---|---|---|---|---|---|
| 640x480 | 1.7 | 1.0 | 1.0 | 0.5 | 4.2 |
| 1241x376 | 1.9 | 1.1 | 1.0 | 0.6 | |
| 1024x768 | 2.5 | 1.4 | 1.4 | 0.7 | 10.2 |
| 1920x1080 | 5.4 | 2.8 | 2.4 | 1.4 | 27.6 |

L4:

| Size | ALIKED FP32 | ALIKED FP16 | XFeat FP32 | XFeat FP16 | RaCo FP32 |
|---|---|---|---|---|---|
| 640x480 | 2.4 | 1.7 | 1.2 | 0.7 | 9.6 |
| 1241x376 | 3.3 | 2.2 | 1.3 | 0.9 | 15.0 |
| 1024x768 | 4.9 | 3.1 | 2.0 | 1.2 | 25.1 |
| 1920x1080 | 12.8 | 7.5 | 4.6 | 2.7 | 67.3 |
