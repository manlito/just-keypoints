// Compiled with AVX2 and FMA enabled (CMakeLists.txt); without them the build has no such version.
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER)) && !defined(__AVX512F__)
#define JKP_KERNELS_FN cpu_kernels_avx2
#define JKP_KERNELS_NAME "avx2"
#include "backend/cpu/cpu_kernels.inl"
#else
#include "backend/cpu/cpu_kernels.h"
const jkp::CpuKernels* jkp::cpu_kernels_avx2() { return nullptr; }
#endif
