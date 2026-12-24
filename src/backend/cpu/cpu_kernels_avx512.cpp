// Compiled with AVX-512F and FMA enabled (CMakeLists.txt); without them the build has no such version.
#if defined(__AVX512F__) && (defined(__FMA__) || defined(_MSC_VER))
#define JKP_KERNELS_FN cpu_kernels_avx512
#define JKP_KERNELS_NAME "avx512"
#include "backend/cpu/cpu_kernels.inl"
#else
#include "backend/cpu/cpu_kernels.h"
const jkp::CpuKernels* jkp::cpu_kernels_avx512() { return nullptr; }
#endif
