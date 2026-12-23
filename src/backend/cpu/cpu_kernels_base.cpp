// The kernels for the machine the compiler targets by default, and the choice between the versions.
#define JKP_KERNELS_FN cpu_kernels_base
#if defined(__ARM_NEON) && defined(__aarch64__)
#define JKP_KERNELS_NAME "neon"
#elif defined(__wasm_simd128__)
#define JKP_KERNELS_NAME "wasm-simd128"
#elif defined(__SSE2__) || defined(_M_X64)
#define JKP_KERNELS_NAME "sse2"
#else
#define JKP_KERNELS_NAME "scalar"
#endif
#include "backend/cpu/cpu_kernels.inl"

#include <cstdlib>
#include <string>

#if defined(_MSC_VER) && defined(_M_X64) && !defined(__clang__)
#include <intrin.h>
#endif

namespace jkp {
namespace {

bool machine_has(bool avx512) {
#if defined(_MSC_VER) && defined(_M_X64) && !defined(__clang__)
  int r[4];
  __cpuid(r, 0);
  if (r[0] < 7) return false;
  __cpuid(r, 1);
  const bool fma = r[2] & (1 << 12), xsave = r[2] & (1 << 27);
  if (!fma || !xsave) return false;
  const unsigned long long enabled = _xgetbv(0);  // what the system saves: 0x6 = YMM, 0xe6 = ZMM and masks
  __cpuidex(r, 7, 0);
  if (avx512) return (r[1] & (1 << 16)) && (enabled & 0xe6) == 0xe6;
  return (r[1] & (1 << 5)) && (enabled & 0x6) == 0x6;
#elif defined(__x86_64__)
  __builtin_cpu_init();
  if (!__builtin_cpu_supports("fma")) return false;
  return avx512 ? __builtin_cpu_supports("avx512f") != 0 : __builtin_cpu_supports("avx2") != 0;
#else
  (void)avx512;
  return false;
#endif
}

const CpuKernels& choose() {
  const char* env = std::getenv("JKP_CPU_ISA");
  const std::string want = env ? env : "";
  const bool any = want != "base" && want != "avx2" && want != "avx512";
  if ((any || want == "avx512") && cpu_kernels_avx512() && machine_has(true)) return *cpu_kernels_avx512();
  if ((any || want != "base") && cpu_kernels_avx2() && machine_has(false)) return *cpu_kernels_avx2();
  return *cpu_kernels_base();
}

}  // namespace

const CpuKernels& cpu_kernels() {
  static const CpuKernels& k = choose();
  return k;
}

}  // namespace jkp
