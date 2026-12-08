#include "bench.h"
#include "xrequant_reg.h"

static inline void setup(const Params *p) {
    xreqr_cfg((uint64_t)p->mode | ((uint64_t)p->shift << 3));
    xreqr_set_zp(p->zin, p->zout);
}

__attribute__((noinline))
void requant_scalar(const int32_t *restrict x, int8_t *restrict y, size_t n, const Params *p) {
    setup(p); // Included in every timed invocation, including N=0.
    const int64_t m = p->multiplier;
    for (size_t i = 0; i < n; ++i)
        y[i] = (int8_t)xreqr_scalar((uint64_t)(int64_t)x[i], m);
}

__attribute__((noinline))
void requant_p2(const int32_t *restrict x, int8_t *restrict y, size_t n, const Params *p) {
    setup(p);
    const int64_t m = p->multiplier;
    size_t i = 0;
    // Inputs start 64-byte aligned; each pair starts at an 8-byte boundary.
    // Output starts aligned and advances by two bytes. Direct LD/SH avoid
    // strict-aliasing violations and unnecessary C packing instructions.
    for (; i + 1 < n; i += 2) {
        uint64_t raw;
        __asm__ volatile ("ld %0, 0(%1)" : "=r"(raw) : "r"(x+i) : "memory");
        const uint64_t result = xreqr_p2(raw, m);
        __asm__ volatile ("sh %0, 0(%1)" :: "r"(result), "r"(y+i) : "memory");
    }
    if (i < n)
        y[i] = (int8_t)xreqr_scalar((uint64_t)(int64_t)x[i], m);
}
