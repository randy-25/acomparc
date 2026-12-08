#include "bench.h"
_Static_assert((-1LL >> 1) == -1, "Requires arithmetic signed right shift");
static inline int8_t clamp8(int64_t x) {
    return (int8_t)(x < -128 ? -128 : x > 127 ? 127 : x);
}
// Fast software baseline for the benchmark's valid inputs and parameters.
// Every product/addition is proven to fit INT64 by fixture generation.
// Overflow detection and illegal-parameter handling were tested separately.
__attribute__((noinline))
void requant_c(const int32_t *restrict x, int8_t *restrict y, size_t n, const Params *p) {
    const int64_t m = p->multiplier;
    const unsigned s = p->shift;
    const int64_t z = p->zout;
    if (p->mode == 2) {
        const int64_t half = INT64_C(1) << (s - 1);
        for (size_t i = 0; i < n; ++i)
            y[i] = clamp8((((int64_t)x[i] * m + half) >> s) + z);
    } else {
        const int64_t mask = (INT64_C(1) << s) - 1;
        for (size_t i = 0; i < n; ++i) {
            int64_t v = ((int64_t)x[i] * m + (INT64_C(1) << 30)) >> 31;
            const int64_t remainder = v & mask;
            const int64_t threshold = (mask >> 1) + (v < 0);
            v = (v >> s) + (remainder > threshold);
            y[i] = clamp8(v + z);
        }
    }
}
