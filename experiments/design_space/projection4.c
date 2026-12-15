#include "projection.h"

// Software-only scheduling change. Keep four independent accumulators and
// reuse each centered activation across adjacent rows of the weight matrix.
void projection_accumulate_i8(const int8_t *a, const int8_t *bt,
                              const int32_t *bias, int32_t *c,
                              size_t rows, size_t k, size_t cols, int32_t zp)
{
    if (!rows || !cols) return;
    if (rows > 1023 || cols > 1023 || !k || k > 1023) __builtin_trap();
    for (size_t t = 0; t < rows; ++t) {
        size_t o = 0;
        for (; o + 4 <= cols; o += 4) {
            int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            const int8_t *w = bt + o*k;
            for (size_t i = 0; i < k; ++i) {
                int32_t x = a[t*k+i] - zp;
                s0 += x*w[i];
                s1 += x*w[k+i];
                s2 += x*w[2*k+i];
                s3 += x*w[3*k+i];
            }
            c[t*cols+o] = s0;
            c[t*cols+o+1] = s1;
            c[t*cols+o+2] = s2;
            c[t*cols+o+3] = s3;
        }
        for (; o < cols; ++o) {
            int32_t sum = 0;
            for (size_t i = 0; i < k; ++i) sum += (a[t*k+i]-zp)*bt[o*k+i];
            c[t*cols+o] = sum;
        }
    }
    if (bias)
        for (size_t t = 0; t < rows; ++t)
            for (size_t o = 0; o < cols; ++o) c[t*cols+o] += bias[o];
}
