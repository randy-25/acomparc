#include <stdint.h>

// Q-projection dimensions: A[32][128], BT[128][128], C[32][128].
// Raw signed INT8 products accumulated to INT32; no zero-point/requantization.
__attribute__((noinline, section(".text.init")))
void scalar_matmul_qproj(const int8_t *restrict a,
                         const int8_t *restrict bt,
                         int32_t *restrict c)
{
    for (unsigned row = 0; row < 32; ++row) {
        for (unsigned col = 0; col < 128; ++col) {
            int32_t sum = 0;
            for (unsigned k = 0; k < 128; ++k)
                sum += (int32_t)a[row * 128 + k] * (int32_t)bt[col * 128 + k];
            c[row * 128 + col] = sum;
        }
    }
}
