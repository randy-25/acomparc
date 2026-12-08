#include <stdint.h>

// Ordinary scalar RISC-V baseline. No custom instructions or vector intrinsics.
// A and BT each contain 8 rows of 20 INT8 elements; C contains 8x8 INT32 elements.
// Keep the function in the section selected by Wally's existing linker script.
__attribute__((noinline, section(".text.init")))
void scalar_matmul_8x8(const int8_t *restrict a,
                       const int8_t *restrict bt,
                       int32_t *restrict c)
{
    for (unsigned row = 0; row < 8; ++row) {
        for (unsigned col = 0; col < 8; ++col) {
            int32_t sum = 0;
            for (unsigned k = 0; k < 20; ++k)
                sum += (int32_t)a[row * 20 + k] * (int32_t)bt[col * 20 + k];
            c[row * 8 + col] = sum;
        }
    }
}
