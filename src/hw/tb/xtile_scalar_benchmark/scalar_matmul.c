#include <stdint.h>

// Ordinary scalar RISC-V baseline. No custom instructions or vector intrinsics.
// Keep the function in the section selected by Wally's existing linker script.
__attribute__((noinline, section(".text.init")))
void scalar_matmul_8x8(const int8_t *restrict a,
                       const int8_t *restrict bt,
                       int32_t *restrict c)
{
    for (unsigned row = 0; row < 8; ++row) {
        for (unsigned col = 0; col < 8; ++col) {
            int32_t sum = 0;
            for (unsigned k = 0; k < 8; ++k)
                sum += (int32_t)a[row * 8 + k] * (int32_t)bt[col * 8 + k];
            c[row * 8 + col] = sum;
        }
    }
}
