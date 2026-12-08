#include <stdint.h>
#include "projection.h"

/* Shape and input zero point of the first TinyStories Q projection. */
enum { TOKENS = 32, FEATURES = 128, INPUT_ZERO_POINT = -17 };

static _Alignas(64) int8_t input[TOKENS * FEATURES];
static _Alignas(64) const int8_t weights[FEATURES * FEATURES] = {
    [0] = 1,
    [FEATURES + 1] = -2,
    [FEATURES * FEATURES - 1] = 3,
};
static _Alignas(64) int32_t output[TOKENS * FEATURES];

static int8_t activation(unsigned int token, unsigned int k)
{
    return (int8_t)((int)((3u * token + 5u * k) & 63u) - 32);
}

int main(void)
{
    /* Dirty the first output cache block and write A from the CPU. */
    volatile int32_t *cached_output = output;
    for (unsigned int n = 0; n < 64u / sizeof(*cached_output); ++n) {
        cached_output[n] = INT32_C(1234567);
    }
    for (unsigned int t = 0; t < TOKENS; ++t) {
        for (unsigned int k = 0; k < FEATURES; ++k) {
            input[t * FEATURES + k] = activation(t, k);
        }
    }

    projection_accumulate_i8(input, weights, 0, output, TOKENS, FEATURES,
                             FEATURES, INPUT_ZERO_POINT);

    for (unsigned int t = 0; t < TOKENS; ++t) {
        for (unsigned int n = 0; n < FEATURES; ++n) {
            const int32_t expected = (activation(t, n) - INPUT_ZERO_POINT) *
                                     weights[n * FEATURES + n];
            if (output[t * FEATURES + n] != expected) {
                return 1;
            }
        }
    }
    return 0;
}
