#include "projection.h"
#include "requantization.h"
#include "qproj_data.h"
#include "qproj_y_ref.h"

extern volatile uint64_t full_chain_counters[][2];
static _Alignas(64) int32_t acc[4096];
static _Alignas(64) int8_t y[4096];

// Export PC boundaries for the independent Spike histogram check.
#define SAMPLE(label, cycles, retired) \
    __asm__ volatile (".globl " #label "\n" #label ":\n" \
                      "csrr %0, mcycle\ncsrr %1, minstret" \
                      : "=r"(cycles), "=r"(retired) :: "memory")

int main(void)
{
    uint64_t c0, c1, c2, i0, i1, i2;
    SAMPLE(begin_projection, c0, i0);
    projection_accumulate_i8(input, weights, NULL, acc, 32, 128, 128, INPUT_ZERO_POINT);
    SAMPLE(begin_conversion, c1, i1);
    requantize_i32_to_i8(acc, y, 4096, INT64_C(1205592262), 39, -17);
    SAMPLE(end_conversion, c2, i2);
    full_chain_counters[0][0] = i1-i0;
    full_chain_counters[0][1] = c1-c0;
    full_chain_counters[1][0] = i2-i1;
    full_chain_counters[1][1] = c2-c1;
    for (size_t i = 0; i < 4096; ++i)
        if (acc[i] != expected_acc[i] || y[i] != expected_y[i]) return 1;
    return 0;
}
