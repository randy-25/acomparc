#include "requantization.h"
#include "xrequant_reg/include/xrequant_reg.h"

static inline void setup(unsigned int mode, unsigned int shift,
                         int32_t input_zero_point, int32_t output_zero_point,
                         size_t count)
{
    uint64_t cfg;
    if (count > UINT32_MAX || !xreqr_pack_cfg(mode, shift, &cfg)) {
        __builtin_trap();
    }
    /* Each call owns its configuration, including the first call after reset. */
    xreqr_cfg(cfg);
    xreqr_set_zp(input_zero_point, output_zero_point);
}

void requantize_shift_i64_to_i32(const int64_t *input, int32_t *output,
                                size_t count, unsigned int shift)
{
    if (count == 0) {
        return;
    }
    setup(0, shift, 0, 0, count);
    for (size_t i = 0; i < count; ++i) {
        output[i] = (int32_t)xreqr_scalar((uint64_t)input[i], 0);
    }
}

void requantize_i64_to_i8(const int64_t *input, int8_t *output, size_t count,
                          int64_t multiplier, unsigned int shift,
                          int32_t output_zero_point)
{
    if (count == 0) {
        return;
    }
    setup(1, shift, 0, output_zero_point, count);
    for (size_t i = 0; i < count; ++i) {
        output[i] = (int8_t)xreqr_scalar((uint64_t)input[i], multiplier);
    }
}

static inline void convert_i32_pairs(const int32_t *input, int8_t *output,
                                     size_t count, int64_t multiplier)
{
    size_t i = 0;
    for (; i + 1 < count; i += 2) {
        /* The API allows ordinary INT32 input and byte-aligned INT8 output. */
        const uint64_t packed = (uint32_t)input[i] |
                                ((uint64_t)(uint32_t)input[i + 1] << 32);
        const uint64_t converted = xreqr_p2(packed, multiplier);
        output[i] = (int8_t)(uint8_t)converted;
        output[i + 1] = (int8_t)(uint8_t)(converted >> 8);
    }
    if (i < count) {
        output[i] = (int8_t)xreqr_scalar((uint32_t)input[i], multiplier);
    }
}

void requantize_i32_to_i8(const int32_t *input, int8_t *output, size_t count,
                          int64_t multiplier, unsigned int shift,
                          int32_t output_zero_point)
{
    if (count == 0) {
        return;
    }
    setup(2, shift, 0, output_zero_point, count);
    convert_i32_pairs(input, output, count, multiplier);
}

void requantize_i8_to_i32(const int8_t *input, int32_t *output, size_t count,
                          int64_t multiplier, unsigned int shift,
                          int32_t input_zero_point)
{
    if (count == 0) {
        return;
    }
    setup(3, shift, input_zero_point, 0, count);
    for (size_t i = 0; i < count; ++i) {
        output[i] = (int32_t)xreqr_scalar((uint8_t)input[i], multiplier);
    }
}

void requantize_two_round_i32_to_i8(const int32_t *input, int8_t *output,
                                    size_t count, int32_t q31_multiplier,
                                    unsigned int second_right_shift,
                                    int32_t output_zero_point)
{
    if (count == 0) {
        return;
    }
    if (q31_multiplier <= 0) {
        __builtin_trap();
    }
    setup(4, second_right_shift, 0, output_zero_point, count);
    convert_i32_pairs(input, output, count, q31_multiplier);
}
