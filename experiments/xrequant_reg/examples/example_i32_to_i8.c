#include "xrequant_reg.h"
#include <stddef.h>

#if !defined(__riscv) || __riscv_xlen != 64
#error "Compile this example for the modified RV64 target"
#endif

/* Non-overlapping buffers; src must have normal INT32 alignment.
 * Runtime arithmetic overflow still raises the instruction's exception.
 */
bool convert_i32_to_i8(const int32_t *src, int8_t *dst, size_t count,
                       int64_t multiplier, unsigned shift, int32_t zout) {
    uint64_t cfg;
    if (!xreqr_pack_cfg(2, shift, &cfg)) return false;
    if (!count) return true;
    xreqr_cfg(cfg);
    xreqr_set_zp(0, zout);
    size_t i = 0;
    for (; count - i >= 2; i += 2) {
        // Explicit loads/packing are portable for 4-byte-aligned INT32 input;
        // an aligned little-endian assembly kernel can use LD/P2/SH directly.
        const uint64_t pair = (uint64_t)(uint32_t)src[i] |
                              ((uint64_t)(uint32_t)src[i + 1] << 32);
        const uint64_t result = xreqr_p2(pair, multiplier);
        const int lo = (int)(result & 255);
        const int hi = (int)((result >> 8) & 255);
        dst[i] = (int8_t)(lo < 128 ? lo : lo - 256);
        dst[i + 1] = (int8_t)(hi < 128 ? hi : hi - 256);
    }
    if (i < count) dst[i] = (int8_t)xreqr_scalar((uint64_t)(uint32_t)src[i], multiplier);
    return true;
}
