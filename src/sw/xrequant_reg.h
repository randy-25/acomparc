#ifndef XREQUANT_REG_H
#define XREQUANT_REG_H
#include <stdbool.h>
#include <stdint.h>

/* Validate before packing so fields cannot spill into one another. */
static inline bool xreqr_pack_cfg(unsigned mode, unsigned shift, uint64_t *cfg) {
    if (!cfg || mode > 4 || (mode == 4 ? shift > 31 : shift < 1 || shift > 63))
        return false;
    *cfg = (uint64_t)mode | ((uint64_t)shift << 3);
    return true;
}

#if defined(__riscv) && __riscv_xlen == 64
/* Proposed custom-2 allocation. Requires matching simulator/CPU support.
 * Volatile asm plus memory clobbers conservatively order setup and conversion
 * calls in the single-threaded bare-metal use. They are not hardware fences.
 * Use these helpers for all configuration accesses; do not mix other asm APIs.
 */
static inline void xreqr_cfg(uint64_t cfg) {
    __asm__ volatile (".insn r 0x5b, 0, 0, x0, %0, x0" :: "r"(cfg) : "memory");
}
static inline void xreqr_set_zp(int32_t zin, int32_t zout) {
    __asm__ volatile (".insn r 0x5b, 1, 0, x0, %0, %1"
                      :: "r"((int64_t)zin), "r"((int64_t)zout) : "memory");
}
static inline int64_t xreqr_scalar(uint64_t input, int64_t multiplier) {
    int64_t result;
    __asm__ volatile (".insn r 0x5b, 2, 0, %0, %1, %2"
                      : "=r"(result) : "r"(input), "r"(multiplier) : "memory");
    return result;
}
static inline uint64_t xreqr_p2(uint64_t inputs, int64_t multiplier) {
    uint64_t result;
    __asm__ volatile (".insn r 0x5b, 3, 0, %0, %1, %2"
                      : "=r"(result) : "r"(inputs), "r"(multiplier) : "memory");
    return result;
}
#endif
#endif
