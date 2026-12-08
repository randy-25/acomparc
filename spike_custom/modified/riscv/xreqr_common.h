#ifndef RISCV_XREQR_COMMON_H
#define RISCV_XREQR_COMMON_H

#include <cstdint>
#include <limits>
#include "trap.h"

namespace xreqr {

// Decode a two's-complement field without out-of-range unsigned-to-signed casts.
// Internal callers use widths 8, 32 or 64.
inline int64_t signed_bits(uint64_t raw, unsigned width)
{
  const uint64_t mask = width == 64 ? UINT64_MAX : (UINT64_C(1) << width) - 1;
  raw &= mask;
  if ((raw & (UINT64_C(1) << (width - 1))) == 0)
    return static_cast<int64_t>(raw);
  return -1 - static_cast<int64_t>((~raw) & mask);
}

inline void check_parameters(
    uint64_t cfg, bool cfg_valid, bool zp_valid, bool packed,
    int64_t multiplier, int32_t input_zp, int32_t output_zp,
    insn_bits_t instruction)
{
  const unsigned mode = static_cast<unsigned>(cfg & 7);
  const unsigned shift = static_cast<unsigned>((cfg >> 3) & 63);

  bool valid = cfg_valid && zp_valid && (cfg >> 9) == 0 && mode <= 4;
  valid = valid && (mode == 4 ? shift <= 31 : shift >= 1);
  valid = valid && (!packed || mode == 2 || mode == 4);
  valid = valid && (mode == 3 || input_zp == 0);
  valid = valid && ((mode != 0 && mode != 3) || output_zp == 0);
  valid = valid && (mode != 4 ||
      (multiplier >= 1 && multiplier <= std::numeric_limits<int32_t>::max()));

  if (!valid)
    throw trap_illegal_instruction(instruction);
}

// Caller MUST run check_parameters first, then pass the decoded mode/shift.
// Returns the signed integer result; packing or WRITE_RD belongs to the handler.
inline int64_t convert(
    uint64_t raw_input, int64_t multiplier, unsigned mode, unsigned shift,
    int32_t input_zp, int32_t output_zp, insn_bits_t instruction)
{
  const unsigned width = mode <= 1 ? 64 : mode == 3 ? 8 : 32;
  int64_t input = signed_bits(raw_input, width);
  if (mode == 3)
    input -= static_cast<int64_t>(input_zp); // Widened centering fits INT64.

  int64_t product = input;
  if (mode != 0 && __builtin_mul_overflow(input, multiplier, &product))
    throw trap_xrequant_overflow(instruction);

  const unsigned first_shift = mode == 4 ? 31 : shift;
  const int64_t rounding_offset = INT64_C(1) << (first_shift - 1);
  int64_t rounded_product;
  if (__builtin_add_overflow(product, rounding_offset, &rounded_product))
    throw trap_xrequant_overflow(instruction);

  // Spike's decode.h requires arithmetic signed right shift on its host.
  // Rplus: nearest, with exact ties toward positive infinity.
  int64_t shifted = rounded_product >> first_shift;

  if (mode == 4) {
    // Raway: nearest, ties away from zero. Shift zero is an exact bypass.
    const int64_t mask = (INT64_C(1) << shift) - 1;
    const int64_t remainder = shifted & mask;
    const int64_t threshold = (mask >> 1) + (shifted < 0);
    shifted = (shifted >> shift) + (remainder > threshold);
  }

  if (mode == 0 || mode == 3) {
    if (shifted < std::numeric_limits<int32_t>::min() ||
        shifted > std::numeric_limits<int32_t>::max())
      throw trap_xrequant_overflow(instruction);
    return shifted;
  }

  int64_t result;
  if (__builtin_add_overflow(shifted, static_cast<int64_t>(output_zp), &result))
    throw trap_xrequant_overflow(instruction);

  if (result < -128) result = -128;
  else if (result > 127) result = 127;
  return result;
}

} // namespace xreqr
#endif
