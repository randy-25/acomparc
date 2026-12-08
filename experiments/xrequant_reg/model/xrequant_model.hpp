#ifndef XREQUANT_REGISTER_MODEL_HPP
#define XREQUANT_REGISTER_MODEL_HPP

#include <array>
#include <cstdint>
#include <limits>

namespace xreqr {
using wide = __int128;
constexpr uint32_t opcode = 0x5b; // Proposed custom-2 allocation.
struct Fault { unsigned cause; uint32_t instruction; };

inline int64_t signed_bits(uint64_t raw, unsigned width) {
    const uint64_t mask = width == 64 ? UINT64_MAX : (UINT64_C(1) << width) - 1;
    raw &= mask;
    if (!(raw & (UINT64_C(1) << (width - 1)))) return static_cast<int64_t>(raw);
    return -1 - static_cast<int64_t>((~raw) & mask);
}

class Machine {
    std::array<uint64_t, 32> regs_{};
    bool cfg_valid_ = false, zp_valid_ = false;
    unsigned mode_ = 0, shift_ = 0;
    int64_t zin_ = 0, zout_ = 0;

    static int64_t checked(wide value, uint32_t insn) {
        if (value < std::numeric_limits<int64_t>::min() ||
            value > std::numeric_limits<int64_t>::max()) throw Fault{25, insn};
        return static_cast<int64_t>(value);
    }
    static int64_t round_first(int64_t value, unsigned shift, uint32_t insn) {
        const int64_t sum = checked(wide(value) + (wide(1) << (shift - 1)), insn);
        const wide divisor = wide(1) << shift;
        // Explicit floor division: no dependence on signed right-shift behavior.
        wide quotient = wide(sum) / divisor;
        if (sum < 0 && wide(sum) % divisor) --quotient;
        return static_cast<int64_t>(quotient);
    }
    static int64_t round_second(int64_t value, unsigned shift) {
        if (!shift) return value;
        wide magnitude = value < 0 ? -wide(value) : wide(value);
        magnitude = (magnitude + (wide(1) << (shift - 1))) / (wide(1) << shift);
        return static_cast<int64_t>(value < 0 ? -magnitude : magnitude);
    }
    void validate(bool packed, int64_t multiplier, uint32_t insn) const {
        if (!cfg_valid_ || !zp_valid_ || (packed && mode_ != 2 && mode_ != 4))
            throw Fault{2, insn};
        if ((mode_ == 0 && (zin_ || zout_)) ||
            (mode_ == 3 ? zout_ != 0 : zin_ != 0) ||
            (mode_ == 4 && (multiplier < 1 || multiplier > INT32_MAX)))
            throw Fault{2, insn};
    }
    int64_t convert(uint64_t raw, int64_t multiplier, uint32_t insn) const {
        const unsigned width = mode_ <= 1 ? 64 : mode_ == 3 ? 8 : 32;
        wide value = signed_bits(raw, width);
        if (mode_ == 3) value -= zin_;
        if (mode_ != 0) value *= wide(multiplier);
        int64_t result = round_first(checked(value, insn), mode_ == 4 ? 31 : shift_, insn);
        if (mode_ == 4) result = round_second(result, shift_);
        if (mode_ == 0 || mode_ == 3) {
            if (result < INT32_MIN || result > INT32_MAX) throw Fault{25, insn};
            return result;
        }
        result = checked(wide(result) + zout_, insn);
        return result < -128 ? -128 : result > 127 ? 127 : result;
    }
public:
    void reset() { *this = Machine{}; }
    uint64_t read(unsigned reg) const { return regs_.at(reg); }
    void write(unsigned reg, uint64_t value) { if (reg) regs_.at(reg) = value; }

    void step(uint32_t insn) {
        const unsigned rd = (insn >> 7) & 31, rs1 = (insn >> 15) & 31;
        const unsigned rs2 = (insn >> 20) & 31;
        // Capture both sources before any destination write (including aliases).
        const uint64_t a = read(rs1), b = read(rs2);
        if ((insn & 0xfff07fffU) == opcode) {
            const unsigned mode = a & 7, shift = (a >> 3) & 63;
            if ((a >> 9) || mode > 4 ||
                (mode == 4 ? shift > 31 : shift == 0)) throw Fault{2, insn};
            mode_ = mode; shift_ = shift; cfg_valid_ = true;
            return;
        }
        if ((insn & 0xfe007fffU) == (opcode | 0x1000)) {
            zin_ = signed_bits(a, 32); zout_ = signed_bits(b, 32); zp_valid_ = true;
            return;
        }
        const uint32_t operation = insn & 0xfe00707fU;
        if (operation != (opcode | 0x2000) && operation != (opcode | 0x3000))
            throw Fault{2, insn}; // Includes reserved LD form: not implemented in v1.
        const bool packed = operation == (opcode | 0x3000);
        const int64_t multiplier = signed_bits(b, 64);
        validate(packed, multiplier, insn);
        uint64_t result;
        if (packed) {
            const uint64_t lo = static_cast<uint64_t>(convert(a, multiplier, insn)) & 0xff;
            const uint64_t hi = static_cast<uint64_t>(convert(a >> 32, multiplier, insn)) & 0xff;
            result = lo | (hi << 8); // Commit only after both lanes succeed.
        } else {
            result = static_cast<uint64_t>(convert(a, multiplier, insn));
        }
        write(rd, result);
    }
};
} // namespace xreqr
#endif
