// XREQUANT-REGISTER-MODIFICATION-START

require_rv64;

// Capture operands before any destination write.
const reg_t inputs = RS1;
const int64_t multiplier = xreqr::signed_bits(RS2, 64);
const reg_t cfg = STATE.xreqr_cfg;
const int32_t input_zp = STATE.xreqr_input_zp;
const int32_t output_zp = STATE.xreqr_output_zp;

xreqr::check_parameters(
    cfg, STATE.xreqr_cfg_valid, STATE.xreqr_zp_valid,
    true, multiplier, input_zp, output_zp, insn.bits());

const unsigned mode = static_cast<unsigned>(cfg & 7);
const unsigned shift = static_cast<unsigned>((cfg >> 3) & 63);

// Lane 0: low INT32.
const int64_t result0 = xreqr::convert(
    inputs, multiplier, mode, shift,
    input_zp, output_zp, insn.bits());

// Lane 1: high INT32.
const int64_t result1 = xreqr::convert(
    inputs >> 32, multiplier, mode, shift,
    input_zp, output_zp, insn.bits());

const reg_t packed =
    (static_cast<reg_t>(result0) & 0xff) |
    ((static_cast<reg_t>(result1) & 0xff) << 8);

// Commit only after BOTH conversions succeed.
WRITE_RD(packed);

// XREQUANT-REGISTER-MODIFICATION-END