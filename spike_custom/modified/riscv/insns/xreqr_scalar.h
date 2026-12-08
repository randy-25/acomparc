// XREQUANT-REGISTER-MODIFICATION-START

require_rv64;

const reg_t cfg = STATE.xreqr_cfg;
const reg_t input = RS1;
const int64_t multiplier = xreqr::signed_bits(RS2, 64);
const int32_t input_zp = STATE.xreqr_input_zp;
const int32_t output_zp = STATE.xreqr_output_zp;

xreqr::check_parameters(
    cfg, STATE.xreqr_cfg_valid, STATE.xreqr_zp_valid,
    false, multiplier, input_zp, output_zp, insn.bits());

const unsigned mode = static_cast<unsigned>(cfg & 7);
const unsigned shift = static_cast<unsigned>((cfg >> 3) & 63);

const int64_t result = xreqr::convert(
    input, multiplier, mode, shift,
    input_zp, output_zp, insn.bits());

// Return the signed result in the full RV64 destination register.
WRITE_RD(static_cast<reg_t>(result));

// XREQUANT-REGISTER-MODIFICATION-END