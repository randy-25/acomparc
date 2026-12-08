// XREQUANT-REGISTER-MODIFICATION-START

require_rv64;

// Interpret the low 32 bits as signed; ignore upper bits.
const int32_t input_zp =
    static_cast<int32_t>(static_cast<uint32_t>(RS1));

const int32_t output_zp =
    static_cast<int32_t>(static_cast<uint32_t>(RS2));

STATE.xreqr_input_zp = input_zp;
STATE.xreqr_output_zp = output_zp;
STATE.xreqr_zp_valid = true;

// XREQUANT-REGISTER-MODIFICATION-END