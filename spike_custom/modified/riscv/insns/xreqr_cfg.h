// XREQUANT-REGISTER-MODIFICATION-START

require_rv64;

const reg_t cfg = RS1;

const reg_t mode = cfg & 0x7;
const reg_t shift = (cfg >> 3) & 0x3f;

// Bits [63:9] are reserved. There is no element count.
require((cfg >> 9) == 0);
require(mode <= 4);

if (mode == 4) {
  // Configured shift is the second shift.
  // The first rounding shift is fixed at 31.
  require(shift <= 31);
} else {
  require(shift != 0);
}

// Update state only after all checks succeed.
STATE.xreqr_cfg = cfg;
STATE.xreqr_cfg_valid = true;

// XREQUANT-REGISTER-MODIFICATION-END