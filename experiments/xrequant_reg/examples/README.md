# Register-based XREQUANT software

`src/sw/xrequant_reg.h` supplies the proposed custom-2 `.insn` wrappers.
`example_i32_to_i8.c` demonstrates shared-parameter packed conversions and a
scalar tail. Build the example with `-I src/sw` from the project root.
It requires a modified RV64 CPU/simulator; it is not a host executable.
See `docs/isa/xrequant_register_v1.md` from the project root.
