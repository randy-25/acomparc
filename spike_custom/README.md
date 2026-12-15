# Spike with XTile and register-based XRequant

Use the modified Spike executable to check the accelerated program and measure retired instructions. A stock RV64 Spike can run the scalar baseline. Use [CV-Wally](../cvw_custom/README.md) for cycle measurements.

## What the patch implements

| Extension | Opcode | Instructions | Effect |
|---|---|---|---|
| [XTile](../docs/xtile.md) | `0x0B` | `CFG`, `SET_AB`, `SET_C`, `SET_ZP`, `RUN` | Configure the matrix operands and write the accumulated result to memory. |
| [XRequant](../docs/xrequant_register_v1.md) | `0x5B` | `CFG`, `SET_ZP`, `SCALAR`, `P2` | Configure fixed-point conversion and return one or two converted values in an integer register. |

Use [xtile-xreqr.patch](xtile-xreqr.patch) on the revision in [base_commit.txt](base_commit.txt). It contains the decoder registrations, instruction handlers and processor state. The older `xtile_xrequant.patch` is unnecessary for this build. The patch installs the sources directly.

## Running Spike

[Install modified Spike](../tests/sw/full/README.md#install-modified-spike) · [Verify both implementations](../tests/sw/full/README.md#2-check-correctness-on-spike) · [Profile instructions](../tests/sw/full/README.md#3-profile-on-spike)

The signature reader reports `PASS: spike` after the self-check. The signature build uses `rv64imc_zicsr_zifencei` and the `lp64` ABI. The C wrappers emit the two custom instruction families using `.insn`. Spike executes their functional behavior without the cache maintenance required by the RTL DMA path.

If the accelerated program traps on a custom opcode, check the path passed through `SPIKE` and confirm that the checkout contains `riscv/insns/xreqr_p2.h` and `riscv/insns/xtile_run.h`. Rebuild and install after changing the simulator sources.
