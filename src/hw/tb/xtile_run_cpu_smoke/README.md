# First CPU-driven xtile.run test

This smoke test exercises the integrated CPU, XTILE controller, DMA, shared
arbiter, and RAM with one output element:

```text
A=[3], BT=[-4], M=N=K=1, INT8 inputs, zero points=0
Expected INT32 C=[-12]
```

Run this after the setup suite and the connected configuration-storage check
have passed. It assumes the SoC wiring supplied in this conversation:
`u_xtile`, `u_xtile_ahb_arbiter`, and the existing CPU instance `core`.

## 1. Extract the package

For example:

```text
/home/randy/Documents/ACompArc/model/project/src/hw/tb/xtile_run_cpu_smoke/
```

Keep the existing Makefile source inclusion for the XTILE RTL directory.

## 2. Add the bounded testbench watchdog

Copy the contents of `watchdog_block.txt` into:

```text
/home/randy/Documents/ACompArc/cvw/testbench/testbench.sv
```

Place it inside `module testbench`, immediately before that module's closing
`endmodule`. Add it once. Do not replace any existing testbench blocks.

The watchdog recognizes the basename `test_xtile_run_1x1.elf` from the existing
`ElfFile` plusarg. Only for that ELF, it terminates simulation with `$fatal`
after 20000 rising clock edges. Other ELF programs and test suites are
unaffected. A passing test terminates earlier using Wally's existing 32-bit
jump-to-self termination mechanism.

The block needs no new top-level parameter or custom wsim argument. Its startup
message is:

```text
XTILE run smoke watchdog: 20000 clock edges
```

Changing the testbench requires rebuilding the traced simulator. The usual
`wsim` freshness check should perform that rebuild. If the startup message is
absent, check that the updated testbench was actually compiled before relying
on the watchdog.

## 3. Run

From the extracted directory, in the same Wally tool environment:

```bash
bash run_xtile_run.sh
```

Defaults match the prior successful tests. Optional environment overrides:
`CVW_ROOT`, `WALLYCONF` (default `rv64gc`), `BUILD_DIR`, `RISCV_GCC`,
`RISCV_OBJDUMP`, and `VCD_PATH`.

The script uses the supplied Wally linker script and its own assembly `_start`;
it needs no C runtime, stack, libc, or `syscalls.c`. It produces an ELF,
disassembly, and symbol table under `build/`, then runs:

```bash
wsim rv64gc /absolute/path/test_xtile_run_1x1.elf --sim verilator --vcd
```

No lockstep reference model is enabled. A stock reference model would not
understand XTILE. The normal single-ELF testbench completion message is not the
result verification: the VCD checker and the CPU's own comparison supply that.

The final expected line is:

```text
PASS: xtile.run CPU 1x1 smoke, C=-12, starts=1, done=1, DMA reads=2 writes=1
```

The cycle count printed before that line comes from the actual trace, rather
than an assumed physical FPGA clock period.

## Program and checks

The program performs:

1. CFG with M=N=K=1 and requested tile 1x1.
2. SET_AB and SET_C using real ELF data-symbol addresses.
3. SET_ZP with both zero points explicitly zero.
4. RUN, encoding `0x0000400b`.
5. CPU `lw` of C followed by comparison against -12.
6. A normal CPU write to `s11`/x27: 1 on success, -1 on result mismatch,
   or -2 on an unexpected trap. This is a test marker, not a new ISA operation.

The checker reads addresses from the ELF symbol table. It verifies:

- One launch, associated with the valid run instruction at the expected M-stage
  PC, with CFG and all required setup categories written.
- F/D/E/M remain stalled and RUN remains in M while completion is pending.
- Both CPU and DMA obtain the shared AHB bus.
- Exactly three accepted DMA transfers, using NONSEQ/SINGLE:

  | Transfer | Direction | Size | Data |
  | --- | --- | --- | --- |
  | A | RAM to DMA | 1 byte | 0x03 |
  | BT | RAM to DMA | 1 byte | 0xfc (-4) |
  | C | DMA to RAM | 4 bytes | 0xfffffff4 (-12) |

- Address acceptance and data completion are tracked separately. Wait states
  preserve the outstanding transfer. The current conservative arbiter must
  retain ownership through its outstanding data phase.
- C write byte strobes are correct and its write completes before DONE is
  consumed by the CPU.
- The CPU touches C only after DONE, reads -12 from RAM, resumes execution, and
  reaches the success marker through normal writeback.
- Unexpected traps, engine errors, duplicate starts, early pipeline release,
  premature DONE, wrong addresses/data, or missing completion fail the test.

## Deliberate scope of this first run

This is a valid-command smoke test. Your current top still lacks nonzero
zero-point arithmetic and detailed error metadata, so those paths are not
claimed as tested. Full address/setup rejection, interrupt behavior, overflow
exceptions, larger matrices, repeated runs, and adversarial arbitration remain
separate follow-up tests.

A and BT are initialized by the ELF loader. The CPU does not store the inputs
before RUN, and C is an untouched aligned data region until after RUN. This
avoids needing CPU/DMA cache maintenance for this one test; it does not solve
the general cache-coherence requirement for later programs.

## If it fails

Send the first compile error, or the checker failure and its `Progress:` line.
Also retain `build/wsim.log`, the disassembly, symbol table, and VCD. Typical
progress fields distinguish failure to launch from DMA ownership/handshake,
computation/store, and CPU resumption failures.

After a watchdog failure, the runner still attempts to inspect the partial
trace. For manual checking:

```bash
python3 check_xtile_run_vcd.py /absolute/path/testbench.vcd \
  --symbols build/test_xtile_run_1x1.sym
```

Missing/renamed trace signals are reported rather than treated as a pass. For
multiple traced SoCs, specify their actual scope with `--scope`.

Preparation validation: shell/Python syntax, encoding/fixture checks, positive
and negative synthetic VCD cases (including AHB wait states), and runner/error
handling with mock tools. The full modified CPU, RISC-V assembler, and Verilator
are not available in the preparation environment. The real hardware simulation
must run on your machine, as with the earlier setup tests.
