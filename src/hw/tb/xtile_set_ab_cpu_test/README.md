# First XTILE CPU setup test

This test runs a real program through Wally, then checks the VCD for one
`xtile.set_ab` register update. It does not instantiate a second CPU or replace
the existing Wally testbench.

Place this directory anywhere in your model project. For example:

```text
/home/randy/Documents/ACompArc/model/project/experiments/xtile/tests/cpu_setup/
```

Keep your XTILE source directory included in `sim/verilator/Makefile`:

```makefile
XTILE_RTL_DIR ?= $(WALLY)/../model/project/src/hw/xtile
SOURCES += $(wildcard $(XTILE_RTL_DIR)/*.sv)
```

Run after sourcing the same tool environment used for your successful CPU build:

```bash
bash run_xtile_set_ab.sh
```

The default is `rv64gc`. Override `CVW_ROOT`, `WALLYCONF`, `BUILD_DIR`,
`RISCV_GCC`, or `RISCV_OBJDUMP` through environment variables as needed.

The script uses your supplied `examples/C/common/test.ld`, which places
`_start` at `0x80000000`. This tiny assembly program provides its own `_start`;
it needs no C runtime, stack, libc, `crt.S`, or `syscalls.c`.

The key instructions are consecutive, with compressed instructions disabled:

```assembly
addi t0, zero, 256
addi t1, zero, 512
.insn r 0x0b, 0x1, 0x00, x0, t0, t1
```

The custom instruction's machine word is `0x0062900b`. The two adjacent
producer instructions exercise the existing forwarding/stall mechanisms. The
checker validates delivered operand values, rather than requiring particular
forwarding mux selections in the presence of unrelated stalls.

The supplied testbench recognizes the final 32-bit jump-to-self (`0x0000006f`).
The program installs a local trap handler which records `mcause`, `mepc`, and
`mtval` in `a0`, `a1`, and `a2`, then also jumps to itself. Consequently, reaching
program termination alone is not a pass: the waveform checker must pass too.

The script invokes `wsim` without lockstep comparison. An unmodified reference
ISA model does not implement XTILE. The stock single-ELF testbench may print
`Single Elf file tests are not signatured verified.`; the separate VCD checker
is the result check for this test.

`wsim --vcd` may compile a separate traced simulator configuration. This is
expected even if you already compiled `BUILD_HASH=xtile_setup`. The runner
selects its own build-cache directory; no rebuild of the standalone XTILE
testbench is required. Its freshness rules may not notice external RTL changes:
after changing RTL in the model project, ensure the relevant Wally simulator is
rebuilt. Do not assume a cached binary contains those changes.

Checks:

- Exactly one rising clock edge accepts `w_xtile_set_ab_we` after reset.
- The operands immediately BEFORE that edge are `0x100` and `0x200`.
- Immediately AFTER that edge, the saved bases are `0x100` and `0x200`, and
  `r_xtile_ab_written` is set.
- The saved bases and written flag retain those values at the end of the trace.

Expected final checker output:

```text
PASS: xtile.set_ab, writes=1, A=0x100, BT=0x200, ab_written=1
```

The script searches for a newly written VCD under the Wally `sim` directory and
its own build directory. If your runner places the VCD elsewhere, set `VCD_PATH`
or check it manually:

```bash
python3 check_xtile_set_ab_vcd.py /absolute/path/testbench.vcd
```

Missing signals or ambiguous SoC scopes produce a failure, never an assumed
pass. For multiple traced SoCs, use `--scope TOP.testbench.dut` with the actual
scope printed in your VCD.

This first test does not cover wrong-path flushing, every dependency pattern,
other setup operations, DMA, matrix computation, or `xtile.run`.

Validation performed when preparing this package: shell syntax, Python syntax,
synthetic VCD positive/negative tests, and runner invocation with mock tools.
The real Wally CPU simulation and RISC-V assembly build must run on your machine;
those tools and the complete modified CPU sources are not available here.
