# XTILE CPU setup suite

Run after the first `xtile.set_ab` CPU test has passed. This package executes
all four setup operations through the real Wally CPU using your existing
`wsim`/Verilator flow. It requires no new RTL or testbench edits.

Extract beside your first test, for example:

```text
/home/randy/Documents/ACompArc/model/project/src/hw/tb/xtile_setup_cpu_tests/
```

Then, from that directory and the same tool environment:

```bash
bash run_xtile_setup.sh
```

The runner builds `build/test_xtile_setup.elf` with your existing
`examples/C/common/test.ld`, invokes:

```bash
wsim rv64gc /absolute/path/test_xtile_setup.elf --sim verilator --vcd
```

and streams the new VCD through the checker. Like the first test, this is an
assembly program with its own `_start` at the linker script's `0x80000000`.
It needs no C runtime, stack, libc, or `syscalls.c`.

The Wally Makefile must still include the external XTILE sources:

```makefile
XTILE_RTL_DIR ?= $(WALLY)/../model/project/src/hw/xtile
SOURCES += $(wildcard $(XTILE_RTL_DIR)/*.sv)
```

## Cases

| Case | Check |
| --- | --- |
| Explicit zero points | `set_zp x0,x0` sets its written flag |
| Basic setup | AB, C, CFG, and signed ZP commands reach the interface |
| Back-to-back setup | Five consecutive commands, including two identical AB writes |
| ZP representation | Signed low 32 bits retained; upper 32 source bits ignored |
| RV64 pointers | Pointer bits above bit 31 retained |
| Load-to-setup | Actual `ld` producers followed by dependent setup instructions |
| Dimension fields | M=N=1023 and K=512 produce the expected 64-bit CFG payload |
| Conditional branch training | Fifteen non-taken iterations write C; iteration 16 skips the command |
| Taken branch skips | All four setup kinds skipped without side effects |
| Explicit zero pointers | Zero base addresses are stored as explicit setup values; no DMA occurs |
| Continue after branches | Final AB and C commands execute correctly |

Expected accepted writes:

```text
CFG=3, AB=7, C=21, ZP=5, total=36
```

The final success line is:

```text
PASS: xtile CPU setup suite, writes=36 cfg=3 ab=7 c=21 zp=5
```

## What the checker verifies

- Exact operation order and full source-register values before each accepted
  clock edge; one-hot write enables and matching operation flags.
- All connected pointer and ZP registers after every clock edge, including
  hold behavior when they are not written and reset values.
- The AB, C, and ZP written flags.
- No setup write when M is invalid, stalled, flushed, or trapping.
- No unexpected `XTileStartM` pulse or trap during setup execution.
- Correct 64-bit configuration data whenever `w_xtile_cfg_we` is asserted.

The VCD has settled values after each timestamp. The checker uses command
signals from BEFORE a rising edge, then checks stored state AFTER that edge.
Counting high pulses instead of accepted edges would miss back-to-back writes
whose write enable remains continuously high.

At this checkpoint `xtile_top` is not connected to the CPU, and the CFG
register is inside that computation unit. Therefore the CFG case checks the
CPU command and its payload, not an unconnected CFG consumer. Its output says
this explicitly. Actual CFG storage/field outputs must be checked after the
computation unit is connected.

## Coverage is reported separately

The strict default requires:

- At least one pair of AB writes accepted on consecutive clock edges.
- A setup dependency with `LoadStallD` observed.
- A decoded setup flag observed with the corresponding D/E flush asserted.

The branch loop is trained not-taken before its final taken iteration to
exercise wrong-path flushing. If the processor predicts/handles every branch
without an observed setup flush, correct write results alone do not prove
flush coverage. The checker reports that as incomplete coverage rather than
silently declaring the flush test passed.

For deliberate investigation only, the manual checker supports:

```bash
python3 check_xtile_setup_vcd.py /absolute/path/testbench.vcd --allow-uncovered-flush
```

That option labels an otherwise successful run `PARTIAL`; the normal runner
does not waive coverage. A sampled stalled M-stage setup count is also printed;
zero means that situation was not exercised, even though the issue gating is
checked on every observed edge.

## Files and overrides

- `test_xtile_setup.S`: program, branch/data fixtures, and local trap handler.
- `setup_expectations.py`: independently specified expected setup events.
- `vcd_stream.py`: streaming header/value reader.
- `check_xtile_setup_vcd.py`: checks state, events, and coverage.
- `run_xtile_setup.sh`: compilation, Wally run, VCD discovery, and checking.

Defaults match your successful test. Override `CVW_ROOT`, `WALLYCONF`,
`BUILD_DIR`, `RISCV_GCC`, or `RISCV_OBJDUMP` if necessary. If the VCD is outside
the Wally `sim` tree or the local build directory, pass `VCD_PATH` to the runner
or give its actual path to the checker. For multiple SoC traces, the manual
checker supports `--scope testbench.dut` with the actual scope name.

No RTL changes are required by this package. `wsim` can reuse the traced CPU
build when its cache is current. If you subsequently modify external XTILE RTL,
ensure that the simulator is rebuilt; its source-freshness logic may not track
files outside the CV-Wally repository.

The standard single-ELF testbench may print that single-ELF signatures are not
verified. The VCD checker supplies verification for this test. The runner does
not enable lockstep with an unmodified reference ISA model.

The local trap handler records `mcause`, `mepc`, and `mtval` in `a0`, `a1`, and
`a2` and terminates via a 32-bit self-loop. A premature trap cannot pass the
expected full command sequence.

## Scope and preparation checks

This suite covers the currently connected CPU setup path. It does not execute
`xtile.run`, perform DMA/computation, validate DMA memory permissions, or claim
exhaustive coverage of illegal encodings, interrupts, or every possible stall.

Preparation checks: shell/Python syntax; an independent walk of the assembly's
intent and all 36 expected writes; synthetic VCD positive/negative cases;
coverage-failure handling; and runner invocation/error propagation with mock
tools. The actual RISC-V assembler and complete modified Wally RTL are not
available in the preparation environment. The real CPU run must be performed
on your machine, as with the first setup test.
