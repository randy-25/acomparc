# Scalar versus XTILE on Wally

Run the same signed INT8 8x8 by 8x8 matrix multiplication in two fresh CPU
simulations. Both versions use A and transposed B from the passing 8x8 smoke
test, produce INT32 C, and check all 64 outputs. Each performs 512 MACs.

The scalar baseline is the C triple loop in `scalar_matmul.c`, compiled at
`-O2`. It uses ordinary RISC-V instructions, including the CPU multiplier;
it is not a hand-optimized assembly baseline. The XTILE version executes
CFG, SET_AB, SET_C, SET_ZP=0, and RUN.

## Run

Extract this folder beside your existing CPU tests, then use your normal
Wally/toolchain environment:

```bash
cd /home/randy/Documents/ACompArc/model/project/src/hw/tb/xtile_scalar_benchmark
bash run_comparison.sh
```

Defaults:

```text
CVW_ROOT=/home/randy/Documents/ACompArc/cvw
WALLYCONF=rv64gc
RISCV_GCC=riscv64-unknown-elf-gcc
RISCV_OBJDUMP=riscv64-unknown-elf-objdump
```

Override these through environment variables if needed. Both executables use
`rv64im_zicsr_zifencei`, without compressed instructions. This package assumes
the existing 64-bit AHB integration and Wally rv64gc configuration.

Your generic `test_xtile_run_` watchdog from the passing 8x8 test already
covers these executables. No RTL changes are needed. If the script says that
watchdog is missing, replace the previous watchdog block with the supplied
`watchdog_block.txt` inside `module testbench`; do not add a duplicate. A
testbench change requires rebuilding the simulator.

The script builds two small ELFs and runs `wsim` twice. It checks each VCD
before the next simulation can overwrite it. Wally can reuse its existing
Verilator simulator when its build settings match; a requested rebuild may
still take several minutes. Do not enable stock ISA lockstep for XTILE.

## Measurements

Read `build/comparison.txt` after both tests pass. Detailed counters and
verification results are in `build/scalar/result.json` and
`build/xtile/result.json`.

| Report column | Scalar | XTILE |
| --- | --- | --- |
| kernel/run cycles | Function call, matrix computation, and return | RUN instruction and its wait for completed DMA stores |
| total cycles | Measured region around the scalar call | Four setup instructions plus measured RUN region |
| RAM-complete total | Scalar total plus Wally `fence.i` and the final counter read | Same endpoint as XTILE total |

Pointer preparation, ELF loading, and the final output verification are
outside the timed regions. Counter reads contribute measurement overhead.
The script measures an empty back-to-back `mcycle` pair and reports that cost
without automatically subtracting it.

There are two useful speedups:

```text
CPU-visible speedup = scalar total cycles / XTILE total cycles
RAM-complete speedup = scalar RAM-complete total / XTILE RAM-complete total
```

A scalar store can complete in the CPU's data cache. XTILE DONE already
requires its C writes to complete through AHB. In this Wally implementation,
`fence.i` flushes the data cache and invalidates the instruction cache. The
extra scalar measurement includes that full maintenance operation and its
instruction-fetch effects; it is not a measurement of only C's writeback.
Both completion points are reported so this cost is visible.

These are single executions with initially cold CPU caches, rather than
repeated warm-cache averages. They establish an initial comparison; compiler
tuning and more matrix sizes can follow. Preparing BT is outside both runs
because both consume the same already-transposed matrix.

## Verification and output files

The checker requires all of the following before producing a report:

- Both implementations return the 64 expected signed C values to the CPU.
- All 256 C bytes reach RAM before the timing packet is emitted.
- Scalar execution never activates XTILE or grants the DMA bus ownership.
- XTILE launches once, stalls F/D/E/M until completion, performs 128 INT8
  reads and 64 INT32 writes, and asserts DONE after the final store.
- Counter values form a valid timing packet and the CPU reaches its success
  marker. Missing trace signals, traps, and failed comparisons are errors.

Scalar output verification may use cached data. RAM writeback is checked
independently from AHB writes. XTILE verification also checks CPU RAM reads
after completion. No general cache-coherence claim follows from this test:
the inputs are ELF-initialized, and the CPU does not touch C before RUN.

Other generated files:

```text
build/scalar/test_xtile_run_bench_scalar.elf
build/scalar/benchmark.dis
build/scalar/benchmark.sym
build/scalar/wsim.log
build/xtile/test_xtile_run_bench_xtile.elf
build/xtile/benchmark.dis
build/xtile/benchmark.sym
build/xtile/wsim.log
```

The shared VCD is normally at `cvw/sim/verilator/testbench.vcd` and will
contain the second, XTILE simulation when the script finishes. Its timing
packet can be checked again manually:

```bash
python3 check_benchmark.py /home/randy/Documents/ACompArc/cvw/sim/verilator/testbench.vcd \
    --mode xtile --symbols build/xtile/benchmark.sym \
    --report build/xtile/result.json
```

Keep the matching VCD and ELF symbols together if saving waveforms from
both runs. Runtime in seconds on the host is simulation speed. Hardware
execution time is `cycles / clock_frequency`; FPGA frequency must come from
timing analysis.

## Validation performed before delivery

Shell/Python syntax checks passed. The actual scalar C function was compiled
at host `-O2` and checked against the supplied fixture and 100 deterministic
random INT8 matrix pairs. Synthetic VCD tests exercised both successful
paths and rejection of bad timing, missing C writes, wrong sign extension,
CPU failure, unexpected DMA activity, and early CPU release. A mocked
toolchain/simulator run exercised the full two-run script, including paths
with spaces. RISC-V compilation and actual Wally cycle measurements must
be performed on your machine; no synthetic cycle values are delivered as
benchmark results.
