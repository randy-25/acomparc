# Scalar versus XTILE: 8x8 output, K=20

This is a separate test folder so your passing K=8 benchmark stays available.
It compares scalar C (`-O2`) with the same XTILE setup and RUN instructions,
using the existing 8x8 array and CHUNK_K=8. No accelerator RTL changes are needed.

## Run

Extract this folder beside your other tests, then run in your Wally environment:

```bash
cd /home/randy/Documents/ACompArc/model/project/src/hw/tb/xtile_scalar_benchmark_k20
bash run_comparison.sh
```

Defaults are `CVW_ROOT=/home/randy/Documents/ACompArc/cvw`,
`WALLYCONF=rv64gc`, `RISCV_GCC=riscv64-unknown-elf-gcc`, and
`RISCV_OBJDUMP=riscv64-unknown-elf-objdump`. Environment variables can override
these and `BUILD_DIR`. This test assumes a 64-bit AHB bus and the existing
CHUNK_K=8 accelerator.

Your installed generic `test_xtile_run_` watchdog covers the new ELF names.
The script checks for that watchdog; do not add another copy. The supplied
`watchdog_block.txt` is the same 20,000-clock version from the prior tests.
No new testbench modification is required if it is already installed.

The script builds two small ELFs, runs two fresh `wsim` simulations, and checks
each VCD before it can be overwritten by the next simulation. It uses the same
compiler flags and timing method as your passing K=8 comparison. A matching
cached Verilator build can be reused; allow a rebuild if Wally requests one.

## Matrices and chunks

```text
A:  8x20 signed INT8, row-major              160 bytes in RAM
BT: 8x20 signed INT8, transposed-B storage   160 bytes in RAM
C:   8x8 signed INT32, row-major             256 bytes in RAM
```

This computes C = A * B, with B stored as BT. There are 1,280 MACs. The
deterministic input formulas extend the K=8 fixture:

```text
A[row,k]  = ((3*row + 5*k) % 13) - 6
BT[col,k] = ((7*col + 2*k) % 11) - 5
C[row,col] = sum(A[row,k] * BT[col,k], k=0..19)
```

The expected seven controller-to-DMA commands are:

| Command | Buffer / direction | RAM start | Transfers per row | Rows | RAM row stride |
| --- | --- | --- | ---: | ---: | ---: |
| 1 | Load A | A base + 0 | 8 INT8 | 8 | 20 bytes |
| 2 | Load BT | BT base + 0 | 8 INT8 | 8 | 20 bytes |
| 3 | Load A | A base + 8 | 8 INT8 | 8 | 20 bytes |
| 4 | Load BT | BT base + 8 | 8 INT8 | 8 | 20 bytes |
| 5 | Load A | A base + 16 | 4 INT8 | 8 | 20 bytes |
| 6 | Load BT | BT base + 16 | 4 INT8 | 8 | 20 bytes |
| 7 | Store C | C base | 8 INT32 | 8 | 32 bytes |

The controller computes after each A/BT load pair. It clears the accumulator
before the first chunk, retains partial sums across the next chunks, captures
C once after the third computation, and stores C once. Operand buffers are
reused; their capacity does not increase for K=20.

The matrix row stride remains 20 bytes for all three input chunks. The final
chunk loads four elements from each row, starting at that row's K index 16.

## What the checker verifies

- Both CPU programs verify all 64 signed C values against the full K=20 sum.
- All 256 C bytes are observed in completed RAM writes before the timing packet.
- XTILE launches once and holds CPU F/D/E/M until completion.
- All seven DMA command fields match the table, including chunk depth and stride.
- The DMA bus sequence contains exactly 320 INT8 reads and 64 INT32 writes,
  with the expected addresses, read values, write values, and byte strobes.
- There is exactly one initial accumulator clear and one final C capture.
- DONE follows the completed final C store; CPU readback follows completion.
- Scalar execution never activates XTILE or uses the DMA bus port.

Missing signals, incorrect values, unexpected traps, bad counter packets,
premature C capture, repeated accumulator clearing, and incomplete transfers
cause a failure. No synthetic timing numbers are used as measured results.

## Timing results

Read `build/comparison.txt` after both modes pass. Per-mode counters and check
results are in `build/scalar/result.json` and `build/xtile/result.json`.

| Timing | Scalar | XTILE |
| --- | --- | --- |
| Kernel/run | C function call, computation, return | RUN and its wait for completed DMA stores |
| Total | Measured scalar call region | Four setup instructions plus measured RUN region |
| RAM-complete total | Total plus Wally `fence.i` and final counter read | Same endpoint as XTILE total |

Pointer preparation, ELF loading, BT preparation, and output verification
are outside both timing regions. Counter reads add overhead. The empty timer
pair is reported without automatic subtraction. The scalar baseline uses
ordinary loads, multiply, add, and store instructions and is not hand-tuned.

Scalar stores can complete in the data cache. Wally's `fence.i` flushes the
D-cache and invalidates the I-cache; the additional scalar measurement includes
that full maintenance cost and instruction-fetch effects. The output reports
both CPU-visible and RAM-complete speedups. These are single cold-cache runs.

This test uses ELF-initialized inputs and avoids CPU access to C before XTILE
completes. It does not establish general DMA/CPU cache coherence. Nonzero
zero-point arithmetic and other operand types are outside this test.

Each mode saves its ELF, disassembly, symbols, simulation log, and result JSON
under `build/scalar` or `build/xtile`. The shared VCD normally remains at
`cvw/sim/verilator/testbench.vcd` and contains the XTILE run after completion.
Save it with the matching `benchmark.sym` if preserving waveforms.

Hardware time is `cycles / clock_frequency`. Host wall time is simulator
runtime; no FPGA clock frequency is assumed.

## Validation before delivery

Shell and Python syntax checks passed. Host-compiled scalar C passed the
supplied reference matrix and 100 deterministic random INT8 matrix pairs.
Assembly data was checked against the fixture. Synthetic VCD tests covered
both successful paths and rejected bad timing, incorrect results, missing
writes, wrong final chunk depth, wrong stride, accumulator clearing between
chunks, early C capture, and premature CPU release. A mocked full script run
checked both simulations and report generation, including paths with spaces.
Actual RISC-V compilation, Wally execution, and cycle measurements run on your
machine using the command above.
