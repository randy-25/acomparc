# CPU-driven XTILE 8x8, K=8 test

Run after the CPU-driven 1x1 test passes. This exercises all 64 PEs with one
K chunk, using signed INT8 A and BT and signed INT32 C. Zero points remain zero.

| Quantity | Value |
| --- | --- |
| A | 8 rows x 8 elements, 64 bytes |
| BT | 8 rows x 8 elements, 64 bytes |
| C | 8 rows x 8 elements, 256 bytes |
| MACs | 8 x 8 x 8 = 512 |
| DMA commands | A load, BT load, C store |
| DMA transactions | 128 one-byte reads, 64 four-byte writes |

## Install and run

Extract beside the earlier CPU tests, for example:

```text
/home/randy/Documents/ACompArc/model/project/src/hw/tb/xtile_run_cpu_8x8/
```

In `cvw/testbench/testbench.sv`, REPLACE the existing
`initial begin : xtile_run_smoke_watchdog ... end` block with the supplied
`watchdog_block.txt`. Do not leave both versions in the file. The new block
recognizes ELF basenames starting with `test_xtile_run_`, covering both the
previous 1x1 program and this 8x8 program. It still stops an unfinished test
after 20000 rising clock edges and leaves unrelated programs unaffected.

This is a testbench change, so the traced simulator must rebuild once. The
normal wsim freshness check should do that. Look for the watchdog startup
message before relying on its timeout. No computation RTL changes are required.

Then run from this directory:

```bash
bash run_xtile_run_8x8.sh
```

The script uses the same linker and wsim/Verilator flow as the passing 1x1
test. Standard environment overrides are `CVW_ROOT`, `WALLYCONF`, `BUILD_DIR`,
`RISCV_GCC`, `RISCV_OBJDUMP`, and `VCD_PATH`.

The final expected line is:

```text
PASS: xtile.run CPU 8x8 K=8, C verified=64, starts=1, done=1, DMA reads=128 writes=64
```

The checker prints the actual measured run cycles. It does not assume a
particular latency or interpret the testbench clock as an FPGA performance
measurement.

## Data and CPU program

The input values are deterministic and include negative, positive, and zero
values:

```text
A[row][k]  = ((3*row + 5*k) % 13) - 6
BT[col][k] = ((7*col + 2*k) % 11) - 5
C[row][col] = sum(A[row][k] * BT[col][k], k=0..7)
```

The complete inputs and reference C are in `matrix_fixture.json` and emitted
as static assembly data. The checker independently recomputes C from the
fixture's A and BT and rejects inconsistent reference data.

The program loads the 8x8 configuration, saves the real ELF A/BT/C symbol
addresses, explicitly sets both zero points to zero, and executes one RUN.
After RUN, it loops through all 64 C elements and compares each signed word
against the reference table. CPU register `s11`/x27 receives 1 on success,
-1 on a comparison mismatch, or -2 on an unexpected trap. Two NOPs allow the
marker to reach writeback before the terminating self-loop.

Inputs and the C sentinel are initialized by the ELF loader. The CPU does not
store A/BT or read C before RUN. This preserves the controlled cache conditions
of the 1x1 test and is not a general cache-coherence solution.

## Checks

- Correct setup and 8x8/K=8 configuration at one valid CPU launch.
- F/D/E/M held while RUN is pending; one DONE only after all output writes.
- Exactly three accepted 2D DMA commands:

  | Buffer | Size | Count per row | Rows | RAM row stride |
  | --- | --- | --- | --- | --- |
  | A | 1 byte | 8 | 8 | 8 bytes |
  | BT | 1 byte | 8 | 8 | 8 bytes |
  | C | 4 bytes | 8 | 8 | 32 bytes |

- All 192 DMA address/data phases, their ordering, byte-lane extraction, signed
  input bytes, and output values.
- C write strobes alternate between lower and upper four-byte lanes on the
  64-bit bus as the addresses advance by four bytes.
- Arbiter ownership retained through pending data phases; both CPU and DMA use
  the bus, and CPU readback follows DMA completion.
- All 64 C words returned in CPU cache-fill/read traffic are correct.
- All 64 successive C loads also produce correct sign-extended RV64 values at
  CPU writeback, followed by the CPU success marker.

The expected footprint is one full 8x8 output tile and one K chunk. Multiple K
chunks, boundary output tiles, nonzero zero-point arithmetic, errors, overflow,
and interrupt behavior remain subsequent tests.

## Diagnostics

Keep `build/wsim.log`, `build/test_xtile_run_8x8.dis`, the symbol table, and the
VCD. On failure, send the first error and the checker's `Progress:` line.
The runner also checks partial traces after a simulator failure/watchdog.

Manual checker command:

```bash
python3 check_xtile_run_8x8_vcd.py /absolute/path/testbench.vcd \
  --symbols build/test_xtile_run_8x8.sym
```

Missing trace signals are a failure, not an assumed pass. Use `--scope` if
multiple traced SoCs are present.

Preparation validation includes shell/Python syntax, input/reference/static
assembly consistency, positive and negative synthetic waveforms (upper-byte
input lanes, upper-word stores/strobes, wrong outputs, readback sign extension,
early release/completion, and command stride), and mock runner/error handling.
The actual RISC-V assembler and the complete modified CPU are not available in
the preparation environment. The real Wally run must execute on your machine.
