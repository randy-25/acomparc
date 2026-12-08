# XTILE zero-point and arithmetic-overflow regression

This suite instantiates your actual `xtile_top`, arbiter, and CV-Wally
`ram_ahb`. A small testbench bus master initializes and reads RAM. The CPU
core and instruction decoder are not instantiated, so no full Wally simulator
rebuild is required.

## Run

Extract this folder beside your existing test folders, activate your tool
environment, and run:

```bash
cd /home/randy/Documents/ACompArc/model/project/src/hw/tb/xtile_zero_point_tests
bash run_zero_point.sh
```

Defaults:

```text
CVW_ROOT=/home/randy/Documents/ACompArc/cvw
XTILE_RTL_DIR=$CVW_ROOT/../model/project/src/hw/xtile
INPUT_WIDTH=32       # Original buffer operand width
ACC_WIDTH=64
CHUNK_K=8
RAM_LATENCY=2
TRACE=1
JOBS=2
```

The array inside `xtile_top` should receive `CENTERED_WIDTH=33`; leave the
testbench's original/raw `INPUT_WIDTH` at 32. The testbench checks both INT8
and INT32 operand modes. The script reads the actual RTL files from
`XTILE_RTL_DIR` and writes only its own build directory and simulation output.
It does not modify your CPU, testbench, or accelerator sources.

Optional zero-wait-state run, using a separate build directory automatically:

```bash
RAM_LATENCY=0 bash run_zero_point.sh
```

Disable tracing if only a pass/fail result is needed:

```bash
TRACE=0 bash run_zero_point.sh
```

## Required RTL changes

The suite expects the blocks we just added:

- `xtile_top` inputs `i_a_zp` and `i_b_zp`, signed 32-bit.
- The controller snapshots zero points when accepting a run and exposes them
  to the subtraction logic.
- Each operand is sign-extended before subtracting the saved zero point.
- The array uses centered operand widths and combines all PE overflow flags.
- Each PE checks full products and next partial sums against its accumulator
  width, retaining a sticky overflow flag until reset or `clear_acc`.
- The controller rejects invalid INT8 zero points in `S_CHECK`.
- An arithmetic fault finishes the current feed/drain sequence, then takes
  `S_ERROR` before advancing K or capturing/storing the faulting tile.
- C capture and the C-store valid signal are gated against array overflow.

The source list matches the previous passing standalone `xtile_top` test.
If a CVW dependency has moved, the runner reports its missing path; adjust the
source list to match your checkout. Compiler warnings remain fatal except for
the known cross-file timescale warning. Do not hide width or missing-port
warnings while integrating these changes.

## Test coverage

There are 33 cases: 19 successful computations, four zero-point range
rejections, and ten arithmetic faults.

Successful cases cover:

- The original zero-zero-point 2x2 example.
- A zero point of -17, both nonzero zero points, and INT8 zero-point endpoints.
- INT8 differences that require nine signed bits.
- INT32 differences that require 33 signed bits.
- Both mixed operand modes and INT32 x INT32.
- Multiple K chunks, K=512, boundary output tiles, and clipped active dimensions.
- Captured zero points/configuration/base addresses and a start ignored while busy.
- Successful execution after rejected commands and arithmetic faults without reset.

Rejected cases check each INT8 zero point at -129 and +128. No DMA commands,
reads, writes, accumulator clears, or C captures are allowed for these runs.

Arithmetic-fault cases cover:

- Positive and negative products outside signed INT64.
- Positive and negative partial sums outside signed INT64.
- Intermediate overflow even when later cancellation would bring the final
  mathematical sum back into range.
- Overflow at the end of a chunk and across a chunk boundary.
- Product overflow in a later chunk.
- Early overflow with an active 8x8 wavefront, followed by a successful 8x8 run.
- A completed earlier output tile retained in RAM while the faulting tile
  remains untouched.

## Reference and checking

The testbench uses signed 128-bit arithmetic for its independent reference:

```text
product[k] = (signed A[k] - signed zA) * (signed BT[k] - signed zB)
next_sum   = prior_sum + product[k]
```

Every product and partial sum is checked against signed INT64 bounds in
increasing K order. Overflow classification does not depend on the final sum
alone. The expected failing chunk determines how many A/BT load commands and
reads are allowed before the controller reports an error.

All matrices are initialized and checked through the CPU-side AHB testbench
driver. No testbench code reads or writes the DUT's internal RAM array.
The checker verifies expected command/read/write/clear/capture counts and all
output bytes. Guard bytes surround A, BT, and C. A/BT must remain unchanged;
the faulting and later C tiles must retain their initialization sentinel.
Completed earlier C tiles must retain their correct results.

This suite checks the engine error output, not architectural CPU trap causes,
`mepc`, `mtval`, missing CPU setter instructions, or DMA virtual-memory
permissions. Those require subsequent CPU integration tests. XREQUANT is not
included in this regression.

## Output and waveforms

With the defaults:

```text
obj_xtile_zero_point_32_64_lat2/simulation.log
obj_xtile_zero_point_32_64_lat2/tb_xtile_zero_point.fst
```

The final success line is:

```text
PASS: XTILE zero-point/overflow integration, 33 cases; CHUNK_K=8 RAM_LATENCY=2
```

The SystemVerilog testbench can also be used in Vivado with the same source
list/include path and top `tb_xtile_zero_point`; the C++ DPI helper is for
Verilator only. The FST block is guarded by `XTILE_TRACE_FST`; Vivado can use
its normal waveform window.

## Validation before delivery

Shell syntax, source-list/argument handling, tracing options, paths with
spaces, and failed-simulation exit propagation were checked locally. A
separate Python integer model checked all 33 intended success/rejection/fault
classifications, per-tile/chunk transfer counts, the cancellation case, and
the retained-earlier-tile case. An RTL simulator is not installed in the
preparation environment. Actual compilation, pipeline behavior, RAM
handshakes, and pass/fail results must be verified using your RTL and toolchain.
