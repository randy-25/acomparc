# XTILE packed-input-read integration test

This suite connects your actual `xtile_top`, `xtile_ahb_arbiter`, and CV-Wally
`ram_ahb`. It tests the controller's new whole-row 64-bit input-read selection.
It does not instantiate the CPU or rebuild the full Wally simulator.

## Run

Extract this directory into:

```text
/home/randy/Documents/ACompArc/model/project/src/hw/tb/xtile_packed_read_tests
```

Then run:

```bash
cd /home/randy/Documents/ACompArc/model/project/src/hw/tb/xtile_packed_read_tests
bash run_packed_reads.sh
```

The script uses these defaults:

```text
CVW_ROOT=/home/randy/Documents/ACompArc/cvw
XTILE_RTL_DIR=$CVW_ROOT/../model/project/src/hw/xtile
INPUT_WIDTH=32
ACC_WIDTH=64
CHUNK_K=8
RAM_LATENCY=2
TRACE=1
JOBS=2
```

Your raw buffer width remains 32; the zero-point-corrected array path uses the
33-bit centered width implemented previously. This suite fixes the bus at
64 bits and requires CHUNK_K=8. It includes INT8, INT32, and mixed modes.

Optional runs:

```bash
TRACE=0 bash run_packed_reads.sh
RAM_LATENCY=0 TRACE=0 bash run_packed_reads.sh
```

Each latency uses a separate default build directory. The script checks source
paths before building, preserves fatal compiler warnings except TIMESCALEMOD,
and propagates compilation and simulation failures. It does not edit RTL,
CV-Wally configuration, or your full-CPU testbench.

## Required RTL

Use the current passing zero-point/overflow RTL, plus the controller changes
from the previous step:

- Compute each A/BT chunk row's byte count using its native element size.
- Select HSIZE=3 only when the row byte count is a nonzero multiple of eight,
  its starting address is aligned to eight bytes, and every subsequent row
  is aligned. A single-row command does not need an aligned row stride.
- For this packed case, command count is row bytes divided by eight.
- Otherwise retain the existing native HSIZE=0 or HSIZE=2 and element count.
- Keep native element-size helpers unchanged for matrix addressing and feed.
- Keep existing SINGLE/NONSEQ DMA sequencing and existing C stores.

The DMA and operand buffers already support eight-byte load payloads. The test
checks that these payloads reach the byte-addressed buffer layout correctly.
This optimization changes the transfer width; it does not introduce bursts.

## Checks

The 33 previous zero-point/overflow cases are retained, and 14 focused packing
cases are added. The testbench builds expected commands from matrix geometry;
it does not use the DUT's packing eligibility helpers as its reference.

For every accepted command it checks:

- Starting address, direction, HSIZE, count, rows, buffer selection, and stride.
- Every accepted AHB address/size/direction, including transitions between rows.
- Every DMA-to-buffer handshake: selection, byte offset, size, and all data bits.
- Exactly one packed buffer load for each completed read transfer.
- All final C bytes and unchanged A/BT data, including surrounding guard bytes.
- Original zero-point range checks, arithmetic overflow behavior, snapshots,
  completed-earlier-tile retention, and recovery without reset.

The focused cases cover aligned INT8 and INT32 rows, mixed types, K=128 with
boundary tiles, single-row commands with unused unaligned strides, short K
tails, multirow stride misalignment, INT8 base misalignment, and INT32 bases
aligned to four bytes but not eight. One operand can pack while the other
uses native transfers.

Representative expected input reads (C writes are unchanged):

| Case | Previous element transfers | New input transfers |
| --- | ---: | ---: |
| 8x8 K=8, aligned INT8 | 128 | 16 |
| 8x8 K=8, aligned INT32 | 128 | 64 |
| 8x8 K=512, aligned INT8 | 8,192 | 1,024 |
| 2x3 K=12, INT8 with stride 12 | 60 | 60 |

For multirow INT8 K=20, the 20-byte stride prevents this whole-command
64-bit fast path. That fallback is expected; this version does not split a
command into a packed prefix and smaller tail or choose packed 32-bit reads.
Transaction reduction is not the same as overall cycle speedup.

Success ends with:

```text
PASS: XTILE packed-read/zero-point/overflow integration, 47 cases; CHUNK_K=8 RAM_LATENCY=2
```

Each case prints packed/native read counts and the previous element-read
count. Here `baseline` means the modeled number of element reads, not a second
execution of the unoptimized RTL.

## Logs and waveforms

```text
obj_xtile_packed_reads_32_64_lat2/simulation.log
obj_xtile_packed_reads_32_64_lat2/tb_xtile_packed_reads.fst
```

Vivado can use the SystemVerilog testbench with the same HDL source list and
include path, top `tb_xtile_packed_reads`. The C++ helper is for Verilator only;
Vivado uses its normal simulation waveform support.

## Validation performed before delivery

Shell syntax, runner options, paths containing spaces, and nonzero compiler
and simulator exit propagation were checked. An independent Python reference
checked all 47 intended classifications and their transfer counts, packed data
extraction, row byte conservation, and 98,304 alignment/eligibility profiles.
No RTL simulator or complete current RTL checkout is available in the
preparation environment, so this package has not been compiled or simulated
against your modified RTL here. Run it locally to obtain the actual RTL result.

CPU instruction/trap integration, cache coherence, architectural memory
permissions, packed C stores, and retained-operand reuse are outside this test.
