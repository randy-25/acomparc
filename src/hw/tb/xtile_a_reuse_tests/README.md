# XTILE retained A-strip regression

This suite tests the A-strip reuse changes after the measured packed-input /
packed-C checkpoint (125,386 CPU cycles, 33.917x scalar speedup). The new reuse
performance has not yet been measured.

## Run

Extract into:

```text
/home/randy/Documents/ACompArc/model/project/src/hw/tb/xtile_a_reuse_tests
```

Then:

```bash
cd /home/randy/Documents/ACompArc/model/project/src/hw/tb/xtile_a_reuse_tests
bash run_a_reuse.sh
```

The testbench uses your actual XTILE, arbiter, and CV-Wally `ram_ahb`. It does
not instantiate the CPU or rebuild the full Wally simulator. It explicitly
passes INPUT_BUFFER_BYTES=4096 into the top, which must pass the same value
to the A buffer, controller, and DMA. BT and C buffer capacities remain 256
and 512 bytes respectively. CHUNK_K remains eight.

Defaults:

```text
CVW_ROOT=/home/randy/Documents/ACompArc/cvw
XTILE_RTL_DIR=$CVW_ROOT/../model/project/src/hw/xtile
INPUT_WIDTH=32        # raw buffer/array-boundary operand width before centering
ACC_WIDTH=64
CHUNK_K=8
INPUT_BUFFER_BYTES=4096
COUNT_WIDTH=16
BUFFER_ADDR_WIDTH=16
RAM_LATENCY=2
TRACE=1
JOBS=2
```

The simulation RAM is 512 KiB, with separated A/BT/C regions to fit the larger
fixtures and guard bytes. This is a testbench memory allocation; it does not
change the SoC RAM or allocate a 512-KiB accelerator buffer.

Optional follow-up runs, each with a distinct default build directory:

```bash
# Capacity-based fallback plus reuse of strips small enough to fit:
INPUT_BUFFER_BYTES=256 TRACE=0 bash run_a_reuse.sh

# A strip may fit in bytes but its full-row DMA count must also fit:
COUNT_WIDTH=4 TRACE=0 bash run_a_reuse.sh

# A strip must fit the byte-offset address span as well:
BUFFER_ADDR_WIDTH=10 TRACE=0 bash run_a_reuse.sh

# No RAM wait states:
RAM_LATENCY=0 TRACE=0 bash run_a_reuse.sh
```

CHUNK_K=8, raw INPUT_WIDTH=32, and ACC_WIDTH=64 are required by this particular
case set. The runner reads RTL without editing it. Compiler warnings remain
fatal except TIMESCALEMOD, and compile/simulation failures propagate.

## RTL contract being tested

1. Compute active_rows * K * A_element_bytes and check A-buffer capacity,
   buffer-offset span, and DMA row/count limits before enabling reuse.
2. If eligible, load all K elements for the active A rows in one 2D command.
   Keep the original packed/native input selection for that full-row command.
3. Mark the strip valid only after the A load completes successfully.
4. Skip A loads for later K chunks and later C columns of the same C-row group.
5. Reload A when advancing to another C-row group; never reuse across RUNs.
6. In retained mode, A feed offsets are
   `(lane*K + k_start + local_k) * A_element_bytes`.
7. If ineligible, retain the previous A chunk command and feed layout:
   `(lane*chunk_depth + local_k) * A_element_bytes`.
8. BT remains chunk-loaded; packed C output and arithmetic overflow behavior
   remain as previously implemented.

The expected schedule is computed from matrix geometry and the testbench
parameters, not from the DUT's reuse-enable or valid registers. A full strip
may be prefetched even if computation later overflows in an early K chunk;
the checker accounts for those extra A reads before compute begins.

## Coverage

There are **68 cases**: the previous 56 packed-I/O/zero-point/overflow cases,
updated for the new A-load schedule, plus 12 focused A-reuse cases.

They check:

- Exact A/BT/C command order, addresses, transfer sizes/counts/rows/strides.
- Every input buffer load and every packed C source/AHB payload and strobe.
- A lane enables, byte offsets, and raw A values throughout every compute
  chunk, including K starts beyond zero and final partial chunks.
- A retention across C columns and replacement across C-row groups.
- Full 32x128 K=128 Q-projection dimensions, boundary output tiles, K=512,
  mixed types, and zero points.
- Exactly fitting 4,096-byte INT8 and INT32 strips.
- INT32 K=512 fallback, and an eight-row K=129 strip that does not fit while
  the clipped final one-row strip does fit.
- Unaligned INT8 bases, four-byte-aligned INT32 bases, odd K strides and tails.
- Consecutive runs with changed data/zero points, captured configuration,
  ignored busy starts, and recovery after arithmetic faults without reset.
- An earlier completed C tile retained while a later C-column tile overflows
  using the same retained A strip.
- All C bytes and surrounding guards; A and BT must remain unchanged.

The suite does not inject DMA memory errors or verify CPU trap causes,
permissions, cache coherence, or reset during an active transfer. Those remain
separate integration topics.

## Expected representative results with defaults

For **M=32, N=128, K=128**:

| Quantity | Packed I/O before reuse | With A reuse |
| --- | ---: | ---: |
| A commands | 1,024 | **4** |
| BT commands | 1,024 | **1,024** |
| C commands | 64 | **64** |
| Total commands | 2,112 | **1,092** |
| A read transfers | 8,192 | **512** |
| BT read transfers | 8,192 | **8,192** |
| Total input reads | 16,384 | **8,704** |
| C write transfers | 2,048 | **2,048** |

For **M=12, N=10, K=20**, INT8 and an 8x8 configured tile:

```text
A commands = 2, A reads = 240
BT commands = 12, BT reads = 400
C commands = 4, C writes = 60
Total commands = 18; total input reads = 640
```

The INT8 row stride of 20 prevents whole-row 64-bit packing in this example,
but it does not prevent retaining and reusing A. Packing and reuse are
separate decisions.

Each case prints separate A/BT command and read counts. The field
`same_schedule_elements` counts element-sized reads for the same retained or
fallback schedule; it is not the old no-reuse baseline. Expected counts above
are reference calculations, not newly measured CPU cycles.

Expected final success line with defaults:

```text
PASS: XTILE A-reuse/packed-I-O/zero-point/overflow integration, 68 cases; A_BYTES=4096 CHUNK_K=8 RAM_LATENCY=2
```

## Logs and waveforms

```text
obj_xtile_a_reuse_a4096_cnt16_off16_lat2/simulation.log
obj_xtile_a_reuse_a4096_cnt16_off16_lat2/tb_xtile_a_reuse.fst
```

The same SV testbench can be used in Vivado with its usual waveform support.
The C++ helper is for Verilator only. No full files from the CPU integration
are copied into this package.

## Validation before delivery

Shell syntax, runner argument handling, source paths with spaces, tracing,
capacity/count/offset/latency overrides, and compile/simulation error propagation
were checked with mock tools. An independent Python model checked all 68 case
classifications and schedules for four configurations: default 4-KiB A buffer,
256-byte A buffer, four-bit DMA counts, and ten-bit byte offsets. It also
checked retained/chunk A byte layouts against every expected enabled lane
value, exact-fit and mixed-mode boundaries, packed C data, and memory bounds.

These are reference and runner validations, not RTL simulation. There is no
RTL simulator or complete current RTL checkout available in the preparation
environment. The actual build, state timing and hardware pass/fail result
must be obtained with Randy's RTL and local toolchain.

## After the suite passes

Update the full-CPU Q-projection benchmark checker for four A-strip commands,
1,024 BT commands, 64 C commands, 8,704 total input reads and 2,048 C writes.
Measure in a new results directory against the saved 125,386-cycle packed-I/O
checkpoint. The earlier approximately 87,000-cycle / 49x scalar prediction is
only an estimate; command overhead changes and implementation timing require
measurement. The current CPU checker still expects the old 2,112-command
schedule and must be updated before running that comparison.
