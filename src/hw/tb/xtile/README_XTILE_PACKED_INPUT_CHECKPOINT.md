# XTILE checkpoints: packed transfers and A-strip reuse measured

Checkpoint date: **2026-12-04**. Project: **AdvancedComputerArchitecture**.

This document records results reported by Randy from his local CV-Wally /
Verilator runs. Tables marked measured are actual simulation results, not
performance predictions. The original filename is retained for continuity;
this updated checkpoint includes input packing, output packing, and A-strip reuse.

## 1. Main measured result

For raw signed INT8 GEMM with **M=32, N=128, K=128**, XTILE with packed
transfers and retained A strips completed in **83,926 CPU mcycle cycles**,
versus **4,252,731** for scalar: **50.672x speedup**.

All **4,096 CPU outputs and their RAM writeback were verified**. Both selected
inefficiencies have now been addressed: element-sized bus transfers and repeated
A fetches across C-tile columns. BT remains chunk-loaded and can still be
reloaded across C-row groups. XREQUANT remains unfinished.

| Version | Kernel / RUN cycles | Total cycles | Launch-to-DONE clocks | Scalar speedup |
| --- | ---: | ---: | ---: | ---: |
| Scalar | 4,252,730 | 4,252,731 | N/A | 1.000x |
| Original XTILE | 709,061 | 709,066 | 709,058 | 5.998x |
| Packed inputs only | 135,621 | 135,626 | 135,618 | 31.356x |
| Packed inputs + C | 125,381 | 125,386 | 125,378 | 33.917x |
| Packed I/O + A reuse | **83,921** | **83,926** | **83,918** | **50.672x** |

| Transfer metric | Original XTILE | Packed inputs | Packed I/O | Packed I/O + A reuse |
| --- | ---: | ---: | ---: | ---: |
| A commands | 1,024 | 1,024 | 1,024 | **4** |
| BT commands | 1,024 | 1,024 | 1,024 | **1,024** |
| C commands | 64 | 64 | 64 | **64** |
| Total DMA commands | 2,112 | 2,112 | 2,112 | **1,092** |
| Total input reads | 131,072 | 16,384 | 16,384 | **8,704** |
| C writes | 4,096 | 4,096 | 2,048 | **2,048** |
| Accumulator clears / C captures | 64 / 64 | 64 / 64 | 64 / 64 | **64 / 64** |

Latest per-operand reads: **512 A + 8,192 BT = 8,704 input reads**.
Scalar RAM-complete total is **4,253,066 cycles**; latest XTILE RAM-complete
total is **83,926**, giving **50.676x** at that endpoint. Scalar cache-drain
measurement is **335 cycles**. The empty timer pair is **one cycle** in each
mode, reported without subtraction. Fresh scalar runs reproduced the same
scalar counts through all three optimization stages.

Historical comparisons use the earlier successful logs. The latest runner
reported that the previous packed-I/O JSON report was not found, so its
automatic previous-report comparison was omitted. The fresh scalar/current
comparison passed. Missing earlier JSON does not invalidate it, but earlier
RTL versions were not rerun in the latest invocation.

## 2. Derived improvements

### Input packing: native input reads to packed-input-only

Using the recorded totals:

```text
Scalar / packed-input-only XTILE = 4,252,731 / 135,626 = 31.3563107369x
Scalar RAM-complete / XTILE = 4,253,066 / 135,626 = 31.3587807648x
Native-input / packed-input-only XTILE = 709,066 / 135,626 = 5.2280978573x
XTILE total-cycle reduction = (709,066 - 135,626) / 709,066 = 80.8725845%
Cycles saved = 573,440
Input transactions removed = 131,072 - 16,384 = 114,688
Cycles saved / removed read = 573,440 / 114,688 = 5
```

The exact five-cycle difference per removed read describes these recorded
runs and this DMA implementation. It is not a universal AHB transfer cost;
other wait states, controllers, and memory systems can change it.

Packing reduced the **number of input transactions**, not the total number of
useful input bytes fetched by this schedule:

- Before: 131,072 reads x one byte = 131,072 input bytes.
- After: 16,384 reads x eight bytes = 131,072 input bytes.
- C remains 4,096 writes x four bytes = 16,384 bytes.

At the packing-only stages, repeated operand loads still existed. The later
A-reuse stage below reduces A traffic; repeated BT loads across C-row groups
remain.

### C packing: packed-input-only to packed input/output

```text
Scalar / packed-I/O XTILE = 4,252,731 / 125,386 = 33.9171119583x
Scalar RAM-complete / packed-I/O = 4,253,066 / 125,386 = 33.9197837079x
Packed-input-only / packed-I/O = 135,626 / 125,386 = 1.0816678098x
Additional cycle reduction = (135,626 - 125,386) / 135,626 = 7.5501747%
Additional cycles saved = 10,240
C transactions removed = 4,096 - 2,048 = 2,048
Cycles saved / removed store = 10,240 / 2,048 = 5
Native-input / packed-I/O XTILE = 709,066 / 125,386 = 5.6550651588x
Overall cycle reduction from native-input XTILE = 82.3167378%
```

C packing reduced store transactions by 50%, while the total cycle count fell
by **7.550%**, because input loading, computation, and command overhead remain.
C byte traffic is unchanged: 2,048 x eight bytes = 16,384 bytes. The five-cycle
store difference is specific to these runs, just as for the read difference.

### A-strip reuse: packed I/O to retained A

```text
Scalar / A-reuse XTILE = 4,252,731 / 83,926 = 50.6723899626x
Scalar RAM-complete / A reuse = 4,253,066 / 83,926 = 50.6763815742x
Packed-I/O / A reuse = 125,386 / 83,926 = 1.4940066249x
Additional cycle reduction = (125,386 - 83,926) / 125,386 = 33.0658925%
Additional cycles saved = 41,460
A read transfers removed = 8,192 - 512 = 7,680
A commands removed = 1,024 - 4 = 1,020
Original XTILE / A reuse = 709,066 / 83,926 = 8.4487048114x
```

The earlier simple prediction considered only removed read transfers:

```text
125,386 - (7,680 x 5) = 86,986 predicted cycles
86,986 - 83,926 = 3,060 additional measured cycles saved
3,060 / 1,020 removed A commands = 3
```

The result is slightly better than the approximately 87,000-cycle prediction.
The remaining 3,060-cycle difference is consistent with reduced command/control
overhead: it equals three cycles per eliminated A command. This attribution
is inferred from totals and schedule changes, not a separately instrumented
per-command latency measurement.

Unlike packing alone, reuse also reduces useful input byte traffic:

| Traffic | Before A reuse | With A reuse |
| --- | ---: | ---: |
| A | 65,536 bytes (64 KiB) | 4,096 bytes (4 KiB) |
| BT | 65,536 bytes (64 KiB) | 65,536 bytes (64 KiB) |
| Total input | 131,072 bytes (128 KiB) | 69,632 bytes (68 KiB) |
| C output | 16,384 bytes (16 KiB) | 16,384 bytes (16 KiB) |

A data is loaded once per C-row group, reused across its 16 tile columns,
and replaced for the next row group. The A-buffer capacity was increased
from 256 bytes to **4,096 bytes**. This particular INT8 K=128 case requires
1,024 bytes per strip; the larger budget also supports other tested shapes.
Area, FPGA memory mapping and physical clock frequency have not been measured,
so the cycle benefit is not a claim of unchanged resource use or timing.

## 3. Benchmark conditions and timing boundaries

| Item | Recorded setup |
| --- | --- |
| CPU simulation configuration | CV-Wally `rv64gc` |
| Simulator | Verilator 5.036, revision v5.036, dated 2025-04-27 |
| Scalar implementation | Ordinary triple-loop C, GCC `-O2`, CPU multiply/add/load/store |
| ELF ISA / ABI flags | `-march=rv64im_zicsr_zifencei -mabi=lp64` |
| Other relevant compiler options | `-mcmodel=medany`, freestanding, no builtins, s11 reserved for markers |
| Assembly wrapper | `.option norvc`, `.option norelax`; identical data/wrapper sources for both modes |
| AHB data width | 64 bits |
| Systolic array | 8 rows x 8 columns |
| K chunk depth | 8 |
| Data | Deterministic synthetic fixture, not captured model activations/trained weights |
| Operands | A[32][128] INT8; BT[128][128] INT8, stored row-major by output channel |
| Output | C[32][128] raw INT32 |
| Zero points for this benchmark | A=0, BT=0 |
| Requantization | Not included |
| MAC count | 32 x 128 x 128 = 524,288 |
| Output tiling | 4 tile rows x 16 tile columns = 64 C tiles |
| K chunks per output tile | 128 / 8 = 16 |
| DMA commands per output tile | Before reuse: 33; with reuse: 18 for the first tile of each row group, then 17 |
| DMA sequencing | SINGLE / NONSEQ, not burst transfers |

This is an **RV64GC-configured core running the specified integer benchmark
binary**. Do not relabel these measurements as results from an RV64IMC-only
hardware configuration without rerunning that configuration.

XTILE CPU-visible total includes four setup instructions plus RUN and CSR
measurement overhead. Scalar kernel timing includes the function call/return.
Pointer preparation, BT preparation, ELF loading, and output verification are
outside both measured regions.

XTILE DONE follows completed C stores. The scalar CPU-visible endpoint can
leave C dirty in cache, so a separate RAM-complete endpoint includes Wally's
`fence.i` D-cache flush / I-cache invalidation and related fetch effects. That
335-cycle difference is not an isolated measurement of C writeback alone.

These are individual fresh simulations, not warm-cache averages. The scalar
is an ordinary compiler-generated baseline, not hand-tuned assembly. The ELF
initializes the fixture and the CPU does not access C before XTILE finishes;
this controlled setup does not demonstrate general DMA cache coherence.

Hardware execution time is `cycles / hardware_clock_frequency`. Host simulator
wall time and printed HDL timestamps are not the performance metric. FPGA
frequency, ASIC timing, area, power, GCC version, Git commit IDs, and the full
CPU run's configured RAM latency were not captured in these logs. In particular,
do not assign the standalone test's RAM_LATENCY=2 to the CPU benchmark by
assumption.

## 4. Implemented transfer-packing policies

Packing is selected in the controller's outgoing A/BT command generation.
In the packing-only versions, A and BT both load one K chunk per command.
With A reuse, eligible A commands cover full K rows; BT remains chunk-based.
Native `w_a_size` / `w_bt_size` retain their element encodings: INT8=0,
INT32=2. Per-row bytes equal `r_chunk_depth << native_size`.

A whole A or BT command selects 64-bit reads only when:

1. `P.AHBW == 64`.
2. Chunk row bytes are nonzero and divisible by eight.
3. The chunk starting RAM address is aligned to eight bytes.
4. For multiple rows, the RAM row stride is aligned to eight bytes.
   A single-row command does not use its stride.

The packed command sends `size=3` and `count=row_bytes/8`. Otherwise it retains
the original element-sized transfers and count. Rows, byte strides, chunk
geometry, zero points, buffer selection, and systolic feed scheduling retain
their meanings.

For the latest Q-projection benchmark, each BT chunk load is:

```text
size = 3                 # eight bytes per transfer
count = 1                # one transfer per chunk row
rows = 8
row_stride = 128 bytes
```

Each retained-A strip load is:

```text
size = 3
count = 16                # K=128 INT8 bytes / eight
rows = 8
row_stride = 128 bytes
```

Each packed INT32 C store command is:

```text
size = 3                 # eight bytes / two INT32 elements per transfer
count = 4
rows = 8
row_stride = 512 bytes
```

For C, the controller selects packing only on a 64-bit bus, for INT32 output,
nonzero even active column counts, an aligned C-tile address, and an aligned
row stride when multiple rows are transferred. Otherwise it retains native
stores. INT64 output continues using one eight-byte transfer per element.

The C buffer accepts either one INT32 (size 2), two INT32 values (size 3), or
one INT64 (size 3), distinguished by its saved output type. INT32 indexing
continues dividing byte offsets by four. Packed requests require eight-byte
alignment and two adjacent elements in the same captured row. Data is
`{second_INT32, first_INT32}`; invalid requests return valid=0 and data=0.

A reuse is enabled only if the full active-row strip fits INPUT_BUFFER_BYTES,
the byte-offset address span, and DMA row/count limits. Otherwise the controller
keeps the original per-chunk A load and feed layout. Reuse mode is latched once
active rows are known. A-strip validity is set after successful loading,
retained across C columns, cleared for a new C-row group, and cleared on a new
RUN, DONE, error or reset.

A feed offsets in retained mode are
`(lane*K + k_start + local_k) * element_bytes`; fallback uses
`(lane*chunk_depth + local_k) * element_bytes`. Feed enables and BT offsets
retain their existing chunk schedule. Full strips may be prefetched even if
computation later overflows in an early chunk.

Reuse is capacity-based, not universally profitable. For example, K=9 one-tile
cases can lose packed-prefix reads when the whole nine-element row is fetched
as native elements. These cases remained correct in the actual suite but can
have more transactions. The K=128 target has aligned full rows and 16 output
tile columns, making it a favorable reuse case. A profitability policy would
be a separate future enhancement.

The DMA and byte-addressed operand buffers already supported eight-byte
payloads. Their existing handshake and address-advance behavior was exercised
by the new command sizes. No burst protocol or overlapping-transfer design
was introduced.

## 5. Correctness checkpoints already passed

### Zero-point / arithmetic-overflow engine integration

The earlier suite passed **33 cases**, using actual XTILE, the arbiter, and
CV-Wally RAM with **RAM_LATENCY=2**, CHUNK_K=8, raw operand width 32 and
accumulator width 64.

Covered nonzero zero points, INT8 values needing nine centered bits, INT32
values needing 33 centered bits, mixed types, multiple K chunks, boundary
tiles, K=512, snapshots, invalid INT8 zero-point ranges, product/partial-sum
overflow, retained earlier completed tiles, and recovery without reset.

The overflow policy checks products and intermediate partial sums, even if
later cancellation would make the mathematical final sum fit. The controller
finishes feed/drain before reporting a compute fault and prevents capture /
storage of the faulting tile.

### Packed-input engine integration

The expanded suite passed **all 47 cases** with RAM_LATENCY=2. It retained the
previous 33 cases and added 14 packed/alignment/fallback cases. Checks included
exact DMA command fields, AHB addresses/sizes, every DMA-to-buffer load payload
and byte offset, final C, unchanged A/BT, and memory guards.

Representative measured transfer counts:

| Engine test | Native-schedule reads | Observed reads after packing |
| --- | ---: | ---: |
| Aligned INT8 8x8, K=8 | 128 | 16 |
| Aligned INT32 8x8, K=8 | 128 | 64 |
| INT8 8x8, K=512 | 8,192 | 1,024 |
| INT32 x INT32, boundary tiles | 180 | 90 |
| INT8 K=128, boundary output tiles | 4,864 | 608 |
| Multirow INT8 K=20 example | 320 | 320: expected stride fallback |

### Packed C engine integration

The subsequent actual XTILE + arbiter + RAM run passed **all 56 integration
cases**, CHUNK_K=8, RAM_LATENCY=2. These retain the earlier 47 cases and add
nine C-focused cases. C checks cover complete buffer-to-DMA payloads/offsets,
AHB data-phase values and strobes, odd widths, misaligned row strides, C bases
aligned to four but not eight bytes, clipped even remainders, single-row stride
exceptions, unchanged INT64 stores, and prior zero-point/overflow recovery.

Examples observed in that log:

| Case | Before packed C | After packed C |
| --- | ---: | ---: |
| 2x2 INT32 C | 4 writes | 2 writes |
| Aligned 8x8 INT32 C | 64 writes | 32 writes |
| K=128 with boundary C tiles | 90 writes | 45 writes |
| Aligned 8x8 INT64 C | 64 writes | 64 writes |

The package also provides separate C-buffer unit configurations for 32/64-bit
buses and 32/64-bit accumulators. The uploaded integration log did not include
the unit summaries, so this document specifically records the 56 integration
passes rather than claiming those separate unit logs were supplied.

### Full CPU packed input/output benchmark before A reuse

The earlier packed-I/O CPU run passed all 4,096 outputs and RAM writeback. Its trace
checker verified 64 tiles, 16 K chunks/tile, 2,112 commands, 16,384 packed
64-bit reads, **2,048 packed C writes**, 64 clears/captures, blocking RUN
behavior, and DONE ordering after C completion. Its mcycle totals were
125,386 total, 125,381 kernel; launch-to-DONE was 125,378 clocks.

### A-reuse engine integration and latest full CPU run

The actual engine suite passed **68 cases**, A_BYTES=4096, CHUNK_K=8,
COUNT_WIDTH=16, BUFFER_ADDR_WIDTH=16 and RAM_LATENCY=2. The uploaded log
confirmed expected command order, input/C payloads, lane offsets and raw A
values, row-group changes, exact-fit capacities, fallback, K remainders,
consecutive runs and recovery after arithmetic overflow.

Notable actual results:

- M=32, N=128, K=128: 1,092 commands; 512 A reads + 8,192 BT reads; 2,048 C writes.
- M=12, N=10, K=20: two A commands / 240 A reads; 12 BT commands / 400 BT reads;
  four C commands / 60 C writes; 640 total input reads.
- INT32 K=512: insufficient full-strip capacity correctly selected chunk loads.
- K=129 with a clipped final row group: the full eight-row group fell back,
  while the smaller final group reused A.
- Arithmetic overflow in a later C-column tile used retained A, kept the
  earlier completed tile, and was followed by successful recovery.

The optional smaller-buffer, count-limit and offset-limit runs were validated
by the independent Python model and runner plumbing; their actual RTL logs
were not supplied here, so do not list those optional configurations as RTL
passes.

The latest full-CPU benchmark then verified all 4,096 outputs and RAM writeback
with **83,926 total cycles**, 83,921 kernel cycles and 83,918 launch-to-DONE
clocks. It confirmed four A commands, 1,024 BT commands, 64 C commands,
8,704 input reads, 2,048 C writes and 64 clears/captures. These are actual
reported CPU simulation results, not a projection from the engine test.

This benchmark uses zero zero-points. It does not establish full-CPU coverage
for nonzero zero points, all arithmetic-trap causes/mtval values, arbitrary
memory faults, or missing setup instructions.

## 6. Alignment and software padding decision

INT8 K=20 has a 20-byte row stride, so successive row starts alternate between
eight-byte offsets zero and four. A single base-address adjustment cannot align
every row. The current controller correctly uses native transfers when the
whole command cannot use 64-bit reads.

Software can pad K=20 to K=24 in both A and BT, store rows with 24 elements,
and configure K=24. Fill A padding with A's zero point and BT padding with BT's
zero point, so padding becomes zero after centering and leaves C unchanged.
Then the controller processes three full chunks: 8 + 8 + 8.

Keeping logical K=20 with physical stride=24 would require separate physical
stride support; the current controller derives stride from K. The tested model
paths with K=128 / K=512 are already compatible with the eight-byte packing
policy, so this padding change is not needed for the measured Q projection.

## 7. Development status and remaining work

Completed and measured:

1. Packed A/BT reads: 47-case engine regression; 135,626 CPU cycles (31.356x).
2. Packed INT32 C stores: 56-case engine integration; 125,386 CPU cycles (33.917x).
3. Retained A strips across C-tile columns: 68-case engine integration;
   **83,926 CPU cycles (50.672x)**.

The two selected inefficiencies have been addressed: bus transfer packing
(input and output) and repeated A fetches across output tile columns.

Remaining work:

- Resume XREQUANT with all agreed modes and its own controller/computation/DMA
  integration. Requantization remains unfinished.
- Broaden CPU architectural error/cache/permission validation as needed.
- FPGA implementation, resource/frequency measurement and later ASIC evaluation.
- Broader model/shape benchmarking. Further BT reuse or reuse-profitability
  selection are optional later improvements, not completed results.

Do not claim XREQUANT, physical FPGA/ASIC results, or a measured whole-transformer
speedup as completed results. Continue RTL changes and explanations block by
block, as Randy requested.

## 8. Report-ready wording

> For a synthetic signed INT8 matrix multiplication at Q-projection dimensions
> M=32, N=128 and K=128, XTILE with packed AHB transfers and retained A strips
> completed in 83,926 CPU cycles, compared with 4,252,731 cycles for the GCC -O2
> scalar baseline on the RV64GC-configured CV-Wally core, giving a 50.67x cycle
> speedup. Input packing and output packing first reduced cycles to 135,626
> and 125,386 respectively. Retaining A across output tile columns then reduced
> input reads from 16,384 to 8,704 and total DMA commands from 2,112 to 1,092,
> producing a further 33.07% cycle reduction. All 4,096 outputs and RAM writeback
> were verified. Requantization was excluded; physical frequency and area were
> not measured.

The earlier approximately 400x figure was a compute-oriented estimate, not a
measured integrated result. Use the measured table above for the report.
Speedups from this GEMM must not be presented as measured whole-model speedups.

## 9. Local paths and commands

```text
CV-Wally:
/home/randy/Documents/ACompArc/cvw

XTILE RTL:
/home/randy/Documents/ACompArc/model/project/src/hw/xtile

Packed-read regression:
/home/randy/Documents/ACompArc/model/project/src/hw/tb/xtile_packed_read_tests

Packed C regression:
/home/randy/Documents/ACompArc/model/project/src/hw/tb/xtile_packed_c_tests

A-reuse regression:
/home/randy/Documents/ACompArc/model/project/src/hw/tb/xtile_a_reuse_tests

CPU benchmark:
/home/randy/Documents/ACompArc/model/project/src/hw/tb/xtile_qproj_benchmark

Latest CPU comparison:
.../xtile_qproj_benchmark/build_a_reuse/comparison.txt

Latest CPU per-mode evidence:
.../xtile_qproj_benchmark/build_a_reuse/{scalar,xtile}/result.json
.../xtile_qproj_benchmark/build_a_reuse/{scalar,xtile}/compact.trace
.../xtile_qproj_benchmark/build_a_reuse/{scalar,xtile}/wsim.log
.../xtile_qproj_benchmark/build_a_reuse/{scalar,xtile}/benchmark.dis
.../xtile_qproj_benchmark/build_a_reuse/{scalar,xtile}/benchmark.sym
```

Run the current packed input/output plus A-reuse benchmark:

```bash
cd /home/randy/Documents/ACompArc/model/project/src/hw/tb/xtile_qproj_benchmark
bash run_comparison.sh
```

The current checker expects **1,092 commands, 8,704 input reads and 2,048 C
writes**, with new results in `build_a_reuse`. Previous packed-I/O results,
if retained, are in `build_packed_io`; use `check_benchmark_packed_io.py` to
recheck those traces. Input-only results are in `build_packed_inputs`; use
`check_benchmark_input_only.py` for that stage. Historical comparisons here
use earlier successful logs when previous JSON reports were unavailable.

Archive reports, traces, ELF/disassembly, RTL commit, configuration and tool
versions for reproducibility. Commit IDs and actual local toolchain versions
must be added from Randy's checkout rather than invented here. Keep separate
result directories for each stage to support the report's staged comparison.

For a later conversation, ask:

```text
Read README_XTILE_PACKED_INPUT_CHECKPOINT.md. It now includes A-strip reuse.
Use 83,926 cycles and 50.672x as the latest measured Q-projection result.
Keep the 709,066 / 135,626 / 125,386 cycle checkpoints for stage comparisons.
Packing and A reuse are finished; XREQUANT is not. Resume remaining work
block by block.
```
