# Q-projection benchmark: packed transfers and retained A strips

Measure A-strip reuse on the same deterministic synthetic matrix multiplication:

```text
M=32, N=128, K=128
A[32][128] INT8 x BT[128][128] INT8 -> C[32][128] INT32
Array: 8x8; CHUNK_K=8; 64-bit AHB
```

The scalar C, assembly wrapper, fixture, CFG, timing boundaries, and reference
are unchanged. Input reads and INT32 C stores remain packed. The new change
loads each eight-row A strip once for all 16 neighboring output tile columns.
BT remains chunk-loaded. Zero points are zero in this CPU benchmark, and
requantization is excluded.

Randy's supplied engine log passed all **68 A-reuse integration cases** with a
4,096-byte A buffer and RAM_LATENCY=2. Its full Q-projection case confirmed four
A commands / 512 A reads, 1,024 BT commands / 8,192 BT reads, 64 C commands /
2,048 C writes. This validates the schedule and results; full-CPU performance
for A reuse is the next measurement and is not yet reported here.

## Run

Extract into the existing benchmark directory, replacing package files while
**keeping the previous `build*` result directories**:

```bash
cd /home/randy/Documents/ACompArc/model/project/src/hw/tb/xtile_qproj_benchmark
bash run_comparison.sh
```

New results go into **`build_a_reuse`**. The default previous report is
`build_packed_io/xtile/result.json`, whose measured total was **125,386 cycles**
(33.917x over scalar). When available, the final report calculates additional
speedup and percentage cycle reduction against it. A missing old report does
not invalidate the fresh scalar/current-XTILE comparison.

A new simulator build is selected with:

```text
--params MAKE_VCD=0 --define=-DXTILE_QPROJ_A_REUSE_V1
```

Expect a full Verilator rebuild, potentially several minutes. Both scalar and
XTILE ELFs then use that new build in separate fresh simulations. The checker
rejects old per-chunk A commands, so stale or fallback-only RTL cannot silently
pass as the retained-strip implementation.

The full-CPU top must use the enlarged A-buffer setting. With the current
4096-byte default, this INT8 strip occupies 1,024 bytes and fits. An explicit
256-byte override in the SoC top would prevent reuse; the checker will detect
the resulting command mismatch. The package does not edit CPU/accelerator RTL.
It installs the same optional compact trace/watchdog support if necessary,
retaining its original backup and leaving an identical block unchanged.

## Expected work and previous checkpoints

| Quantity | Native input RTL | Packed inputs only | Packed I/O | Packed I/O + A reuse |
| --- | ---: | ---: | ---: | ---: |
| MACs | 524,288 | 524,288 | 524,288 | 524,288 |
| Output tiles | 64 | 64 | 64 | 64 |
| K chunks per tile | 16 | 16 | 16 | 16 |
| A commands | 1,024 | 1,024 | 1,024 | **4** |
| BT commands | 1,024 | 1,024 | 1,024 | **1,024** |
| C commands | 64 | 64 | 64 | **64** |
| Total DMA commands | 2,112 | 2,112 | 2,112 | **1,092** |
| Input read transfers | 131,072 | 16,384 | 16,384 | **8,704** |
| C write transfers | 4,096 | 4,096 | 2,048 | **2,048** |
| Measured CPU total cycles | 709,066 | 135,626 | 125,386 | **Pending this run** |

Retained-A details:

```text
A commands: size=3, count=16, rows=8, row_stride=128 bytes
A reads: 4 strips x 8 rows x 16 transfers = 512
BT reads: 64 tiles x 16 chunks x 8 transfers = 8,192
Total input reads: 512 + 8,192 = 8,704
C commands: size=3, count=4, rows=8, row_stride=512 bytes
C writes: 64 tiles x 8 rows x 4 transfers = 2,048
```

The first tile of each C-row group loads A before its BT chunks. Later tile
columns use that saved A strip and load only BT. The first tile therefore has
a different command/beat count from neighboring tiles. The checker models
those exact clear/capture boundaries rather than assuming a constant number
of commands per tile. A is reloaded when moving to the next C-row group.
The bus protocol remains SINGLE/NONSEQ.

The checker verifies every DMA command, address, full input/output payload,
C byte strobe and response completion; all 64 clears/captures; blocking CPU
RUN behavior; all 4,096 CPU outputs; and all 16,384 C bytes reaching RAM. Old A
chunk commands, wrong row-group data, early C capture/DONE, incorrect payloads,
missing work, and traps fail the check.

## Results and options

Read and share:

```text
build_a_reuse/comparison.txt
```

Each mode saves `result.json`, `compact.trace`, `wsim.log`, `benchmark.dis`,
and `benchmark.sym` under `build_a_reuse/scalar` or `build_a_reuse/xtile`.
Reports include separate A/BT commands and read counts.

Defaults remain CVW_ROOT=/home/randy/Documents/ACompArc/cvw, WALLYCONF=rv64gc,
RISCV_GCC=riscv64-unknown-elf-gcc, RISCV_OBJDUMP=riscv64-unknown-elf-objdump,
MAX_CYCLES=20000000. BUILD_DIR and PREVIOUS_XTILE_REPORT can be overridden.
A compatible saved native-input, packed-input-only, or packed-I/O report can
be selected for the historical comparison:

```bash
PREVIOUS_XTILE_REPORT=/absolute/path/to/previous/result.json bash run_comparison.sh
```

Use a new BUILD_DIR to retain existing evidence. Do not enable stock ISA
lockstep for custom instructions. Comparisons with saved earlier results
assume comparable RTL configurations and software toolchains.

## Measurement boundaries

XTILE CPU-visible total includes four setup instructions plus RUN; kernel/RUN
cycles exclude setup. Scalar kernel includes its function call/return. CSR
overhead is included, with the empty timer pair reported without subtraction.
Pointer preparation, BT preparation, ELF loading, and output verification are
outside both timing regions.

XTILE DONE follows completed C stores. Scalar RAM-complete timing includes
Wally `fence.i` D-cache flush/I-cache invalidation and related fetch effects,
which are broader than C writeback alone. These are individual fresh runs,
not warm-cache averages or a hand-tuned scalar baseline.

The CPU simulation configuration is rv64gc. ELFs use integer
`-march=rv64im_zicsr_zifencei -mabi=lp64`, with a noncompressed assembly wrapper;
the scalar loop uses GCC -O2. The synthetic fixture is ELF-initialized, and
CPU access to C starts after XTILE finishes. This controlled setup does not
establish general DMA cache coherence or full-model accuracy. Use mcycle /
physical clock frequency for hardware time, not simulator wall time or the
printed HDL timestamp.

A reuse is capacity-based, not a claim that every shape becomes faster. For
example, an unaligned full K row can lose the packed-prefix opportunities of
separate chunk commands. Some K=9 one-tile cases in the engine log had more
reads with whole-strip loading. The measured target here uses aligned K=128
rows and 16 output tile columns, where the expected savings are substantial.
Broader profitability selection can be considered separately.

## Recheck saved traces

Current A-reuse version:

```bash
python3 check_benchmark.py build_a_reuse/xtile/compact.trace --mode xtile \
    --symbols build_a_reuse/xtile/benchmark.sym \
    --report build_a_reuse/xtile/rechecked_result.json
```

Archived packed-I/O version without A reuse:

```bash
python3 check_benchmark_packed_io.py build_packed_io/xtile/compact.trace --mode xtile \
    --symbols build_packed_io/xtile/benchmark.sym \
    --report build_packed_io/xtile/rechecked_result.json
```

Archived packed-input-only version:

```bash
python3 check_benchmark_input_only.py build_packed_inputs/xtile/compact.trace --mode xtile \
    --symbols build_packed_inputs/xtile/benchmark.sym \
    --report build_packed_inputs/xtile/rechecked_result.json
```

Use each archived checker only with its corresponding trace. Rechecking saved
traces does not require rebuilding or changing RTL.

## Validation before delivery

Shell/Python syntax, expected A-strip schedule and variable tile boundaries,
all 64 tiles/1,092 commands in synthetic traces, complete RAM/output checking,
negative command/data/order/timing cases, scalar C at host -O2, unchanged
assembly fixture, installer idempotence, saved-report comparisons and paired
runner plumbing were checked locally. Archived input-only and packed-I/O
checkers retain compatibility with their earlier synthetic traces. Synthetic
counter values are checker fixtures, not measurements. Actual RISC-V/RTL
compilation and mcycle values require Randy's local toolchain.
