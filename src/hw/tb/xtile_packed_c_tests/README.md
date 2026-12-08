# XTILE packed INT32 C output tests

This is a new regression package for the C-buffer and controller changes after
the packed-input-only checkpoint. It leaves the previous 47-case suite and
135,626-cycle CPU benchmark checkpoint intact.

## Run

Extract into:

```text
/home/randy/Documents/ACompArc/model/project/src/hw/tb/xtile_packed_c_tests
```

Then:

```bash
cd /home/randy/Documents/ACompArc/model/project/src/hw/tb/xtile_packed_c_tests
bash run_packed_c.sh
```

The runner first builds a small C-buffer unit test in three configurations:

1. BUS_WIDTH=64, ACC_WIDTH=64: packed INT32 plus existing INT64.
2. BUS_WIDTH=32, ACC_WIDTH=64: native INT32; eight-byte requests rejected.
3. BUS_WIDTH=64, ACC_WIDTH=32: packed INT32; unsupported INT64 capture rejected.

If those pass, it builds/runs the actual XTILE + arbiter + CV-Wally `ram_ahb`
integration test: the previous 47 cases updated for C packing plus nine focused
C-store cases, for **56 integration cases**. No CPU core is instantiated and no
full Wally simulator rebuild is required.

Defaults match the passing engine suite: raw INPUT_WIDTH=32, ACC_WIDTH=64,
CHUNK_K=8, 64-bit bus, RAM_LATENCY=2. Unit-test widths are set separately by the
runner. CVW_ROOT and XTILE_RTL_DIR default to Randy's existing directories.
JOBS defaults to 2; TRACE defaults to 1. Compiler warnings remain fatal except
TIMESCALEMOD. RTL compilation and simulation failures propagate to the shell.

Options:

```bash
# Only the three small C-buffer unit configurations:
RUN_INTEGRATION=0 bash run_packed_c.sh

# Only the full engine integration, for example after unit tests passed:
bash run_integration.sh

# No waveform dumping:
TRACE=0 bash run_packed_c.sh

# Integration with zero RAM wait states, in its own default build directory:
RAM_LATENCY=0 TRACE=0 bash run_integration.sh
```

The source files are read from your RTL checkout; the runners do not edit them.

## Required RTL changes

The C-buffer format helpers distinguish:

- One INT32: saved output type 0, request size 2, bus at least 32 bits.
- Two INT32 values: saved output type 0, request size 3, bus at least 64 bits.
- One INT64: saved output type 1, request size 3, bus at least 64 bits.

INT32 element indices still divide the byte offset by four. Packed reads need
eight-byte alignment and two existing adjacent columns within one captured row.
They must not join the last column of one row with the first of the next.
Data is `{second_INT32, first_INT32}`; native INT32 has zero upper bus bits.
Invalid requests supply valid=0 and data=0. Data/valid must not depend on ready.

The controller selects packed C commands only for INT32 output on a 64-bit bus,
with a nonzero even active column count, an eight-byte-aligned C-tile address,
and an aligned stride when more than one row is transferred. Packed count is
row bytes divided by eight. Otherwise it uses native element transfers.
INT64 C is unchanged. The DMA FSM and SINGLE/NONSEQ protocol stay the same.

## What is checked

The small C-buffer test covers every INT32 tile shape from 1x1 through 8x8,
all byte offsets through and beyond each active tile, supported/unsupported
sizes, odd row lengths, cross-row pair rejection, boundary pairs, distinct
signed low words, ignored accumulator upper bits for INT32, snapshots, stalled
ready, repeated handshakes, reset, invalid captures, and recovery. It also
checks full-tile INT64 values including signed limits, or their rejection on
unsupported bus/accumulator configurations.

The integration test independently builds expected commands from matrix
geometry and checks:

- Every input command and read payload from the previously passing suite.
- Every C command, including its transfer size/count, rows, address and stride.
- Every C-buffer-to-DMA handshake: full data, selection, byte offset, and size.
- Every AHB C address, data-phase payload, byte strobe and response completion.
- All final C bytes, surrounding guards, and unchanged A/BT data.
- Zero-point range checks, product/partial-sum overflow, snapshots, recovery,
  and retention of earlier completed tiles while faulting tiles remain untouched.

Focused C cases cover even and odd active column counts, N-odd unaligned row
strides, single-row commands with unused odd strides, C bases aligned to four
but not eight bytes, even clipped column remainders, odd requested tile widths,
and existing INT64 stores.

## Representative expected counts

| Case | Input reads | C writes before C packing | C writes now |
| --- | ---: | ---: | ---: |
| Classic 2x2 INT8, K=2 | 8 | 4 | 2 |
| Aligned 8x8 INT8, K=8 | 16 | 64 | 32 |
| Aligned 8x8 INT32, K=8, INT64 C | 64 | 64 | 64 |
| Aligned 8x8 INT8, K=512 | 1,024 | 64 | 32 |
| 2x3 INT8, odd active C columns | 5 | 6 | 6 |
| 2x4 INT8, C base offset +4 | 6 | 8 | 8 |

These are reference expectations, not results from an RTL run in the preparation
environment. Overall cycle speedup is not inferred from the write-count ratio.

Each integration case prints C-store counts separated into packed INT32,
native INT32, and INT64, plus the original C-element count. The expected final
integration success line is:

```text
PASS: XTILE packed-input/C-output/zero-point/overflow integration, 56 cases; CHUNK_K=8 RAM_LATENCY=2
```

Logs and optional FST files are in:

```text
obj_c_buffer_packed_64_64/
obj_c_buffer_packed_32_64/
obj_c_buffer_packed_64_32/
obj_xtile_packed_c_32_64_lat2/
```

Vivado can use the same SystemVerilog testbenches and HDL dependencies with
its normal waveform support. The C++ DPI helper is for Verilator only.

## Validation before delivery

Shell syntax and runner plumbing were checked with mock compiler/simulator
commands, including paths with spaces, tracing options, RAM latency overrides,
and failed-build/simulation exit propagation. An independent Python model
checked the 56 intended case classifications, input and C transfer counts,
C payload order/row bounds/bus lanes/strobes, 250,560 C-buffer shape/size/offset
profiles, and 98,304 input-packing alignment profiles. These checks do not
constitute RTL simulation. No RTL simulator or complete current RTL checkout
is available here; compile/run the package on your local checkout.

## After this passes

Update the full-CPU Q-projection checker for packed C stores. For M=32, N=128,
K=128, expected input reads remain 16,384 and C writes become 2,048. Use a new
results directory and compare against the saved packed-input-only total of
135,626 cycles (31.356x over scalar). That additional speedup has not yet been
measured. The current input-only CPU checker intentionally still expects 4,096
C writes and will reject the new output format until updated.
