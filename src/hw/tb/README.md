# RTL Verification

## 1. Verification Overview

Start with a unit test to check one hardware block. Then run the XTile integration test to check memory transfers and matrix results together. The final CV-Wally check runs compiled C on the processor with the data cache enabled.

| Question | Test |
|---|---|
| Does each multiply accumulate at the correct clock edge? | [Processing element](#processing-element) and [systolic array](#systolic-array) |
| Does each operand reach the correct lane and each result reach memory? | [Buffers](#operand-and-output-buffers) and [DMA](#dma) |
| Does the controller issue the right transfers when a tile changes shape? | [Controller](#controller) and [top-level integration](#top-level-integration) |
| Does each conversion produce the correct value on the expected cycle? | [XRequant](#4-xrequant-verification) |
| Can the CPU see the result after XTile writes memory? | [CV-Wally integration](#5-cv-wally-integration-verification) |

See the [XTile](../../../docs/xtile.md) and [XRequant](../../../docs/xrequant_register_v1.md) architecture guides for the instruction formats and datapaths. The [model run guide](../../../tests/sw/full/README.md) covers installation, inference and profiling.

## 2. Verification Environment

Run these commands in Bash from the project root. The unit tests use Verilator, GNU Make and a C++20 compiler. XRequant also uses Python 3 to generate reference values. The XTile buffer, DMA and integration tests use files from the [CV-Wally checkout](../../../tests/sw/full/README.md#install-cv-wally). Only the processor test in Section 5 needs a RISC-V cross-compiler.

```bash
export CVW_ROOT="$HOME/Documents/ACompArc/cvw"
export XTILE_RTL_DIR="$PWD/src/hw/xtile"
export XREQUANT_REG_RTL_DIR="$PWD/src/hw/xrequant_reg"
export TRACE=0
export JOBS=2
verilator --version
```

Adjust `CVW_ROOT` if your checkout is elsewhere. [run_units.sh](run_units.sh) saves each build and simulation log under `build/rtl-units/<testbench>/`. For the XTile scripts that support waveforms, set `TRACE=1` before the command to generate an FST file. Check the final PASS message and exit status because a script can run several simulations.

## 3. XTile Verification

### Processing Element

The [single PE test](xtile/rtl/tb_single_pe.sv) feeds signed operands on consecutive cycles. The first accumulated product appears on the third rising edge counting the edge that accepts the operands. The accumulator must progress through −21, −51 and −49 without overflow, hold its value when idle and return to zero on clear.

```bash
bash src/hw/tb/run_units.sh single_pe
```

### Systolic Array

The [array test](xtile/rtl/tb_xtile_array.sv) staggers operands at the array boundary and checks every output against a reference matrix product. It runs a 2 × 2 tile with two terms per dot product and an 8 × 8 tile with eight terms. Neither case should assert overflow.

```bash
bash src/hw/tb/run_units.sh xtile_array
```

### Operand and Output Buffers

The operand buffer supplies signed values to the array. The test checks byte offsets, sign extension and lane enables. Disabled or out-of-range lanes must be invalid, and the buffer must reject unsupported transfer sizes and loads that exceed its capacity.

```bash
bash src/hw/tb/xtile/rtl/run_xtile_operand_buffer.sh
```

The output buffer captures a tile of C and supplies it to the DMA. The test checks all 64 combinations of active rows and columns from 1 through 8 for INT32 results. Packed reads must preserve element order and stay within the row. The test also checks stalled reads, INT64 handling and unsupported widths. Set `RUN_INTEGRATION=0` to run just the buffer tests. The current integration test is below.

```bash
RUN_INTEGRATION=0 bash src/hw/tb/xtile_packed_c_tests/run_packed_c.sh
```

### DMA

Run the DMA against a test bus, check CV-Wally RAM independently, then connect both through the AHB arbiter.

```bash
bash src/hw/tb/run_units.sh xtile_dma ram_ahb_cvw xtile_dma_ram
```

| Test | Expected behavior |
|---|---|
| [DMA](xtile/rtl/tb_xtile_dma.sv) | Transfer the requested bytes across row strides, preserve neighboring bytes, reject invalid commands and report bus errors without accepting failed data. |
| [AHB RAM](xtile/rtl/tb_ram_ahb_cvw.sv) | Read back the same data written through the AHB interface. |
| [DMA, arbiter and RAM](xtile/rtl/tb_xtile_dma_ram.sv) | Handle a CPU request during a DMA command and reconstruct the 4 × 4 matrix containing 1 through 16 in row-major order despite RAM wait cycles. |

### Controller

The [A-reuse testbench](xtile_a_reuse_tests/tb_xtile_a_reuse.sv) checks the controller through the commands it issues to the DMA. The command in the next section runs these checks together with the output comparisons.

| Scenario | Expected controller behavior |
|---|---|
| A strip fits in the 4,096-byte input buffer | Load the rows of A once and reuse them across output column tiles. |
| A strip exceeds capacity | Load A in chunks. Reevaluate whether the last, shorter strip fits. |
| Two adjacent INT32 results fit one aligned 64-bit write | Pack the pair into one transfer. Fall back to individual writes when the row or address prevents packing. |
| Overflow or a new RUN | Report the error for the failing operation and allow the next valid command to use fresh data. |

### Top-Level Integration

Run XTile with its buffers, DMA, arbiter and CV-Wally RAM. This test covers nonzero zero points, partial tiles, aligned and unaligned transfers, and a projection with 32 rows, 128 columns and a reduction length of 128. A passing case must satisfy both the transfer checks and the expected output or error response.

```bash
bash src/hw/tb/xtile_a_reuse_tests/run_a_reuse.sh
```

For the 32 × 128 projection, the test observed 64 output tiles but only four A load commands. Each command loads eight rows of A, which the controller reuses across 16 column tiles. The DMA wrote 4,096 INT32 outputs in 2,048 packed transfers.

## 4. XRequant Verification

### Configuration Registers

The [configuration test](xrequant_reg/tb_xrequant_reg_cfg.sv) writes zero points before CFG, tries all 512 mode and shift combinations and tests reserved bits. Rejected writes must preserve the previous configuration. CFG must preserve the zero points, and reset must clear both valid flags.

```bash
bash src/hw/tb/xrequant_reg/run_rtl_cfg_test.sh
```

### Arithmetic Operations

The [arithmetic test](xrequant_reg/tb_xrequant_reg_blocks.sv) compares operand preparation, rounding and finalization against Python-generated vectors. It uses the older [single multiplier](../xrequant_reg/unused/xrequant_reg_multiply.sv) in the testbench. Run the next test to check the split multiplier used in CV-Wally.

```bash
bash src/hw/tb/run_units.sh xrequant_reg_blocks
```

### Partial Multiplication

The following command runs RTL lint and three simulations. The first simulation checks that merging the partial products reproduces the exact signed 128-bit product. The next two check execution timing and results.

```bash
bash src/hw/tb/xrequant_reg/run_mul2_test.sh
```

### Pipeline Execution

The directed test checks when the unit holds Execute, releases a result or cancels an operation. A canceled operation must leave no pending result for the next instruction. The vector test compares scalar and packed operations against the generated reference. Its input also includes setup and control rows, so the number of checked operations differs from the number of rows.

### Mode Latency

Count the cycles that one valid conversion occupies the CV-Wally Execute stage. The counts exclude CFG, SET_ZP, loads, stores, writeback and unrelated stalls. Software can reuse the same configuration across many conversions.

| Mode | Conversion | Execute cycles | Reason |
|---:|---|---:|---|
| 0 | INT64 → INT32 | 1 | The operand bypasses multiplication and goes directly to rounding. |
| 1 | INT64 → INT8 | 2 | The first cycle registers partial products. The second merges, rounds and saturates. |
| 2 | INT32 → INT8 | 2 | Scalar and packed conversions use the same two cycles. |
| 3 | INT8 → INT32 | 2 | The first cycle subtracts the input zero point before multiplication. The second finishes the conversion. |
| 4 | INT32 → INT8 | 2 | Both rounding steps run in the second cycle, including for packed inputs. |

Packed instructions process two lanes in parallel. A mode 4 packed conversion therefore produces two INT8 values in two Execute cycles.

## 5. CV-Wally Integration Verification

The [cache test](../../../tests/sw/full/test_xtile_cache.c) writes A through the CPU and dirties the first cache block of C. It then runs XTile with DMA cache maintenance enabled and compares all 4,096 output values with a reference computed from sparse diagonal weights. This catches stale inputs and stale output data that a standalone RAM test cannot expose.

```bash
make -C tests/sw/full -f Makefile.xreqr \
    BACKEND=xtile-xreqr MODE=test REPORT=signature \
    XTILE_DMA_CACHE_SYNC=1 CVW_ROOT="$CVW_ROOT" rtl-cache-smoke
```

This small projection checks XTile memory access. To exercise both extensions in the transformer, follow the [full correctness test](../../../tests/sw/full/README.md#optional-full-correctness-test-on-cv-wally). Use the [part profiler](../../../tests/sw/full/README.md#5-profile-individual-blocks-and-parts) for cycles across blocks 0–7.

## 6. Verification Results Summary

The standalone tests used Verilator 5.032 with waveform recording disabled.

| Test | Observed result |
|---|---|
| PE and array | PASS for the signed accumulation sequence and both tile sizes |
| Operand buffer | PASS for 34 checks |
| Output buffer | PASS for 26,135 checks per bus/accumulator width pair (64/64, 32/64 and 64/32 bits) |
| DMA | PASS for 26 tests |
| AHB RAM and arbitration | PASS for RAM readback and 32 DMA transfers alongside 12 CPU transfers with 88 RAM wait cycles |
| Controller and XTile integration | PASS for 68 cases with a 4,096-byte input buffer, K chunks of 8 and RAM latency of 2 cycles |
| CFG and zero points | PASS for configuration writes, rejection and reset |
| Arithmetic blocks | PASS for 5,000 vectors |
| Split multiplier | PASS for 10,196 exact products |
| Execute control | PASS for 22 directed checks and 7 cancellations |
| Execute vectors | PASS for 27,848 operations from 36,942 protocol rows |
| CV-Wally cache test | PASS for all 4,096 projection outputs on `rv64gc` with DMA cache maintenance enabled |

The [recorded eight-block runs](../../../tests/sw/full/README.md#recorded-runs) used Verilator 5.036. Their whole-chain cycle counts come from separate model simulations.

## 7. Earlier testbenches and measurements

The [projection benchmark](../../../results/history/xtile_projection.md) compares scalar execution, packed transfers and input reuse. Its timing covers one matrix multiplication. For the eight-block speedup, see the [whole-chain measurements](../../../tests/sw/full/README.md#recorded-runs).

### Compatibility with current RTL

Use the commands above for the current design. The following older scripts remain in the tree for reference.

| Earlier scripts | Why they are excluded |
|---|---|
| `xtile/rtl/run_xtile_controller.sh` and `xtile/rtl/run_xtile_top.sh` | Their testbenches omit current zero-point ports. The controller test also omits array overflow. |
| `xtile_zero_point_tests/run_zero_point.sh` and `xtile_packed_read_tests/run_packed_reads.sh` | Their monitors reject the packed 64-bit C write that replaces two 32-bit writes. |
| `xtile_packed_c_tests/run_integration.sh` | For K = 9 it expects an initial 8-element A transfer. The current controller reads the full 9-element row for reuse. |
| `xrequant_reg/run_rtl_all.sh` | It references a missing `semiunused/` source directory and an older top module. |
| `xrequant_reg/run_comb_execute_test.sh` and `xrequant_reg/run_mode_latency_test.sh` | They target the earlier combinational execution path. Use `run_mul2_test.sh` for the current timing. |

The [Vivado project script](xtile/vivado/create_xtile_vivado.tcl) selects the older `tb_xtile_top` by default. The missing zero-point ports also affect that setup. For a waveform of the current integrated engine, use the environment in Section 2 and run the following command. The script prints the FST path after simulation.

```bash
TRACE=1 bash src/hw/tb/xtile_a_reuse_tests/run_a_reuse.sh
```

### Test sources and original notes

The first column opens the local test directory. The second opens the original instructions at commit `5384dfb`. Some notes describe older hardware revisions or local installations. Sections 2–6 above identify the tests used for the current results.

| Test directory | Archived documentation |
|---|---|
| [Packing and reuse measurements](xtile/) | [Original notes](https://github.com/randy-25/acomparc/blob/5384dfbfe8dcd918901c0c334d0efb76a28394f4/src/hw/tb/xtile/README_XTILE_PACKED_INPUT_CHECKPOINT.md) |
| [Vivado waveform groups](xtile/vivado/) | [Original notes](https://github.com/randy-25/acomparc/blob/5384dfbfe8dcd918901c0c334d0efb76a28394f4/src/hw/tb/xtile/vivado/README.md) |
| [A-strip reuse and command counts](xtile_a_reuse_tests/) | [Original notes](https://github.com/randy-25/acomparc/blob/5384dfbfe8dcd918901c0c334d0efb76a28394f4/src/hw/tb/xtile_a_reuse_tests/README.md) |
| [Packed output transfers](xtile_packed_c_tests/) | [Original notes](https://github.com/randy-25/acomparc/blob/5384dfbfe8dcd918901c0c334d0efb76a28394f4/src/hw/tb/xtile_packed_c_tests/README.md) |
| [Packed input transfers](xtile_packed_read_tests/) | [Original notes](https://github.com/randy-25/acomparc/blob/5384dfbfe8dcd918901c0c334d0efb76a28394f4/src/hw/tb/xtile_packed_read_tests/README.md) |
| [32 × 128 projection](xtile_qproj_benchmark/) | [Original notes](https://github.com/randy-25/acomparc/blob/5384dfbfe8dcd918901c0c334d0efb76a28394f4/src/hw/tb/xtile_qproj_benchmark/README.md) |
| [8 × 8 CPU test](xtile_run_cpu_8x8/) | [Original notes](https://github.com/randy-25/acomparc/blob/5384dfbfe8dcd918901c0c334d0efb76a28394f4/src/hw/tb/xtile_run_cpu_8x8/README.md) |
| [1 × 1 CPU test](xtile_run_cpu_smoke/) | [Original notes](https://github.com/randy-25/acomparc/blob/5384dfbfe8dcd918901c0c334d0efb76a28394f4/src/hw/tb/xtile_run_cpu_smoke/README.md) |
| [Scalar comparison at K = 8](xtile_scalar_benchmark/) | [Original notes](https://github.com/randy-25/acomparc/blob/5384dfbfe8dcd918901c0c334d0efb76a28394f4/src/hw/tb/xtile_scalar_benchmark/README.md) |
| [Scalar comparison at K = 20](xtile_scalar_benchmark_k20/) | [Original notes](https://github.com/randy-25/acomparc/blob/5384dfbfe8dcd918901c0c334d0efb76a28394f4/src/hw/tb/xtile_scalar_benchmark_k20/README.md) |
| [A and BT address writes](xtile_set_ab_cpu_test/) | [Original notes](https://github.com/randy-25/acomparc/blob/5384dfbfe8dcd918901c0c334d0efb76a28394f4/src/hw/tb/xtile_set_ab_cpu_test/README.md) |
| [Configuration and pointer writes](xtile_setup_cpu_tests/) | [Original notes](https://github.com/randy-25/acomparc/blob/5384dfbfe8dcd918901c0c334d0efb76a28394f4/src/hw/tb/xtile_setup_cpu_tests/README.md) |
| [Zero points and overflow](xtile_zero_point_tests/) | [Original notes](https://github.com/randy-25/acomparc/blob/5384dfbfe8dcd918901c0c334d0efb76a28394f4/src/hw/tb/xtile_zero_point_tests/README.md) |
