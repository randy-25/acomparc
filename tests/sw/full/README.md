# Eight-block inference simulation

[The test program](test_allblocks.c) runs TinyStories blocks 0–7 and compares integer outputs against frozen reference values. Use Spike to check the program and count retired instructions. Use CV-Wally with Verilator to measure execution cycles.

| Backend | Dense projections | Attention scores and context | Requantization |
|---|---|---|---|
| `scalar` | C | C | C |
| `xtile-xreqr` | XTile | XTile | Register-based XRequant |

Both backends run causal masking, softmax, residual additions and the GELU lookup in C. The [numerical specification](../../../docs/numerical_spec.md) defines all seven parts.

## 1. Setup

Run commands from the project root. Install the [RV64 toolchain](../../../README.md#risc-v-gnu-toolchain), [export parameters and fixtures](../../../docs/tflite_c_export.md) and prepare [modified Spike](../../../spike_custom/README.md). Only RTL simulation requires [integrated CV-Wally](../../../cvw_custom/README.md).

```bash
export SPIKE_XREQR="$HOME/Documents/ACompArc/spike-xreqr-install/bin/spike"
test -x "$SPIKE_XREQR"
```

Use [Makefile.xreqr](Makefile.xreqr) and specify the backend explicitly. The default input directories are `build/parameter_export/c/` and `build/fixtures/full/`. Override them with absolute `PARAMS_DIR` and `GOLDEN_DIR` paths when necessary.

| Setting | What the test does |
|---|---|
| `MODE=test` | Run eight complete chains and check 64 block boundaries, including INT32 sums, INT8 outputs, input preservation and buffer guards. |
| `MODE=profile PROFILE_CASES=1` | Measure one input through all eight blocks and check the final output. |
| `REPORT=signature` | Return a compact self-check result and, in profile mode, whole-chain counters. |
| `REPORT=console` | Print diagnostics. Profiling also runs separate block and part passes for instruction counts. |

All builds use `lp64`. The base compiler target is `rv64imc_zicsr`. Signature reporting adds `zifencei`. Cache maintenance adds `zicbom` for accelerated RTL runs. The simulated CPU configuration is `rv64gc`.

## 2. Check correctness on Spike

Run both implementations with the same simulator. A compatible stock RV64 Spike also supports the scalar program.

```bash
(
    set -e
    for backend in scalar xtile-xreqr; do
        make -C tests/sw/full -f Makefile.xreqr \
            BACKEND="$backend" MODE=test REPORT=signature \
            XTILE_DMA_CACHE_SYNC=0 SPIKE="$SPIKE_XREQR" run
    done
)
```

Look for `PASS: spike` for each backend. A signature self-check tests the program without printing the intermediate arrays.

## 3. Profile on Spike

### Whole-chain comparison

```bash
(
    set -e
    for backend in scalar xtile-xreqr; do
        make -C tests/sw/full -f Makefile.xreqr \
            BACKEND="$backend" MODE=profile PROFILE_CASES=1 REPORT=signature \
            XTILE_DMA_CACHE_SYNC=0 SPIKE="$SPIKE_XREQR" run
    done
)
```

The [signature reader](read_signature.py) prints `PROFILE,backend,case,-1,chain,raw_minstret`. The block index −1 identifies the entire chain.

### Block and part breakdown

```bash
(
    set -e -o pipefail
    mkdir -p build/profile
    for backend in scalar xtile-xreqr; do
        make -C tests/sw/full -f Makefile.xreqr \
            BACKEND="$backend" MODE=profile PROFILE_CASES=1 REPORT=console \
            XTILE_DMA_CACHE_SYNC=0 SPIKE="$SPIKE_XREQR" run \
            | tee "build/profile/$backend.log"
    done
)
```

Use `chain` for the independent whole-chain measurement and `forward` for one block. The seven part names are `ln1`, `qkv`, `attention`, `out_residual`, `ln2`, `mlp_gelu` and `mlp_out_boundary`. Each part record contains a raw `minstret` delta.

The console build measures the chain, blocks and parts in separate passes. Their totals can differ because the calls and instrumentation differ. Only the chain has an `mcycle` interval. Use RTL for cycle analysis. The [instruction comparison](../../../results/instruction_comparison_benchmark/report.md) uses console measurements, so its counts differ slightly from the signature runs below.

## 4. Measure cycles on CV-Wally

Set these variables in the current shell after [applying the integration patch](../../../cvw_custom/README.md). The following commands use the one-input [Wally profiler](wally_xreqr_profile.py). It runs `wsim rv64gc` with Verilator and reads both counters from the same passing signature.

```bash
export CVW_ROOT="$HOME/Documents/ACompArc/cvw"
export XTILE_RTL_DIR="$PWD/src/hw/xtile"
export XREQUANT_REG_RTL_DIR="$PWD/src/hw/xrequant_reg"
export WALLY_PROFILE=tests/sw/full/wally_xreqr_profile.py
```

On first use, the profiler inserts a signature monitor into `testbench/testbench.sv` in the external checkout and saves `testbench.sv.original` in the run directory. It prints the path to `wally.log` at startup. Each run creates a separate `wally-counters-*` directory beside the ELF. This method avoids generating a large compact trace.

### Scalar C

The profiler defaults to the accelerated ELF. The two substitutions below select the scalar ELF for this invocation only. The checks stop the command if the expected default path has changed.

```bash
(
    set -e -o pipefail
    grep -Fq 'build/tests/full_xreqr/xtile-xreqr/profile1/signature/' "$WALLY_PROFILE"
    grep -Fq 'dma-cache-sync/test_allblocks.elf' "$WALLY_PROFILE"
    make -C tests/sw/full -f Makefile.xreqr \
        BACKEND=scalar MODE=profile PROFILE_CASES=1 REPORT=signature \
        XTILE_DMA_CACHE_SYNC=0 riscv
    sed \
        -e 's@build/tests/full_xreqr/xtile-xreqr/profile1/signature/@build/tests/full_xreqr/scalar/profile1/signature/@' \
        -e 's@dma-cache-sync/test_allblocks\.elf@test_allblocks.elf@' \
        "$WALLY_PROFILE" | python3 - --cvw "$CVW_ROOT"
)
```

### XTile and register-based XRequant

The DMA bypasses the CPU data cache. Enable [cache maintenance](../../../docs/xtile.md) for this run so the DMA sees current inputs and the CPU reads the completed outputs.

```bash
make -C tests/sw/full -f Makefile.xreqr \
    BACKEND=xtile-xreqr MODE=profile PROFILE_CASES=1 REPORT=signature \
    XTILE_DMA_CACHE_SYNC=1 riscv &&
    python3 "$WALLY_PROFILE" --cvw "$CVW_ROOT"
```

For each backend, verify that the profiler prints `minstret`, `mcycle` and `PASS`. The profiler expects the default build directories under `build/tests/full_xreqr/`. It reads one whole-chain measurement per simulation.

## Recorded runs

All three configurations passed the one-input, eight-block self-check on Spike and CV-Wally `rv64gc` with Verilator 5.036. Both accelerated RTL runs included DMA cache maintenance. The middle row records an earlier implementation with scalar attention products. The current `xtile-xreqr` backend reproduces the last configuration.

| Configuration | Spike `minstret` | Wally `minstret` | Wally `mcycle` | Wally CPI | Same-clock speedup |
|---|---:|---:|---:|---:|---:|
| Scalar C | 461,088,136 | 461,088,136 | 478,415,233 | 1.038 | 1.00× |
| XTile + XRequant, scalar attention products | 45,101,782 | 45,301,324 | 62,380,071 | 1.377 | 7.67× |
| XTile + XRequant, XTile attention products | 26,645,830 | 26,956,444 | 44,259,503 | 1.642 | **10.81×** |

CPI divides Wally cycles by Wally retired instructions. Same-clock speedup divides the scalar cycle count by the corresponding Wally cycle count. Moving the attention products to XTile reduced cycles by **29.05%** relative to the earlier accelerated run. The current measurements cover the whole chain and do not assign cycles to individual parts.
