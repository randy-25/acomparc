# Register-based XREQUANT in eight-block C inference

From the root of the TinyStories model checkout:

```bash
cd "$HOME/Documents/ACompArc/model/project"

unzip -o "$HOME/Downloads/xreqr_full_inference_install_v4.zip" -d .

export CVW_ROOT="$HOME/Documents/ACompArc/cvw"
export SPIKE_XREQR="$HOME/Documents/ACompArc/spike-xreqr-install/bin/spike"

python3 experiments/xrequant_reg/full_inference/apply.py --project "$PWD" &&
    bash experiments/xrequant_reg/full_inference/verify.sh
```

The installer targets the inference layout under `src/sw` and `tests/sw/full`.
The verification runner uses `tests/sw/full/Makefile.xreqr` and writes build
outputs under `build/tests/full_xreqr`. The ordinary inference build continues
to use `tests/sw/full/Makefile`. The installer checks existing target files
before writing and stores originals under
`experiments/xrequant_reg/full_inference/backups` when updating them.
The installer upgrades version 2 or 3. The signature build runs the counter
sanity check without formatting a console message.

The build uses the existing `src/sw/xrequant_reg.h` and
the `link.ld` and `report.py` from `experiments/xrequant_reg/benchmark`.

## Backends

| `BACKEND` | Projection | Requantization |
|---|---|---|
| `scalar` | Pure C | Pure C |
| `xreqr` | Pure C | Register-based XREQUANT |
| `xtile-xreqr` | Existing XTILE projection | Register-based XREQUANT |
| `custom` | Existing XTILE projection | Earlier DMA-based XREQUANT |

Use `scalar` and `xreqr` to measure the effect of requantization with the same
projection kernel. The five existing functions cover modes 0 through 4.
Modes 2 and 4 pack adjacent INT32 elements into P2 and use one scalar conversion
for an odd tail. Each nonempty call sets mode, shift and zero points. The
multiplier is supplied in an operand register. The P2 loop uses separate typed
loads and stores so every buffer alignment accepted by the public C API works.

## Functional tests and profiling

Use the existing generated C parameter and full golden fixture directories
(`build/parameter_export/c` and `build/fixtures/full` by default). Pass
`PARAMS_DIR` or `GOLDEN_DIR` if you generate them elsewhere.

`verify.sh` runs the eight-input correctness test in Spike and Wally for
both `scalar` and `xreqr`, then profiles the benchmark input in both simulators.
`PROFILE` reports retired instructions. `PROFILE_CYCLES` reports Wally cycles.

Wally profiling uses the compact trace support from the current register-XREQUANT
benchmark. `WALLYCONF` defaults to `rv64gc`. Use the same configuration for both
backends. For `xtile-xreqr`, use a simulator build with both extensions and the
working XTILE DMA configuration for the model's buffers.

## XTILE with the data cache enabled

`XTILE_DMA_CACHE_SYNC=1` enables software cache maintenance in the XTILE
projection kernel. It uses Zicbom and 64-byte data-cache blocks, as configured
in Wally's `rv64gc`. The CPU cleans the input and weight ranges and flushes the
output range before XTILE starts. It invalidates the output range after XTILE
completes and before reading the accumulators or adding bias. This assumes the
single-hart bare-metal inference path owns the buffers and their cache blocks
until the blocking XTILE instruction returns.

Run the short cache check from the repository root. The test uses the first Q
projection's dimensions and zero point, dirties a CPU cache block in the
output, writes activations on the CPU, and checks all INT32 outputs.

```bash
make -C tests/sw/full -f Makefile.xreqr BACKEND=xtile-xreqr \
    REPORT=signature MODE=test XTILE_DMA_CACHE_SYNC=1 WALLYCONF=rv64gc \
    rtl-cache-smoke
```

Set `XTILE_DMA_CACHE_SYNC=0` in the same command to test the previous buffer
handling. The smoke target runs without the compact DMA trace.

For a full one-input correctness run with cache maintenance:

```bash
make -C tests/sw/full -f Makefile.xreqr BACKEND=xtile-xreqr \
    REPORT=signature MODE=profile PROFILE_CASES=1 XTILE_DMA_CACHE_SYNC=1 riscv

elf="$PWD/build/tests/full_xreqr/xtile-xreqr/profile1/signature/dma-cache-sync/test_allblocks.elf"
(
    cd "$CVW_ROOT" && source ./setup.sh && cd sim &&
    wsim rv64gc "$elf" --sim verilator
)
```

The profiling region is one call to `tinystories_blocks_forward`. Counts include
loop overhead, configuration, packing, loads, stores and raw counter-read
overhead. The same backend and input should have equal `PROFILE` retired
instruction counts in Spike and Wally. Compare `PROFILE_CYCLES` from Wally for
the cycle ratio. `REPORT=console` retains the CVW C runtime and verbose stage
profile for Spike.

## Full inference results

One benchmark input completed all eight blocks on CV-Wally `rv64gc` using
Verilator 5.036. The `xtile-xreqr` run used the data cache and
`XTILE_DMA_CACHE_SYNC=1`. The final output and guard checks passed.

| Metric | Scalar C on Spike | XTILE + XREQUANT on Wally |
|---|---:|---:|
| Retired instructions (`minstret`) | 461,088,136 measured | 45,301,324 measured |
| Cycles (`mcycle`) | 461,088,136 estimated at 1.0 CPI | 62,380,071 measured |
| Cycles per retired instruction | 1.0 assumed | 1.377 calculated |

At the same clock frequency, these counts give an **estimated 7.39× speedup**.
That is **639% higher throughput** for the same workload, or **86.5% less
execution time**. The scalar cycle count comes from multiplying the measured
Spike instruction count by the assumed scalar CPI. A scalar `mcycle`
measurement on Wally is still pending.

The measured Wally interval includes the forward pass's projection setup, DMA
cache maintenance, time spent waiting for XTILE, and remaining CPU work. The
`wally_xreqr_profile.py` script captured the counter values from the passing
ELF's signature.

## Verification performed

- The `rv64gc` cache smoke test validated all 4,096 INT32 accumulators for one
  Q projection with the data cache and DMA cache maintenance enabled.
- The archived pure-C baseline and the new backend driven by the archived
  XREQUANT ISA model passed all eight input cases and 64 INT8/INT32 block checks.
- Captured outputs matched byte for byte across 3,328 requantization calls,
  covering 24,641,536 output elements across the chain and block-check traversals.
  The packed-lane and odd-tail tests also passed.
- Startup assembly assembled for RV64, and the report decoder accepted synthetic
  Spike and Wally records and rejected a failed self-check.
