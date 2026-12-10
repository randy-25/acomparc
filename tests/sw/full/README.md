# Eight-block inference simulation

`test_allblocks.c` runs the TinyStories forward pass through blocks 0–7 and checks the result against the golden fixture. `Makefile.xreqr` builds the RV64 program and selects the backend.

| Backend | Dense projections | Attention matrix multiplications | Requantization |
| --- | --- | --- | --- |
| `scalar` | C | C | C |
| `xtile-xreqr` | XTILE | XTILE | Register-based XREQUANT |

The accelerated attention path offloads both score calculation and the weighted sum of values. Softmax runs in C.

The commands below use `MODE=profile PROFILE_CASES=1`, which runs **one input through all eight blocks**. `REPORT=signature` lets the simulators check the bare-metal program's result. Use `MODE=test` for all eight input fixtures and the per-block correctness checks.

## Setup

Run from the model project root with `riscv64-unknown-elf-gcc` and Python 3 available. The test uses generated C parameters under `build/parameter_export/c` and golden data under `build/fixtures/full`. Pass `PARAMS_DIR` and `GOLDEN_DIR` to Make if the files are elsewhere.

```bash
cd "$HOME/Documents/ACompArc/model/project"
export CVW_ROOT="$HOME/Documents/ACompArc/cvw"
export SPIKE_XREQR="$HOME/Documents/ACompArc/spike-xreqr-install/bin/spike"
```

`xtile-xreqr` requires a Spike build with both custom extensions. The Wally commands use the integrated `rv64gc` checkout with Verilator available.

## Spike

The `run` target builds the ELF, runs it in Spike, and checks the output signature. Both commands below use the configured Spike binary. A compatible stock RV64 Spike also works for `scalar`.

### Scalar C

```bash
make -C tests/sw/full -f Makefile.xreqr \
    BACKEND=scalar MODE=profile PROFILE_CASES=1 REPORT=signature \
    XTILE_DMA_CACHE_SYNC=0 SPIKE="$SPIKE_XREQR" run
```

### XTILE + register-based XREQUANT

```bash
make -C tests/sw/full -f Makefile.xreqr \
    BACKEND=xtile-xreqr MODE=profile PROFILE_CASES=1 REPORT=signature \
    XTILE_DMA_CACHE_SYNC=0 SPIKE="$SPIKE_XREQR" run
```

The XTILE Spike command disables software DMA cache maintenance. A passing run prints `PASS: spike` and a `PROFILE` line with the retired instructions for the eight-block chain.

## CV-Wally with Verilator

The `riscv` target builds the ELF. The profiler then runs it on Wally with Verilator, verifies the output, and decodes the two counters from the same simulation. It uses the signature monitor to collect the counters without generating a compact trace.

| Simulator | Output on success |
| --- | --- |
| CV-Wally + Verilator | `PASS`, `wally.log`, and the decoded `minstret` and `mcycle` values |

Run the commands from the project root using the profiler in `tests/sw/full/`. It installs the Wally signature monitor if needed and prints the path to `wally.log` at startup. Use `tail -n 30 -F` with that path in another terminal to follow the simulation.

```bash
export WALLY_PROFILE=tests/sw/full/wally_xreqr_profile.py
```

### Scalar C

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

This selects the scalar ELF for this invocation of the profiler.

### XTILE + register-based XREQUANT

Set `XTILE_DMA_CACHE_SYNC=1` for the cache-enabled Wally run. This enables the cache maintenance around XTILE DMA transfers.

```bash
make -C tests/sw/full -f Makefile.xreqr \
    BACKEND=xtile-xreqr MODE=profile PROFILE_CASES=1 REPORT=signature \
    XTILE_DMA_CACHE_SYNC=1 riscv &&
    python3 "$WALLY_PROFILE" --cvw "$CVW_ROOT"
```

## Recorded runs

All three configurations passed the one-input, eight-block self-check on
Spike and on CV-Wally `rv64gc` with Verilator 5.036. The XTILE runs on
Wally used the data cache with DMA cache maintenance enabled. Spike used
`XTILE_DMA_CACHE_SYNC=0`.

| Configuration | Spike `minstret` | Wally `minstret` | Wally `mcycle` | Wally CPI |
| --- | ---: | ---: | ---: | ---: |
| Scalar C | 461,088,136 | 461,088,136 | 478,415,233 | 1.038 |
| XTILE + XREQUANT, scalar attention | 45,101,782 | 45,301,324 | 62,380,071 | 1.377 |
| XTILE + XREQUANT, XTILE attention | 26,645,830 | 26,956,444 | 44,259,503 | 1.642 |

Compared with the previous XTILE + XREQUANT run, offloading the attention
matrix multiplications reduced retired instructions by **40.92% on Spike**
and **40.50% on Wally**. Wally cycles fell by **29.05%**, a **1.41× speedup**
over the previous XTILE + XREQUANT run and a **10.81× speedup** over scalar C
at the same clock frequency.

The Wally profiler decoded both counter deltas from each passing ELF's signature.
