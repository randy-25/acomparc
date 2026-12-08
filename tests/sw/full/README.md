# Eight-block inference simulation

`test_allblocks.c` runs the TinyStories forward pass through blocks 0–7 and checks the result against the golden fixture. `Makefile.xreqr` builds the RV64 program and selects the backend.

| Backend | Matrix projections | Requantization |
| --- | --- | --- |
| `scalar` | C | C |
| `xtile-xreqr` | XTILE | Register-based XREQUANT |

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

The XTILE Spike command uses the configuration from the recorded functional run, with software DMA cache maintenance disabled. A passing run prints `PASS: spike` and a `PROFILE` line with the retired instructions for the eight-block chain.

## CV-Wally with Verilator

The `riscv` target builds the same workload for Wally. Run the ELF with `wsim --sim verilator` to use Wally's full CPU testbench. This direct invocation avoids the compact trace that the Makefile's `rtl` target enables in profile mode. Each command below saves `wally.log` beside its ELF and prints `PASS` after the Wally self-check succeeds.

### Scalar C

```bash
make -C tests/sw/full -f Makefile.xreqr \
    BACKEND=scalar MODE=profile PROFILE_CASES=1 REPORT=signature \
    XTILE_DMA_CACHE_SYNC=0 riscv &&
(
    set -o pipefail
    elf="$PWD/build/tests/full_xreqr/scalar/profile1/signature/test_allblocks.elf"
    log="${elf%/*}/wally.log"
    cd "$CVW_ROOT" && source ./setup.sh && cd sim &&
        wsim rv64gc "$elf" --sim verilator 2>&1 | tee "$log" &&
        grep -Fq -- "$elf succeeded." "$log" && printf 'PASS\n'
)
```

### XTILE + register-based XREQUANT

Set `XTILE_DMA_CACHE_SYNC=1` for the cache-enabled Wally run. This enables the cache maintenance around XTILE DMA transfers.

```bash
make -C tests/sw/full -f Makefile.xreqr \
    BACKEND=xtile-xreqr MODE=profile PROFILE_CASES=1 REPORT=signature \
    XTILE_DMA_CACHE_SYNC=1 riscv &&
(
    set -o pipefail
    elf="$PWD/build/tests/full_xreqr/xtile-xreqr/profile1/signature/dma-cache-sync/test_allblocks.elf"
    log="${elf%/*}/wally.log"
    cd "$CVW_ROOT" && source ./setup.sh && cd sim &&
        wsim rv64gc "$elf" --sim verilator 2>&1 | tee "$log" &&
        grep -Fq -- "$elf succeeded." "$log" && printf 'PASS\n'
)
```

## Recorded runs

| Backend | Spike | CV-Wally + Verilator |
| --- | --- | --- |
| `scalar` | Passed with 461,088,136 retired instructions | Full run pending. No measured scalar Wally cycle count. |
| `xtile-xreqr` | Passed with 45,101,782 retired instructions, with DMA cache maintenance disabled | Passed with the data cache and DMA maintenance enabled. The profiling signature recorded 45,301,324 retired instructions and 62,380,071 cycles. |

The recorded Wally counters came from `wally_xreqr_profile.py` using the cache-enabled ELF above. The direct `wsim` commands here check correctness and save the simulator log.
