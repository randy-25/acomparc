# Run and profile TinyStories on RISC-V

Run the commands in Bash from the project root, the directory containing `models/`, `scripts/` and `tests/`. The examples use `$HOME/Documents/ACompArc/model/project` for the project and `$HOME/Documents/ACompArc/cvw` for CV-Wally. Adjust those paths if your checkouts are elsewhere.

| Step| Start here |
|---|---|
| Prepare a fresh machine | [Install the tools](#first-time-installation), then [prepare the model](#1-prepare-the-model) |
| Check that the outputs match | [2. Check correctness on Spike](#2-check-correctness-on-spike) |
| Count instructions for the full model or one part | [3. Profile on Spike](#3-profile-on-spike) |
| Measure the end-to-end speedup | [4. Measure cycles on CV-Wally](#4-measure-cycles-on-cv-wally) |
| Find which parts take the most cycles | [5. Profile individual blocks and parts](#5-profile-individual-blocks-and-parts) |
| Review existing results without running a simulator | [Whole-chain measurements](#recorded-runs) or [per-part comparison](../../../results/cycle_comparison_benchmark/report.md) |


## First-time installation

On Ubuntu 24.04, prepare Python and the RISC-V compiler first. Install Spike for Sections 2–3 and CV-Wally for Sections 4–5. Skip the clone steps for tools you already installed. Run each command from the project root.

### Python dependencies

In your Python environment, install the project dependencies.

```bash
python -m pip install -r requirements.txt
```

Exporting C parameters requires NumPy and the LiteRT schema. Host diagnostics also use PyTorch and Transformers. Quantizing a new FP32 checkpoint requires `torchao` and `litert-torch`. See the [verified export report](../../../models/tinystories_3m_blocks_w8a8/verified/export_report.json) for the original package versions.

### RISC-V GNU toolchain

Install the [RISC-V GNU toolchain](https://github.com/riscv-collab/riscv-gnu-toolchain) with Newlib, `lp64` support, a compatible `libgcc` and the ISA extensions below. Check that the bare-metal tools are on your path.

```bash
riscv64-unknown-elf-gcc --version
riscv64-unknown-elf-objdump --version
```

The program uses the integer `lp64` ABI. The base compiler target is `rv64imc_zicsr`. Signature builds add `zifencei` and accelerated RTL runs add `zicbom` for cache maintenance. The simulated CPU configuration is `rv64gc`.

### Install modified Spike

Install a C++ build toolchain and the Spike dependencies. On Ubuntu, start with

```bash
sudo apt-get update
sudo apt-get install build-essential git device-tree-compiler libboost-regex-dev libboost-system-dev
```

Use a fresh checkout. Run the following from the project root. The subshell stops if any step fails.

```bash
(
    set -e
    patch="$PWD/spike_custom/xtile-xreqr.patch"
    base="$(cat spike_custom/base_commit.txt)"
    src="$HOME/Documents/ACompArc/riscv-isa-sim-xtile"
    prefix="$HOME/Documents/ACompArc/spike-xreqr-install"
    git clone https://github.com/riscv-software-src/riscv-isa-sim.git "$src"
    git -C "$src" checkout --detach "$base"
    git -C "$src" submodule update --init --recursive
    git -C "$src" apply --check "$patch"
    git -C "$src" apply "$patch"
    mkdir -p "$src/build-xreqr"
    cd "$src/build-xreqr"
    ../configure --prefix="$prefix"
    make -j"$(nproc)"
    make install
)
```

Select the installed binary in each shell used for the accelerated run.

```bash
export SPIKE_XREQR="$HOME/Documents/ACompArc/spike-xreqr-install/bin/spike"
test -x "$SPIKE_XREQR"
```

The [Spike integration notes](../../../spike_custom/README.md) describe the custom instructions and source patch.

### Install CV-Wally

Use the [CV-Wally toolchain setup](https://github.com/openhwfoundation/cvw#toolchain-installation-and-configuration) and the tested Verilator version 5.036. Run from the project root. Skip the clone and patch steps if this checkout already contains the integration.

```bash
export CVW_ROOT="$HOME/Documents/ACompArc/cvw"
(
    set -e
    patch="$PWD/cvw_custom/xtile-xreqr.patch"
    git clone https://github.com/randy-25/cvw.git "$CVW_ROOT"
    git -C "$CVW_ROOT" checkout --detach ff84ec10824bcbb904838efac415975eed717e66
    git -C "$CVW_ROOT" submodule update --init --recursive
    git -C "$CVW_ROOT" apply --check "$patch"
    git -C "$CVW_ROOT" apply "$patch"
)
```

Set the paths below from the project root in the shell that launches Verilator. Explicit paths also work when the project is outside the default `model/project` directory next to `cvw`.

```bash
export CVW_ROOT="$HOME/Documents/ACompArc/cvw"
export XTILE_RTL_DIR="$PWD/src/hw/xtile"
export XREQUANT_REG_RTL_DIR="$PWD/src/hw/xrequant_reg"
test -f "$XTILE_RTL_DIR/xtile_top.sv"
test -f "$XREQUANT_REG_RTL_DIR/xrequant_reg_execute.sv"
git -C "$CVW_ROOT" diff --stat
```

See the [CV-Wally integration notes](../../../cvw_custom/README.md) for pipeline control, DMA and hardware source files.

## 1. Prepare the model

If you already have the exported parameters and expected outputs, go straight to the desired run. For a new checkout, activate your Python environment and run the following once. The scripts read the [verified TFLite blocks](../../../models/tinystories_3m_blocks_w8a8/verified/) and generate C arrays. The second command prepares the expected outputs, also called fixtures, used to check correctness.

```bash
cd "$HOME/Documents/ACompArc/model/project" &&
python3 scripts/export_c_parameters.py &&
python3 scripts/export_full_fixtures.py
```

The [build file](Makefile.xreqr) looks in `build/parameter_export/c/` and `build/fixtures/full/`. The exporters protect existing outputs. Use `--overwrite` only when intentionally regenerating them. See [model export and replacement](../../../docs/tflite_c_export.md) for alternative models and directories.

### Reading the commands

| Option | Meaning |
|---|---|
| `BACKEND` or `--backend` | Select scalar C or the accelerated implementation. Make uses uppercase variables and the Python runner uses lowercase options. |
| `MODE=test` | Check eight input cases, 64 block boundaries, input preservation and buffer guards. |
| `MODE=profile PROFILE_CASES=1` | Measure the first input through blocks 0–7. |
| `REPORT=signature` | Return a compact result that a script checks automatically. |
| `REPORT=console` | Print detailed instruction counts for the chain, blocks and parts during profiling. |
| `XTILE_DMA_CACHE_SYNC` | Set to 1 for accelerated CV-Wally runs so the CPU and XTile see the same data. Use 0 for Spike and scalar C. |

The [test program](test_allblocks.c) reads `minstret` for completed instructions and `mcycle` for elapsed clock cycles. CPI means cycles per retired instruction. Use counters from the same run to calculate it.

## 2. Check correctness on Spike

Run both implementations with the same [modified Spike](#install-modified-spike) executable. A compatible stock RV64 Spike also supports the scalar program.

```bash
(
    set -e
    SPIKE_XREQR="${SPIKE_XREQR:-$HOME/Documents/ACompArc/spike-xreqr-install/bin/spike}"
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
    SPIKE_XREQR="${SPIKE_XREQR:-$HOME/Documents/ACompArc/spike-xreqr-install/bin/spike}"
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
    SPIKE_XREQR="${SPIKE_XREQR:-$HOME/Documents/ACompArc/spike-xreqr-install/bin/spike}"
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

After [installing CV-Wally](#install-cv-wally), set these variables in the current shell. The following commands use the one-input [Wally profiler](wally_xreqr_profile.py). It runs `wsim rv64gc` with Verilator and reads both counters from the same passing signature.

```bash
export CVW_ROOT="$HOME/Documents/ACompArc/cvw"
export XTILE_RTL_DIR="$PWD/src/hw/xtile"
export XREQUANT_REG_RTL_DIR="$PWD/src/hw/xrequant_reg"
export WALLY_PROFILE=tests/sw/full/wally_xreqr_profile.py
```

On first use, the profiler inserts a signature monitor into `testbench/testbench.sv` in the external checkout and saves `testbench.sv.original` in the run directory. It prints the path to `wally.log` at startup. Each run creates a separate `wally-counters-*` directory beside the ELF. This method avoids generating a large compact trace.

### Optional DMA check

On a fresh installation, run the [small memory test](test_xtile_cache.c) to check that XTile can read and write data correctly with the CPU cache enabled.

```bash
make -C tests/sw/full -f Makefile.xreqr \
    BACKEND=xtile-xreqr MODE=test REPORT=signature \
    XTILE_DMA_CACHE_SYNC=1 CVW_ROOT="$CVW_ROOT" rtl-cache-smoke
```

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

### Optional full correctness test on CV-Wally

To check all eight inputs in RTL, run the command below after setting the Section 4 paths. This takes longer than profiling one case. For scalar C, use `BACKEND=scalar` and `XTILE_DMA_CACHE_SYNC=0` together.

```bash
make -C tests/sw/full -f Makefile.xreqr \
    BACKEND=xtile-xreqr MODE=test REPORT=signature \
    XTILE_DMA_CACHE_SYNC=1 CVW_ROOT="$CVW_ROOT" rtl
```

## 5. Profile individual blocks and parts

Use this section to find where the CPU spends cycles. Once the model files and integrated CV-Wally checkout are ready, each command below works in a fresh terminal. You can skip Sections 2–4. Choose **one** of the three run commands.

### Run both implementations

```bash
cd "$HOME/Documents/ACompArc/model/project" &&
python3 tests/sw/full/profile_parts.py --cvw "$HOME/Documents/ACompArc/cvw" --backend both
```

The [profiler](profile_parts.py) runs XTile + XRequant first, then scalar C. It builds each program, selects the cache settings, runs Verilator and saves the results. On first use it installs the signature monitor in the external CV-Wally testbench and saves a backup in the run directory.

### Run only XTile and XRequant

```bash
cd "$HOME/Documents/ACompArc/model/project" &&
python3 tests/sw/full/profile_parts.py --cvw "$HOME/Documents/ACompArc/cvw" --backend xtile-xreqr
```

### Run only scalar C

```bash
cd "$HOME/Documents/ACompArc/model/project" &&
python3 tests/sw/full/profile_parts.py --cvw "$HOME/Documents/ACompArc/cvw" --backend scalar
```

### Follow progress and find the results

In another terminal, follow the two logs. A message about a missing log is expected until that implementation starts. Press Ctrl+C in the monitoring terminal to stop following the logs.

```bash
cd "$HOME/Documents/ACompArc/model/project" &&
tail -F build/cycle-parts/{xtile-xreqr,scalar}/wally.log
```

Look for `PASS` and 80 checked intervals per implementation. The profiler writes these files under `build/cycle-parts/`.

| File or directory | Contents |
|---|---|
| `xtile-xreqr.zip` and `scalar.zip` | One archive per completed run |
| `xtile-xreqr/` and `scalar/` | Each contains `counters.csv`, `run.json`, `build.log` and `wally.log` |

**Restarting a run.** Repeat the same command after an interruption. The script skips a backend if its ZIP exists. An unfinished backend starts over. To repeat a completed run, move its ZIP and matching directory aside first, especially if you changed the code or model.

### Read the measurements

Each CSV contains ten intervals per block for case 0. The `block` row measures the entire instrumented block. The seven part rows measure Parts 1–7. The two extra rows, `mlp_expand` and `gelu`, are already included in Part 6 (`mlp_gelu`). Sum only the seven part rows for cycle shares. Use Section 4 for the independent end-to-end speedup.

### Compare a fresh pair of runs

The following commands copy the comparison script and the two new CSVs into a fresh directory. They leave the committed benchmark data unchanged.

```bash
(
    set -e
    cd "$HOME/Documents/ACompArc/model/project"
    out="$(mktemp -d build/comparison-XXXXXX)"
    cp results/cycle_comparison_benchmark/compare.py "$out/"
    cp build/cycle-parts/scalar/counters.csv "$out/scalar.csv"
    cp build/cycle-parts/xtile-xreqr/counters.csv "$out/xtile-xreqr.csv"
    python3 "$out/compare.py"
    echo "$out/comparison.csv"
    echo "$out/report.md"
)
```

Use the generated tables to compare your measurements against the [recorded results](../../../results/cycle_comparison_benchmark/report.md). See the [cycle analysis](../../../docs/cycle_analysis.md) for the interpretation of the original measurements.

## Recorded runs

All three configurations passed the one-input, eight-block self-check on Spike and CV-Wally `rv64gc` with Verilator 5.036. Both accelerated RTL runs included DMA cache maintenance. The middle row records an earlier implementation with scalar attention products. The current `xtile-xreqr` backend reproduces the last configuration.

| Configuration | Spike `minstret` | Wally `minstret` | Wally `mcycle` | Wally CPI | Same-clock speedup |
|---|---:|---:|---:|---:|---:|
| Scalar C | 461,088,136 | 461,088,136 | 478,415,233 | 1.038 | 1.00× |
| XTile + XRequant, scalar attention products | 45,101,782 | 45,301,324 | 62,380,071 | 1.377 | 7.67× |
| XTile + XRequant, XTile attention products | 26,645,830 | 26,956,444 | 44,259,503 | 1.642 | **10.81×** |

CPI divides Wally cycles by Wally retired instructions. Same-clock speedup divides the scalar cycle count by the corresponding Wally cycle count. Moving the attention products to XTile reduced cycles by **29.05%** relative to the earlier accelerated run. These whole-chain runs are independent of the part profiler.



## Host text generation

```bash
python scripts/generate_text.py \
    --params build/parameter_export \
    --prompt 'Once upon a time, a small fox' \
    --max-new-tokens 20 \
    --context-mode prefix \
    --out build/fox_generation.json
```

This is a Python host workflow using FP32 embedding and final-head computations around the selected transformer-block path.

Use `--help` on each script for its available options.
