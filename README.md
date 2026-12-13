# EE66455 - Advanced Computer Architecture Project

### Name: Randy Revaldo Pratama / 阮金鴻 <br> Student ID: 115165425

[Presentation slides](PPTSlides/)

## Description

This project runs integer inference for all eight transformer blocks of TinyStories-3M on bare-metal RISC-V. XTILE accelerates matrix accumulation and register-based XREQUANT accelerates fixed-point requantization. Modified Spike checks correctness and counts retired instructions. CV-Wally with Verilator measures cycles on the integrated RTL.

## Work environment

We ran the software and simulations on **Ubuntu 24.04**.

## Model and execution scope

| Property | Configuration |
|---|---|
| Model | roneneldan/TinyStories-3M, GPT-Neo |
| Transformer blocks | 8 |
| Hidden features | 128 |
| Attention heads | 16 |
| Features per head | 8 |
| MLP hidden features | 512 |
| Batch / sequence length | 1 / 32 |
| Base compiler target / ABI | `rv64imc_zicsr` / `lp64` |
| Custom instructions | XTILE and register-based XREQUANT on the accelerated backend |
| Spike and scalar Wally signature builds | `rv64imc_zicsr_zifencei` |
| Accelerated Wally signature build with DMA cache maintenance | `rv64imc_zicsr_zifencei_zicbom` |
| CV-Wally RTL simulation | `rv64gc` with Verilator 5.036 |
| SoC synthesis for PPA | `syn_sram_rv64gc_soc` (derived from `rv64gc`), top `wallypipelinedsocwrapper` |

The [full inference build](tests/sw/full/Makefile.xreqr) uses the integer `lp64` ABI for Spike and Wally. Signature builds add `Zifencei`. The accelerated Wally run enables `Zicbom` for DMA cache maintenance (`XTILE_DMA_CACHE_SYNC=1`). The accelerated backend emits XTILE and XREQUANT instructions through inline assembly (`.insn`).

We used CV-Wally’s `rv64gc` configuration because it supports the integer workload and provides instruction and data caches. Both scalar and accelerated RTL runs used this configuration. The [PPA comparison](phy_impl_report/README.md) covers both RV64GC-based SoCs, including their floating-point hardware.

The C implementation executes blocks 0–7 using INT8 block boundaries and INT32 and INT64 intermediate values. The W8A8 TFLite graphs contain mixed INT8 and FP32 operations. The bare-metal kernels implement the [integer numerical specification](docs/numerical_spec.md) without floating-point arithmetic.

Tokenization, embeddings, final LayerNorm and the vocabulary head run on the Python host.

## Retired-Instruction Profile Summary

- [Measurements and stage comparison](results/instruction_comparison_benchmark/report.md)
- [Detailed MAC, assembly, and bottleneck analysis](docs/instruction_analysis.md)

<i>The MAC instruction estimates and bottleneck analysis were calculated with assistance from ChatGPT using the measured Spike instruction counts and compiled disassembly.</i>

## Custom instructions and cycle estimates

- [XTILE instruction specification](docs/xtile.md)
- [Register-based XREQUANT v1 instruction specification](docs/xrequant_register_v1.md)
- [Current two-cycle XREQUANT RTL implementation](experiments/xrequant_reg/mul2/README.md)
- [Original Scalar Cycle Analysis](docs/scalar_cycle_analysis.md)
- [XTILE systolic array cycle estimate](docs/systolic_array_estimation_cycle.md)
- [Preliminary scalar and XTILE cycle comparison](docs/comparison_scalar_custom.md)

## Directory layout

```text
project/
├── src/                              # Reusable implementation
│   ├── sw/                           # Bare-metal RV64IMC C code
│   │   ├── blocks/                   # Block 0–7 orchestration
│   │   ├── backends/scalar/           # Scalar projection and requantization
│   │   ├── legacy/xrequant_dma/        # Original buffer-based XREQUANT software
│   │   └── *.c, *.h                  # Inference kernels, xtile.h, and xrequant_reg.h
│   ├── hw/                           # XTILE and register-based XREQUANT RTL and tests
│   └── python/
│       └── tinystories_integer/      # Integer reference and parameter-export library
│
├── scripts/                          # Commands for export, validation, and analysis
│
├── models/
│   ├── tinystories_3m_fp32/           # FP32 checkpoint and tokenizer
│   ├── tinystories_3m_blocks_w8a8/   # TFLite block sets
│   │   └── verified/                 # Eight blocks used for the reported runs
│   ├── profiles/                     # Frozen integer policy and model hashes
│   └── artifact_manifest.json        # Artifact identities and checksums
│
├── tests/
│   ├── sw/
│   │   ├── full/                     # Eight-block C correctness and profiling
│   │   └── data/                     # Frozen regression vectors
│   └── python/                       # Archive and profiling-parser unit tests
│
├── experiments/
│   ├── component_tests/              # Individual-stage tests across all eight blocks
│   ├── xrequant_reg/                 # Register-XREQUANT examples and experiments
│   ├── block0/
│   │   ├── qproj/                    # Historical Q-projection experiment and results
│   │   └── notebooks/                # Original block-0 analysis
│   └── ...                           # Other experiments and Spike modification work
│
├── notebooks/                        # Current eight-block numerical analysis
│
├── docs/
│   ├── numerical_spec.md             # Equations, formats, and requantization rules
│   ├── xrequant_register_v1.md        # Register-based XREQUANT instruction specification
│   └── history/inference/            # Historical implementation guides and manifests
│
├── results/
│   ├── instruction_comparison_benchmark/  # Scalar/custom measurements and assembly
│   └── validation/                   # Retained numerical validation reports
│
├── third_party/cvw-common/           # Bare-metal console runtime
├── spike_custom/                     # Spike integration
├── cvw_custom/                       # CV-Wally integration
├── phy_impl_report/                  # Baseline and modified SoC synthesis reports
├── requirements.txt                  # Python dependencies
├── build/                            # Generated outputs ignored by Git
│   ├── parameter_export/             # Parameter archives and generated C files
│   ├── fixtures/                     # Generated C test checkpoints
│   └── tests/                        # Compiled binaries and profiling outputs
│
└── README.md                         # Project overview and execution instructions
```

## Prerequisites

Run the commands below from the repository root. For Spike inference, use the committed TFLite blocks and runtime. A separate CV-Wally checkout is only required for RTL simulation.

### Python dependencies

In your Python environment, install the project dependencies.

```bash
python -m pip install -r requirements.txt
```

Exporting C parameters requires NumPy and the LiteRT schema. Host diagnostics also use PyTorch and Transformers. Quantizing a new FP32 checkpoint requires `torchao` and `litert-torch`. See the [verified export report](models/tinystories_3m_blocks_w8a8/verified/export_report.json) for the original package versions.

### Bare-metal requirements

#### RISC-V GNU toolchain

Install the [RISC-V GNU toolchain](https://github.com/riscv-collab/riscv-gnu-toolchain) with Newlib, `lp64` support, a compatible `libgcc` and the ISA extensions listed above. Check that the bare-metal tools are on your path.

```bash
riscv64-unknown-elf-gcc --version
riscv64-unknown-elf-objdump --version
```

#### Simulator sources and versions

The setup commands below apply the repository’s integration patches to the following simulator revisions.

| Dependency | Source | Recorded base commit | Integration patch |
| --- | --- | --- | --- |
| Spike | [riscv-software-src/riscv-isa-sim](https://github.com/riscv-software-src/riscv-isa-sim) | `76ced61f540a55d6d26a23e6dadd02f83ea634ca` | `spike_custom/xtile-xreqr.patch` |
| CV-Wally | [randy-25/cvw](https://github.com/randy-25/cvw) | `ff84ec10824bcbb904838efac415975eed717e66` | `cvw_custom/xtile-xreqr.patch` |

#### Clone and build Spike

The scalar backend works with standard RV64 Spike or the modified build. For `xtile-xreqr`, build the modified Spike with both XTILE and register-based XREQUANT. The [existing Spike setup notes](spike_custom/README.md) describe the earlier custom simulator. Build prerequisites are in the [upstream Spike README](https://github.com/riscv-software-src/riscv-isa-sim#build-steps).

Run the following from the project root for a fresh Spike checkout.

```bash
PROJECT_ROOT="$PWD"
SPIKE_SRC="$HOME/Documents/ACompArc/riscv-isa-sim-xtile"
SPIKE_PREFIX="$HOME/Documents/ACompArc/spike-xreqr-install"
SPIKE_BASE_COMMIT="76ced61f540a55d6d26a23e6dadd02f83ea634ca"

test -s "$PROJECT_ROOT/spike_custom/xtile-xreqr.patch" &&
    git clone https://github.com/riscv-software-src/riscv-isa-sim.git "$SPIKE_SRC" &&
    git -C "$SPIKE_SRC" checkout --detach "$SPIKE_BASE_COMMIT" &&
    git -C "$SPIKE_SRC" submodule update --init --recursive &&
    git -C "$SPIKE_SRC" apply "$PROJECT_ROOT/spike_custom/xtile-xreqr.patch" &&
    mkdir -p "$SPIKE_SRC/build-xreqr" &&
    (cd "$SPIKE_SRC/build-xreqr" &&
        ../configure --prefix="$SPIKE_PREFIX" &&
        make -j"$(nproc)" &&
        make install)
```

Point the inference runner at the built executable.

```bash
export SPIKE_XREQR="$HOME/Documents/ACompArc/spike-xreqr-install/bin/spike"
```

#### Clone and set up CV-Wally for RTL simulation only

Clone the tested fork and check out the recorded commit before initializing its submodules. For tool installation, see the [upstream CV-Wally README](https://github.com/openhwfoundation/cvw#toolchain-installation-and-configuration).

```bash
PROJECT_ROOT="$PWD"
export CVW_ROOT="$HOME/Documents/ACompArc/cvw"
CVW_BASE_COMMIT="ff84ec10824bcbb904838efac415975eed717e66"

test -s "$PROJECT_ROOT/cvw_custom/xtile-xreqr.patch" &&
    git clone https://github.com/randy-25/cvw.git "$CVW_ROOT" &&
    git -C "$CVW_ROOT" checkout --detach "$CVW_BASE_COMMIT" &&
    git -C "$CVW_ROOT" submodule update --init --recursive &&
    git -C "$CVW_ROOT" apply "$PROJECT_ROOT/cvw_custom/xtile-xreqr.patch"
```

The [full-block simulation guide](tests/sw/full/README.md) runs the integrated `rv64gc` configuration with Verilator.


## Existing model inputs

To reproduce the reported benchmarks, use the [verified TFLite blocks](models/tinystories_3m_blocks_w8a8/verified/) already in the repository. The C exporter reads one file per transformer block and loads the matching numerical profile automatically.

| Input | Location | Used by |
|---|---|---|
| Eight W8A8 TFLite blocks | `models/tinystories_3m_blocks_w8a8/verified/block0_w8a8.tflite` through `block7_w8a8.tflite` | C parameter export |
| Saved validation inputs | `models/tinystories_3m_blocks_w8a8/verified/validation_inputs.npz` | Host validation |
| Local FP32 checkpoint and tokenizer | `models/tinystories_3m_fp32/` | Optional quantization, host validation and text generation |

## Export integer parameters

```bash
python scripts/export_c_parameters.py
```

The default export creates the following files.

```text
build/parameter_export/parameters.json
build/parameter_export/parameters.npz
build/parameter_export/c/integer_parameter_types.h
build/parameter_export/c/block0_params.h
build/parameter_export/c/block0_params.c
...
build/parameter_export/c/block7_params.h
build/parameter_export/c/block7_params.c
```

The export includes weights, biases where present, zero points, requantization multipliers and shifts, LayerNorm constants, softmax/GELU lookup tables, residual conversions, and block-boundary conversions.

Existing outputs require `--overwrite` or another `--out-dir`.

## Generate full-chain C fixtures

Generate the eight test inputs and their expected INT8 and INT32 outputs at every block boundary.

```bash
python scripts/export_full_fixtures.py
```

The script writes the fixtures to `build/fixtures/full/`.

## Run full-block simulation

The [full-block simulation guide](tests/sw/full/README.md) covers Spike and CV-Wally/Verilator for both `scalar` and `xtile-xreqr`. Use `tests/sw/full/Makefile.xreqr` for these backends. They share the same block parameters and numerical policy. The accelerated backend uses XTILE for dense projections and the two attention matrix multiplications, and register-based XREQUANT for supported conversions. Softmax runs in C.

Use `MODE=test` for eight complete inference chains and 64 block checks against the INT8 and INT32 golden data, with output and guard validation. Use `MODE=profile PROFILE_CASES=1 REPORT=signature` to measure one input through all eight blocks. Build outputs are organized by backend, mode, and report format under `build/tests/full_xreqr/`.

To run the scalar self-check on Spike, use the following command after exporting the parameters and fixtures.

```bash
make -C tests/sw/full -f Makefile.xreqr BACKEND=scalar MODE=test REPORT=signature SPIKE="${SPIKE_XREQR:-spike}" run
```

To profile the accelerated backend on the modified Spike build, use the executable selected during setup.

```bash
make -C tests/sw/full -f Makefile.xreqr BACKEND=xtile-xreqr MODE=profile PROFILE_CASES=1 REPORT=signature XTILE_DMA_CACHE_SYNC=0 SPIKE="$SPIKE_XREQR" run
```

## Retired-instruction profiling

Spike prints a `PROFILE` record for the eight-block chain in signature mode. The `-1` block identifier denotes the full chain.

```text
PROFILE,backend,case,-1,chain,raw_minstret
```

For per-block and per-stage counts in Spike, use `REPORT=console`. A `forward` record measures one block. Use the `chain` record for the whole-chain comparison.

On CV-Wally `rv64gc` with Verilator 5.036, the optimized `xtile-xreqr` build passed the one-input, eight-block self-check with the data cache and DMA cache maintenance enabled. It retired **26,956,444 instructions** and took **44,259,503 cycles**, **29.05% fewer cycles** than the earlier XTILE + XREQUANT run and a **10.81× speedup** over the measured scalar baseline of 478,415,233 cycles at the same clock frequency. The [full-block simulation guide](tests/sw/full/README.md) lists all three runs and the profiling commands.

## Optional model replacement

Skip this section to reproduce the reported results. Keep `verified/` unchanged so the original benchmark remains reproducible.

### Use an existing set of TFLite blocks

Place the eight files named `block0_w8a8.tflite` through `block7_w8a8.tflite` in `models/tinystories_3m_blocks_w8a8/candidate/`. The exporter accepts one block per file. A single end-to-end TFLite model is unsupported.

If the files match the verified model hashes, the default profile works from any directory.

```bash
python scripts/export_c_parameters.py --models-dir models/tinystories_3m_blocks_w8a8/candidate --out-dir build/candidate_parameters
```

For changed weights or a fresh quantization, supply a matching, validated numerical profile. For example, place it alongside the candidate blocks as `profile.json` and run this command instead.

```bash
python scripts/export_c_parameters.py --models-dir models/tinystories_3m_blocks_w8a8/candidate --profile models/tinystories_3m_blocks_w8a8/candidate/profile.json --out-dir build/candidate_parameters
```

The exporter checks the block hashes and graph layout. A changed model also needs matching test vectors before running the C self-check. The supplied fixtures belong to the verified model. See the [model export guide](docs/tflite_c_export.md) for compatibility checks.

### Export W8A8 blocks from FP32

The quantization script reads a local FP32 checkpoint and tokenizer. It captures FP32 block inputs for calibration and writes eight TFLite blocks, `validation_inputs.npz` and `export_report.json`. The default command reads `models/tinystories_3m_fp32/` and creates a new timestamped directory under `models/tinystories_3m_blocks_w8a8/`.

```bash
python scripts/export_tflite.py
```

To use another compatible TinyStories-3M checkpoint, put its configuration, weights and tokenizer in `models/candidate_fp32/`. Choose a new output directory that does not already exist.

```bash
python scripts/export_tflite.py --fp32-dir models/candidate_fp32 --out-dir models/tinystories_3m_blocks_w8a8/candidate
```

The script expects eight GPT-Neo blocks, 128 hidden features, 16 heads and an MLP width of 512. It records the original TinyStories-3M model ID and revision even when you change the input directory. For a different checkpoint, record its actual provenance and validate the new blocks and numerical profile before exporting C parameters.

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

## AI Usage

ChatGPT was used to assist with code generation and retired-instruction count analysis.
