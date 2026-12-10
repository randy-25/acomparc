# EE66455 - Advanced Computer Architecture Project

### Name: Randy Revaldo Pratama / 阮金鴻 <br> Student ID: 115165425

Presentation Slides = [Click here to go to the folder](PPTSlides/)

## Description
This project implements integer inference for TinyStories-3M’s eight transformer blocks on bare-metal RV64IMC. Two custom extensions, XTILE for matrix accumulation and register-based XREQUANT for fixed-point requantization, accelerate the computation. Modified Spike checks correctness and measures retired instructions. CV-Wally with Verilator runs the same inference workload on the integrated RTL.

## Work Environment
All the scripts and codes are executed with **Ubuntu 24.04** operating system. 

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
| ISA / ABI | rv64imc_zicsr / lp64 |

The C implementation executes blocks 0–7 with integer arithmetic and INT8 block boundaries. Internal calculations use INT32 and INT64.

Embedding, final model LayerNorm, tokenization, and the vocabulary head remain in the Python host workflow.

The W8A8 TFLite exports contain mixed INT8/FP32 operations. The bare-metal implementation replaces the required operations with the project's integer numerical policy.

## Retired-Instruction Profile Summary

- [Measurements and stage comparison](results/instruction_comparison_benchmark/report.md)
- [Detailed MAC, assembly, and bottleneck analysis](docs/instruction_analysis.md)

<i>The MAC instruction estimates and bottleneck analysis were calculated with assistance from ChatGPT using the measured Spike instruction counts and compiled disassembly.</i>

## Customized Instruction Cycle Comparison
- [Xtile Instruction Description](docs/xtile.md)
- [Register-based XREQUANT v1 instruction specification](docs/xrequant_register_v1.md)
- [Current two-cycle XREQUANT RTL implementation](experiments/xrequant_reg/mul2/README.md)
- [Original Scalar Cycle Analysis](docs/scalar_cycle_analysis.md)
- [Xtile Based Instruction Rough Analysis](docs/systolic_array_estimation_cycle.md)
- [Rough Cycle Comparison](docs/comparison_scalar_custom.md)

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
│   ├── tinystories_3m_blocks_w8a8/    # Timestamped eight-block TFLite exports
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
├── requirements.txt                     # Core and host Python dependencies
├── build/                            # Generated outputs; ignored by Git
│   ├── parameter_export/             # Parameter archives and generated C files
│   ├── fixtures/                     # Generated C test checkpoints
│   └── tests/                        # Compiled binaries and profiling outputs
│
└── README.md                         # Project overview and execution instructions
```

`src/` holds the implementation, `scripts/` provides executable workflows,
and `tests/` verifies the main implementation. Smaller experiments remain
under `experiments/`. Generated files go into `build/`, while retained
measurement evidence belongs in `results/`.

## Prerequisites

### Python Dependency List

Use the project's existing virtual environment for the verified workflow.

Core parameter and integer-reference tools require NumPy. Reading TFLite
models also requires the supported generated schema available in the
project's LiteRT environment. Full host diagnostics require PyTorch,
Transformers, and LiteRT.

Dependency lists are provided in:

- `requirements.txt`

Install project requirements:

```bash
python -m pip install -r requirements.txt
```

TFLite quantization additionally requires `torchao` and `litert-torch`, using versions compatible with the original export environment. The saved model export report records the package versions.

### Baremetal Requirements

#### RISC-V GNU toolchain

Install the compiler and Toolchain: 

```
https://github.com/riscv-collab/riscv-gnu-toolchain
```

Select the **bare-metal Newlib toolchain**, which provides `riscv64-unknown-elf-gcc`. Ensure the toolchain supports this project's `rv64imc_zicsr` architecture and `lp64` ABI, including a compatible `libgcc`.

Verify:

```bash
riscv64-unknown-elf-gcc --version
riscv64-unknown-elf-objdump --version
```

#### Simulator sources and versions

Keep the simulator changes in the project and the upstream source checkouts
next to it. Use the existing `spike_custom/` for Spike changes and
`cvw_custom/` for the CV-Wally integration changes. Store a tested base commit
and the corresponding patch for each simulator. A pinned fork submodule is
also an option if the full CV-Wally checkout should live under the project.

| Dependency | Source | Recorded base commit | Integration patch |
| --- | --- | --- | --- |
| Spike | [riscv-software-src/riscv-isa-sim](https://github.com/riscv-software-src/riscv-isa-sim) | `76ced61f540a55d6d26a23e6dadd02f83ea634ca` | `spike_custom/xtile-xreqr.patch` |
| CV-Wally | [randy-25/cvw](https://github.com/randy-25/cvw) | `ff84ec10824bcbb904838efac415975eed717e66` | `cvw_custom/xtile-xreqr.patch` |

These are the base commits checked out in the tested source trees. The
project changes are applied on top of those commits. The commands below
require both exported patches for a fresh build.

#### Clone and build Spike

Use standard RV64 Spike for the scalar backend. For `xtile-xreqr`, build the
modified Spike with both XTILE and register-based XREQUANT. The
[existing Spike setup notes](spike_custom/README.md) describe the earlier
custom simulator. Build prerequisites are in the
[upstream Spike README](https://github.com/riscv-software-src/riscv-isa-sim#build-steps).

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

#### Clone and set up CV-Wally

Clone the tested fork and check out the recorded commit before initializing
its submodules. For tool installation, see the
[upstream CV-Wally README](https://github.com/openhwfoundation/cvw#toolchain-installation-and-configuration).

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

The [full-block simulation guide](tests/sw/full/README.md) runs the integrated
`rv64gc` configuration with Verilator.

#### Keep the CV-Wally C runtime in the project

Console builds use `crt.S`, `syscalls.c`, `test.ld`, and their supporting
files from `examples/C/common/`. The project copy belongs in
`third_party/cvw-common/`. It includes the modified `syscalls.c` from the
tested checkout, the license, and the base commit in `CVW_COMMIT`.

To recreate the runtime copy from a patched checkout, run from the project
root with `CVW_ROOT` set. The commands copy the tracked runtime files from the
working tree, including the integration changes.

```bash
export CVW_COMMON="$PWD/third_party/cvw-common"
(
    set -e -o pipefail
    mkdir -p "$PWD/third_party"
    mkdir "$CVW_COMMON"
    git -C "$CVW_ROOT" ls-tree -r --name-only -z HEAD -- examples/C/common/ |
        tar -C "$CVW_ROOT" --null -T - -cf - |
        tar -xf - -C "$CVW_COMMON" --strip-components=3
    git -C "$CVW_ROOT" show HEAD:LICENSE > "$CVW_COMMON/LICENSE"
    git -C "$CVW_ROOT" rev-parse HEAD > "$CVW_COMMON/CVW_COMMIT"
)
```

Export `CVW_COMMON` in each shell that should use the project copy. The
full-block `REPORT=signature` build uses its own `start_signature.S` and
benchmark linker script. Running the Verilator CPU simulation still requires
`CVW_ROOT` to point to the full integrated checkout.

## Existing model inputs

The default verified model directory is:

```text
models/tinystories_3m_blocks_w8a8/20261011T134954617091Z/
```

It contains blocks 0–7. Host validation also uses the saved validation
inputs and the FP32 model/tokenizer under:

```text
models/tinystories_3m_fp32/
```

The numerical profile is:

```text
models/profiles/int8_boundaries_v1.json
```

## Export integer parameters

```bash
python scripts/export_c_parameters.py
```

Default outputs:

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

The fixtures here provides the input reference and output golden reference for the testing. 

```bash
python scripts/export_full_fixtures.py
```

Default fixture directory:

```text
build/fixtures/full/
```

## Run full-block simulation

[Full-block simulation guide](tests/sw/full/README.md) covers Spike and
CV-Wally/Verilator for both `scalar` and `xtile-xreqr`. Use
`tests/sw/full/Makefile.xreqr` for these backends. They share the same block
parameters and numerical policy. The accelerated backend uses XTILE for dense
projections and the two attention matrix multiplications, and register-based
XREQUANT for supported conversions. Softmax runs in C.

Use `MODE=test` for eight complete inference chains and 64 block checks against
the INT8 and INT32 golden data, with output and guard validation.
Use `MODE=profile PROFILE_CASES=1 REPORT=signature` to measure one input through
all eight blocks. Build outputs are organized by backend, mode, and report
format under `build/tests/full_xreqr/`.

## Retired-instruction profiling

Spike prints a `PROFILE` record for the eight-block chain in signature mode.
The `-1` block identifier denotes the full chain.

```text
PROFILE,backend,case,-1,chain,raw_minstret
```

For per-block and per-stage counts in Spike, use `REPORT=console`. A `forward`
record measures one block. Use the `chain` record for the whole-chain comparison.

On CV-Wally `rv64gc` with Verilator 5.036, the optimized `xtile-xreqr` build
passed the one-input, eight-block self-check with the data cache and DMA cache
maintenance enabled. It retired **26,956,444 instructions** and took
**44,259,503 cycles**, **29.05% fewer cycles** than the earlier XTILE + XREQUANT
run and a **10.81× speedup** over the measured scalar baseline of 478,415,233
cycles at the same clock frequency. The [full-block simulation guide](tests/sw/full/README.md)
lists all three runs and the profiling commands.

## Export new W8A8 TFLite blocks

```bash
python scripts/export_tflite.py
```

Loads the local FP32 checkpoint, calibrates each block using captured FP32 block inputs, and exports into a new timestamped model directory.

Outputs include eight TFLite blocks, `validation_inputs.npz`, and `export_report.json`. 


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



