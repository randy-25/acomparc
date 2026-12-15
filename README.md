# EE66455 - Advanced Computer Architecture Project

### Name: Randy Revaldo Pratama / 阮金鴻 <br> Student ID: 115165425

[Final deliverables](DELIVERABLES.md) · [Run and profile the model](tests/sw/full/README.md) · [Architecture design-space analysis](DESIGN.md) · [Presentation slides](PPTSlides/)

## Description

This project runs integer inference for all eight transformer blocks of TinyStories-3M on bare-metal RISC-V. XTile accelerates matrix accumulation and register-based XRequant accelerates fixed-point requantization. Modified Spike checks correctness and counts retired instructions. CV-Wally with Verilator measures cycles on the integrated RTL. For one 32-token input, the accelerated eight-block chain took **44,259,503 cycles**, a [10.81× speedup at the same clock frequency](#cycle-performance) over scalar C.

## Work Environment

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
| Custom instructions | XTile and register-based XRequant on the accelerated backend |
| Spike and scalar Wally signature builds | `rv64imc_zicsr_zifencei` |
| Accelerated Wally signature build with DMA cache maintenance | `rv64imc_zicsr_zifencei_zicbom` |
| CV-Wally RTL simulation | `rv64gc` with Verilator 5.036 |
| SoC synthesis for PPA | `syn_sram_rv64gc_soc` (derived from `rv64gc`), top `wallypipelinedsocwrapper` |

The [full inference build](tests/sw/full/Makefile.xreqr) uses the integer `lp64` ABI for Spike and Wally. Signature builds add `Zifencei`. The accelerated Wally run enables `Zicbom` for DMA cache maintenance (`XTILE_DMA_CACHE_SYNC=1`). The accelerated backend emits XTile and XRequant instructions through inline assembly (`.insn`).

We used CV-Wally’s `rv64gc` configuration because it supports the integer workload and provides instruction and data caches. Both scalar and accelerated RTL runs used this configuration. The [PPA comparison](phy_impl_report/README.md) covers both RV64GC-based SoCs, including their floating-point hardware.

The C implementation executes blocks 0–7 using INT8 block boundaries and INT32 and INT64 intermediate values. The W8A8 TFLite graphs contain mixed INT8 and FP32 operations. The bare-metal kernels implement the [integer numerical specification](docs/numerical_spec.md) without floating-point arithmetic.

Tokenization, embeddings, final LayerNorm and the vocabulary head run on the Python host.

## Integrated Hardware Architecture

![CV-Wally with XRequant in Execute and XTile connected to the shared AHB bus](docs/diagrams/cvw_integrated_architecture.png)

Adapted from [CORE-V Wally](https://github.com/openhwfoundation/cvw). Purple marks custom instruction decoding, orange marks XRequant and green marks XTile and its memory interface. 

### XTile Integration

XTile performs dense projections and the two attention matrix products on an 8 × 8 systolic array. The CPU sets the matrix dimensions, base addresses and zero points through custom instructions. When RUN reaches the Memory stage, `XTileStallM` holds the instruction until the accelerator completes or reports a fault.

The DMA loads the input and weight buffers and writes INT32 accumulators back to memory. An AHB arbiter shares the bus between the DMA and CV-Wally’s external bus unit. See the [XTile instruction interface and hardware architecture](docs/xtile.md).

### XRequant Integration

XRequant operates alongside the integer execution unit in Execute. It reads forwarded register operands, applies the configured fixed-point conversion and returns the result through the integer writeback path. Modes 2 and 4 also support packed conversion of two INT32 values into two INT8 results using a shared multiplier.

Configuration and zero-point writes take effect in the Memory stage. Mode 0 bypasses multiplication and takes one Execute cycle. Modes 1–4 take two Execute cycles. During the first cycle, `XReqBusyE` holds the instruction while the unit registers the partial products. These counts exclude configuration instructions and unrelated pipeline stalls. See the [XRequant register interface](docs/xrequant_register_v1.md) and [two-stage multiplier implementation](experiments/xrequant_reg/mul2/README.md#cycle-boundary).

### Pipeline Execution and Memory Access

The two units exchange data through software. For a projection, the CPU prepares the buffers, runs XTile, loads the accumulators, adds bias where required and passes the values to XRequant in integer registers. The CPU then stores the converted outputs. XRequant has no DMA interface.

XTile bypasses the CPU data cache. Before RUN, the cached CV-Wally build cleans the input and weight cache blocks and flushes the output blocks. After RUN, it invalidates the output blocks before the CPU reads them. The [projection helpers](src/sw/projection.c) use fences to order these operations. Spike runs with DMA cache maintenance disabled.

## Retired-Instruction Profile Summary

For one input across blocks 0–7, Spike’s `REPORT=console` run retired **461,087,565 instructions** with scalar C and **26,644,987** with `xtile-xreqr`, a **94.22% reduction**. Both runs passed the chain, block and stage output checks.

Part 6 (MLP expansion and GELU) accounted for 15,537,984 instructions, or **58.31%** of the summed accelerated stage counts. Attention followed at 17.77%. These percentages describe retired instructions. The RTL profile below measures cycles for the full chain and for each part in separate passes.

[Spike measurements by block and stage](results/instruction_comparison_benchmark/report.md) · [Assembly and instruction analysis](docs/instruction_analysis.md)

## Cycle Performance

All three configurations passed the same one-input, eight-block self-check on CV-Wally `rv64gc` with Verilator 5.036. The table uses the RTL counters from `REPORT=signature`. Speedup divides the scalar cycle count by each configuration’s cycle count at the same clock frequency.

| Configuration | Retired instructions (`minstret`) | Cycles (`mcycle`) | CPI | Speedup |
|---|---:|---:|---:|---:|
| Scalar C | 461,088,136 | 478,415,233 | 1.038 | 1.00× |
| XTile + XRequant, scalar attention products | 45,301,324 | 62,380,071 | 1.377 | 7.67× |
| XTile + XRequant, XTile attention products | 26,956,444 | 44,259,503 | 1.642 | **10.81×** |

Moving the attention score and context matrix products to XTile reduced cycles by **29.05%** compared with the first accelerated build. Softmax still runs in C. Both accelerated builds include DMA cache maintenance.

### Cycle distribution by part

Across blocks 0–7, Part 6 accounts for **51.68%** of the accelerated cycles summed over Parts 1–7. XTile and XRequant speed up MLP expansion by 29.25×. GELU improves by 1.49× and takes **18,032,371 cycles (40.74%)**, the largest remaining cost for this input. Attention follows at 16.92%.

[Cycle comparison by part and block](results/cycle_comparison_benchmark/report.md) · [Cycle analysis](docs/cycle_analysis.md)

[Recorded runs and profiling commands](tests/sw/full/README.md#recorded-runs) 

## Physical Implementation and PPA

We synthesized the baseline and modified `wallypipelinedsocwrapper` designs with the same `syn_sram_rv64gc_soc` configuration. Both include the CPU caches and SRAM mappings. Main memory is external. The runs used SAED32 RVT at the typical corner, 1.05 V and 25 °C.

| Metric | Baseline | With XTile and XRequant |
|---|---:|---:|
| Design Compiler cell area | 3.844 mm² | 8.493 mm² |
| RTL Architect cell area | 3.640 mm² | 6.989 mm² |
| Design Compiler frequency estimated from setup slack | 283.3 MHz | 246.5 MHz |
| RTL Architect frequency estimated from setup slack | 289.0 MHz | 274.7 MHz |
| Design Compiler vectorless power estimate | 407 mW | 1,610 mW |

**Neither design met the 1 GHz target.** Both tools rejected the reset false-path constraint. Assuming the simulated cycle counts hold at the estimated frequencies, the projected speedup is **9.41×** with Design Compiler timing and **10.27×** with RTL Architect timing. The vectorless power estimates do not measure inference energy.

[Full PPA comparison, constraints and synthesis reports](phy_impl_report/README.md)

## Directory layout

```text
project/
├── src/                              # Reusable implementation
│   ├── sw/                           # Bare-metal RV64IMC C code
│   │   ├── blocks/                   # Block 0–7 orchestration
│   │   ├── backends/scalar/           # Scalar projection and requantization
│   │   ├── legacy/xrequant_dma/        # Original buffer-based XRequant software
│   │   └── *.c, *.h                  # Inference kernels, xtile.h, and xrequant_reg.h
│   ├── hw/                           # XTile and register-based XRequant RTL
│   │   └── tb/                       # RTL verification guide and testbenches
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
│   ├── README.md                     # Experiment index and build dependencies
│   ├── component_tests/              # Individual-stage tests across all eight blocks
│   ├── xrequant_reg/                 # Register-based XRequant experiments
│   ├── block0/
│   │   ├── qproj/                    # Historical Q-projection experiment and results
│   │   └── notebooks/                # Original block-0 analysis
│   └── ...                           # Other experiments and Spike modification work
│
├── notebooks/                        # Current eight-block numerical analysis
│
├── docs/
│   ├── diagrams/                     # Architecture figures and Draw.io source
│   ├── xtile.md                      # XTile instruction interface and RTL
│   ├── cycle_analysis.md             # CV-Wally cycle breakdown and GELU analysis
│   ├── instruction_analysis.md       # Scalar and accelerated assembly
│   ├── history/cycles/               # Preliminary cycle analysis
│   ├── numerical_spec.md             # Equations, formats, and requantization rules
│   ├── xrequant_register_v1.md        # Register-based XRequant instruction specification
│   └── history/inference/            # Implementation index and manifests
│
├── results/
│   ├── history/                      # Earlier instruction and projection measurements
│   ├── cycle_comparison_benchmark/   # Paired RTL counters and comparison tables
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

## Running the project

Use the [simulation and profiling guide](tests/sw/full/README.md) for installation, model preparation and model benchmark commands. The scalar backend runs the model in C. The accelerated backend uses XTile and register-based XRequant.

| Goal | Instructions |
|---|---|
| Set up the tools and verified model | [Installation](tests/sw/full/README.md#first-time-installation) · [Prepare the model](tests/sw/full/README.md#1-prepare-the-model) |
| Verify outputs and count instructions | [Spike self-check](tests/sw/full/README.md#2-check-correctness-on-spike) · [Instruction profiling](tests/sw/full/README.md#3-profile-on-spike) |
| Verify the accelerator RTL | [XTile and XRequant testbenches](src/hw/tb/README.md) |
| Measure performance on CV-Wally | [Whole chain](tests/sw/full/README.md#4-measure-cycles-on-cv-wally) · [Individual blocks and parts](tests/sw/full/README.md#5-profile-individual-blocks-and-parts) |
| Change the model or generate text | [TFLite and C export](docs/tflite_c_export.md) · [Host text generation](tests/sw/full/README.md#host-text-generation) |

See the [experiment index](experiments/README.md) for earlier designs, validation records and files used by the current build.

## AI Usage

ChatGPT was used to assist with code generation and retired-instruction count analysis.
