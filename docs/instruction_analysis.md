# Retired-instruction analysis for XTILE and register-based XREQUANT

For one input through TinyStories-3M blocks 0–7, scalar C retired **461,087,565 instructions** and the accelerated backend retired **26,644,987**. This is a **94.22% reduction**. The largest remaining source of retired instructions is Part 6, MLP expansion plus GELU.

## 1. What Spike measured

The [profiler](../tests/sw/full/test_allblocks.c) reads `minstret` around the complete chain, each block and each stage in separate passes. Both `REPORT=console` runs passed the chain, block and stage output checks. The counts below include measurement overhead. Adjacent counter reads differed by one instruction in both logs.

| Part | Stage | Scalar C | XTILE + XREQUANT | % Reduction | Share of accelerated stages |
|---|---|---:|---:|---:|---:|
| 1 | First LayerNorm | 2,117,309 | 1,888,028 | 10.8289% | 7.09% |
| 2 | Q, K and V projections | 102,736,208 | 542,476 | 99.4720% | 2.04% |
| 3 | Attention | 23,437,008 | 4,735,129 | 79.7964% | 17.77% |
| 4 | Output projection and first residual | 35,132,301 | 969,227 | 97.2412% | 3.64% |
| 5 | Second LayerNorm | 2,117,329 | 1,888,043 | 10.8290% | 7.09% |
| 6 | MLP expansion and GELU | 159,391,281 | **15,537,984** | 90.2517% | **58.31%** |
| 7 | MLP output, second residual and INT8 boundary | 136,156,197 | 1,084,168 | 99.2037% | 4.07% |
| | **Sum of stage intervals** | **461,087,633** | **26,645,055** | **94.2213%** | **100%** |

Each stage row sums eight block intervals. The accelerated stage sum exceeds the directly measured chain by 68 instructions because the passes use different call and measurement boundaries. The stage shares use 26,645,055 as their denominator. The overall reduction uses the directly measured chain.

[Benchmark report](../results/instruction_comparison_benchmark/report.md)

## 2. From a scalar MAC loop to XTILE

Consider the MLP expansion in one block. The [projection](../src/sw/projection.c) multiplies 32 token vectors of length 128 by 512 weight vectors of length 128. Each of the 16,384 outputs requires a dot product of length 128, for **2,097,152 multiply-accumulates (MACs)**.

### Scalar assembly

The [scalar executable](../results/instruction_comparison_benchmark/scalar_kernels.dis) repeats this inner loop once per MAC. The branch at `0x80000a9e` returns to the first load until the dot product is complete.

```asm
80000a86: lb     t3,0(a0)            # Load one activation
80000a8a: lb     t1,0(t4)            # Load one weight
80000a8e: addi   a0,a0,1
80000a90: subw   t3,t3,a7            # Subtract the input zero point
80000a94: mulw   t1,t1,t3            # Multiply
80000a98: addi   t4,t4,1
80000a9a: addw   t5,t1,t5            # Accumulate
80000a9e: bne    t6,a0,80000a86      # Repeat over K
```

One output requires 128 × 8 = 1,024 inner-loop instructions. Across the entire expansion, the CPU retires **16,777,216 instructions in this loop alone**. The outer loops, output stores and bias addition are additional work.

### XTILE assembly

The [accelerated executable](../results/instruction_comparison_benchmark/custom_kernels.dis) issues the following five custom instructions **once for the entire matrix product**. The excerpts retain the encoded words shown by objdump. Comments decode the operands using the [XTILE instruction wrappers](../src/sw/xtile.h).

```asm
80000cd4: .insn  4, 0x0007800b       # xtile_cfg     a5
80000cd8: .insn  4, 0x00b5100b       # xtile_set_ab  a0, a1
80000cdc: .insn  4, 0x0006a00b       # xtile_set_c   a3
80000ce0: .insn  4, 0x01c8b00b       # xtile_set_zp  a7, t3
80000ce4: .insn  4, 0x0000400b       # xtile_run
```

The CPU packs the dimensions, operand types and tile configuration into `a5` before this sequence. For the expansion, M = 32, N = 512 and K = 128. Registers `a0` and `a1` point to the input and transposed weight layout, and `a3` points to the INT32 output. Register `a7` supplies the activation zero point, and `t3` supplies zero for the weight zero point.

When the CPU issues `xtile_run`, XTILE fetches the operands, centers the inputs, traverses the tiles and writes the accumulators. The CPU then adds the bias and requantizes the result. The five instructions cover the accelerator interface only.

| Work for one MLP expansion | Scalar C | XTILE |
|---|---|---|
| One dot product | 128 iterations of the eight-instruction loop | Computed inside XTILE |
| All 16,384 dot products | 16,777,216 inner-loop instructions | Four setup instructions and one RUN for the matrix |
| Bias addition and output conversion | CPU | CPU with register-based XREQUANT for conversion |

Across eight blocks, the six dense projections per block perform **50,331,648 MACs**. The scalar inner loop accounts for an estimated **402,653,184 instructions**, or 87.33% of the scalar chain. This calculation excludes the two attention matrix products.

The [attention kernel](../src/sw/attention.c) also uses XTILE for score and context products. Head preparation, causal masking, softmax and output formatting still require CPU instructions. Attention falls from 23,437,008 to 4,735,129 instructions across eight blocks, a 79.80% reduction.

## 3. From scalar requantization to register-based XREQUANT

After the expansion and bias addition, `requantize_i32_to_i8` converts 16,384 INT32 accumulators to INT8 activations. The two implementations use the same multiplier, shift and output zero point.

### Scalar assembly

The [scalar routine](../src/sw/backends/scalar/requantization.c) processes one value per iteration. Before entering the loop, it prepares the rounding offset in `t1` and the INT8 limits in `t3` and `t4`.

```asm
80000bb8: lw     a6,0(a0)            # Load one INT32 accumulator
80000bbc: mul    a6,a6,a3            # Multiply by the integer multiplier
80000bc0: add    a6,a6,t1            # Add the rounding offset
80000bc2: sra    a6,a6,a4            # Arithmetic right shift
80000bc6: add    a6,a6,a5            # Add the output zero point
80000bc8: blt    a6,t3,80000be4      # Below -128, branch to the lower clamp
80000bcc: li     a7,127
80000bd0: blt    t4,a6,80000bd6      # Above 127, keep the upper clamp
80000bd4: mv     a7,a6
80000bd6: sb     a7,0(a1)            # Store one INT8 result
80000bda: addi   a0,a0,4
80000bdc: addi   a1,a1,1
80000bde: bne    a2,a0,80000bb8
```

An in-range result takes **13 instructions**. If the result exceeds 127, the branch skips the move at `0x80000bd4`. If it falls below −128, the code at `0x80000be4` loads −128 and jumps to the store. Either clipped path takes **12 instructions**.

### Register-based XREQUANT assembly

The [accelerated routine](../src/sw/requantization.c) sets the mode, shift and zero points once per call. The following instructions appear before the loop. The comments use the names from the [register instruction wrappers](../src/sw/xrequant_reg.h).

```asm
80000dd2: .insn  4, 0x0007005b       # xreqr_cfg     a4   (mode 2 and shift)
80000dd6: li     a4,0                # Input zero point = 0
80000dd8: .insn  4, 0x00f7105b       # xreqr_set_zp  a4, a5
```

The loop then processes two values at a time. Register `a5` holds two packed INT32 inputs, and `a3` supplies their shared multiplier. At `0x80000e04`, `xreqr_p2` performs the multiply, rounding, shift, zero-point addition and saturation for both lanes. It returns two INT8 results in the low 16 bits of `a5`.

```asm
80000df6: lwu    a5,4(a4)            # Load the second INT32 value
80000dfa: lwu    a7,0(a4)            # Load the first INT32 value
80000dfe: slli   a5,a5,0x20
80000e00: or     a5,a5,a7            # Pack the two inputs into a5
80000e04: .insn  4, 0x00d7b7db       # xreqr_p2  a5, a5, a3
80000e08: srli   a7,a5,0x8           # Extract the second result
80000e0c: sb     a5,0(a6)            # Store the first INT8 result
80000e10: sb     a7,1(a6)            # Store the second INT8 result
80000e14: addi   a4,a4,8
80000e16: addi   a6,a6,2
80000e18: bne    t1,a4,80000df6
```

| Inner-loop work | Scalar C | Register-based XREQUANT |
|---|---:|---:|
| Outputs per iteration | 1 | 2 |
| Instructions per pair of outputs | 24–26 | 11 |
| Iterations for 16,384 outputs | 16,384 | 8,192 |
| Instructions for 16,384 outputs | 196,608–212,992 | 90,112 |

The scalar range depends on how often values saturate. Both columns exclude setup and return instructions. The packed loop uses four instructions to load and pack the inputs, one conversion, three instructions to separate and store the results, two pointer updates and one branch. An odd element count would require a final single-value conversion. All packed passes in Part 6 have even lengths.

## 4. Why Part 6 still retires 15.54 million instructions

Part 6 fell from 159,391,281 to 15,537,984 instructions, a **90.25% reduction**. It remains the largest stage because the expansion produces four times as many features per token and GELU processes those values repeatedly. Each of the eight blocks retired exactly **1,942,248 instructions** in this interval.

### Expanded activation size

The matrix product transforms a 32 × 128 input into a 32 × 512 output. That gives 16,384 expanded values per block and **131,072 values** across all eight blocks. XTILE performs the matrix product. The CPU still traverses the expanded tensor for bias addition, requantization and the intermediate steps of the [integer GELU implementation](../src/sw/blocks/block0.c).

The implementation evaluates the tanh approximation to GELU in stages. It forms the half-input and cubic branches, aligns their scales, computes the tanh argument, looks up tanh, adds one and multiplies the two branches. Each intermediate representation has its own scale and rounding requirements. The lookup table replaces the tanh calculation, while the surrounding array passes remain.

### Repeated conversion passes

The expansion uses one packed conversion pass. GELU uses five ordinary packed passes and one packed pass with two-stage rounding. Both packed loops retire 11 instructions per pair. Across eight blocks, the seven passes therefore account for **7 × 65,536 × 11 = 5,046,272 instructions**, or **32.48% of Part 6**. The scaled branch sum also requires a separate INT64 conversion pass.

### Reconstructing the measured count

The following counts come from the compiled loop bodies and their trip counts for this build. Spike measured the combined stage. The individual rows are an assembly reconstruction, with each compressed or uncompressed instruction counted once.

| Work across all eight blocks | Calculation | Instructions |
|---|---:|---:|
| Expansion bias addition | 8 × 131,072 | 1,048,576 |
| Packed conversions across expansion and GELU | 7 × 11 × 65,536 | 5,046,272 |
| Scalar INT64 conversion after combining the branches | 6 × 131,072 | 786,432 |
| Three GELU scalar multiplications | 3 × 7 × 131,072 | 2,752,512 |
| Signed cube | 8 × 131,072 | 1,048,576 |
| Scaled branch addition | 12 × 131,072 | 1,572,864 |
| Tanh lookup | 9 × 131,072 | 1,179,648 |
| Add one | 6 × 131,072 | 786,432 |
| Final branch multiplication | 10 × 131,072 | 1,310,720 |
| Inner-loop subtotal | 118.5 × 131,072 | **15,532,032** |
| Setup, outer loops, calls and measurement boundaries | 744 × 8 | 5,952 |
| Reconstructed total | 1,942,248 × 8 | **15,537,984** |

For each block, the 744 instructions outside the inner loops comprise 217 in the projection routine, 245 in the conversion routines, 39 in the GELU helpers, 199 in the GELU caller, 37 in the stage wrapper and 7 at the profiler boundary. The GELU caller processes the scaled branch sum in four [4,096-element chunks](../src/sw/mlp_gelu.h). Its 23-instruction chunk body runs four times.

Grouping instructions by function gives approximately **13,766,216 instructions for GELU and its conversions (88.60% of Part 6)**, **1,771,416 for the expansion projection and its conversion (11.40%)**, and **352 for the shared wrapper and measurement boundary**. These figures apply to the supplied executable. Compiler changes can alter the loop bodies. Directly measuring the two substages would independently check this attribution.

## 5. Whole-chain performance on CV-Wally

The [CV-Wally signature runs](../tests/sw/full/README.md) measured one input through all eight blocks with Verilator. These builds use a different runtime from the Spike console profile. The accelerated Wally build also performs DMA cache maintenance. Each CPI below uses counters from the same Wally run.

| CV-Wally configuration | Retired instructions | Cycles | CPI |
|---|---:|---:|---:|
| Scalar C | 461,088,136 | 478,415,233 | 1.038 |
| XTILE projections and attention with register-based XREQUANT | 26,956,444 | 44,259,503 | 1.642 |

The measured whole-chain speedup is **10.81× at the same clock frequency**. A single XTILE instruction can occupy many cycles, while a sequence of integer operations can retire quickly.

*ChatGPT assisted with the assembly interpretation and instruction-count calculations.*

The [CV-Wally cycle analysis](cycle_analysis.md) separates expansion from GELU and compares their instruction and cycle shares.
