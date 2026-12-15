# Architecture Design-Space Analysis

On CV-Wally, the final design runs **all eight transformer blocks 10.81× faster** than scalar C at the same clock. The **36.80×** speedup applies only to the isolated Block 0 query projection and its requantization.

## 1. Workload and Baseline Bottleneck

The [scalar projection loop](docs/instruction_analysis.md) loads an activation and a weight, subtracts their zero points, multiplies and accumulates, advances two pointers and branches for every multiply-accumulate (MAC). Accelerating only the multiplication would leave most of that loop intact. This observation motivated XTile.

Across eight transformer blocks, the [B0 scalar baseline](results/design_space/chain.csv) retires 109.3 million loads, 59.5 million conditional branches and 55.4 million multiplies. These counts show how often the CPU moves data and controls loops. They do not measure memory stalls.

### Software-only optimization

Adjacent output channels use the same activation. [B1](experiments/design_space/projection4.c) loads and centers it once, then updates four accumulators. The [eight-block Spike profile](results/design_space/chain.csv) shows where this saves work.

| Retired instructions | B0 · One output | B1 · Four outputs |
|---|---:|---:|
| Loads | 109.3 million | 71.8 million |
| Conditional branches | 59.5 million | 21.5 million |
| Multiplies | 55.4 million | 55.4 million |

B1 cuts total retired instructions by **32.85%**, but the CPU still loads a separate weight and executes a MAC for every activation–weight pair. XTile addresses both costs by reusing weights across rows and computing several outputs in parallel.

## 2. Accelerating Matrix Multiplication with XTile

[XTile](docs/xtile.md) replaces the scalar loop with a matrix command. Its 8 × 8 array reuses activations across columns and weights across rows. The [synthetic projection experiment](results/history/xtile_projection.md) shows how the DMA feeds the array.

| DMA configuration | Input reads | Output writes | Projection cycles |
|---|---:|---:|---:|
| One element per transfer | 131,072 | 4,096 | 709,066 |
| Pack inputs | 16,384 | 4,096 | 135,626 |
| Pack inputs and outputs | 16,384 | 2,048 | 125,386 |
| Also reuse activation rows | 8,704 | 2,048 | 83,926 |

Packing eight INT8 values into each 64-bit read saved the most cycles. Keeping activation rows in the buffer across 16 output tiles avoided repeated reads. This experiment times the matrix product alone. Section 5 includes requantization.

## 3. Accelerating Requantization with XRequant

After XTile accelerated the query projection, scalar requantization consumed **44.01%** of the combined kernel cycles. We considered using another DMA engine, but the [eight-block profile](results/design_space/chain.csv) shows that at least **74.47%** of converted elements have INT32 inputs.

| Design consideration | XTile projection | Buffer-based XRequant (INT32 → INT8) |
|---|---|---|
| Inputs per 64-bit read | Eight INT8 values | Two INT32 values |
| Reuse within a tile | One activation feeds up to eight columns | Each input produces one output |
| Work per input | Multiple MACs | One conversion |

With little reuse to offset DMA setup and cache maintenance, we chose [register-based XRequant](docs/xrequant_register_v1.md). The CPU uses its data cache and converts two INT32 values per packed instruction. The [measured comparison](results/design_space/wally.csv) covers scalar and register-based conversion only.

| Block 0 query benchmark | X1 · Scalar conversion | X2 · Register conversion | Speedup |
|---|---:|---:|---:|
| Projection cycles | 87,557 | 87,557 | 1.00× |
| Requantization cycles | 68,833 | 29,949 | **2.30×** |
| Combined cycles | 156,390 | 117,506 | **1.33×** |

## 4. Optimizing Attention Computation

Once XTile handled the dense projections and XRequant handled conversions, the CPU still performed two matrix products per attention head. It compared each query with every key to compute attention scores, then used the softmax probabilities to combine the value vectors. With 16 heads per block and eight blocks, that left **256 matrix products** in scalar code.

The existing array could perform both products. The challenge was how the projection outputs were stored. Each token occupies a row of 128 features, with eight consecutive features per head. For example, head 0 occupies elements 0–7 for the first token and 128–135 for the next. The scalar loop could jump directly between these positions. [XTile](docs/xtile.md) expects contiguous matrix rows and takes its right operand in transposed form.

We changed [how software prepares each head](src/sw/attention.c) so the two products could share the same XTile interface.

| Operation | Software preparation | Execution |
|---|---|---|
| Scores · Q × Kᵀ | Gather Q and K by head. K already has the required orientation. | XTile |
| Softmax | Apply softmax to each score row to obtain probabilities P. | CPU |
| Context · P × V | Transpose each head’s V so each feature forms a contiguous row. | XTile |

**Scores.** Each score compares two eight-feature vectors. Software packs Q and K into separate 32 × 8 matrices, one row per token. The mathematical right operand is Kᵀ, so XTile expects its transpose, K. We can pass the packed key rows directly. XTile returns a 32 × 32 score matrix for each head.

**Context.** Each output feature is a weighted sum across 32 tokens. Softmax already produces a contiguous 32 × 32 probability matrix P for each head. Software gathers V into an 8 × 32 buffer so that all 32 values of one feature sit together. XTile computes the 32 × 8 context matrix, and software places each head’s eight features back into the corresponding token rows.

### Eight-block performance with and without attention optimization

Both [CV-Wally runs](tests/sw/full/README.md#recorded-runs) used XTile for dense projections and register XRequant for conversions. The CPU handled softmax in both runs. Speedup uses the same scalar baseline of 478,415,233 cycles as Section 5.

| Implementation | Attention scores and context | Eight-block cycles | Speedup vs scalar |
|---|---|---:|---:|
| XTile + XRequant without attention optimization | CPU | 62,380,071 | 7.67× |
| XTile + XRequant with attention optimization | XTile | 44,259,503 | 10.81× |

Moving both attention products to XTile saved **18,120,568 cycles (29.05%)** across eight blocks, including the cost of packing inputs and restoring the output layout. This software change required no new RTL.

## 5. Overall Performance and Hardware Cost

### Block 0 query projection and requantization (B0 → B1 → X1 → X2)

The [isolated query benchmark](experiments/design_space/README.md) measures one 32 × 128 input projected onto 128 output channels, followed by 4,096 INT32-to-INT8 conversions. All four designs use the same CV-Wally configuration. XTile timings include DMA cache maintenance.

| Design | Implementation | CV-Wally cycles | Progressive speedup | Speedup vs B0 |
|---|---|---:|---:|---:|
| B0 | Scalar projection and conversion | 4,323,931 | — | 1.00× |
| B1 | Four scalar outputs per loop | 2,867,244 | 1.51× | 1.51× |
| X1 | XTile + scalar conversion | 156,390 | 18.33× | 27.65× |
| X2 | XTile + register XRequant | 117,506 | 1.33× | **36.80×** |

Progressive speedup divides the previous row’s cycles by the current row’s cycles. Speedup vs B0 uses 4,323,931 cycles as the numerator throughout. Both columns use the original [kernel cycle counts](results/design_space/wally.csv) before rounding. This measurement excludes the key and value projections and the rest of the transformer.

### Eight-block inference (B0 → X2)

The [full inference benchmark](tests/sw/full/README.md#recorded-runs) measures all seven parts of blocks 0–7 for one 32-token input. Both runs use the same clock. The final implementation includes the attention layout optimization from Section 4.

| Design | Implementation | CV-Wally cycles | Speedup vs B0 |
|---|---|---:|---:|
| B0 | Scalar C | 478,415,233 | 1.00× |
| X2 | XTile projections and attention products + register XRequant | 44,259,503 | **10.81×** |

The full run also includes work that remains on the CPU, including layer normalization, softmax and GELU. This explains why the eight-block speedup is lower than the query kernel speedup. The hardware cost comparison below uses **10.81×**. Due to the substantial simulation time required for full eight-block RTL inference, cycle measurements for B1 and X1 were limited to the isolated query projection and requantization benchmark.

### Physical implementation and PPA

The [SAED32 synthesis estimates](phy_impl_report/README.md) compare the baseline SoC with the combined XTile and XRequant design. Scaling the eight-block speedup by the estimated clock ratio and dividing by the cell area ratio gives the relative throughput per area.

| Tool | Cell area increase | Estimated clock, baseline → modified | Timing-adjusted throughput per area vs baseline |
|---|---:|---:|---:|
| Design Compiler | 121% | 283.3 → 246.5 MHz | 4.26× |
| RTL Architect | 92% | 289.0 → 274.7 MHz | 5.35× |

Neither design met the 1 GHz target. Both tools rejected the reset false-path constraint. The estimates assume unchanged cycle counts and cannot isolate the area cost of either extension. Vectorless power estimates do not establish energy per inference.

## 6. Remaining Bottlenecks and Future Improvements

The [part-level measurements](docs/cycle_analysis.md) separate MLP expansion from GELU. Expansion fell from 141,605,104 to 4,841,085 cycles. GELU still takes 18,032,371 cycles, or **40.74% of summed accelerated part cycles**. A 30% reduction in GELU time would save more cycles than eliminating the remaining expansion work entirely. The next experiment should separate GELU arithmetic, table lookups and intermediate memory accesses.
