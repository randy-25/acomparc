# Where CV-Wally spends cycles after acceleration

**GELU is the largest measured optimization opportunity for this input.** Across eight blocks it takes 18,032,371 cycles, or 40.74% of the accelerated time summed over Parts 1–7. The entire attention stage takes 7,487,964 cycles (16.92%). The [measurement report](../results/cycle_comparison_benchmark/report.md) gives the counts for every part and block.

## 1. What changed inside the MLP

The [Part 6 computation](numerical_spec.md#part-6-mlp-expansion-and-gelu) first projects 128 features to 512, then applies GELU to every expanded value. For one input, each operation produces 32 × 512 × 8 = 131,072 output values across the eight blocks.

| Operation | Scalar cycles | Accelerated cycles | Speedup | Share of accelerated Part 6 |
|---|---:|---:|---:|---:|
| Expansion | 141,605,104 | 4,841,085 | 29.25× | 21.16% |
| GELU | 26,951,046 | 18,032,371 | 1.49× | 78.83% |
| Entire Part 6 | 168,556,712 | 22,874,032 | 7.37× | 100% |

Expansion consumed 84.01% of scalar Part 6. XTile now handles the matrix product, and XRequant converts its outputs. Expansion accounts for 136,764,019 of the 145,682,680 cycles saved in Part 6. GELU also gets faster, but it now consumes more than three times as many cycles as expansion. This is why Part 6 grows from 35.23% to 51.68% of total part cycles even as its absolute cost falls.

The accelerated GELU averages 137.58 cycles per expanded value. The [block implementation](../src/sw/blocks/block0.c) computes the half-input branch and the cubic branch, aligns their scales, looks up tanh, adds one and combines the branches. XRequant accelerates the conversions. The CPU still traverses intermediate arrays and performs the [elementwise arithmetic and table access](../src/sw/gelu.c). The measurement covers this complete sequence. It cannot distinguish lookup time, arithmetic time and memory stalls individually.

GELU accounts for 40.72%–40.75% of each accelerated block’s summed part cycles. The pattern holds across all eight blocks for case 0. Other inputs and sequence lengths were outside this run.

## 2. What the instruction profile predicted

The earlier [Spike console profile](instruction_analysis.md) placed 58.31% of accelerated stage instructions in Part 6. The new CV-Wally pass places 15,614,037 of 26,956,623 retired instructions there (57.92%) and measures a 51.68% cycle share. The builds differ in reporting, instrumentation and cache maintenance. All CPI calculations use the two counters from the same RTL interval.

| Accelerated operation | Retired instructions | Cycles | CPI |
|---|---:|---:|---:|
| QKV | 603,715 | 2,805,244 | 4.647 |
| MLP expansion | 1,847,413 | 4,841,085 | 2.620 |
| GELU | 13,766,448 | 18,032,371 | 1.310 |

QKV has the highest CPI among the seven parts and achieves a 37.00× cycle speedup. A blocking XTile RUN retires once while matrix work and DMA transfers consume many cycles. GELU has lower CPI but retires far more instructions. Optimizing by CPI alone would prioritize the wrong operation here.

## 3. What to investigate next

A first experiment would combine adjacent GELU loops to reduce intermediate loads and stores while preserving every integer rounding and saturation boundary. A second option for this fixed model is to precompute the final INT8 result for each of the 256 possible INT8 input codes in each block. The final tables would require 2,048 bytes across eight blocks. Generate them from the integer reference with each block’s parameters, verify all 2,048 mappings, then rerun the chain self-check and benchmark. The current measurements do not establish the speedup of either approach.

If GELU alone took half as many cycles and all other costs stayed fixed, the summed part time would fall from 44.26 million to 35.25 million cycles, an additional **1.26×** speedup. This estimate assumes unchanged cache and control costs. Attention is the next largest part, but its timer includes both matrix products, data preparation and software softmax. A separate measurement would be needed to isolate softmax.

## 4. How to compare the timers

| Measurement across blocks 0–7 | Scalar cycles | Accelerated cycles |
|---|---:|---:|
| Independent whole chain | 478,415,233 | 44,259,503 |
| Sum of Parts 1–7 | 478,417,949 | 44,263,863 |
| Sum of instrumented outer block intervals | 478,419,844 | 44,265,832 |

Use the independent whole chain for the **10.81× same-clock speedup**. The stage pass reads counters around individual calls and checks outputs between blocks. Its summed parts exceed the independent chain by 2,716 scalar cycles and 4,360 accelerated cycles. These differences include changes in execution and measurement boundaries, so no fixed counter overhead was subtracted.

The Part 6 timer encloses both child intervals. It exceeds their sum by 562 scalar cycles and 576 accelerated cycles. Include Part 6 once in the seven-part total. The block timer likewise encloses the seven parts. See [profiling commands](../tests/sw/full/README.md#5-profile-individual-blocks-and-parts).
