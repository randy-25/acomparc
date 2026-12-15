# CV-Wally cycle comparison by transformer part

One 32-token input (case 0) passes through blocks 0–7. The [scalar](scalar.csv) and [XTile + XRequant](xtile-xreqr.csv) profiles each contain 80 intervals. Both files passed coverage, counter, CPI and nesting checks.

## 1. Where cycles are spent

Each row sums a part across eight blocks. Speedup is scalar cycles divided by accelerated cycles. Each share uses that backend’s sum of Parts 1–7.

| Part | Scalar cycles | Scalar share | Accelerated cycles | Accelerated share | Speedup | Cycles saved |
|---|---:|---:|---:|---:|---:|---:|
| 1. LayerNorm 1 | 2,935,700 | 0.61% | 2,640,984 | 5.97% | 1.11× | 294,716 |
| 2. QKV | 103,791,973 | 21.69% | 2,805,244 | 6.34% | 37.00× | 100,986,729 |
| 3. Attention | 25,261,702 | 5.28% | 7,487,964 | 16.92% | 3.37× | 17,773,738 |
| 4. Output projection + residual | 35,631,040 | 7.45% | 1,895,971 | 4.28% | 18.79× | 33,735,069 |
| 5. LayerNorm 2 | 2,985,895 | 0.62% | 2,690,845 | 6.08% | 1.11× | 295,050 |
| 6. Expansion + GELU | 168,556,712 | 35.23% | 22,874,032 | 51.68% | 7.37× | 145,682,680 |
| 7. MLP output + residual + boundary | 139,254,927 | 29.11% | 3,868,823 | 8.74% | 35.99× | 135,386,104 |
| **Sum of parts** | 478,417,949 | 100.00% | 44,263,863 | 100.00% | 10.81× | 434,154,086 |

## 2. Inside Part 6

Expansion and GELU are measured inside Part 6. Their parent includes the time between the two calls. These subintervals never enter the total a second time.

| Operation | Scalar cycles | Share of scalar Part 6 | Accelerated cycles | Share of accelerated Part 6 | Speedup |
|--- |---:|---:|---:|---:|---:|
| 6a. Expansion | 141,605,104 | 84.01% | 4,841,085 | 21.16% | 29.25× |
| 6b. GELU | 26,951,046 | 15.99% | 18,032,371 | 78.83% | 1.49× |

## 3. Retired instructions and CPI

CPI is summed mcycle divided by summed minstret for the same intervals. All values here come from the instrumented RTL run.

| Region | Scalar instructions | Scalar CPI | Accelerated instructions | Accelerated CPI |
|---|---:|---:|---:|---:|
| 1. LayerNorm 1 | 2,117,390 | 1.386 | 1,888,109 | 1.399 |
| 2. QKV | 102,736,256 | 1.010 | 603,715 | 4.647 |
| 3. Attention | 23,437,056 | 1.078 | 4,845,273 | 1.545 |
| 4. Output projection + residual | 35,132,333 | 1.014 | 989,680 | 1.916 |
| 5. LayerNorm 2 | 2,117,418 | 1.410 | 1,888,132 | 1.425 |
| 6. Expansion + GELU | 159,391,617 | 1.058 | 15,614,037 | 1.465 |
| 7. MLP output + residual + boundary | 136,156,245 | 1.023 | 1,127,677 | 3.431 |
| 6a. Expansion | 138,023,513 | 1.026 | 1,847,413 | 2.620 |
| 6b. GELU | 21,367,928 | 1.261 | 13,766,448 | 1.310 |
| **Sum of Parts 1–7** | 461,088,315 | 1.038 | 26,956,623 | 1.642 |

## 4. Individual blocks

The outer block timer spans all seven parts and their instrumentation. Boundary checks occur after that timer stops. The last column uses the sum of seven part intervals within each accelerated block.

| Block | Scalar cycles | Scalar CPI | Accelerated cycles | Accelerated CPI | Speedup |
|---|---:|---:|---:|---:|---:|
| 0 | 59,803,948 | 1.038 | 5,535,522 | 1.642 | 10.804× |
| 1 | 59,803,418 | 1.038 | 5,534,026 | 1.644 | 10.806× |
| 2 | 59,804,737 | 1.038 | 5,534,290 | 1.643 | 10.806× |
| 3 | 59,805,056 | 1.038 | 5,534,944 | 1.642 | 10.805× |
| 4 | 59,802,165 | 1.038 | 5,532,436 | 1.642 | 10.809× |
| 5 | 59,802,959 | 1.038 | 5,531,936 | 1.641 | 10.810× |
| 6 | 59,801,790 | 1.038 | 5,531,031 | 1.641 | 10.812× |
| 7 | 59,795,771 | 1.037 | 5,531,647 | 1.641 | 10.810× |

Outer block intervals total 478,419,844 scalar cycles and 44,265,832 accelerated cycles. They exceed the summed parts by 1,895 and 1,969 cycles respectively.

Use the [independent whole-chain run](../../tests/sw/full/README.md#recorded-runs) for end-to-end speedup. See [cycle analysis](../../docs/cycle_analysis.md) for interpretation and [comparison.csv](comparison.csv) for every block and region. Run `python3 results/cycle_comparison_benchmark/compare.py` from the project root to rebuild both outputs from the included CSVs.
