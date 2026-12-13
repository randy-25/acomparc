# Spike instruction comparison for scalar C and XTILE with register-based XREQUANT

The eight-block chain retired **461,087,565 instructions** with scalar C and **26,644,987** with `xtile-xreqr`. This saves **434,442,578 instructions (94.2213%)**. Scalar C retired **17.305×** as many instructions as the accelerated implementation.

Both Spike console logs passed the chain, block and stage output checks. The tables cover blocks 0–7 for 1 matched input case. Counts use raw `minstret` deltas without counter overhead subtraction.

## Retired instructions by stage

| Region | Scalar C | Accelerated | Reduction | Scalar / accelerated | Share of accelerated stages |
|---|---:|---:|---:|---:|---:|
| chain | 461,087,565 | 26,644,987 | 94.2213% | 17.305× | — |
| ln1 | 2,117,309 | 1,888,028 | 10.8289% | 1.121× | 7.0858% |
| qkv | 102,736,208 | 542,476 | 99.4720% | 189.384× | 2.0359% |
| attention | 23,437,008 | 4,735,129 | 79.7964% | 4.950× | 17.7711% |
| out_residual | 35,132,301 | 969,227 | 97.2412% | 36.248× | 3.6375% |
| ln2 | 2,117,329 | 1,888,043 | 10.8290% | 1.121× | 7.0859% |
| mlp_gelu | 159,391,281 | 15,537,984 | 90.2517% | 10.258× | 58.3147% |
| mlp_out_boundary | 136,156,197 | 1,084,168 | 99.2037% | 125.586× | 4.0689% |

The largest remaining stage is **`mlp_gelu`** at **58.31%**, followed by **`attention`** at **17.77%**. Together they account for **76.09%** of the accelerated stage total. The `mlp_gelu` interval includes both the MLP expansion and GELU, so it cannot establish the cost of GELU alone.

## Retired instructions by block

| Block | Scalar forward | Accelerated forward | Reduction | Scalar / accelerated |
|---|---:|---:|---:|---:|
| 0 | 57,636,989 | 3,331,666 | 94.2196% | 17.300× |
| 1 | 57,631,670 | 3,326,349 | 94.2283% | 17.326× |
| 2 | 57,635,376 | 3,330,051 | 94.2222% | 17.308× |
| 3 | 57,636,492 | 3,331,167 | 94.2204% | 17.302× |
| 4 | 57,636,541 | 3,331,218 | 94.2203% | 17.302× |
| 5 | 57,636,715 | 3,331,396 | 94.2200% | 17.301× |
| 6 | 57,636,911 | 3,331,593 | 94.2197% | 17.300× |
| 7 | 57,636,803 | 3,331,479 | 94.2199% | 17.301× |

The profiler counts instructions for the chain, complete blocks and individual stages in separate passes. The accelerated block intervals sum to 26,644,919 instructions and the stage intervals sum to 26,645,055. Stage shares use the latter denominator. Use the directly measured chain for the overall reduction. [All intervals](dynamic_regions.csv)

## Comparison with the buffer-based implementation

The [archived Spike benchmark](../history/instruction_comparison_benchmark/report.md) used buffer-based XREQUANT and scalar attention. All 74 scalar intervals agree across the two datasets. The chain count changed from **36,302,539** to **26,644,987**, a **26.6030%** reduction.

| Region | Previous accelerated | Current accelerated | Instructions saved |
|---|---:|---:|---:|
| chain | 36,302,539 | 26,644,987 | +9,657,552 |
| ln1 | 1,232,756 | 1,888,028 | -655,272 |
| qkv | 1,636 | 542,476 | -540,840 |
| attention | 23,011,073 | 4,735,129 | +18,275,944 |
| out_residual | 592,363 | 969,227 | -376,864 |
| ln2 | 1,232,771 | 1,888,043 | -655,272 |
| mlp_gelu | 9,704,984 | 15,537,984 | -5,833,000 |
| mlp_out_boundary | 527,024 | 1,084,168 | -557,144 |

Positive savings mean fewer instructions. Attention saved 18,275,944 instructions as XTILE took over score and context matrix multiplication. Softmax still runs in C. The other six stages together added 8,618,392 instructions. Register-based requantization uses software loops for loads, conversions and stores where the original instructions handled whole buffers. Both changes are present in this comparison, so these numbers cannot isolate the cost of either change alone.

## Static assembly checks

Scalar C contains no XTILE or XREQUANT sites. The decoder uses the encoded instruction bits, including when objdump prints `.insn` or `.4byte`. Each site is one instruction address in the executable. A loop can execute that address many times.

| Operation | Opcode | Static sites |
|---|---|---:|
| `xtile_cfg` | `0x0B` | 2 |
| `xtile_set_ab` | `0x0B` | 2 |
| `xtile_set_c` | `0x0B` | 2 |
| `xtile_set_zp` | `0x0B` | 2 |
| `xtile_run` | `0x0B` | 2 |
| `xreqr_cfg` | `0x5B` | 5 |
| `xreqr_set_zp` | `0x5B` | 5 |
| `xreqr_scalar` | `0x5B` | 5 |
| `xreqr_p2` | `0x5B` | 2 |

The accelerated executable has **10 XTILE sites** and **17 register-based XREQUANT sites**. The scalar and packed conversion sites count separately.

[Static counts by function](static_functions.csv) · [Scalar kernels](scalar_kernels.dis) · [Accelerated kernels](custom_kernels.dis) · [Machine-readable results](comparison.json) · [Input hashes](input_provenance.json)

## Measurement scope and reproduction

These are `REPORT=console` measurements from Spike. The [full inference guide](../../tests/sw/full/README.md) records separate signature builds and measured Wally cycles. Different build options, startup code and instrumentation can change the instruction count. Use Wally cycles to evaluate RTL performance.

From the project root, place the original Spike logs and objdump files under `build/instruction_analysis_v2/{scalar,xtile-xreqr}/`. Regenerate the comparison in a separate directory with the following command.

```bash
python scripts/analyze_instruction_comparison.py --input-dir build/instruction_analysis_v2 --history-csv results/history/instruction_comparison_benchmark/dynamic_regions.csv --out-dir build/instruction_comparison
```
