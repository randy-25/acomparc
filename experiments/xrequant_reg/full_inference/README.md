# Eight-block inference with scalar attention products

This experiment used XTile for projections and register-based XRequant for conversions. The CPU still computed the attention products. For installation, simulation and profiling, use the [current run guide](../../../tests/sw/full/README.md).

## Measured performance

Both implementations passed the final output and guard checks for the same input across eight blocks on CV-Wally `rv64gc` with Verilator 5.036. The accelerated run included DMA cache maintenance.

| Metric | Scalar C | XTile and XRequant with scalar attention products |
|---|---:|---:|
| Retired instructions | 461,088,136 | 45,301,324 |
| Cycles | 478,415,233 | 62,380,071 |
| Cycles per instruction | 1.038 | 1.377 |

The measured speedup was **7.67×** at the same clock frequency. An earlier estimate of 7.39× assumed one cycle per scalar instruction. The measured scalar cycle count replaced that assumption. The [later implementation](../../../tests/sw/full/README.md#recorded-runs) also moved attention products to XTile and reached **10.81×**.

## Verification performed

- The `rv64gc` cache smoke test validated all 4,096 INT32 accumulators for one Q projection with the data cache and DMA cache maintenance enabled.
- The archived pure-C baseline and the new backend driven by the archived XREQUANT ISA model passed all eight input cases and 64 INT8/INT32 block checks.
- Captured outputs matched byte for byte across 3,328 requantization calls, covering 24,641,536 output elements across the chain and block-check traversals. The packed-lane and odd-tail tests also passed.
- Startup assembly assembled for RV64, and the report decoder accepted synthetic Spike and Wally records and rejected a failed self-check.
