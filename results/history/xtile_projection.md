# XTile projection benchmark

This benchmark measured a single signed INT8 matrix multiplication on CV-Wally `rv64gc` with Verilator 5.036. The fastest version used **83,926 cycles** compared with **4,252,731 cycles** for scalar C. The resulting **50.67×** speedup applies to the raw matrix product. The [eight-block comparison](../../tests/sw/full/README.md#recorded-runs) includes attention, requantization and the rest of the model.

## Workload and measurement

The [benchmark](../../src/hw/tb/xtile_qproj_benchmark/) used synthetic A and transposed weights BT with zero points of zero. Each of the 32 rows and 128 output columns required 128 multiply-accumulates, for 524,288 operations. The test verified all 4,096 INT32 outputs and their RAM writeback. It excluded bias and requantization.

The executable used `rv64im_zicsr_zifencei` and `lp64`. Scalar C used GCC `-O2`. The XTile interval included four setup instructions, RUN and counter overhead. Scalar timing included the function call and return. Both intervals excluded pointer preparation, weight transposition, program loading and output checks.

| Implementation | CPU cycles | Speedup | DMA input reads | DMA output writes |
|---|---:|---:|---:|---:|
| Scalar C | 4,252,731 | 1.00× | — | — |
| Original XTile | 709,066 | 6.00× | 131,072 | 4,096 |
| Packed inputs | 135,626 | 31.36× | 16,384 | 4,096 |
| Packed inputs and outputs | 125,386 | 33.92× | 16,384 | 2,048 |
| Packed transfers and A reuse | 83,926 | 50.67× | 8,704 | 2,048 |

## Why the transfer count fell

Packing fills a 64-bit bus transfer with eight INT8 inputs or two INT32 outputs. The final design also keeps eight rows of A in the input buffer while the engine processes all 16 column tiles in that row group. Across four row groups, this reduces A load commands from 1,024 to four. The 1,024 BT load commands and 64 C store commands remain unchanged.

The final run issued 512 reads for A and 8,192 for BT. The [current integration test](../../src/hw/tb/README.md#top-level-integration) checks these transfers independently of the CPU timing experiment.

## When the result reaches RAM

The CPU interval can end while scalar results are still dirty in cache. Including the cache and fetch effects of the additional fence raised the scalar measurement to 4,253,066 cycles. XTile completed the C stores before reporting DONE, so its interval remained 83,926 cycles.

See the [original measurement tables](https://github.com/randy-25/acomparc/blob/5384dfbfe8dcd918901c0c334d0efb76a28394f4/src/hw/tb/xtile/README_XTILE_PACKED_INPUT_CHECKPOINT.md) for launch-to-DONE timing, alignment cases and test conditions.
