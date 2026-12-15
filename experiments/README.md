# Experiments and implementation history

[Architecture comparison](design_space/README.md) covers the scalar baseline, four-output software loop, XTile alone and XTile with XRequant.

Use the [model run guide](../tests/sw/full/README.md) for installation, simulation and profiling. Use the [RTL verification guide](../src/hw/tb/README.md) for the current hardware tests. Earlier experiment instructions may refer to installers, source paths or instruction formats from that stage of development.

## Which instructions apply today?

Use the [register experiments](xrequant_reg/README.md) for focused host, Spike and CPU tests. The [XTile projection measurements](../results/history/xtile_projection.md) explain the effects of packed transfers and input reuse.

The original eight-block package, standalone XRequant validation and split multiplier package retain their installation notes because their manifests record file hashes. Their setup commands describe earlier checkouts. The current checkout contains the integrated RTL. The standalone validation README refers to an earlier `docs/isa/` location. Use the [register specification](../docs/xrequant_register_v1.md) for the current design. Follow the [current installation steps](../tests/sw/full/README.md#first-time-installation) for a fresh checkout.

## Files used by the current project

| File | Purpose |
|---|---|
| [Benchmark linker script](xrequant_reg/benchmark/link.ld) | [Makefile.xreqr](../tests/sw/full/Makefile.xreqr) uses this memory layout for signature builds. |
| [Benchmark report helpers](xrequant_reg/benchmark/report.py) | [read_signature.py](../tests/sw/full/read_signature.py) imports the functions that read Spike signatures and CV-Wally traces. |
| [Two-cycle multiplier notes](xrequant_reg/mul2/README.md#cycle-boundary) | The [project overview](../README.md#xrequant-integration) links here for the XRequant Execute-stage timing. |

## Earlier experiments

| Topic | Original work | Current reference |
|---|---|---|
| Model preparation | [Notebook archive](archive/README.md) and [Block 0 analysis](block0/notebooks/block0_integer_inference_summary.md) | [TFLite and C export](../docs/tflite_c_export.md) |
| FP32 generation | [KV-cache check](generation_kv_cache/README.md) | [Host generation](../tests/sw/full/README.md#host-text-generation) |
| Integer inference | [Seven implementation steps and integration](../docs/history/inference/README.md) | [Numerical specification](../docs/numerical_spec.md) |
| Instruction counts | [Block 0 profiling](integer_inference/tests/block0/profile/README.md) and [buffer-based measurements](../results/history/instruction_comparison_benchmark/report.md) | [Register-based analysis](../docs/instruction_analysis.md) |
| Cycle measurements | [Q projection](block0/qproj/results/Result.md) and [scalar kernels](cycle_analysis/README.md) | [Measured cycles by part](../docs/cycle_analysis.md) |
| XTile | [Original design](xtile/README.md) | [Integrated XTile](../docs/xtile.md) |
| XRequant | [Buffer-based interface](xrequant/README.md) and [standalone RTL validation](xrequant_reg_rtl/VALIDATION.json) | [Register interface and RTL](../docs/xrequant_register_v1.md) |
| Eight-block execution | [Accelerated projections with scalar attention products](xrequant_reg/full_inference/README.md) | [Whole-chain results including accelerated attention](../tests/sw/full/README.md#recorded-runs) |
