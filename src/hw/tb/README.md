# Hardware testbenches

| Suite | Location |
| --- | --- |
| XTILE module and integration testbenches | [xtile/rtl](xtile/rtl/) |
| Vivado/XSim setup and waveform views | [xtile/vivado](xtile/vivado/) |
| XTILE packed-input checkpoint | [XTILE checkpoint](xtile/README_XTILE_PACKED_INPUT_CHECKPOINT.md) |
| XTILE RTL feature tests | [A reuse](xtile_a_reuse_tests/), [packed reads](xtile_packed_read_tests/), [packed C](xtile_packed_c_tests/), [zero points](xtile_zero_point_tests/) |
| XTILE CPU tests | [setup](xtile_setup_cpu_tests/), [set A/B](xtile_set_ab_cpu_test/), [run smoke](xtile_run_cpu_smoke/), [run 8×8](xtile_run_cpu_8x8/) |
| XTILE benchmarks | [scalar](xtile_scalar_benchmark/), [scalar K=20](xtile_scalar_benchmark_k20/), [Q projection](xtile_qproj_benchmark/) |
| Register-based XREQUANT tests | [xrequant_reg](xrequant_reg/) |
| Original XREQUANT unit tests | [xrequant_unit_tests](xrequant_unit_tests/) |

Run from the project root and set `CVW_ROOT` for the XTILE runners.

```bash
export CVW_ROOT=/path/to/cvw
bash src/hw/tb/xtile/rtl/run_xtile_controller.sh
bash src/hw/tb/xtile/rtl/run_xtile_operand_buffer.sh
bash src/hw/tb/xtile/rtl/run_xtile_top.sh
bash src/hw/tb/xtile/vivado/create_xtile_vivado.sh --create-only
bash src/hw/tb/xrequant_reg/run_rtl_all.sh
```

Version the testbenches, runners, input fixtures, and Vivado waveform template
(`.wcfg`). The local ignore rules cover build directories and generated traces.
