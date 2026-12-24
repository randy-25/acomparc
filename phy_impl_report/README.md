# CV-Wally RV64GC: Baseline vs Modified SoC

- **Synthesis top** `wallypipelinedsocwrapper`
- **Configuration** `syn_sram_rv64gc_soc`, derived from the `rv64gc` configuration used for the benchmark
- **Library and corner** SAED32 RVT, typical process, 1.05 V, 25 °C
- **Clock constraint** 1.000 ns (1 GHz)
- **Tools** Design Compiler X-2025.06 (DC) and RTL Architect U-2022.12-SP6 (RTLA)

The four archives contain byte-identical configuration headers. Both SoCs retain the CPU caches and SRAM mappings. Main memory is external to the synthesized design (`UNCORE_RAM_SUPPORTED=0`, `EXT_MEM_SUPPORTED=1`). The modified logs show elaboration of XTILE’s 8 × 8 array, DMA, buffers, and AHB arbiter, along with register-based XREQUANT inside the core. These results supersede the earlier `wallypipelinedcorewrapper` estimates for the full accelerator design.

## 1. Result in short

| Metric | Baseline | Modified | Change |
| --- | ---: | ---: | ---: |
| Total cell area (DC) | 3.844 mm² | 8.493 mm² | **+120.9%** |
| SRAM macro area (DC) | 3.047 mm² | 3.047 mm² | 0.0% |
| Standard-cell area (DC) | 0.798 mm² | 5.447 mm² | ≈ +582.6% |
| Total cell area (RTLA) | 3.640 mm² | 6.989 mm² | **+92.0%** |
| SRAM macro area (RTLA) | 3.046 mm² | 3.046 mm² | 0.0% |
| Standard-cell area (RTLA) | 0.594 mm² | 3.943 mm² | ≈ +563.8% |
| Estimated frequency from setup slack (DC) | 283.3 MHz | 246.5 MHz | −13.0% |
| Estimated frequency from setup slack (RTLA) | 289.0 MHz | 274.7 MHz | −4.9% |
| Vectorless power estimate (DC) | 407 mW | 1,610 mW | 3.96× |
| Wally cycles, eight-block inference | 478,415,233 | 44,259,503 | **10.81× speedup at the same clock** |

SRAM macro area and standard-cell area are components of total cell area. Section 3 reports each value rounded independently to 0.001 mm², so their sum may differ from the total by 0.001 mm².

All four runs had negative setup slack at 1 GHz. The synthesis logs also show that both tools rejected the reset false-path constraint. Treat the timing figures as the results of these runs under the reported constraints. See [Section 7](#7-run-limitations-and-follow-up) for the constraint issue.

## 2. Timing

These values come from the `clk` path group in `qor.rep`. The tool’s reported critical path length and the clock period inferred from slack are distinct quantities.

| Metric | DC baseline | DC modified | RTLA baseline | RTLA modified |
| --- | ---: | ---: | ---: | ---: |
| Worst setup slack (ns) | −2.530444 | −3.056933 | −2.46 | −2.64 |
| Reported critical path length (ns) | 3.561454 | 4.087948 | 3.76 | 4.03 |
| Logic levels on worst path | 82 | 89 | 91 | 104 |
| Total negative setup slack (ns) | −44,271.98 | −120,042.82 | −22,759.62 | −26,379.37 |
| Violating setup paths | 29,406 | 79,994 | 14,798 | 18,590 |
| Worst hold slack (ns) | 0.00 | 0.00 | −0.16 | −0.22 |
| Hold violations reported | 0 | 0 | 4,848 | 18,959 |

RTL Architect reports these additional setup path groups:

| Path group | Baseline WNS (ns) | Modified WNS (ns) |
| --- | ---: | ---: |
| Input to register | −1.12 | −1.20 |
| Register to output | −1.54 | −1.63 |
| Input to output | −0.34 | −0.24 |

In RTLA, the worst setup path ends at a **D-cache SRAM macro** in both designs. The baseline path starts at the `STATUS_MPRV_INT_reg` CSR register, and the modified path starts at `AddressMReg/q_reg[6]` in the load/store unit. Both DC critical paths also end at SRAM macro pins. The DC startpoints are flattened register names (`R_1246` and `R_1355`).

The frequency estimate uses the reported `clk` setup slack and a fixed-netlist assumption:

```text
Estimated period (ns) = 1.000 ns − setup WNS (ns)
Estimated frequency (MHz) = 1000 / estimated period (ns)
```

| Tool | Baseline estimated period | Modified estimated period |
| --- | ---: | ---: |
| DC | 3.530444 ns | 4.056933 ns |
| RTLA | 3.46 ns | 3.64 ns |

## 3. Area

Areas below come from `area.rep`. Buffer/inverter area is part of combinational area.

| Metric | DC baseline | DC modified | RTLA baseline | RTLA modified |
| --- | ---: | ---: | ---: | ---: |
| Total cell area (mm²) | 3.844 | 8.493 | 3.640 | 6.989 |
| Macro/black-box area (mm²) | 3.047 | 3.047 | 3.046 | 3.046 |
| Standard-cell area (mm²) | 0.798 | 5.447 | 0.594 | 3.943 |
| Combinational area (mm²) | 0.617 | 4.856 | 0.415 | 3.326 |
| Noncombinational area (mm²) | 0.180 | 0.591 | 0.180 | 0.617 |
| Buffer/inverter area (mm²) | 0.123 | 1.158 | 0.101 | 0.817 |
| Reported cells | 265,521 | 1,756,311 | 174,506 | 1,196,030 |
| Reported sequential cells | 26,996 | 86,019 | 27,385 | 91,165 |
| Macros/black boxes | 600 | 600 | 600 | 600 |

The added cell area is **4.649 mm² in DC** and **3.349 mm² in RTLA**, with the SRAM macro counts and areas matching within each tool. The standard-cell totals are approximately **6.83×** and **6.64×** their respective baselines. This is the area change for the combined SoC modification. The archived area reports provide totals for the wrapper, so they do not establish a separate mapped area for each XTILE or XREQUANT block.

DC reports 333 ports in both designs. RTLA reports 333 for baseline and 966 for modified. The archived reports lack a detailed port listing, so the reason for the RTLA count difference is unresolved.

## 4. Power (DC only)

| Power component | Baseline (mW) | Modified (mW) |
| --- | ---: | ---: |
| Switching | 14.5 | 21.1 |
| Internal | 288 | 680 |
| Leakage | 105 | 911 |
| **Total** | **407** | **1,610** |

The table uses the units in `power.rep` (µW for dynamic terms and pW for leakage) and rounds to the precision of the raw report. Both reports used low-effort activity propagation and warn about unannotated activity. Treat the totals as vectorless estimates under the 1 GHz constraint. Power is available from DC for this comparison.

## 5. Design rule checks and tool runtime

| Metric | DC baseline | DC modified | RTLA baseline | RTLA modified |
| --- | ---: | ---: | ---: | ---: |
| Max-capacitance violations | 492 | 7,083 | 10,040 | 49,683 |
| Max-transition violations | 71 | 1,443 | 0 | 0 |
| Tool wall-clock time | 1 h 21 min 13 s | 6 h 9 min 38 s | 1 h 3 min 39 s | 7 h 24 min 41 s |

These are synthesis and physical-estimation runs. The wall-clock figures here describe the EDA jobs.

## 6. Application execution time

The following counters were measured separately in Spike and CV-Wally/Verilator for one input through all eight blocks. The full optimized Spike test also passed all eight fixtures.

| Configuration | Spike `minstret` | Wally `minstret` | Wally `mcycle` | Wally CPI |
| --- | ---: | ---: | ---: | ---: |
| Scalar C | 461,088,136 | 461,088,136 | 478,415,233 | 1.038 |
| XTILE + XREQUANT, scalar attention | 45,101,782 | 45,301,324 | 62,380,071 | 1.377 |
| XTILE + XREQUANT, XTILE attention | 26,645,830 | 26,956,444 | 44,259,503 | 1.642 |

Moving attention to XTILE reduced Wally cycles by **29.05%** relative to XTILE + XREQUANT with scalar attention. At a common clock, the optimized run is **10.81×** the scalar baseline by cycle count.

For a projected runtime, multiply the measured Wally cycles by the estimated periods in Section 2. The table assumes the scalar workload runs on the baseline SoC, both XTILE workloads run on the modified SoC, and their memory behavior preserves the simulated cycle counts.

| Metric | Scalar C | XTILE + XREQUANT, scalar attention | XTILE + XREQUANT, XTILE attention |
| --- | ---: | ---: | ---: |
| Same-clock cycle speedup | 1.00× | 7.67× | **10.81×** |
| Estimated runtime using DC timing | 1.689 s | 0.253 s | 0.180 s |
| Estimated speedup using DC timing | 1.00× | 6.67× | **9.41×** |
| Estimated runtime using RTLA timing | 1.655 s | 0.227 s | 0.161 s |
| Estimated speedup using RTLA timing | 1.00× | 7.29× | **10.27×** |

## 7. Run limitations and follow-up

- **Reset timing constraint.** Both scripts attempted `set_false_path -from [get_ports reset]`. In the SoC wrapper, `reset` is an output. DC emitted `UID-10` and RTLA emitted `UIC-010`, so the intended reset exception was not applied. Before a timing-closure rerun, review the reset path and target the asynchronous input `reset_ext` for that exception. Use the corrected constraint in both designs.
- **DC process diagnostics.** Both DC logs report `PROC-3` during optimization. The logs continued through report generation. Review those diagnostics when reproducing the runs.
- **Frequency and runtime estimates.** The two tools report pre-layout estimates, and all runs miss the 1 GHz target. Timing closure requires a follow-up at the intended operating frequency. Report DC-to-DC and RTLA-to-RTLA comparisons separately.
- **Power.** A workload-specific estimate requires switching activity from a representative simulation.

## 8. Raw reports

| Run | Archive |
| --- | --- |
| Baseline DC | `CVW_Baseline_SoC_DesignCompiler_1GHz.tar.gz` |
| Modified DC | `CVW_Modified_SoC_DesignCompiler_1GHz.tar.gz` |
| Baseline RTLA | `CVW_Baseline_SoC_RTLArchitect_1GHz.tar.gz` |
| Modified RTLA | `CVW_Modified_SoC_RTLArchitect_1GHz.tar.gz` |

Each archive contains `reports/`, `config/`, and the corresponding tool log. Timing comes from `qor.rep` and `timing.rep`, cell area comes from `area.rep`, and the DC power estimates come from `power.rep`.
