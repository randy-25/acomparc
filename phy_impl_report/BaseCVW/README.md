# CV-Wally RV64GC Baseline SoC Synthesis Results

- **Synthesis top** `wallypipelinedsocwrapper`
- **Configuration** `syn_sram_rv64gc_soc`, derived from `rv64gc`
- **Library and corner** SAED32 RVT, typical process, 1.05 V, 25 °C
- **Clock constraint** 1.000 ns (1 GHz)
- **Tools** Design Compiler X-2025.06 in topographical mode and RTL Architect U-2022.12-SP6

The baseline uses upstream CV-Wally revision `ff84ec10824bcbb904838efac415975eed717e66` with the SoC synthesis configuration and the external-memory interface. Both designs use matching configuration headers. The CPU caches and their mapped SRAM macros are in the synthesis scope. The 8 MB behavioral main memory stays outside it (`UNCORE_RAM_SUPPORTED=0`, `EXT_MEM_SUPPORTED=1`, `USE_SRAM=1`).

## 1. PPA summary

| Metric | Design Compiler | RTL Architect |
| --- | ---: | ---: |
| Total cell area | 3.844 mm² | 3.640 mm² |
| Worst setup slack at 1 GHz | −2.530444 ns | −2.46 ns |
| Estimated frequency from setup slack | 283.3 MHz | 289.0 MHz |
| Total vectorless power | 407 mW | Unavailable |

Both runs miss the 1 GHz setup target. The frequency estimates describe these mapped netlists under the reported constraints.

## 2. Timing

| Metric | Design Compiler | RTL Architect |
| --- | ---: | ---: |
| Worst setup slack (ns) | −2.530444 | −2.46 |
| Reported critical path length (ns) | 3.561454 | 3.76 |
| Logic levels on worst path | 82 | 91 |
| Total negative setup slack (ns) | −44,271.98 | −22,759.62 |
| Violating setup paths | 29,406 | 14,798 |
| Worst hold slack (ns) | 0.00 | −0.16 |
| Hold violations reported | 0 | 4,848 |

RTL Architect also reports setup WNS of −1.12 ns for input-to-register paths, −1.54 ns for register-to-output paths, and −0.34 ns for input-to-output paths.

The estimated setup-limited periods are **3.530444 ns** (DC) and **3.46 ns** (RTL Architect). They use the `clk` path group from `qor.rep` and assume a fixed mapped netlist.

```text
Estimated period (ns) = 1.000 ns − setup WNS (ns)
Estimated frequency (MHz) = 1000 / estimated period (ns)
```

### Worst setup paths

- DC reports a path from flattened register `R_1246` to SRAM macro `sram_byte[15].sramIP27`.
- RTL Architect reports a path from CSR register `STATUS_MPRV_INT_reg` to a D-cache SRAM macro.

## 3. Area

| Metric | Design Compiler | RTL Architect |
| --- | ---: | ---: |
| Total cell area (mm²) | 3.844 | 3.640 |
| Macro/black-box area (mm²) | 3.047 | 3.046 |
| Standard-cell area (mm²) | 0.798 | 0.594 |
| Combinational area (mm²) | 0.617 | 0.415 |
| Noncombinational area (mm²) | 0.180 | 0.180 |
| Buffer/inverter area (mm²) | 0.123 | 0.101 |
| Reported cells | 265,521 | 174,506 |
| Reported sequential cells | 26,996 | 27,385 |
| Macros/black boxes | 600 | 600 |

Both tools report 333 ports and 600 SRAM macros. Those macros account for most of the baseline mapped cell area. Buffer and inverter area is included in combinational area.

## 4. Power

| Component | Power (mW) |
| --- | ---: |
| Switching | 14.5 |
| Internal | 288 |
| Leakage | 105 |
| **Total** | **407** |

DC used vectorless activity estimation and reported unannotated activity. The estimates reflect the 1 GHz constraint. The RTL Architect archive contains no power report.

## 5. Design rules and runtime

| Metric | Design Compiler | RTL Architect |
| --- | ---: | ---: |
| Max-capacitance violations | 492 | 10,040 |
| Max-transition violations | 71 | 0 |
| Tool wall-clock time | 1 h 21 min 13 s | 1 h 3 min 39 s |

## 6. Inference measurement

The scalar C run retired **461,088,136** instructions and took **478,415,233** cycles in CV-Wally/Verilator for one input through all eight blocks. This is the cycle-count baseline for the accelerated workload. These counters come from workload simulation.

## 7. Report limitations

- Both tools rejected `set_false_path -from [get_ports reset]` because `reset` is a SoC wrapper output. The intended exception was unapplied. Review the path from the wrapper input `reset_ext` before a timing-closure rerun and apply the same constraints to both designs.
- DC reported `PROC-3` diagnostics during optimization and continued through report generation.
- The area, timing, and power figures describe synthesis and physical estimation. An operating frequency still requires timing closure under the intended constraints.

## 8. Source reports

- `CVW_Baseline_SoC_DesignCompiler_1GHz.tar.gz`
- `CVW_Baseline_SoC_RTLArchitect_1GHz.tar.gz`

Timing is from `qor.rep` and `timing.rep`. Area is from `area.rep`, and DC power is from `power.rep`. The matched baseline-versus-modified results are in `README_baseline_mod_comparison.md`.
