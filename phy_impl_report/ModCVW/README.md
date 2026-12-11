# CV-Wally RV64GC Modified SoC Synthesis Results

- **Synthesis top** `wallypipelinedsocwrapper`
- **Configuration** `syn_sram_rv64gc_soc`, derived from `rv64gc`
- **Library and corner** SAED32 RVT, typical process, 1.05 V, 25 °C
- **Clock constraint** 1.000 ns (1 GHz)
- **Tools** Design Compiler X-2025.06 in topographical mode and RTL Architect U-2022.12-SP6

The modified SoC includes XTILE’s 8 × 8 systolic array, operand and result buffers, DMA, and AHB arbiter. The CPU core includes register-based XREQUANT. Both designs use matching configuration headers. The CPU caches and their mapped SRAM macros are in the synthesis scope. The 8 MB behavioral main memory stays outside it (`UNCORE_RAM_SUPPORTED=0`, `EXT_MEM_SUPPORTED=1`, `USE_SRAM=1`).

## 1. PPA summary

| Metric | Design Compiler | RTL Architect |
| --- | ---: | ---: |
| Total cell area | 8.493 mm² | 6.989 mm² |
| Worst setup slack at 1 GHz | −3.056933 ns | −2.64 ns |
| Estimated frequency from setup slack | 246.5 MHz | 274.7 MHz |
| Total vectorless power | 1,610 mW | Unavailable |

Both runs miss the 1 GHz setup target. The frequency estimates describe these mapped netlists under the reported constraints.

## 2. Timing

| Metric | Design Compiler | RTL Architect |
| --- | ---: | ---: |
| Worst setup slack (ns) | −3.056933 | −2.64 |
| Reported critical path length (ns) | 4.087948 | 4.03 |
| Logic levels on worst path | 89 | 104 |
| Total negative setup slack (ns) | −120,042.82 | −26,379.37 |
| Violating setup paths | 79,994 | 18,590 |
| Worst hold slack (ns) | 0.00 | −0.22 |
| Hold violations reported | 0 | 18,959 |

RTL Architect also reports setup WNS of −1.20 ns for input-to-register paths, −1.63 ns for register-to-output paths, and −0.24 ns for input-to-output paths.

The estimated setup-limited periods are **4.056933 ns** (DC) and **3.64 ns** (RTL Architect). They use the `clk` path group from `qor.rep` and assume a fixed mapped netlist.

```text
Estimated period (ns) = 1.000 ns − setup WNS (ns)
Estimated frequency (MHz) = 1000 / estimated period (ns)
```

### Worst setup paths

- DC reports a path from flattened register `R_1355` to SRAM macro `sram_byte[8].sramIP25`.
- RTL Architect reports a path from LSU register `AddressMReg/q_reg[6]` to a D-cache SRAM macro.

## 3. Area

| Metric | Design Compiler | RTL Architect |
| --- | ---: | ---: |
| Total cell area (mm²) | 8.493 | 6.989 |
| Macro/black-box area (mm²) | 3.047 | 3.046 |
| Standard-cell area (mm²) | 5.447 | 3.943 |
| Combinational area (mm²) | 4.856 | 3.326 |
| Noncombinational area (mm²) | 0.591 | 0.617 |
| Buffer/inverter area (mm²) | 1.158 | 0.817 |
| Reported cells | 1,756,311 | 1,196,030 |
| Reported sequential cells | 86,019 | 91,165 |
| Macros/black boxes | 600 | 600 |

Both tools report 600 SRAM macros. The increase over the matched baseline is **4.649 mm² (+120.9%)** in DC and **3.349 mm² (+92.0%)** in RTL Architect. The reports give combined SoC totals. RTL Architect reports 966 ports here and 333 in the baseline. The cause is unresolved in the archived reports. Buffer and inverter area is included in combinational area.

## 4. Power

| Component | Power (mW) |
| --- | ---: |
| Switching | 21.1 |
| Internal | 680 |
| Leakage | 911 |
| **Total** | **1,610** |

DC used vectorless activity estimation and reported unannotated activity. The estimates reflect the 1 GHz constraint. The RTL Architect archive contains no power report.

## 5. Design rules and runtime

| Metric | Design Compiler | RTL Architect |
| --- | ---: | ---: |
| Max-capacitance violations | 7,083 | 49,683 |
| Max-transition violations | 1,443 | 0 |
| Tool wall-clock time | 6 h 9 min 38 s | 7 h 24 min 41 s |

## 6. Inference measurement

The optimized XTILE + XREQUANT build retired **26,956,444** instructions and took **44,259,503** cycles in CV-Wally/Verilator for one input through all eight blocks. That is a **10.81×** speedup over scalar C at a common clock. Using the estimated clocks for each SoC gives projected speedups of **9.41×** (DC) and **10.27×** (RTL Architect), assuming the measured cycle counts carry over. These counters come from workload simulation.

## 7. Report limitations

- Both tools rejected `set_false_path -from [get_ports reset]` because `reset` is a SoC wrapper output. The intended exception was unapplied. Review the path from the wrapper input `reset_ext` before a timing-closure rerun and apply the same constraints to both designs.
- DC reported `PROC-3` diagnostics during optimization and continued through report generation.
- The area, timing, and power figures describe synthesis and physical estimation. An operating frequency still requires timing closure under the intended constraints.

## 8. Source reports

- `CVW_Modified_SoC_DesignCompiler_1GHz.tar.gz`
- `CVW_Modified_SoC_RTLArchitect_1GHz.tar.gz`

Timing is from `qor.rep` and `timing.rep`. Area is from `area.rep`, and DC power is from `power.rep`. The matched baseline-versus-modified results are in `README_baseline_mod_comparison.md`.
