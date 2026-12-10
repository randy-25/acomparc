# CV-Wally RV64GC with Accelerator: Synthesis Results

Design: `wallypipelinedcorewrapper` (CV-Wally RV64GC with the xrequant / xtile modification)
Library: SAED32 RVT, tt 1.05 V 25 C
Target clock: 1.0 ns (1 GHz)
Config: `syn_sram_rv64gc_noAtomic` (same as the baseline)

Two runs are summarized:

- **Design Compiler (DC)**: version X-2025.06, report folder `Mod_SynthReport`
- **RTL Architect (RTLA)**: version U-2022.12-SP6, report folder `Mod_RTLArchitectReport`

The two tools use different timing engines. RTLA uses estimated delays, ideal clocks and physical awareness. DC uses a plain synthesis timing model. Compare the numbers between tools loosely. For the comparison with the baseline, see `README_Baseline_vs_Modified.md`.

## 1. PPA summary

| | Design Compiler | RTL Architect |
|---|---|---|
| **Performance** | Worst path about 2.5 ns, about **390 MHz** | Worst path about 2.5 ns, about **390 MHz** |
| **Power** | About **213 mW** (rough estimate) | Not reported |
| **Area** | **3.37 M um^2** | **3.31 M um^2** |

Verdict: the design **does not meet 1 GHz**. It reaches about 40% of the target speed. The frequency estimate is 1 / (1.0 ns target + worst negative slack). It is a rough guide, not a sign-off number.

## 2. Timing

| | Design Compiler | RTL Architect |
|---|---|---|
| Worst setup slack | -1.54 ns | -1.54 ns |
| Total negative slack (TNS) | -11,170 | -3,472 |
| Violating paths | 11,921 | 5,560 |
| Worst path length | 2.52 ns | 2.57 ns (includes -0.20 ns clock latency) |
| Logic levels on worst path | 64 | 61 |
| Hold violations | 1 (-0.003 ns, negligible; hold fixing is off) | 5,541 (worst -0.19 ns, TNS -374) |

RTLA path groups:

| Group | Slack | Violating paths |
|---|---|---|
| clk (reg2reg) | -1.54 ns | 5,560 |
| in2reg | -0.62 ns | 3,788 |
| reg2out | -0.57 ns | 63 |
| in2out | -0.06 ns | 53 |

### Critical path

- **RTLA:** starts at the execute-stage instruction register (net `XReqInsnE[15]`, the X-request instruction in the E stage) and ends at `IEUResultMReg[63]`. It has 61 logic levels. The path goes from the accelerator request decode through the execute stage to the result register.
- **DC:** the path names are anonymous retimed registers (`clk_r_REG...`), so the block cannot be identified. It has 64 logic levels.

### Violating endpoints by block (RTLA)

| Block | Endpoints |
|---|---|
| ifu (icache, branch predictor, PC) | 8,119 |
| lsu (dcache, address, load data) | 5,243 |
| ieu | 1,118 |
| xrequant_reg (u_xrequant_reg_execute) | 380 |
| ebu | 14 |

The new `xrequant_reg` block adds about 380 violating endpoints. The `ieu` has about twice as many as before.

## 3. Area

| | Design Compiler | RTL Architect |
|---|---|---|
| Total cell area (um^2) | 3,367,432 | 3,306,665 |
| SRAM macros (600 x `SRAM1RW64x8`) | 3,046,655 | 3,046,201 |
| Combinational area | 271,336 | 209,812 |
| Flip-flop area | 49,441 | 50,652 |
| Std-cell logic (combinational + flops) | about 320,800 | about 260,500 |
| Leaf cells | 110,209 | 80,509 |
| Flip-flops | 7,367 | 7,279 |
| Clock-gating cells | not reported | 217 |
| Core utilization | 66% | 18% |

- The SRAM macro count (600) and area are the same as in the baseline. The SRAM mapping survived the update.
- The SRAM macros are about 90-92% of the total area.
- **Four new `DW_mult_tc` multipliers** appear in the area reports (about 50,500 um^2 in DC and 58,500 um^2 in RTLA, estimated before mapping). The baseline had none. They are most likely part of the accelerator (not verified).
- The design has **488 ports**, against 281 in the baseline. See section 6.

## 4. Power (DC only)

| Item | Value |
|---|---|
| Total | about 213 mW |
| Internal | 162 mW |
| Switching | 9.7 mW |
| Leakage | 41.2 mW |

- This is a low-effort estimate with no switching activity annotated, so treat the numbers as rough.
- RTLA has no power report. Add `report_power` to the RTLA script later (see the next steps).

## 5. Design rule violations

| | Design Compiler | RTL Architect |
|---|---|---|
| Max-capacitance | 274 nets | 8,385 nets |
| Max-transition | 33 | 0 |
| Max-fanout | 0 | not reported |

RTLA max-cap and hold violations are normally fixed later in the flow (buffering, CTS, P&R). The clocks are still ideal here.

## 6. Other notes

- `check_design` (DC) reports **138 unconnected ports**. 69 are the same as in the baseline (`MTIME_CLINT[63:0]` and the interrupt inputs). The other 69 are new: `XTileErrorTval[63:0]` and `XTileErrorCause[4:0]`. These are unused accelerator outputs.
- The port count went from 281 to 488 (+207). That means the accelerator interface is exposed at the wrapper boundary. `xrequant_reg` and the `r_xtile_run_state_reg` register are inside the synthesized design (they appear in the paths). **Please confirm whether the `xtile` compute array is inside or outside the wrapper.** If it is outside, its area, power and timing are not in these numbers.
- DC compile time: about 600 s (10 minutes). The baseline took about 1,010 s. The runs were on different machines (ws23 and ws24), so do not read much into this.
- The report timestamps (Dec 9 10:30 and 11:11) are earlier than the baseline reports (18:44 and 20:26), and the host is different. Please confirm these reports came from the run you intended. The matching tool versions, clock, SRAM macro count and library suggest they are comparable.

## 7. Suggested next steps

1. Re-run base and modified at a relaxed clock of about 2.5-3.0 ns (for example `FREQ=400` or `FREQ=350`) to get meaningful numbers. At 1 GHz the tools give up on the worst paths.
2. Look at the execute-stage path: `XReqInsnE` decode -> ALU / `IEUResultMReg`. Consider moving the accelerator request decode out of the critical path, for example by registering the decode result one stage earlier.
3. Check where the four multipliers come from, and whether they can share hardware or be pipelined.
4. Add `report_power` to the RTLA script and re-run both designs, so power can be compared.
5. Ignore RTLA hold and max-cap numbers for now. They are normally fixed in later steps.

## 8. Limits of this summary

- The violator lists are very long (about 71k lines in RTLA, 18k in DC). I grouped the RTLA endpoints by block. I could not group the DC endpoints because they are retimed register names.
- Timing, area and power come from different tools and estimation modes. Use the numbers for direction, not for sign-off.
