# CV-Wally RV64GC: Baseline vs Modified (Accelerator) Comparison

Design: `wallypipelinedcorewrapper`
Library: SAED32 RVT, tt 1.05 V 25 C
Target clock: 1.0 ns (1 GHz), config `syn_sram_rv64gc_noAtomic`
Tools: Design Compiler X-2025.06 (DC), RTL Architect U-2022.12-SP6 (RTLA)

Details of each run are in `README.md` (baseline) and `README_Modified_CVW.md` (modified).

## 1. Result in short

| | Baseline | Modified | Change |
|---|---|---|---|
| **Performance** (DC, worst path) | about 525 MHz | about 393 MHz | **-25%** |
| **Performance** (RTLA, worst path) | about 497 MHz | about 394 MHz | **-21%** |
| **Area** (DC, total) | 3.289 M um^2 | 3.367 M um^2 | **+2.4%** |
| **Area** (RTLA, total) | 3.240 M um^2 | 3.307 M um^2 | **+2.1%** |
| **Area** (logic only, DC) | 242.8 k um^2 | 320.8 k um^2 | **+32%** |
| **Area** (logic only, RTLA) | 194.0 k um^2 | 260.5 k um^2 | **+34%** |
| **Power** (DC, rough) | 200 mW | 213 mW | **+6.5%** |
| **Application finish time** (estimated, section 6) | 0.91-0.96 s | 0.16 s (first XTILE version), **0.11 s (optimized software)** | **5.8-6.1x** / **8.1-8.6x faster** |

- The frequency estimate is 1 / (1.0 ns target + worst negative slack). Both designs fail 1 GHz, so this is only a rough guide.
- Total area barely changes because about 92-94% of it is SRAM, and the SRAM is the same in both designs. The logic grows by about a third.
- The accelerator costs about **20-25% in frequency** at this target.
- Even with the lower clock, the workload runs about **5.8-6.1x faster** in real time (7.67x fewer cycles) with the first XTILE software, because the accelerator executes about 10x fewer instructions.
- With the optimized software (XTILE attention), it runs about **8.1-8.6x faster** (10.81x fewer cycles), about 1.41x faster than the first XTILE version on the same hardware.

## 2. Timing

| | DC base | DC mod | RTLA base | RTLA mod |
|---|---|---|---|---|
| Worst setup slack (ns) | -0.91 | **-1.54** | -1.01 | **-1.54** |
| Worst path length (ns) | 1.87 | 2.52 (+34%) | 2.14 | 2.57 (+20%) |
| Logic levels on worst path | 42 | 64 (+52%) | 52 | 61 (+17%) |
| TNS | -7,120 | -11,170 (+57%) | -2,530 | -3,472 (+37%) |
| Violating paths | 11,769 | 11,921 (+1%) | 5,668 | 5,560 (-2%) |
| Hold violations | 0 | 1 (-0.003 ns) | 5,004 | 5,541 (+11%) |
| Worst hold slack (ns) | 0 | -0.003 | -0.16 | -0.19 |
| Hold TNS | 0 | -0.003 | -275.6 | -373.9 (+36%) |

RTLA path groups:

| Group | Base slack | Mod slack |
|---|---|---|
| clk (reg2reg) | -1.01 ns | -1.54 ns |
| in2reg | -0.59 ns | -0.62 ns |
| reg2out | -0.40 ns | -0.57 ns |
| in2out | **+0.35 ns (pass)** | **-0.06 ns (fail, 53 paths)** |

What changed:

- **The worst path moved.**
  - Baseline: forwarding mux -> 64-bit address adder (`IEUAdrE`) -> icache LRU register.
  - Modified: execute-stage instruction register (`XReqInsnE`) -> ... -> `IEUResultMReg[63]`, with 61 levels. The accelerator request decode now sits in front of the execute result.
- **The number of violating paths stays about the same** (the caches and branch predictor still dominate). The accelerator makes the worst paths worse, rather than adding many new failing paths.
- `in2out` used to pass and now fails slightly (-0.06 ns).

### Violating endpoints by block (RTLA)

| Block | Base | Mod |
|---|---|---|
| ifu (icache, bpred, PC) | 7,248 | 8,119 (+12%) |
| lsu (dcache, address, load data) | 6,066 | 5,243 (-14%) |
| ieu | 552 | 1,118 (2.0x) |
| xrequant_reg | none | 380 (new) |
| ebu | 42 | 14 |

These counts come from the violator lists. Compare them loosely, because the tool stops optimizing paths that fail by a large margin.

## 3. Area

| | DC base | DC mod | Change | RTLA base | RTLA mod | Change |
|---|---|---|---|---|---|---|
| Total cell area (um^2) | 3,289,464 | 3,367,432 | +77,968 (+2.4%) | 3,240,156 | 3,306,665 | +66,509 (+2.1%) |
| SRAM macros (um^2) | 3,046,655 | 3,046,655 | 0 | 3,046,201 | 3,046,201 | 0 |
| Combinational area | 198,706 | 271,336 | +72,630 (+36.6%) | 148,457 | 209,812 | +61,354 (+41.3%) |
| Flip-flop area | 44,103 | 49,441 | +5,338 (+12.1%) | 45,497 | 50,652 | +5,155 (+11.3%) |
| Std-cell logic (comb + FF) | 242,808 | 320,776 | +77,968 (+32.1%) | 193,955 | 260,464 | +66,509 (+34.3%) |
| Buf/inv area | 49,961 | 55,439 | +11.0% | 54,493 | 57,014 | +4.6% |
| Leaf cells | 85,933 | 110,209 | +28.2% | 59,062 | 80,509 | +36.3% |
| Flip-flops (excl. macros) | 6,570 | 7,367 | +797 (+12.1%) | 6,572 | 7,279 | +707 (+10.8%) |
| SRAM macros (count) | 600 | 600 | 0 | 600 | 600 | 0 |
| Ports | 281 | 488 | +207 | 281 | 488 | +207 |
| Nets | 90,846 | 118,187 | +30% | 65,283 | 90,540 | +39% |
| Core utilization | 53% | 66% | | 14% | 18% | |

- **The whole increase is logic.** The logic grew by 66-78 k um^2 (+32-34%). The SRAM did not change, so the SRAM mapping from the tutorial survived the file update.
- **New multipliers.** The mod design has four `DW_mult_tc` blocks (about 50.5 k um^2 in DC and 58.5 k um^2 in RTLA, estimated before mapping). The baseline had none. They account for about **65% (DC) to 88% (RTLA) of the added logic area**. They are most likely the accelerator's multipliers (not verified).
- About 700-800 new flip-flops (+11-12%).

## 4. Power (DC only)

| | Base | Mod | Change |
|---|---|---|---|
| Total | 200 mW | 213 mW | +6.5% |
| Internal | 156 mW | 162 mW | +3.8% |
| Switching | 11.1 mW | 9.7 mW | -12.6% |
| Leakage | 33.2 mW | 41.2 mW | **+24%** |

- Leakage grows with the extra logic. The total is dominated by the SRAM internal power, so the total changes by only about 6%.
- Switching power is lower, but no switching activity is annotated in either run, so the tool guesses the activity. The likely reason is the estimation method, not a real saving. **Do not read this as a real saving.**
- There is no RTLA power report for either design yet.

## 5. Design rule violations

| | DC base | DC mod | RTLA base | RTLA mod |
|---|---|---|---|---|
| Max-capacitance | 531 | 274 | 8,886 | 8,385 |
| Max-transition | 246 | 33 | 0 | 0 |
| Max-fanout | 1 | 0 | n/a | n/a |

These are not meaningful signals at this stage. They depend on how the tool buffered each run.

## 6. Application execution time (simulation results + estimated max clock)

Simulation results at the same clock, from Spike and Wally:

| Configuration | Spike `minstret` | Wally `minstret` | Wally `mcycle` | Wally CPI |
| --- | ---: | ---: | ---: | ---: |
| Scalar C | 461,088,136 | 461,088,136 | 478,415,233 | 1.038 |
| XTILE + XREQUANT, scalar attention | 45,101,782 | 45,301,324 | 62,380,071 | 1.377 |
| XTILE + XREQUANT, XTILE attention (optimized software) | 26,645,830 | 26,956,444 | 44,259,503 | 1.642 |

Execution time = cycles x clock period. The clock period is the 1.0 ns target plus the worst negative slack from the synthesis reports (see section 2). Assumptions: the scalar run uses the baseline core, and both XTILE runs use the modded core, each at its own estimated max clock. The optimized software changes only the program, so the hardware and its clock are the same as in the second XTILE run.

| | Scalar C (baseline core) | XTILE + XREQUANT, scalar attention (modded core) | XTILE + XREQUANT, XTILE attention (modded core) |
|---|---|---|---|
| Cycles (`mcycle`) | 478,415,233 | 62,380,071 | **44,259,503** |
| Max clock, DC | about 525 MHz (1.906 ns) | about 393 MHz (2.543 ns) | about 393 MHz (2.543 ns) |
| **Finish time, DC** | **0.912 s** | **0.159 s** | **0.113 s** |
| Max clock, RTLA | about 498 MHz (2.01 ns) | about 394 MHz (2.54 ns) | about 394 MHz (2.54 ns) |
| **Finish time, RTLA** | **0.962 s** | **0.158 s** | **0.112 s** |
| **Speedup vs scalar (real time)** | 1x | 5.75x (DC), 6.07x (RTLA) | **8.10x (DC), 8.55x (RTLA)** |
| Speedup vs scalar (same clock, cycles) | 1x | 7.67x | 10.81x |

- **Same-clock speedup:** 478.4 M / 44.3 M cycles = **10.81x** for the optimized software. The lower clock of the modded core costs about 20-25% of this, which gives the 8.1-8.6x real-time speedup.
- **Optimized software vs the first XTILE version:** 29% fewer cycles (62.4 M to 44.3 M), so 1.41x faster on the same hardware. The instruction count dropped 40.5% (45.3 M to 27.0 M).
- **At an ideal 1 GHz** the times would be 0.478 s (scalar), 0.062 s (XTILE, scalar attention) and 0.044 s (XTILE, XTILE attention). Neither core reaches 1 GHz.
- **Why it is faster:** the accelerator runs execute far fewer instructions (27.0 M against 461 M for the optimized version, about 17x fewer). Their CPI is higher (1.642 against 1.038), but each instruction does much more work. CPI alone is not a good speed measure here.
- **Break-even clock:** the optimized modded core could run at about 9% of the scalar clock (about 49 MHz) and still tie with scalar. It is estimated at about 393 MHz.
- **Alternative assumption:** if the scalar program also ran on the modded core, it would be limited to the same clock (about 393 MHz). Scalar would then take about 1.22 s, and the speedup would equal the cycle ratio, 10.81x.
- **Instruction count check:** Wally `minstret` for the first XTILE run (45,301,324) is about 0.4% higher than Spike (45,101,782). The scalar run matches exactly. This may be worth a look, in case the accelerator run does some extra work.
- **Missing Spike reference:** there is no Spike `minstret` for the XTILE attention run, so its instruction count could not be checked. Confirm that its output matches the scalar result before you rely on this result.
- **Reliability:** the max clocks come from synthesis runs that fail 1 GHz by a wide margin, and they are pre-layout (ideal clock, estimated wires). Real max clocks after place and route will probably be lower. A re-run at a relaxed clock would give better numbers. The ratio between the two designs should stay similar.

## 7. Caveats

1. **Both designs fail 1 GHz by 0.9-1.5 ns.** When a tool cannot meet timing, it stops trying on the worst paths, so small design changes can make large random differences. The directions here (slower, bigger logic) agree between both tools, so I trust the direction. I trust the exact percentages less. A re-run of both designs at a relaxed clock would confirm them.
2. **The accelerator array may not be fully included.** The port count rose by 207, which shows an accelerator interface at the wrapper boundary. `xrequant_reg` and the `xtile` run-state register are inside the synthesized design. If the main `xtile` array is outside the wrapper, its area, timing and power are missing from these numbers. Please confirm.
3. **The two sets of reports have different timestamps and hosts.** The modified reports were created on `ws23` and dated Dec 9 10:30 / 11:11. The baseline came from `ws24` (18:44 / 20:26). The tool versions, clock, library and SRAM macro count match, which supports a fair comparison, but please confirm the modified reports came from the intended run.
4. **Power is a rough estimate.** It has no switching activity, and it only exists for DC.
5. **Estimated areas** (the `DW_mult_tc` values) are before technology mapping.

## 8. Suggested next steps

1. **Re-run both designs at a relaxed clock** (for example `FREQ=400`, 2.5 ns) so the comparison is not distorted by failing paths.
2. **Confirm where the `xtile` array is instantiated.** If it is outside, decide whether to include it in the synthesized block.
3. **Fix the critical path.** The accelerator request decode (`XReqInsnE`) is on the worst path. Try registering the decode result one stage earlier, or move it off the execute-stage result path.
4. **Look at the four multipliers.** Check whether they can share hardware or be pipelined, since they are most of the area increase.
5. **Add `report_power` to the RTLA script** and re-run both designs. Use a switching-activity (SAIF) file from a simulation that actually exercises the accelerator, for a more realistic power number.
6. Ignore RTLA hold and max-cap numbers for now. They are normally fixed in later steps.
