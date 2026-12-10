# CV-Wally RV64GC: Synthesis Comparison

Design: `wallypipelinedcorewrapper` (CV-Wally, RV64GC)
Library: SAED32 RVT, tt 1.05 V 25 C
Target clock: 1.0 ns (1 GHz)
Run date: 2026-12-09

Two runs are compared:

- **Design Compiler (DC)**: version X-2025.06, report folder `SynthReport`
- **RTL Architect (RTLA)**: version U-2022.12-SP6, report folder `RTLArchitectReport`

The two tools use different timing engines. RTLA uses estimated delays, ideal clocks and physical awareness. DC uses a plain synthesis timing model. Compare the numbers loosely.

## 1. PPA summary

| | Design Compiler | RTL Architect |
|---|---|---|
| **Performance** | Worst path about 1.9 ns, about **525 MHz** | Worst path about 2.0 ns, about **500 MHz** |
| **Power** | About **200 mW** (rough estimate) | Not reported |
| **Area** | **3.29 M um^2** | **3.24 M um^2** |

Verdict: the design **does not meet 1 GHz** in either run. It reaches about half the target speed. At a relaxed clock of about 2.0 to 2.2 ns it would probably be close, but this needs a re-run to confirm.

## 2. Timing

| | Design Compiler | RTL Architect |
|---|---|---|
| Worst setup slack | -0.91 ns | -1.01 ns |
| Total negative slack (TNS) | -7,120 | -2,530 |
| Violating paths | 11,769 | 5,668 |
| Worst path length | 1.87 ns | 1.96 ns |
| Logic levels on worst path | 42 | 52 |
| Hold violations | 0 (hold fixing is off) | 5,004 (worst -0.16 ns, TNS -276) |

RTLA also reports other path groups:

- in2reg: slack -0.59 ns
- reg2out: slack -0.40 ns
- in2out: slack +0.35 ns (passes)

### Critical paths

- **DC:** instruction-hit address (`IHAdrM`) -> load-data path -> `ReadDataW`.
- **RTLA:** execute-stage register (`RdM`) -> forwarding mux -> 64-bit address adder (`IEUAdrE[34]`) -> icache LRU register.
- **RTLA violating endpoints by block:** dcache about 5,700, icache about 5,600, branch predictor about 1,270.

The cache and address path is the common bottleneck.

## 3. Area

| | Design Compiler | RTL Architect |
|---|---|---|
| Total cell area (um^2) | 3,289,464 | 3,240,156 |
| SRAM macros (600 x `SRAM1RW64x8`) | 3,046,655 | 3,046,201 |
| Combinational area | 198,706 | 148,457 |
| Flip-flop area | 44,103 | 45,497 |
| Std-cell logic (combinational + flops) | about 242,800 | about 194,000 |
| Leaf cells | 85,933 | 59,062 |
| Flip-flops | 6,570 | 6,572 |
| Core utilization | 53% | 14% |
| Total net length | 5.1 M | 8.7 M |

- About 94% of the area is SRAM, and it is the same in both runs. Cache size sets the area.
- RTLA logic is about 20% smaller than DC logic, and it has about 31% fewer cells.
- RTLA's floorplan is sparse (14% utilization), and its net length is about 70% longer. This probably adds wire delay. Not confirmed. Check that both runs use the same floorplan size.

## 4. Power (DC only)

| Item | Value |
|---|---|
| Total | about 200 mW |
| Internal | 156 mW |
| Switching | 11 mW |
| Leakage | 33 mW |

- This is a low-effort estimate (`-analysis_effort low`). The tool warned that switching activity is not annotated, so treat the numbers as rough.
- RTLA has no power number. The RTLA zip has no power report. RTLA can report power with `report_power`; it was probably not run or not included.

## 5. Design rule violations

| | Design Compiler | RTL Architect |
|---|---|---|
| Max-capacitance | 531 nets | 8,886 nets |
| Max-transition | 246 | 0 |
| Max-fanout | 1 | not reported |

RTLA's max-cap and hold violations are normally fixed later in the flow (buffering, CTS, P&R). The clocks are still ideal here.

## 6. Other notes

- `check_design` (DC) gives 69 unconnected-port warnings, mainly `MTIME_CLINT[63:0]` and the interrupt inputs (`MTimerInt`, `MExtInt`, `SExtInt`, `MSwInt`). This is expected when the CLINT and interrupt sources are outside the wrapper. It is not an error.
- DC compile time: about 1,010 s (about 17 minutes).

## 7. Suggested next steps

1. Relax the clock to about 2.0 to 2.2 ns and re-run both flows.
2. Look at the forwarding -> address adder -> cache path. It is the common cause in both runs.
3. Check which cache and branch predictor sizes you need. They set the area and most violating endpoints.
4. Run `report_power` in RTLA with switching activity (for example SAIF from simulation) so power can be compared properly.
5. Ignore RTLA's hold and max-cap numbers for now. They are normally fixed in later steps.

## 8. Limits of this summary

- The violator lists are very long (about 70k lines in RTLA, about 19k in DC). I grouped RTLA endpoints by block. I could not group the DC endpoints because they are retimed register names (`clk_r_REG...`).
- Timing, area and power come from different tools and estimation modes. Use the numbers for direction, not for sign-off.
