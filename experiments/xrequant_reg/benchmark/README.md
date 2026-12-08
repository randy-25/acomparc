# Register-XREQUANT: C / scalar / P2 benchmark

This standalone shared-scale INT32-to-INT8 microbenchmark compares an optimized
pure-C implementation with the integrated register scalar and P2 instructions.
It changes no existing C inference code, hardware, Spike, or testbench files.
It uses the existing passing baremetal runner helpers and the XTILE compact
writeback monitor already present in the supplied Wally testbench snapshot.

## Run

Extract the package from the project root:

```bash
cd "$HOME/Documents/ACompArc/model/project"
unzip -n "$HOME/Downloads/xreqr_benchmark.zip" -d .
export SPIKE_XREQR="$HOME/Documents/ACompArc/spike-xreqr-install/bin/spike"
export CVW_ROOT="$HOME/Documents/ACompArc/cvw"
python3 experiments/xrequant_reg/benchmark/run.py build
python3 experiments/xrequant_reg/benchmark/run.py spike
python3 experiments/xrequant_reg/benchmark/run.py wally
python3 experiments/xrequant_reg/benchmark/run.py compare
```

Use the same sourced toolchain/Wally environment as the passing functional
tests. A Wally run may take several minutes. The default per-command timeout is
1800 seconds; `--timeout 3600` overrides it. Interrupting or timing out the runner
terminates its launched simulator/build child processes.

The build records compiler version, exact flags/commands, ELF SHA256, and marker
addresses. All benchmark C files use `-O2`, RV64IMC/Zicsr/Zifencei, no LTO,
freestanding code, and a reserved s11 for final result transport. There is no
floating-point/vector dependency. Standard instructions and `.insn` custom
wrappers are sufficient; custom assembler mnemonic registration is unnecessary.

Expected execution confirmations:

```text
PASS: spike, all outputs/guards and 147 timing records verified
PASS: wally, all outputs/guards and 147 timing records verified
```

`compare` prints the N=1024 instruction/cycle results for both modes and all
three backends. It writes the full size sweep and speedups to `build/`.

## Workload and correctness

| Property | Value |
|---|---|
| Modes | 2 and 4, the modes supported by P2 |
| Sizes | 0, 1, 2, 3, 16, 64, 257, 1024 elements |
| Backend 0 | Pure C, valid-input fast arithmetic path |
| Backend 1 | Scalar custom instruction for every element |
| Backend 2 | P2 for each pair, scalar instruction for an odd tail |
| Repetition | One verified warmup, then three measured/verified samples per group |
| Fixed overhead | Three separately reported empty-function timing samples |
| Total timing records | 147 = 2 modes × 8 sizes × 3 backends × 3 samples + 3 empty samples |
| Input/output | 64-byte-aligned INT32 input; compact INT8 output with eight-byte guards on each side |
| Reference | Offline Python integer arithmetic using quotient/remainder rounding |

The synthetic fixture has 1024 deterministic inputs, including positive and
negative small values, INT32 extremes, saturation cases, and seeded random
values. The same input, output buffer, parameters, and prefix lengths are used
by all backends. Guards detect incorrect tail stores, including an accidental
word store in place of P2's halfword store. Correctness/guard checks happen
after every warmup and timed call, outside the timed interval.

| Mode | Multiplier | Shift | zin | zout |
|---|---:|---:|---:|---:|
| 2 | 641059315 | 37 | 0 | -5 |
| 4 | 1073741824 | 7 | 0 | -5 |

Mode 4 performs both rounding stages in one scalar/P2 instruction. Python's
reference explicitly performs the two rounds. Every product/rounding offset is
proven to fit INT64 during fixture generation. The C baseline therefore uses
the valid-input fast path; it does not add per-element overflow or parameter
checks. Trapping semantics were covered by the earlier functional tests.

P2 uses aligned `ld`, one P2 instruction, and `sh` per pair. Scalar uses normal
INT32 loads, scalar conversion, and INT8 stores. These are examples for later
C integration; the previous DMA API and its buffer layout are not modified.

## Precisely what is measured

An assembly wrapper prepares pointers/arguments and saves registers before
the timer boundary, then executes:

```asm
csrr s0, mcycle
csrr s1, minstret
jalr ra, t0, 0        # selected C/scalar/P2 kernel
csrr s2, minstret
csrr s3, mcycle
```

The raw cycle delta is `s3-s0`; the retired-instruction delta is `s2-s1`.
Recording these deltas and restoring the wrapper's registers happen afterward.
The interval includes the selected kernel's call/return, prologue/epilogue,
parameter loads, loop control, input loads and output stores. Every custom
kernel invocation includes CFG and SET_ZP once before its loop. Each multiplier
is passed through a CPU register. There is no DMA.

The cycle interval also brackets the two minstret reads. The empty function
uses the identical wrapper to expose timer/call overhead. All results remain
raw: the report does not silently subtract that overhead. N=0 shows each entry
point's fixed overhead, including custom configuration; it is not an isolated
latency measurement of CFG/SET_ZP. Per-element rates and speedups omit N=0.

One warmup per group prepares the code/data path, followed by the three samples.
Cycles are reported as minimum, median, and maximum; the comparison uses the
median. No cold-cache or whole-model speedup is claimed. The endpoint is
CPU-visible completion; later dirty-cache writeback to RAM is a separate cost.
Output reset and verification, measurement recording, and transport are outside
the timer interval. These are single-core, interrupt-disabled baremetal runs.

## How results are collected

The identical ELF runs on both engines. Startup enables mcycle/minstret counting
and initializes machine trap handling. Any unexpected trap fails the test.

Spike writes the result signature using its existing HTIF
`+signature=<path> +signature-granularity=8` support. Its cycle counter is a
functional-model quantity: the comparison uses Spike for instruction count.
Only Wally's mcycle deltas are reported as hardware execution cycles.

After all timed work and checks, the ELF emits its stored signature through
ordinary register writebacks. The existing `+XTILE_COMPACT_TRACE=<path>` monitor
captures that short packet. This requires no full waveform or new simulator
compile-time options. Transport happens after timing and cannot inflate the
recorded kernel deltas. The runner requires Wally's actual self-check PASS,
then validates the packet's framing, length, metadata, verified flag and canary.
Stalled/flushed writebacks do not become packet words.

The build preflights full-disassembly marker headings to prevent the earlier
aliased-label problem. There are no expected traps in this benchmark, so the
same-PC watchdog workaround from the functional suite is unnecessary here.

The supplied Wally snapshot contains `XTILE_COMPACT_TRACE_V1`. If the runner
cannot find that existing support, it stops before launching simulation and
identifies the required file. There is no automatic testbench/RTL patching.

## Read the reports

| File under `build/` | Contents |
|---|---|
| `spike_results.csv` | Instructions per mode/size/backend, including empty call |
| `wally_results.csv` | Instructions; cycles min/median/max; cycles per element |
| `comparison.md` | Size-sweep instruction reductions and Wally cycle speedups |
| `comparison.csv` / `.json` | Baseline/custom counts, raw cycles, and ratios |
| `spike_results.json` / `wally_results.json` | All raw samples plus group summaries and ELF hash |
| `build_manifest.json` | Compiler, flags, ELF hash, result marker addresses |
| `manifest.json` / `oracle.json` | Workload metadata, inputs, and golden outputs |
| `spike.log` / `wally.log` | Actual engine output |
| `spike.signature` / `wally_compact.trace` | Raw result transports |

Instruction reduction = C instructions / custom instructions.
Cycle speedup = C median Wally cycles / custom median Wally cycles.
A ratio greater than one means improvement. No minimum benefit is assumed.

The comparison requires the same ELF hash and matching retired-instruction
deltas across the two engines. A discrepancy stops comparison so it can be
investigated before drawing performance conclusions. Rebuilding invalidates
old reports; rerunning an engine removes its old success report first.

On a mismatch, Wally's five-word self-check record gives status 2, zero-based
timing-row index, failing byte address, expected byte, and actual byte. An
unexpected trap uses row `0x7fff`, address=mepc, expected=0, actual=mcause.
Inspect the engine log and `manifest.json` for the corresponding row. Warmup
failures use the next timing row's index.

## Validation before delivery

Strict C compilation and baremetal RV64 ELF linking passed locally using
Clang/Zig. Native C with UBSan matched the independent oracle for all 16
mode/size groups. The complete ELF passed a local RISC-V emulation harness,
with actual XREQUANT scalar/P2 handler bodies through the existing UBSan CPU
adapter: 16,672 custom instructions, no traps, and all 147 result rows verified.
Its emitted packet matched the stored signature exactly.

The result decoder passed signature/compact-trace tests, including filtered
stalled/flushed writebacks and rejected malformed payloads. Injected wrong
scalar/P2 results and a too-wide packed output store were caught. The existing
Wally label extractor found all required markers.

Those local counters use a synthetic instruction-counter adapter and are not
performance results. No local emulation timings are included in this package.
Actual installed Spike and integrated Wally benchmark runs remain pending.
The user's earlier arithmetic and 15-case pipeline suites already passed both.
