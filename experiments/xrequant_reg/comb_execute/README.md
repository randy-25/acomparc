# Combinational register-XREQUANT execution in Wally E

This update removes arithmetic sequencing from the active CPU path. Preparation,
multiplication, rounding, zero-point addition, saturation, and error checks are
connected as combinational modules. The result uses Wally's existing E-to-M
result register. Mode4 still performs both rounding operations, without an
extra arithmetic clock state.

The wrapper no longer sends CPU conversions through the standalone endpoint's
request/response FSM. It asserts no arithmetic busy stall. Retained setup and
fault metadata remain registered, with setup changes committed only when the
matching M-stage instruction completes successfully.

## Install and verify

Run in the same project and sourced Wally/toolchain environment as before:

```bash
cd "$HOME/Documents/ACompArc/model/project"
unzip -n "$HOME/Downloads/xreqr_comb_execute.zip" -d .
export CVW_ROOT="$HOME/Documents/ACompArc/cvw"
python3 experiments/xrequant_reg/comb_execute/apply.py --project "$PWD"
bash experiments/xrequant_reg/comb_execute/verify.sh
```

Keep the current passing benchmark ELF and Spike result files. Do not rebuild
the C benchmark for this RTL-only comparison. Instruction encodings, arithmetic
semantics, and C code are unchanged, so the existing Spike reference remains
valid. The verification requires matching ELF hashes and instruction deltas.

The installer preserves current reports/ELF in
`experiments/xrequant_reg/benchmark/before_comb_execute/`. That new archive has
its own Git ignore file to avoid accidentally committing generated binaries.
Original replaced source goes in this folder's ignored `backups/` directory.
Repeated installation keeps the original baseline/backups.

It installs three hardware files:

| File | Role |
|---|---|
| `xrequant_reg_comb.sv` | New pure combinational evaluation of all five modes and P2 |
| `xrequant_reg_execute.sv` | Direct E result, pending M setup forwarding, M fault/setup metadata |
| `xrequant_reg_top.sv` | Registered standalone endpoint using the same combinational evaluator |

Existing arithmetic primitive modules remain in use. The old lane FSM file is
retained as an unused reference; the active endpoint and Wally adapter do not
instantiate it. No controller, datapath, hazard, trap, or core interface edits
are required. The existing custom RTL wildcard includes the new module.

The installer replaces latency tests, adds direct E integration tests, and
touches Wally's testbench timestamp to force a fresh simulator build. Testbench
contents are unchanged. The first Wally verification may therefore take several
minutes to rebuild; subsequent runs reuse that binary.

Verification runs the complete standalone RTL suite, new E/M tests, both shared
baremetal functional images on Wally, the mixed XTILE/XREQUANT pipeline test,
and the existing C/scalar/P2 benchmark. It then produces both the normal
software/custom comparison and the before/after RTL comparison. No confirmation
or source upload is needed for these steps.

## Pipeline behavior

E evaluates current forwarded register operands and configuration. A CFG or
SET_ZP waiting in the older M slot is forwarded into E, including its valid
flag. Therefore back-to-back setup/conversion instructions need no internal
setup stall. The pending value is speculative until M commits; a trap cancels
the write, and younger E computation has no architectural side effects.

| Event | Behavior |
|---|---|
| Ordinary scalar/P2 | Combinational E result; existing M result register captures it when E advances |
| E held by another core stall | Result follows current forwarded operands; no internal request snapshot is taken |
| M setup held | Forward pending setup to held E; no retained-state update until M completes |
| M completes while E is held | Commit current M setup; next M slot is a bubble |
| Older trap/return/CSR redirect | Suppress younger E metadata capture and pending setup effects as appropriate |
| Conversion error | Capture cause2/25 with the E-to-M slot; hold M fault until trap entry |
| Faulting CFG | Do not forward or commit rejected setup |
| Reset | Clear retained setup validity and M metadata |

No `FlushM` gate is added to setup commit. It can mean a bubble in the following
M slot while the current older M instruction still must complete. Fault outputs
depend on registered M metadata, so TrapM does not erase a fault combinationally.
The core's existing PC/instruction registers still supply precise mepc/mtval.

This changes the operand contract from the old multicycle adapter: operands
are sampled at the actual E-to-M advancement edge, as with ordinary combinational
ALU execution. The old unit-specific test that changed operands after request
acceptance and expected a frozen result is superseded by the new live-E/M-capture
tests. Ordinary Wally forwarding/load-use controls remain responsible for
operand availability.

## Latency versus clock timing

The CPU arithmetic occupies one normal E-stage opportunity when operands are
ready. This does not make a whole RISC-V instruction or loop complete in one
cycle: fetch/decode, loads/stores, hazards, M/W progression and branch behavior
still exist.

For component testing, the standalone endpoint captures inputs at request
acceptance and registers its response on the next clock. Its successful
response latency is now one clock for every mode; setup still waits for the
response handshake before committing. Wally uses the evaluator directly, not
this test endpoint, so it avoids that extra request/response scheduling.

**Clock-frequency closure has not been established.** A path containing a wide
multiply, rounding additions/shifts, and finalization can be long, especially
for mode4. Verilator verifies logic and cycle scheduling, not physical delay.
Any measured cycle speedup assumes the configured clock period is feasible.
Synthesis/static timing analysis must check the target clock before making a
hardware elapsed-time claim. Across designs with different feasible frequencies:

`elapsed-time speedup = (old cycles / new cycles) * (new frequency / old frequency)`.

If the full path misses timing, the next implementation should split arithmetic
at timing-driven register boundaries, retaining short control rather than one
FSM clock for every module.

## Reports and tests

The final comparison writes:

`experiments/xrequant_reg/benchmark/build/comb_execute_comparison.json`

It prints scalar/P2 before/after cycles at N=1024 for modes2/4. The normal
benchmark report still compares C against the new custom paths. Modes0/1/3
arithmetic and hazards are covered by RTL tests; their software-loop performance
has not yet been benchmarked by the existing mode2/4 workload.

Local validation before delivery:

- Strict-warning lint and 5,000 arithmetic-block vectors passed.
- Standalone instruction endpoint passed 36,942 protocol rows, including 27,848
  checked/committed responses and 24 reset/flush cancellations.
- Direct E/M evaluation passed 27,848 operations from that reference stream,
  with registered faults, stalls and retained setup checked through pipeline
  slot transitions. Endpoint-only cancelled requests have no effect in this
  reference replay; direct E cancellation is tested separately.
- 38 directed E/M result/fault checks passed, covering setup/validity forwarding,
  held stages, bubbles, live E operands, M capture, trap/return/fence priority,
  illegal setup, arithmetic fault, x0, packed results and recovery.
- One-clock endpoint timing/backpressure checks passed for all modes and P2:
  36 conversions and 27 cancellations, including flush before response and
  while holding a response.
- Installer source/report backup and idempotence checks passed.

Actual integrated Wally retesting, post-change benchmark results, synthesis,
area and Fmax remain pending. The package contains no invented performance
numbers. The prior passing CPU/Spike suites and measured 7/8-clock design
provide the baseline preserved by installation.
