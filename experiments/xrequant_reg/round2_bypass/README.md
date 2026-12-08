# Skip the unused second rounding state

This patch changes one RTL transition in `xrequant_reg_lane.sv`:

```systemverilog
// After successful first rounding:
else state <= (mode_reg == 3'd4) ? ROUND2 : FINALIZE;
```

Modes 0-3 proceed directly to FINALIZE. Mode 4 keeps ROUND2 and both arithmetic
rounding stages. No arithmetic expression, instruction encoding, overflow rule,
or architectural commit rule changes. The E-stage adapter already waits for a
response handshake, so it needs no edit. Spike semantics and the C benchmark
ELF stay unchanged.

| Successful scalar or P2 response | Before | After |
|---|---:|---:|
| Modes 0-3 | 8 clocks | 7 clocks |
| Mode 4, including shift 0 | 8 clocks | 8 clocks |

These are request-acceptance to response-valid clocks at the standalone
instruction endpoint. Response backpressure, CPU integration, loads, stores,
and loop control add their own time. This saves one schedule cycle per
successful conversion instruction; the integrated benchmark must determine the
actual loop-level improvement. Scalar mode2 may still trail the software loop.

## Apply and verify

From your model project root, with the usual Wally/toolchain environment:

```bash
unzip -n "$HOME/Downloads/xreqr_round2_bypass.zip" -d .
python3 experiments/xrequant_reg/round2_bypass/apply.py --project "$PWD"
bash experiments/xrequant_reg/round2_bypass/verify.sh
```

Set `CVW_ROOT` to your existing Wally checkout if it is not already exported:

```bash
export CVW_ROOT="$HOME/Documents/ACompArc/cvw"
```

The installer validates its edit anchors before changing files. It then:

1. Preserves current benchmark reports and the benchmark ELF in
   `experiments/xrequant_reg/benchmark/before_round2_bypass/`.
2. Backs up the original lane/top-test source in this folder's `backups/`.
3. Changes only the ROUND1 next-state selection in your existing lane file.
4. Updates the existing top test's fixed eight-cycle expectation to track
   successfully committed CFG writes and expect seven/eight clocks by mode.
5. Installs a focused mode-latency/backpressure/flush test and its runner.
6. Touches the lane and Wally testbench timestamps to force a fresh core build,
   even if archive timestamps or external-source detection would retain an old
   simulator. Wally testbench contents are unchanged.

Rerunning the installer keeps existing original backups/baseline reports.
If your RTL was already manually optimized before the first install, it cannot
capture a genuine pre-optimization baseline; it says so rather than relabeling
new results as old results.

The verification script runs:

- Focused mode latency: 90 checked conversions and 81 cancellations.
- Existing complete standalone arithmetic/protocol RTL suite.
- Existing shared baremetal functional images on Wally.
- Existing 15-case mixed XTILE/XREQUANT pipeline regression on Wally.
- Existing benchmark on Wally, followed by the ordinary C/scalar/P2 comparison.
- The before/after Wally comparison using matching ELF hashes and unchanged
  retired-instruction deltas.

The first Wally run rebuilds the simulator and may take several minutes. The
later runs reuse it. Keep the already passing benchmark ELF and Spike result
files; **do not run the benchmark build command for this comparison**. No Spike
rebuild or rerun is required for a latency-only RTL change.

Expected focused-test output:

```text
PASS: mode latency: modes0-3=7 clocks, mode4=8 clocks; 90 conversion checks, 81 cancellations
```

The final comparison prints mode2/mode4 scalar/P2 cycle changes at N=1024 and
saves `experiments/xrequant_reg/benchmark/build/round2_bypass_comparison.json`.
The normal benchmark `comparison.md` continues to compare each custom version
against software. Earlier results remain in `before_round2_bypass/`.

## Coverage and validation before delivery

Local strict-warning RTL lint and the full standalone suite passed:

- 5,000 arithmetic-block vectors.
- 36,942 instruction/protocol rows; 27,848 committed responses and 24
  cancellations, covering scalar/P2 results, malformed instructions, retained
  setup, exceptions, resets, and backpressure.
- E-stage adapter: all 23 abstract pipeline-hold/redirect/fault checks.
- Focused timing test: scalar modes0-4, P2 modes2/4, mode4 shift0 and nonzero
  shifts, stable held responses, flush delays0-8, and successful reuse after
  every flush. It checks 90 conversions and 81 cancellations.
- Installer application, baseline/source preservation, idempotence, and lint
  of its generated top-test update.

The payload folder includes complete optimized RTL and top-test files for
review. The installer uses anchored edits to preserve other local file content.
The focused testbench/runner are copied from that payload into the test folder.

Actual integrated Wally runs and post-optimization performance results remain
pending on your machine. The prior integration/benchmark results established
the baseline; this package does not claim an unmeasured speedup or Fmax change.
