# XREQUANT register: two-cycle E multiplication

This patch starts from the passing combinational E design. It changes the CPU
arithmetic path to **two E cycles for modes 1–4**, including all rounding and
finalization. Mode 0, CFG and SET_ZP keep their single E cycle. Illegal encodings
or invalid configuration/parameters also report their fault without multiplying.
P2 still computes both lanes in parallel. The instruction encodings, arithmetic,
trap causes, Spike implementation, and benchmark ELF stay the same.

## Install and verify

Extract this ZIP into the project root. It initially adds files only under
`experiments/xrequant_reg/mul2/`. Then run:

```bash
cd "$HOME/Documents/ACompArc/model/project"
export CVW_ROOT="$HOME/Documents/ACompArc/cvw"
python3 experiments/xrequant_reg/mul2/apply.py --project "$PWD" --cvw "$CVW_ROOT"
bash experiments/xrequant_reg/mul2/verify.sh
```

The installer preserves current benchmark reports and the ELF under
`experiments/xrequant_reg/benchmark/before_mul2/`, and preserves replaced sources
under `experiments/xrequant_reg/mul2/backups/`. Reapplying keeps those originals.
It checks that the existing Wally hazard logic uses `XReqBusyE` for E stalls and
false-BTB protection. It touches the Wally testbench timestamp to trigger a fresh
build; it makes no content changes to the Wally tree.

The existing passing ELF and Spike reports are required for an RTL-only comparison.
Do not rebuild the benchmark or rerun Spike during this comparison. `verify.sh`
runs the standalone RTL tests, new two-cycle tests, both Wally functional images,
the Wally pipeline regression, and the Wally benchmark. It then checks results and
instruction counts against Spike and compares the old and new Wally cycles.

To run the new RTL tests alone:

```bash
bash src/hw/tb/xrequant_reg/run_mul2_test.sh
```

The earlier `run_comb_execute_test.sh` tests the former zero-busy CPU adapter.
Use `run_mul2_test.sh` for this adapter instead.

## Cycle boundary

| E cycle | Multiplying modes 1–4 | Mode 0 |
|---|---|---|
| First | Validate, prepare operands, calculate two partials per lane; assert busy | Prepare, shift/round, check INT32 result; no busy |
| First ending edge | Capture partials and forwarded mode/shift/output zero point; E stays held, M receives a bubble | CPU captures result/fault in its E/M registers |
| Second | Combine registered partials, round, add output zero point and saturate/check; release busy | Already left E |
| Second ending edge | CPU captures result/fault in its E/M registers | — |

When another pipeline stall holds the second cycle, the saved partials and
configuration remain stable. The unit advances only when E and M can advance.
An older M stall blocks initial issue. Trap, return, fence redirects and reset
discard unfinished work. Architectural CFG/ZP writes and precise faults retain
the existing M-stage handling; computation remains in E.

## Multiplication split

For signed 64-bit operands A and B:

```
B = signed(B[63:32]) * 2^32 + unsigned(B[31:0])
low  = A * unsigned(B[31:0])    // stored in 97 signed bits
high = A * signed(B[63:32])     // stored in 96 signed bits
product = sign_extend_128(low) + (sign_extend_128(high) << 32)
```

The first cycle performs the shorter partial multiplications in parallel. The
second cycle reconstructs the exact signed 128-bit product. It does not perform
a full 64×64 multiplication and simply delay its result. Keeping all product
bits preserves the existing signed-64 product overflow check before rounding.

## Files in the active CPU path

All RTL paths below are relative to `src/hw/xrequant_reg/`.

| File | Role |
|---|---|
| `xrequant_reg_execute.sv` | Wally adapter, partial-product registers, busy control, setup forwarding and M metadata |
| `xrequant_reg_front.sv` | Decode, parameter validation and operand preparation |
| `xrequant_reg_decode.sv` | Instruction encoding decode |
| `xrequant_reg_validate.sv` | Mode, shift, multiplier and zero-point rules |
| `xrequant_reg_prepare.sv` | Input interpretation and mode 3 zero-point subtraction |
| `xrequant_reg_mul_partials.sv` | First-cycle partial multiplications |
| `xrequant_reg_mul_merge.sv` | Second-cycle exact product reconstruction |
| `xrequant_reg_finish.sv` | Shared rounding/finalization wiring and packed fault handling |
| `xrequant_reg_round_first.sv` | First round and product/addition overflow checks |
| `xrequant_reg_round_second.sv` | Mode 4 second round |
| `xrequant_reg_finalize.sv` | Output zero point, INT8 saturation or INT32 check |
| `xrequant_reg_cfg.sv` | Retained configuration and zero-point registers |

`xrequant_reg_comb.sv` now shares front/finish but retains full combinational
multiplication as a reference. `xrequant_reg_top.sv` remains its independent
single-cycle request/response endpoint for protocol regression; Wally does not
instantiate it. `xrequant_reg_lane.sv` and `xrequant_reg_multiply.sv` remain legacy
or reference blocks. Their standalone timing does not describe the active CPU
adapter. No extra rounding stage is inserted between the second E cycle and M.

## Expected benchmark effect

Assuming one extra stall per multiplying instruction, and otherwise unchanged
execution, for N=1024 including setup:

| Mode | Backend | Current measured cycles | Estimated two-cycle cycles |
|---|---|---:|---:|
| 2 | Scalar | 7190 | 8214 |
| 2 | P2 | 3614 | 4126 |
| 4 | Scalar | 7190 | 8214 |
| 4 | P2 | 3614 | 4126 |

These are predictions, not Wally measurements. Retired instruction counts should
remain unchanged. `benchmark/build/mul2_comparison.json` records actual changes
after running the verifier on the integrated core.

The purpose of the extra cycle is to introduce a timing boundary inside the
arithmetic path. Synthesis and timing analysis are still required to establish
whether either cycle meets the target clock and whether a higher clock improves
total runtime. The second cycle still contains merging plus rounding and
finalization. Verilator cycle counts cannot establish maximum clock frequency.

## Validation included

See `VALIDATION.json` for the tested scope. Local strict lint, exact multiplication,
independent Python-golden arithmetic/protocol vectors, and directed CPU-adapter
tests pass. The full integrated Wally runs are performed by `verify.sh` on your
machine. No integrated Wally benchmark result or synthesis result is claimed here.
