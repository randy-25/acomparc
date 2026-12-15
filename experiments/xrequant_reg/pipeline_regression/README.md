# XTile and XRequant pipeline regression

This test exercises instruction ordering, branch suppression, older exceptions and recovery. It reuses the [bare-metal runner](../baremetal/run.py).

## Run

Use the [project toolchain](../../../tests/sw/full/README.md#first-time-installation) and run from the repository root. Adjust the paths for your installation.

```bash
python3 experiments/xrequant_reg/pipeline_regression/run.py build
export SPIKE_XREQR="$HOME/Documents/ACompArc/spike-xreqr-install/bin/spike"
python3 experiments/xrequant_reg/pipeline_regression/run.py spike
export CVW_ROOT="$HOME/Documents/ACompArc/cvw"
python3 experiments/xrequant_reg/pipeline_regression/run.py wally
```

Expected execution results:

```text
PASS: spike, pipeline regression (15 cases)
PASS: wally, pipeline regression (15 cases)
```

The identical `build/test_xreqr_pipeline.elf` runs on both engines. The build checks full objdump headings for distinct `tohost`, `begin_signature`, `selfcheck_record`, and `sig_end_canary` markers before simulation. Wally success requires its actual self-check success message; a zero launcher status alone is insufficient. No RTL rebuild is needed solely for these new program files.

## What it checks

| Case | Sequence / expected behavior |
|---|---|
| 1 | XTILE CFG immediately followed by XREQUANT scalar; scalar result 3 |
| 2 | XTILE SET_AB immediately followed by scalar; result 3 |
| 3 | XTILE SET_C immediately followed by scalar; result 3 |
| 4 | XTILE SET_ZP immediately followed by scalar; result 3 |
| 5 | XTILE RUN immediately followed by scalar; resume with result 3 |
| 6 | Read XTILE output: `(7-2) * (-4-(-1)) = -15` |
| 7 | Taken branch skips CFG; retained mode2/shift3 still yields 3 |
| 8 | Taken branch skips SET_ZP; retained output zero point remains -5 |
| 9 | Taken branch skips overflowing scalar; no trap or destination write |
| 10 | Taken branch skips P2 with overflowing lane1; no trap or destination write |
| 11 | Older ECALL followed by younger CFG; skipped CFG must not change state |
| 12 | Older ECALL followed by younger SET_ZP; skipped SET_ZP must not change state |
| 13 | Older ECALL followed by younger scalar; destination sentinel remains |
| 14 | Older ECALL followed by younger P2; destination sentinel remains |
| 15 | Recovery after exceptions: mode4 P2 completes and returns `0xff01` |

Cases 1-4 check the scalar result immediately; cases 5-6 collectively verify that all four older XTILE setup instructions took effect. Nonzero XTILE zero points ensure that simply retaining reset zeros would produce a wrong output.

The critical instruction pairs share a 64-byte instruction-cache line and have no padding between them. This targets the interaction where an older M-stage XTILE setup must complete while a younger E-stage XREQUANT stalls. An E-stage stall may insert a bubble into the next M slot; that bubble must not suppress the current older setup instruction's commit.

Each branch is trained not taken seven times and then taken over the custom instruction. This encourages a speculative path, but the program cannot force a particular branch predictor to mispredict. A passing ELF checks architectural side effects; it does not prove that a specific internal flush signal toggled.

Each ECALL is immediately followed by the younger custom instruction. The trap handler checks machine ECALL cause 11, exact `mepc`, and zero `mtval`, then resumes after both instructions. The four ECALL sites must produce exactly four traps. The handler reports every other trap as a failure. These cases check older-trap priority and suppression of younger effects; they do not guarantee that the custom unit had already accepted a request before the trap.

## Memory scope

A, BT, and C are initialized by the ELF loader on separate 64-byte cache lines, matching the supplied rv64gc configuration. The CPU never reads or stores C before XTILE RUN completes. The result record occupies another line.

This is a controlled cold-output DMA test. It does not establish cache coherence for dirty or previously cached XTILE buffers, virtual-memory permissions, asynchronous interrupts, all possible pipeline timing, or performance/PPA. Those require separate experiments.

## Debugging

Logs and engine result JSON files are in this folder's `build/`. On a failure, Wally prints the five `selfcheck_record` words:

| Word | Value |
|---|---|
| 0 | Status: 0 unfinished, 1 pass, 2 mismatch |
| 1 | Case number from the table above |
| 2 | Address of that case's label |
| 3 | Expected value for the failed comparison |
| 4 | Actual value |

Spike uses HTIF `tohost=1` for success and `tohost=2*case+1` for failure. If either engine fails, send its log and case number before editing RTL. An unexpected trap reports expected cause zero and the actual cause, identifying the case interrupted by that trap.

The runner accepts the same `RISCV_GCC`, `RISCV_OBJDUMP`, `SPIKE_XREQR`, `CVW_ROOT`/`WALLY`, and `WALLYCONF` overrides as the existing tests. The default per-command timeout is 900 seconds; override with `--timeout 1800` if needed.

## Recorded validation

The [validation record](VALIDATION.json) describes the checks performed when this experiment was prepared. [Original test notes](https://github.com/randy-25/acomparc/blob/5384dfbfe8dcd918901c0c334d0efb76a28394f4/experiments/xrequant_reg/pipeline_regression/README.md) preserve the setup and validation details.
