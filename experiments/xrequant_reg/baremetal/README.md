# XREQUANT register: shared Spike / CV-Wally functional tests

Build once, then run the same bare-metal RV64 ELF on the newly installed Spike
and the integrated Wally RTL. No C library, proxy kernel, UART, or testbench
changes are required. The supplied Wally snapshot already supports
`selfcheck_record` and completion by `sw` to `tohost`.

## Install and build

Extract this package in `~/Documents/ACompArc/model/project`. It adds only
`experiments/xrequant_reg/baremetal/`; it does not change RTL, Spike, the existing
host tests, or the legacy XREQUANT implementation.

From that project root, with your toolchain/Wally environment sourced:

```bash
python3 experiments/xrequant_reg/baremetal/run.py build
export SPIKE_XREQR="$HOME/Documents/ACompArc/spike-xreqr-install/bin/spike"
python3 experiments/xrequant_reg/baremetal/run.py spike
```

Successful Spike execution ends with:

```text
PASS: spike, full
PASS: spike, cfg-first
PASS: spike, both test images
```

The program exits through HTIF: `tohost=1` means success; an odd value greater
than one means failure. The runner requires exit status zero and enforces a
timeout. It does not infer correctness from instruction registration alone.

## Run the identical images on Wally

After Spike passes:

```bash
export CVW_ROOT="$HOME/Documents/ACompArc/cvw"
python3 experiments/xrequant_reg/baremetal/run.py wally
```

The runner invokes `wsim rv64gc /absolute/path/test_xreqr.elf --sim verilator`
for each image. It can reuse the existing compiled simulator if it is current.
Any necessary rebuild is handled by your existing `wsim` flow. No parameter
overrides or waveform output are requested.

Successful execution ends with:

```text
PASS: wally, full
PASS: wally, cfg-first
PASS: wally, both test images
```

For each image the runner requires Wally's actual
`<absolute ELF path> succeeded.  Brilliant!!!` message. Some `wsim` versions do
not propagate simulation failures, so a zero shell status alone is insufficient.

## Coverage

| Image / checks | Coverage |
|---|---|
| `full`: 19,295 records | 5,228 scalar records, 1,388 ordinary P2 records, setup and additional overlap/x0/malformed cases |
| Scalar arithmetic | All five modes and every legal shift; signed input widths; multiplier extremes; saturation; checked overflow; ignored upper source bits |
| Packed arithmetic | Modes 2 and 4; shared multiplier; both lane positions; all-or-nothing writeback on either lane's failure; upper 48 output bits zero |
| Setup | All 512 low-nine-bit CFG values; each reserved CFG bit; rejected CFG retains previous state; signed low32 zero points |
| Exceptions | 446 expected illegal-instruction traps and 777 overflow traps in `full`; exact cause, `mepc`, and instruction-valued `mtval`; destination preservation |
| Register use | Separate destination, `rd=rs1`, `rd=rs2`, all operands identical, shared sources, and `rd=x0` including faults |
| `cfg-first`: 6 records | Missing setup after reset, then CFG present but SET_ZP missing, followed by successful conversion |
| Both images: consecutive pipeline checks | CFG/SET_ZP ordering; custom result to integer consumer; custom result to dependent custom instruction; load to custom instruction; custom result to store; packed result consumer; taken branch skips a CFG |

The main image first tests both setup flags absent and then SET_ZP present but
CFG absent. A fresh second image is necessary to test the reverse setup order
because software cannot clear these retained valid flags.

Mode 4's two rounding stages execute inside each scalar/P2 instruction. Directed
vectors distinguish this from a single combined shift. P2 handles two lanes in
one instruction.

The Python oracle uses arbitrary-precision arithmetic and quotient/remainder
rounding. It does not call the C++ implementation or RTL. The instruction
records include expected result and expected exception cause. All executed test
instructions are 32 bits so the trap handler can safely resume at `mepc+4`.

This suite is functional verification. It does not measure speedup, exercise
interrupts during execution, prove every flush path, or test XTILE DMA/cache
behavior. Those remain separate integration/regression and performance steps.

## Files and failure details

Each `build/full/` and `build/cfg-first/` contains:

- `test_xreqr.elf` and `test_xreqr.dis`: identical inputs for both engines.
- `summary.json`, `cases.json`, and `records.json`: generated coverage and case metadata.
- `spike.log` and `wally.log`: output from the corresponding execution.

`build/spike_results.json` and `build/wally_results.json` are written only after
both images pass; an earlier success report is removed before a new run starts.
Build artifacts are ignored by the included `.gitignore`.

On failure, the five 64-bit words at `selfcheck_record` are:

| Word | Meaning |
|---|---|
| 0 | Status: 0 unfinished, 1 pass, 2 mismatch |
| 1 | Zero-based record index; 1,000,000 or above denotes a consecutive pipeline check |
| 2 | Record address |
| 3 | Expected value for the failing comparison |
| 4 | Actual value for that comparison |

Wally prints these values automatically. For a record failure, find its tag:

```bash
python3 - full 123 <<'PY'
import json, pathlib, sys
p = pathlib.Path('experiments/xrequant_reg/baremetal/build') / sys.argv[1]
index = int(sys.argv[2])
print(json.dumps(json.loads((p / 'cases.json').read_text())[index], indent=2))
print('Record:', json.loads((p / 'records.json').read_text())[index])
PY
```

Replace `123` with the failing index. For a Spike failure that only prints an
exit code, the normal small indices encode as `tohost = 2*(index+1)+1`; debug
mode can also inspect `selfcheck_record`. Send the log and index before changing
the implementation.

Optional environment overrides: `RISCV_GCC`, `RISCV_OBJDUMP`, `SPIKE_XREQR`,
`CVW_ROOT` (or `WALLY`), and `WALLYCONF` (default `rv64gc`). The default timeout
is 900 seconds per command; use, for example, `run.py wally --timeout 1800` on a
slower machine. A timeout also terminates the launched simulator/build children.

## Validation before delivery

Both images assembled and linked locally for RV64IMC with Zicsr/Zifencei.
The full image and the CFG-first image ran to `tohost=1` in a local RISC-V
emulation harness. The harness delegates custom arithmetic to the actual new
Spike scalar/P2 handler bodies, using Spike register/trap types and UBSan;
CFG/SET_ZP/decode and trap delivery are adapters. Their observed custom
instruction/trap counts were 19,317/1,223 and 28/3 respectively.

The harness rejected four injected faults: wrong scalar result, nonzero packed
upper bits, wrong overflow cause, and wrong `mtval`.

These checks validate the test harness and handler arithmetic. Full installed
Spike and integrated CV-Wally execution have **not** been run locally and must
be checked with the commands above. Compilation of either implementation is
not a functional test result.
