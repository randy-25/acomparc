# XREQUANT config and computation-unit tests

Standalone tests for the two modules developed block by block. They require no
CV-Wally package, CPU simulation, DMA, or model files. Production RTL is not
included or overwritten: compile your own `xrequant_cfg_reg.sv` and
`xrequant_unit.sv`.

## Run

Extract the complete `xrequant_unit_tests` folder into:

```text
/home/randy/Documents/ACompArc/model/project/src/hw/tb/xrequant_unit_tests
```

Keep your RTL in:

```text
/home/randy/Documents/ACompArc/model/project/src/hw/xrequant
```

Then:

```bash
cd /home/randy/Documents/ACompArc/model/project/src/hw/tb/xrequant_unit_tests
bash run_xrequant_unit.sh
```

For a different RTL location:

```bash
XREQUANT_RTL_DIR=/absolute/path/to/xrequant bash run_xrequant_unit.sh
```

Requirements: Python 3, Verilator with `--binary`/`--timing` support (the user's
5.036 supports these), a C++ compiler, and make. `JOBS=2` by default. Both modules
are small compared with the complete CV-Wally SoC. Only `TIMESCALEMOD` is
suppressed because the RTL snippets omit timescales while the testbenches define
them. Other warnings remain fatal; there are no blanket warning suppressions.
Build and simulation failures stop
the runner, including failures piped through `tee`.

The runner regenerates deterministic vectors, builds/tests CFG first, then the
computation unit. Per-test build logs, simulation logs, and FST waveforms are in
`obj_tb_xrequant_cfg_reg/` and `obj_tb_xrequant_unit/`.

## Expected contract

The testbench uses the exact public interfaces given in the conversation:

- CFG: `i_cfg_we`, `i_cfg_data_in`, `o_cfg_data_ok`, `o_cfg_written`,
  `o_cfg_data_out`, `o_mode`, `o_shift`, `o_count`, `clk`, `rst_n`.
- Unit: `i_input_valid`, `o_input_ready`, `i_input_data`, `i_mode`, `i_shift`,
  signed `i_multiplier[63:0]`, signed `i_input_zp[31:0]`, signed
  `i_output_zp[31:0]`, `o_output_valid`, `i_output_ready`,
  `o_output_data[31:0]`, `o_output_error`, `clk`, `rst_n`.

INT8 output occupies the low byte; upper 24 bits are zero as specified in the
finalization block. INT32 output uses all 32 bits. Data on an error response is
unspecified, but both data and error must remain stable while stalled. Public
outputs are zero/inactive outside a valid response, as in our handshake block.
The unit accepts one request at a time, captures all parameters, and rejects
new input while busy or holding a result. Reset aborts an outstanding request.
The test does not hardcode an exact arithmetic latency; a response must appear
within 20 clocks. All stimulus changes on falling edges and checks avoid NBA
races. The testbench does not depend on internal RTL names.

## Arithmetic coverage

`generate_vectors.py` uses Python's unbounded integer arithmetic. It checks the
required signed INT64 overflow points BEFORE shifts, then computes rounded
answers using quotient/remainder rules. Mode 4's second round uses an independent
absolute-magnitude ties-away-from-zero calculation; self-checks compare it with
the specified remainder/threshold equation.

Tests include:

- All five modes; every legal shift; signed input widths and ignored upper bits.
- Positive/negative halfway cases and saturation boundaries.
- Full signed 64-bit multipliers in modes 1–3; ignored multiplier in mode 0.
- Full signed 32-bit input/output zero points where allowed.
- Mode 3's widened centering, including `127 - INT32_MIN`.
- Exact INT64 product limits; positive/negative product overflow.
- Rounding-add overflow even when the shifted result would be small.
- INT32 output-range failure, which must not saturate.
- Mode 4 shift zero, multiplier limits, negative second-round ties, and a vector
  that differs from a single combined shift.
- Invalid mode, shift, ZP, and mode-4 multiplier requests at the unit boundary.
- New successful requests following error responses without reset.
- Parameter changes after acceptance, attempted requests while busy, early
  output-ready, output backpressure for up to four clocks, and exact handshake
  counts.
- Reset during computation and reset while holding a stalled result; neither
  aborted request may leak a later response.

The suite drives public inputs rather than forcing internal registers.
Some defensive checks are unreachable for valid public parameters: in
particular, output-ZP addition cannot exceed INT64 after a legal first right
shift with a checked product, and mode 4's bounded INT32 operands cannot
overflow its second-round addition. The suite does not claim to have triggered
those internal error branches. It does test the observable INT8 saturation and
applicable overflow behavior.

`vector_summary.json` contains the exact vector/outcome counts. Vector labels in
`vectors.hex` identify a failing case in the fatal message. The global watchdog
bounds an accidental stall. This is arithmetic/config verification, not CPU
trap-cause, DMA, memory-fault, or full-model validation. Invalid RUN parameters
will also need validation before memory access when the controller is built.

## Configuration coverage

The CFG test checks all 8 mode encodings × all 64 shift encodings, zero/one/full
32-bit counts, each count bit, each reserved bit, valid payloads without write
enable, invalid writes before/after a valid write, retained decoded outputs,
consecutive writes, and asynchronous reset (including reset with write enabled).
`o_cfg_data_ok` is checked independently of write enable.

## Vivado / XSim

Add `xrequant_unit.sv` and `tb_xrequant_unit.sv` as SystemVerilog simulation
sources; choose `tb_xrequant_unit` as simulation top. Point its string parameter
`VECTOR_FILE` to the absolute path of the supplied `vectors.hex`, or copy
`vectors.hex` into XSim's working directory and keep the default parameter.
The already generated vectors are included, so Python is not required for XSim.
Run all; the watchdog is 10 ms of HDL time. For CFG, select
`tb_xrequant_cfg_reg` with `xrequant_cfg_reg.sv` instead. Waveforms can be added
normally in Vivado; the Verilator-only FST block is disabled under XSim.

## Package validation status

The generator's rounding self-checks, vector formatting/counts, Python syntax,
shell syntax, and runner failure behavior are checked during preparation.
Actual RTL PASS results require running this package against your two modules;
no Verilator executable is available in the preparation environment. This
package does not claim a local RTL simulation pass.
