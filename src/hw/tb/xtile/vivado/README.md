# XTILE Vivado project and grouped waveforms

The waveform extension is **`.wcfg`** (an XML file). This package supplies a
portable template plus a Tcl script that regenerates the groups using objects
found in the live XSim hierarchy.

## Paths

| Item | Default |
| --- | --- |
| CV-Wally | Set `CVW_ROOT` to your checkout |
| XTILE RTL | `src/hw/xtile` |
| XTILE integration testbench | `src/hw/tb/xtile/rtl/tb_xtile_top.sv` |
| Generated Vivado project | `src/hw/tb/xtile/vivado/obj_vivado_xtile_top/xtile_top_sim.xpr` |

## One command

Make Vivado available in your shell first, using the `settings64.sh` from your
installed Vivado version if necessary. Then:

```bash
cd src/hw/tb/xtile/vivado
bash create_xtile_vivado.sh
```

This creates/reopens the project, opens Vivado GUI, launches behavioral XSim,
builds the waveform groups before time advances, and runs the complete test.
The project references your existing source files, so future RTL edits are
used when you relaunch simulation.

Other modes:

```bash
# Create the project without launching simulation or GUI.
bash create_xtile_vivado.sh --create-only

# Run simulation in batch mode without a GUI.
bash create_xtile_vivado.sh --batch

# Stop after 5 us for a shorter initial waveform inspection.
SIM_TIME=5us bash create_xtile_vivado.sh

# Original narrow PE profile; INT32 modes are intentionally rejected.
INPUT_WIDTH=9 ACC_WIDTH=32 bash create_xtile_vivado.sh
```

Defaults are INPUT_WIDTH=32, ACC_WIDTH=64, CHUNK_K=8, COUNT_WIDTH=16,
BUFFER_ADDR_WIDTH=16, input/weight buffers 256 bytes, output buffer 512 bytes,
RAM_LATENCY=2 and SIM_TIME=all. With the unchanged testbench, a complete default
run should end with `PASS: xtile_top integration, 16 cases` at about 864 us.

The project uses `xc7z020clg400-1` as its default part. This selects a device for
the simulation project; the scripts perform no synthesis, implementation or
board programming. If that device family is not installed, use an installed
part through `VIVADO_PART`.

## Files

| File | Purpose |
| --- | --- |
| `create_xtile_vivado.sh` | Shell launcher; GUI/batch/create-only modes |
| `create_xtile_vivado.tcl` | Source registration, include path, parameters and XSim startup hook |
| `xtile_top_wave_groups.tcl` | Editable signal list, group order and radix |
| `xtile_top_waves.tcl` | Finds signals, builds groups, logs activity and saves a native WCFG |
| `xtile_top_grouped.wcfg` | XML template for manual opening in an existing simulation |
| `README.md` | These instructions |

On first creation the template is copied into the generated project directory.
At simulation launch, Vivado saves a freshly generated native configuration to:

```text
src/hw/tb/xtile/vivado/obj_vivado_xtile_top/xtile_top_grouped.wcfg
```

This runtime-generated file is the preferred version: it uses the actual
objects present in your compiled hierarchy. The script skips missing optional
internal signals and lists them in `wave_missing_signals.txt` in the project
directory. Missing required top-level clock/status signals produce an error.

The waveform script initializes XSim with `run 0ns` and adds HDL paths directly
with `add_wave` in the global Tcl context. It does not depend on a preliminary
`get_objects` lookup for regular signals. This fixes the setup stopping at
`Required simulation object is missing: /tb_xtile_top/clk` in the initial
package. A required-signal failure now includes the native `add_wave` error
and available-scope diagnostics instead of hiding the lookup error.

## Waveform groups

| Group | Main signals |
| --- | --- |
| 01 Clock and reset | Clock and active-low reset |
| 02 Test case and progress | M/N/K, operand types, test number |
| 03 CPU command and configuration | Configuration write, bases, start, busy/done/error |
| 04 Decoded configuration | Stored fields; tile rows/columns are encoded count-minus-one |
| 05 Controller FSM and tile counters | State names, tile origins, active dimensions, K/feed/drain counters |
| 06 Controller to DMA commands | Valid/ready, address, transfer size/count/rows, buffer, stride, status |
| 07 DMA FSM and transfer datapath | State names, working addresses/counters, byte lane, temporary data |
| 08 DMA buffer interface | Buffer selection, byte offset, normalized data and handshakes |
| 09 A buffer and array left boundary | Load handshake, lane offsets/enables, signed A values and valids |
| 10 BT buffer and array top boundary | Load handshake, lane offsets/enables, signed BT values and valids |
| 11 Array accumulators and C capture | Clear, result matrix, capture, actual tile counts, output type |
| 12 C buffer snapshot | Snapshot matrix, read indexing, capture checks and DMA source data |
| 13 DMA AHB request and response | DMA-side AHB signals |
| 14 Arbiter ownership | Owner, next owner and data-pending flag |
| 15 CPU side of arbiter | Testbench memory-loader/readback AHB traffic |
| 16 Shared AHB bus | Selected requests and responses toward RAM |
| 17 RAM selection and response | Decoder select, delayed select, data/ready/response |
| 18 RAM internal address and control | Delayed address, selected RAM address, read/write and delay controls |
| 19 Transfer and compute counters | DMA commands, element reads/writes, captures, clears and RAM waits |

If discoverable, the live script adds the first and last PE instances as extra
detail groups, including forwarded operands/valids, multiplier registers and
the accumulator. It discovers these instances instead of assuming names for
your generate blocks. Expand the lane arrays and C matrices in the wave window
to inspect individual entries.

Addresses/data buses use hexadecimal; offsets/counts use unsigned decimal;
operand lanes, accumulator matrices and PE arithmetic use signed decimal;
control bits use binary. FSM signals retain their native enum representation.

## Looking at the run

For computation, find `i_start`, then follow the controller/DMA states. The
array is fed only after both operand loads finish. In the 12x10/K=20 case,
each output tile uses K chunks of 8,8,4, with one accumulator clear and one C
capture per output tile. `w_c_buf_tile_rows/columns` are actual counts; the
stored configuration tile fields remain count-minus-one.

CPU-side AHB activity before `i_start` is matrix initialization. Activity after
`o_done` is result/input/guard verification. During XTILE execution, check DMA
AHB and the arbiter's ownership to follow memory transfers. Buffer byte
offsets and RAM physical addresses are shown in separate groups.

The default waveform logs displayed signals and the two representative PEs,
without recursively logging the whole RAM. To log all displayable objects so
you can add other signals later with their full history:

```bash
LOG_ALL_SIGNALS=1 bash create_xtile_vivado.sh
```

After editing RTL, use **Relaunch Simulation**. The generated project retains
its startup hook and chosen parameter values when reopened. To change those
settings, rerun the shell launcher with the desired environment variables.
The startup hook rebuilds the preset layout each launch; save manual GUI
layout edits under a different `.wcfg` filename if you want to preserve them.

## Existing Vivado project

With `tb_xtile_top` already simulated, you can run this in the Vivado/XSim Tcl
console to create the grouped layout:

```tcl
source /path/to/project/src/hw/tb/xtile/vivado/xtile_top_waves.tcl
```

Signals added after time has advanced need a restart to record their earlier
history. To record from time zero, restart, source the script, then run:

```tcl
restart
source /path/to/project/src/hw/tb/xtile/vivado/xtile_top_waves.tcl
run all
```

Alternatively open the supplied XML template via **File > Simulation Waveform
> Open Configuration**. If instance names differ, use the live Tcl generator
and update `xtile_top_wave_groups.tcl` for any renamed signals.

If you already launched the initial package and saw an empty waveform, replace
the support files with this updated package and run the `restart`/`source`/
`run all` sequence above in the already-loaded simulation. No RTL change or
project recreation is needed for this waveform-script update. Select the
newly opened grouped waveform tab if the earlier empty tab is still visible.

## Path and tool overrides

```bash
CVW_ROOT=/path/to/cvw \
XTILE_RTL_DIR=/path/to/xtile \
XTILE_TB_FILE=/path/to/tb_xtile_top.sv \
VIVADO_PROJECT_DIR=/path/to/new/project \
VIVADO_PART=your_installed_part \
VIVADO_EXE=/path/to/Vivado/bin/vivado \
bash create_xtile_vivado.sh
```

Source filenames are explicitly listed in `create_xtile_vivado.tcl`, matching
the successful Verilator integration script. If your A and BT wrappers share
a source file, adjust that list to include the shared source once. The
Verilator-only C++ DPI helper is excluded. The `VERILATOR` macro is not defined.

The scripts were checked using Tcl command stubs, shell checks and XML parsing.
Vivado is not installed in the preparation environment, so native project
creation and XSim GUI loading must be confirmed on your machine.

## AMD references

- [UG835: add_wave](https://docs.amd.com/r/en-US/ug835-vivado-tcl-commands/add_wave)
- [UG835: add_wave_group](https://docs.amd.com/r/en-US/ug835-vivado-tcl-commands/add_wave_group)
- [UG835: save_wave_config](https://docs.amd.com/r/en-US/ug835-vivado-tcl-commands/save_wave_config)
- [UG900: simulation options and custom Tcl startup](https://docs.amd.com/r/2025.1-English/ug900-vivado-logic-simulation/Vivado-Simulator-Simulation-Options)
