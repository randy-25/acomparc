# CV-Wally integration

The modified `rv64gc` system runs the same eight-block C workload as Spike. XRequant sits in the integer execution path. XTile is a separate SoC accelerator with a DMA master on the shared memory bus. The [simulation guide](../tests/sw/full/README.md) covers the programs and measurements.

![CV-Wally integration with XRequant in Execute and XTile on the shared AHB path](../docs/diagrams/cvw_integrated_architecture.png)

Adapted from [CORE-V Wally](https://github.com/openhwfoundation/cvw).

## 1. How the instructions execute

| Pipeline stage | XTile | XRequant |
|---|---|---|
| Decode | Recognize setup and RUN operations. | Recognize configuration, zero-point, scalar and packed operations. |
| Execute | Capture forwarded integer operands for setup in Memory. | Use forwarded operands and the stored configuration. Select the conversion result for the integer pipeline. |
| Memory | Accept setup writes or hold RUN while the accelerator works. | Commit valid configuration updates and route faults to the trap logic. |
| Writeback | Results reside in the destination memory buffer. | Return conversion results through the integer register file. |

### XTile and memory access

The core asserts `XTileStartM` once when a valid RUN can start safely. `XTileStallM` holds the instruction while the core waits. On completion the controller releases its stall. On error it holds a fault until the trap logic takes over. The [XTile guide](../docs/xtile.md) covers the accelerator’s own controller, buffers and systolic array.

The AHB arbiter selects between CPU and DMA traffic. DMA bypasses the CPU data cache, so the cached build uses `XTILE_DMA_CACHE_SYNC=1` and the Zicbom extension. The [software helpers](../src/sw/projection.c) clean input blocks and flush output blocks before RUN, then invalidate output blocks after RUN. Fences order the transfers. Stalling the CPU alone cannot make dirty cache lines visible to the DMA.

### XRequant and integer writeback

Mode 0 takes one Execute cycle. Modes 1–4 take two Execute cycles. In the first cycle `XReqBusyE` holds the instruction while the multiplier registers partial products. In the second cycle the unit merges the products, rounds and finalizes the result. A packed instruction converts two lanes together. These counts exclude other pipeline stalls and separate setup instructions.

The CPU loads XTile results and passes integer operands to XRequant through registers. See the [register interface](../docs/xrequant_register_v1.md) for the mode definitions and rounding rules.

## 2. Files involved

Paths in this table are relative to the external CV-Wally checkout. The [integration patch](xtile-xreqr.patch) modifies these files.

| Files | Role |
|---|---|
| `src/ieu/controller.sv`, `src/ieu/ieu.sv`, `src/ieu/datapath.sv` | Decode custom operations, route operands and select integer results. |
| `src/wally/wallypipelinedcore.sv` | Connect XRequant and sequence the XTile RUN handshake. |
| `src/wally/wallypipelinedsoc.sv` | Connect XTile, its configuration and the AHB arbiter. |
| `src/hazard/hazard.sv` | Combine accelerator busy and stall requests with pipeline control. |
| `src/privileged/privileged.sv`, `src/privileged/trap.sv`, `src/privileged/csr.sv` | Integrate exception and trap handling. |
| `bin/wsim`, `sim/verilator/Makefile` | Include the project RTL and detect updated sources. |
| `testbench/testbench.sv` | Add simulation tracing and test support. |
| `examples/C/common/syscalls.c` | Update the checkout’s example runtime. Project builds use the committed runtime or signature startup. |

The accelerator modules stay in this repository under [src/hw/xtile](../src/hw/xtile/) and [src/hw/xrequant_reg](../src/hw/xrequant_reg/). The patched build reads both directories directly.

## 3. Prepare a checkout

Use the [CV-Wally toolchain setup](https://github.com/openhwfoundation/cvw#toolchain-installation-and-configuration) and the tested Verilator version 5.036. Run from the project root. Skip the clone and patch steps if this checkout already contains the integration.

```bash
export CVW_ROOT="$HOME/Documents/ACompArc/cvw"
(
    set -e
    patch="$PWD/cvw_custom/xtile-xreqr.patch"
    git clone https://github.com/randy-25/cvw.git "$CVW_ROOT"
    git -C "$CVW_ROOT" checkout --detach ff84ec10824bcbb904838efac415975eed717e66
    git -C "$CVW_ROOT" submodule update --init --recursive
    git -C "$CVW_ROOT" apply --check "$patch"
    git -C "$CVW_ROOT" apply "$patch"
)
```

Set the paths below from the project root in the shell that launches Verilator. Explicit paths also work when the project is outside the default `model/project` directory next to `cvw`.

```bash
export CVW_ROOT="$HOME/Documents/ACompArc/cvw"
export XTILE_RTL_DIR="$PWD/src/hw/xtile"
export XREQUANT_REG_RTL_DIR="$PWD/src/hw/xrequant_reg"
test -f "$XTILE_RTL_DIR/xtile_top.sv"
test -f "$XREQUANT_REG_RTL_DIR/xrequant_reg_execute.sv"
git -C "$CVW_ROOT" diff --stat
```

## 4. Check the DMA path

After [exporting the C data](../docs/tflite_c_export.md), run the small [cache test](../tests/sw/full/test_xtile_cache.c) before a long simulation.

```bash
make -C tests/sw/full -f Makefile.xreqr \
    BACKEND=xtile-xreqr MODE=test REPORT=signature \
    XTILE_DMA_CACHE_SYNC=1 CVW_ROOT="$CVW_ROOT" rtl-cache-smoke
```

The Make target checks the Wally success message for `test_xtile_cache.elf`. This test exercises the XTile memory path. Use [full-block simulation](../tests/sw/full/README.md) to exercise both extensions and compare against scalar C.
