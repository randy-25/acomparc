# Spike with XTile and register-based XRequant

Use the modified Spike executable to check the accelerated program and measure retired instructions. A stock RV64 Spike can run the scalar baseline. Use [CV-Wally](../cvw_custom/README.md) for cycle measurements.

## 1. What the patch implements

| Extension | Opcode | Instructions | Effect |
|---|---|---|---|
| [XTile](../docs/xtile.md) | `0x0B` | `CFG`, `SET_AB`, `SET_C`, `SET_ZP`, `RUN` | Configure the matrix operands and write the accumulated result to memory. |
| [XRequant](../docs/xrequant_register_v1.md) | `0x5B` | `CFG`, `SET_ZP`, `SCALAR`, `P2` | Configure fixed-point conversion and return one or two converted values in an integer register. |

Use [xtile-xreqr.patch](xtile-xreqr.patch) on the revision in [base_commit.txt](base_commit.txt). It contains the decoder registrations, instruction handlers and processor state. The older `xtile_xrequant.patch` is unnecessary for this build. The patch installs the sources directly.

## 2. Build the simulator

Install a C++ build toolchain and the Spike dependencies. On Ubuntu, start with

```bash
sudo apt-get update
sudo apt-get install build-essential git device-tree-compiler libboost-regex-dev libboost-system-dev
```

Use a fresh checkout. Run the following from the project root. The subshell stops if any step fails.

```bash
(
    set -e
    patch="$PWD/spike_custom/xtile-xreqr.patch"
    base="$(cat spike_custom/base_commit.txt)"
    src="$HOME/Documents/ACompArc/riscv-isa-sim-xtile"
    prefix="$HOME/Documents/ACompArc/spike-xreqr-install"
    git clone https://github.com/riscv-software-src/riscv-isa-sim.git "$src"
    git -C "$src" checkout --detach "$base"
    git -C "$src" submodule update --init --recursive
    git -C "$src" apply --check "$patch"
    git -C "$src" apply "$patch"
    mkdir -p "$src/build-xreqr"
    cd "$src/build-xreqr"
    ../configure --prefix="$prefix"
    make -j"$(nproc)"
    make install
)
```

Select the installed binary in each shell used for the accelerated run.

```bash
export SPIKE_XREQR="$HOME/Documents/ACompArc/spike-xreqr-install/bin/spike"
test -x "$SPIKE_XREQR"
```

## 3. Verify the eight-block workload

Install the [RV64 bare-metal toolchain](../README.md#risc-v-gnu-toolchain) and [export the parameters and fixtures](../docs/tflite_c_export.md) first.

```bash
make -C tests/sw/full -f Makefile.xreqr \
    BACKEND=xtile-xreqr MODE=test REPORT=signature \
    XTILE_DMA_CACHE_SYNC=0 SPIKE="$SPIKE_XREQR" run
```

The signature reader reports `PASS: spike` after the self-check. The signature build uses `rv64imc_zicsr_zifencei` and the `lp64` ABI. The C wrappers emit the two custom instruction families using `.insn`. Spike executes their functional behavior without the cache maintenance required by the RTL DMA path.

If the accelerated program traps on a custom opcode, check the path passed through `SPIKE` and confirm that the checkout contains `riscv/insns/xreqr_p2.h` and `riscv/insns/xtile_run.h`. Rebuild and install after changing the simulator sources.

See [full-block simulation](../tests/sw/full/README.md) for the scalar comparison and both report formats. The [instruction report](../results/instruction_comparison_benchmark/report.md) uses the console build for the seven-part breakdown.
