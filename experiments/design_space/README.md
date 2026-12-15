# Reproduce the architecture comparison

[Design decisions and measurements](../../DESIGN.md) · [Spike kernel](../../results/design_space/spike.csv) · [Spike chain](../../results/design_space/chain.csv) · [CV-Wally kernel](../../results/design_space/wally.csv)

Run from the project root after [installing the tools](../../tests/sw/full/README.md#first-time-installation). The scalar, four-output software, XTile-only and combined builds use separate directories under `build/design_space/`. The experiment leaves the production backends unchanged.

## Spike

The first command runs the fixed projection and conversion kernel. The second runs one input through all eight blocks and requires [exported parameters and fixtures](../../tests/sw/full/README.md#1-prepare-the-model). Use the combined register-based Spike patch.

```bash
export SPIKE_XREQR="$HOME/Documents/ACompArc/spike-xreqr-install/bin/spike"
python3 experiments/design_space/measure.py spike
python3 experiments/design_space/measure.py chain
```

The [kernel build](build.sh) discards unused sections. The [chain build](chain.mk) uses the production signature Makefile and keeps both attention products on XTile in X1 and X2. Compare linked `.text` sizes within each workload. The image SHA-256 covers the flat load image from GNU objcopy, excluding debug and symbol tables.

## CV-Wally

Use an integrated checkout. The [existing profiler](../../tests/sw/full/wally_xreqr_profile.py) installs its signature monitor in the external testbench on first use and saves the previous source in the first build directory. The runner invokes `wsim` in a shell that sources the checkout's `setup.sh`.

```bash
export CVW_ROOT="$HOME/Documents/ACompArc/cvw"
python3 experiments/design_space/measure.py wally
```

Each kernel starts in a fresh simulation. Two adjacent counter intervals cover projection and conversion, including argument setup and counter overhead. Checks run afterwards. The output buffers are statically allocated. All variants must pass before the runner writes the table. A standalone [randomized check](random.c) also exercises 64 deterministic cases with seed `0x5a17c0de`, dimensions M and N from 1 to 12 and K from 1 to 23, signed inputs and zero points, and output guards. The runner checks B1 and X2 on Spike and X2 on RTL against scalar dot products and a separate rounding expression.

## Inspect the results

The runner writes `spike.csv`, `chain.csv` and `wally.csv` under `build/design_space/`. Each variant directory retains its ELF and either a Spike histogram and signature or a simulator log. To recompute the tables from those local files without rerunning the simulators, use the following commands.

```bash
python3 experiments/design_space/measure.py spike --summarize
python3 experiments/design_space/measure.py chain --summarize
python3 experiments/design_space/measure.py wally --summarize
```

[measure.py](measure.py) joins the Spike `-g` PC histogram with the linked disassembly and function ranges. It selects the instructions in main between the appropriate `minstret` reads and the executed C callees. The current harness performs validation inline in main. A serialized counter read can occur twice in the histogram and retires once. The runner normalizes these reads and requires exact agreement with each workload's total `minstret` delta. A compiler that outlines verification helpers can invalidate this attribution and trigger a count mismatch.

The mix separates integer loads, stores, multiplies, division and remainder, conditional branches, jumps, system instructions and both custom opcodes. It includes compressed encodings. Other integer operations, including address arithmetic and moves, form the integer ALU category. CPU load/store counts exclude DMA traffic. Custom frequency includes setup and execution instructions. The counter checks reject a mismatch in the expected number of XTile RUNs or selection of packed XRequant.

## Recorded environment

The comparison used source revision `57937d5` plus this experiment, RISC-V GCC 14.2.0 at `-O2`, `lp64`, and `rv64imc_zicsr_zifencei`. The two XTile RTL builds add `zicbom` for cache maintenance. The [Spike patch](../../spike_custom/README.md) was built on `76ced61f` with the instruction list restricted to integer, compressed, multiply/divide, privileged, overlapping decoder entries and the two project extensions. The normal project build includes additional instruction handlers. The [CV-Wally patch](../../cvw_custom/README.md) used `ff84ec10`, `rv64gc` and Verilator 5.032. The recorded RTL run used the checkout's Python wsim launcher directly and generated memory images with its elf2hex script. The published whole-chain cycle runs used Verilator 5.036. Compiler and tool versions can change code layout, instruction counts and cycles.
