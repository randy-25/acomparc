# Register-based XREQUANT

The [instruction specification](../../docs/isa/xrequant_register_v1.md) defines
the scalar and packed forms. This is separate from the old buffer engine.

| Component | Location from project root |
|---|---|
| CFG/ZP RTL | `src/hw/xrequant_reg/` |
| RTL testbench and runner | `src/hw/tb/xrequant_reg/` |
| C wrappers and example | `src/sw/xrequant_reg.h` and `experiments/xrequant_reg/examples/` |
| Host reference model and tests | `experiments/xrequant_reg/` |
| ISA specification | `docs/isa/xrequant_register_v1.md` |

From the project root, run the host semantic tests:

```bash
bash experiments/xrequant_reg/run_tests.sh
```

With Verilator installed, run the independent CFG/ZP RTL test:

```bash
bash src/hw/tb/xrequant_reg/run_rtl_cfg_test.sh
```

Host tests require Python 3, bash, and GCC/G++ with `__int128` and UBSan support.
The host model has passed its arithmetic/configuration tests in preparation;
VALIDATION.json records those results. No RTL simulation PASS is claimed by
that host report. Arithmetic RTL, Spike integration, and CPU integration remain
pending. The C wrappers require modified RV64 hardware or a modified simulator.

Host build outputs are under `experiments/xrequant_reg/build/`; RTL outputs
are under `src/hw/tb/xrequant_reg/build/`. These and Python cache files are
ignored by Git. The arithmetic oracle was reused from the old unit-test package.
The old buffer-wide `src/hw/xrequant/` and its tests are not modified.
