# Register-based XREQUANT CFG/ZP test

From the project root:

```bash
bash src/hw/tb/xrequant_reg/run_rtl_cfg_test.sh
```

Requires Verilator, a C++ compiler and make. RTL sources are resolved relative
to the runner, so it can also be invoked from this directory. No arithmetic
datapath or CPU behavior is tested by this configuration testbench.
