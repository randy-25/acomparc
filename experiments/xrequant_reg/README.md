# Register-based XRequant experiments

See the [instruction interface](../../docs/xrequant_register_v1.md) for the arithmetic and the [RTL tests](../../src/hw/tb/README.md#4-xrequant-verification) for hardware timing. The [model run guide](../../tests/sw/full/README.md) covers full inference.

## Host reference

Run the following command from the project root with Python 3 and a C++17 compiler supporting `__int128` and the undefined behavior sanitizer.

```bash
bash experiments/xrequant_reg/run_tests.sh
```

The script compiles the reference model and writes `experiments/xrequant_reg/build/test_report.json`. The [recorded validation](VALIDATION.json) covers the host model. The [test script](tests/test_model.py) writes fixed values for `rtl_simulation`, `spike_integration` and `cpu_rtl_integration`. The host command does not run those systems. See the [recorded Spike and CV-Wally runs](../../tests/sw/full/README.md#recorded-runs) for integration status.

## Focused tests

| Question | Reference |
|---|---|
| How are two adjacent INT32 values packed? | [C example](examples/example_i32_to_i8.c) and [instruction wrappers](../../src/sw/xrequant_reg.h) |
| Do Spike and CV-Wally agree on results and faults? | [Bare-metal functional tests](baremetal/README.md) |
| Do stalls, exceptions and branches preserve instruction order? | [Pipeline regression](pipeline_regression/README.md) |
| How do scalar C and the two instruction forms compare? | [Conversion benchmark](benchmark/README.md) |
| How did the first eight-block implementation perform? | [Scalar attention results](full_inference/README.md) |

## Execution history

The first standalone design used a sequenced lane. The current execution unit completes mode 0 in one Execute cycle and modes 1–4 in two. The following records describe earlier revisions. Their installers target those revisions and can overwrite current sources.

| Revision | Record |
|---|---|
| Standalone lane | [Original validation](../xrequant_reg_rtl/VALIDATION.json) |
| Bypass the second rounding state when unused | [Design notes](https://github.com/randy-25/acomparc/blob/5384dfbfe8dcd918901c0c334d0efb76a28394f4/experiments/xrequant_reg/round2_bypass/README.md) and [measurements before the change](benchmark/before_round2_bypass/comparison.md) |
| Combinational execution | [Single-cycle experiment](https://github.com/randy-25/acomparc/blob/5384dfbfe8dcd918901c0c334d0efb76a28394f4/experiments/xrequant_reg/comb_execute/README.md) |
| Split multiplication | [Cycle boundary](mul2/README.md#cycle-boundary) and [current timing checks](../../src/hw/tb/README.md#mode-latency) |
