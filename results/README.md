# Results

[Four-way architecture comparison](../DESIGN.md) · [Reproduction commands](../experiments/design_space/README.md)

## Eight-block inference

| Measurement | Results | Interpretation |
|---|---|---|
| Spike retired instructions | [Instruction comparison](instruction_comparison_benchmark/report.md) | [Assembly analysis](../docs/instruction_analysis.md) |
| CV-Wally cycles and CPI | [Part and block comparison](cycle_comparison_benchmark/report.md) | [Cycle analysis](../docs/cycle_analysis.md) |
| Whole-chain performance | [Recorded runs](../tests/sw/full/README.md#recorded-runs) | [Project summary](../README.md#cycle-performance) |
| Integer validation | [Validation records](validation/) | [Numerical specification](../docs/numerical_spec.md) |
| SoC synthesis | [Physical implementation and PPA](../phy_impl_report/README.md) | [Timing and power limitations](../phy_impl_report/README.md#7-run-limitations-and-follow-up) |

## Historical results

- [XTile projection benchmark and DMA transfers](history/xtile_projection.md)
- [Block 0 Q-projection baseline](../experiments/block0/qproj/results/Result.md)
- [Previous instruction comparison](history/instruction_comparison_benchmark/report.md)
- [Preliminary cycle estimates](../docs/history/cycles/comparison_scalar_custom.md)
