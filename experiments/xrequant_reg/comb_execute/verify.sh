#!/usr/bin/env bash
set -euo pipefail
step_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project="$(cd -- "$step_dir/../../.." && pwd)"
cd -- "$project"
if [[ ! -f experiments/xrequant_reg/benchmark/build/test_xreqr_bench.elf ||
      ! -f experiments/xrequant_reg/benchmark/build/spike_results.json ]]; then
    printf 'Keep the passing benchmark ELF and Spike results for this RTL-only comparison.\n' >&2
    exit 1
fi
bash src/hw/tb/xrequant_reg/run_rtl_all.sh
bash src/hw/tb/xrequant_reg/run_comb_execute_test.sh
python3 experiments/xrequant_reg/baremetal/run.py wally --timeout 1800
python3 experiments/xrequant_reg/pipeline_regression/run.py wally --timeout 1800
python3 experiments/xrequant_reg/benchmark/run.py wally --timeout 1800
python3 experiments/xrequant_reg/benchmark/run.py compare
python3 "$step_dir/compare.py" --project "$project"
