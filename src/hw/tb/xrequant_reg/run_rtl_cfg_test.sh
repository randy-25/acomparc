#!/usr/bin/env bash
set -euo pipefail
test_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
rtl_dir="$(cd -- "$test_dir/../../xrequant_reg" && pwd)"
build_dir="$test_dir/build/rtl_cfg"
mkdir -p "$build_dir"
verilator --binary --timing -Wall -Wno-TIMESCALEMOD -j "${JOBS:-2}" \
  --top-module tb_xrequant_reg_cfg --Mdir "$build_dir" \
  "$rtl_dir/xrequant_reg_cfg.sv" "$test_dir/tb_xrequant_reg_cfg.sv"
"$build_dir/Vtb_xrequant_reg_cfg"
