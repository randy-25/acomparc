#!/usr/bin/env bash
set -euo pipefail
test_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
rtl_dir="${XREQUANT_RTL_DIR:-$(cd -- "$test_dir/../../xrequant_reg" && pwd)}"
build_dir="$test_dir/build/mode_latency"
verilator_cmd="${VERILATOR:-verilator}"
mkdir -p "$build_dir"
"$verilator_cmd" --binary --timing --output-split 0 -Wall -Wno-TIMESCALEMOD \
    -CFLAGS '-std=c++20' -j "${JOBS:-2}" --top-module tb_xrequant_reg_mode_latency \
    --Mdir "$build_dir" "$rtl_dir"/*.sv "$test_dir/tb_xrequant_reg_mode_latency.sv" \
    > "$build_dir/build.log" 2>&1 || { cat "$build_dir/build.log"; exit 1; }
"$build_dir/Vtb_xrequant_reg_mode_latency" | tee "$build_dir/sim.log"
