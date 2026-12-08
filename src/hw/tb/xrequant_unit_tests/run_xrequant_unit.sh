#!/usr/bin/env bash
set -euo pipefail

test_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
xrequant_rtl_dir="${XREQUANT_RTL_DIR:-$(cd -- "$test_dir/.." && pwd)/../xrequant}"
if [[ ! -f "$xrequant_rtl_dir/xrequant_unit.sv" ]]; then
    printf 'Missing RTL: %s/xrequant_unit.sv\n' "$xrequant_rtl_dir" >&2
    printf 'Extract this folder under src/hw/tb, or set XREQUANT_RTL_DIR.\n' >&2
    exit 1
fi
if [[ ! -f "$xrequant_rtl_dir/xrequant_cfg_reg.sv" ]]; then
    printf 'Missing RTL: %s/xrequant_cfg_reg.sv\n' "$xrequant_rtl_dir" >&2
    exit 1
fi
command -v verilator >/dev/null || { printf 'verilator is required.\n' >&2; exit 1; }
command -v python3 >/dev/null || { printf 'python3 is required.\n' >&2; exit 1; }
build_jobs="${JOBS:-2}"
if [[ ! "$build_jobs" =~ ^[1-9][0-9]*$ ]]; then
    printf 'JOBS must be a positive integer.\n' >&2
    exit 1
fi

python3 "$test_dir/generate_vectors.py" --output-dir "$test_dir"
printf 'XREQUANT RTL: %s\n' "$xrequant_rtl_dir"

run_test() {
    local top_name="$1"
    local rtl_name="$2"
    local object_dir="$test_dir/obj_${top_name}"
    shift 2
    mkdir -p "$object_dir"
    verilator --binary --timing --assert --trace-fst -j "$build_jobs" \
        -Wno-TIMESCALEMOD \
        --top-module "$top_name" --Mdir "$object_dir" \
        -o "V${top_name}" \
        "$xrequant_rtl_dir/$rtl_name" "$test_dir/$top_name.sv" \
        2>&1 | tee "$object_dir/build.log"
    (
        cd -- "$object_dir"
        "./V${top_name}" "$@" 2>&1 | tee simulation.log
    )
    printf 'Log: %s/simulation.log\n' "$object_dir"
    printf 'Waveform: %s/%s.fst\n' "$object_dir" "$top_name"
}

run_test tb_xrequant_cfg_reg xrequant_cfg_reg.sv
run_test tb_xrequant_unit xrequant_unit.sv "+XREQUANT_VECTORS=$test_dir/vectors.hex"
printf 'PASS: XREQUANT configuration and computation-unit suite\n'
