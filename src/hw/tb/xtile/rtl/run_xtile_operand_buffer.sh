#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cvw_root="${CVW_ROOT:-/home/randy/Documents/ACompArc/cvw}"
rtl_dir="${XTILE_RTL_DIR:-$script_dir/../../../xtile}"
bus_width="${BUS_WIDTH:-64}"
pe_width="${PE_WIDTH:-32}"
build_dir="$script_dir/obj_operand_buffer_${bus_width}_${pe_width}"
cd -- "$script_dir"

trace_args=()
if [[ "${TRACE:-1}" == 1 ]]; then
    trace_args=(--trace-fst)
fi

"${VERILATOR_BIN:-verilator}" --binary --timing -j 2 \
    "${trace_args[@]}" -Wno-TIMESCALEMOD \
    -I"$cvw_root/config/shared" \
    --top-module tb_xtile_operand_buffer \
    -GBUS_WIDTH="$bus_width" -GPE_WIDTH="$pe_width" \
    --Mdir "$build_dir" \
    "$cvw_root/src/cvw.sv" \
    "$rtl_dir/xtile_operand_buffer.sv" \
    "$script_dir/tb_xtile_operand_buffer.sv"

cd -- "$build_dir"
"$build_dir/Vtb_xtile_operand_buffer"
