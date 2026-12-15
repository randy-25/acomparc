#!/usr/bin/env bash
set -euo pipefail
test_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
rtl_dir="${XREQUANT_RTL_DIR:-$(cd -- "$test_dir/../../xrequant_reg" && pwd)}"
verilator_cmd="${VERILATOR:-verilator}"
build_dir="$test_dir/build/mul2"
vectors="$test_dir/build/full_rtl/top_vectors.hex"
mkdir -p "$build_dir"
if [[ ! -f "$vectors" ]]; then
    python3 "$test_dir/generate_rtl_vectors.py" --output-dir "$test_dir/build/full_rtl"
fi
python3 "$test_dir/generate_mul2_vectors.py" --output "$build_dir/mul2_vectors.hex"
"$verilator_cmd" --lint-only -Wall --top-module xrequant_reg_execute "$rtl_dir"/*.sv
for top in tb_xrequant_reg_mul_split tb_xrequant_reg_execute_mul2 tb_xrequant_reg_execute_mul2_vectors; do
    obj="$build_dir/obj_$top"
    "$verilator_cmd" --binary --timing --output-split 0 -Wall -Wno-TIMESCALEMOD -Wno-BLKSEQ \
        -CFLAGS '-std=c++20' -j "${JOBS:-2}" --top-module "$top" --Mdir "$obj" \
        "$rtl_dir"/*.sv "$test_dir/$top.sv" > "$build_dir/$top.build.log" 2>&1 || {
            cat "$build_dir/$top.build.log"; exit 1;
        }
    "$obj/V$top" "+VECTORS=$vectors" "+MUL_VECTORS=$build_dir/mul2_vectors.hex" | tee "$build_dir/$top.sim.log"
done
