#!/usr/bin/env bash
set -euo pipefail
test_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
rtl_dir="$(cd -- "$test_dir/../../xrequant_reg" && pwd)"
build_dir="$test_dir/build/full_rtl"
mkdir -p "$build_dir"
python3 "$test_dir/generate_rtl_vectors.py" --output-dir "$build_dir"
verilator_cmd="${VERILATOR:-verilator}"
"$verilator_cmd" --version > "$build_dir/tool_version.txt" 2>&1
rtl_sources=("$rtl_dir"/*.sv "$rtl_dir"/semiunused/*.sv)
if ! "$verilator_cmd" --lint-only --timing -Wall --top-module xrequant_reg_top \
    "${rtl_sources[@]}" > "$build_dir/lint.log" 2>&1; then
    cat "$build_dir/lint.log"; exit 1
fi
run_test() {
    local top="$1"
    local vectors="${2:-}"
    local obj="$build_dir/obj_$top"
    local args=() trace_options=()
    if [[ -n "$vectors" ]]; then args+=("+VECTORS=$build_dir/$vectors"); fi
    if [[ "${TRACE:-0}" == 1 ]]; then
        args+=("+TRACE"); trace_options+=(--trace-fst -DXREQUANT_TRACE)
    fi
    "$verilator_cmd" --binary --timing "${trace_options[@]}" -Wall -Wno-TIMESCALEMOD \
        -CFLAGS "-std=c++20" -j "${JOBS:-2}" --top-module "$top" --Mdir "$obj" \
        "${rtl_sources[@]}" "$test_dir/$top.sv" > "$build_dir/$top.build.log" 2>&1 || {
            cat "$build_dir/$top.build.log"; return 1;
        }
    (cd -- "$obj"; "$obj/V$top" "${args[@]}") | tee "$build_dir/$top.sim.log"
}
run_test tb_xrequant_reg_cfg
run_test tb_xrequant_reg_blocks block_vectors.hex
run_test tb_xrequant_reg_top top_vectors.hex
python3 - "$build_dir" <<'PY'
import json, sys
from pathlib import Path
p=Path(sys.argv[1])
data=json.loads((p/'vector_summary.json').read_text())
data.update(status='PASS', rtl_lint='PASS',
            tests=['CFG/ZP', 'arithmetic blocks', 'instruction top'],
            simulator=(p/'tool_version.txt').read_text().strip(),
            cpu_integration='NOT IMPLEMENTED', spike_integration='NOT IMPLEMENTED',
            synthesis='NOT RUN')
(p/'rtl_report.json').write_text(json.dumps(data,indent=2)+'\n')
print('PASS: complete standalone RTL suite; report:',p/'rtl_report.json')
PY
