#!/usr/bin/env bash
# Standalone benches with no existing per-test runner.
set -euo pipefail
if (( $# == 0 )); then
    echo "Usage: bash $0 {single_pe|xtile_array|xtile_dma|xtile_dma_ram|ram_ahb_cvw|xrequant_reg_blocks} ..." >&2
    exit 2
fi
tb=$(cd "$(dirname "$0")" && pwd)
hw=$(cd "$tb/.." && pwd)
out="${BUILD_DIR:-$hw/../../build/rtl-units}"
mkdir -p "$out"
out=$(cd "$out" && pwd)
unit() {
    local top=$1
    shift
    local obj="$out/$top"
    mkdir -p "$obj"
    echo "Building $top"
    verilator --binary --timing --assert -Wno-TIMESCALEMOD -j "${JOBS:-2}" \
        --top-module "$top" --Mdir "$obj" "$@" >"$obj/build.log" 2>&1 ||
        { tail -40 "$obj/build.log"; return 1; }
    (cd "$obj" && "./V$top" "${args[@]}") | tee "$obj/simulation.log"
    grep -q '^PASS:' "$obj/simulation.log"
}
for name in "$@"; do
    args=()
    case "$name" in
        single_pe|xtile_array)
            unit "tb_$name" "$hw/xtile/single_pe.sv" "$hw/xtile/xtile_array.sv" "$tb/xtile/rtl/tb_$name.sv" ;;
        xtile_dma|xtile_dma_ram|ram_ahb_cvw)
            cvw=${CVW_ROOT:?Set CVW_ROOT to the CV-Wally checkout}
            cvw=$(cd "$cvw" && pwd)
            files=("-I$cvw/config/shared" "$cvw/src/cvw.sv")
            if [[ "$name" != ram_ahb_cvw ]]; then files+=("$hw/xtile/xtile_dma.sv"); fi
            if [[ "$name" != xtile_dma ]]; then
                files+=("$cvw"/src/generic/flop/{flopen,flopenr,flopr}.sv "$cvw/src/generic/mux.sv"
                    "$cvw/src/generic/mem/ram1p1rwbe.sv" "$cvw/src/uncore/ram_ahb.sv"
                    "$hw/xtile/xtile_ahb_arbiter.sv" "$tb/xtile/rtl/xtile_getenv.cpp")
            fi
            unit "tb_$name" "${files[@]}" "$tb/xtile/rtl/tb_$name.sv" ;;
        xrequant_reg_blocks)
            python3 "$tb/xrequant_reg/generate_rtl_vectors.py" --output-dir "$out/vectors"
            args=("+VECTORS=$out/vectors/block_vectors.hex")
            unit "tb_$name" "$hw"/xrequant_reg/xrequant_reg_{prepare,round_first,round_second,finalize}.sv \
                "$hw/xrequant_reg/unused/xrequant_reg_multiply.sv" "$tb/xrequant_reg/tb_$name.sv" ;;
        *) echo "Unknown test: $name" >&2; exit 2 ;;
    esac
done
