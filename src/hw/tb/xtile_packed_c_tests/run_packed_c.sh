#!/usr/bin/env bash
set -euo pipefail
TB_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
CVW_ROOT=${CVW_ROOT:-${WALLY:-/home/randy/Documents/ACompArc/cvw}}
XTILE_RTL_DIR=${XTILE_RTL_DIR:-"$CVW_ROOT/../model/project/src/hw/xtile"}
VERILATOR_EXE=${VERILATOR_EXE:-verilator}
TRACE=${TRACE:-1}
JOBS=${JOBS:-2}
RUN_INTEGRATION=${RUN_INTEGRATION:-1}
for source_file in "$CVW_ROOT/src/cvw.sv" "$CVW_ROOT/config/shared/BranchPredictorType.vh" \
    "$XTILE_RTL_DIR/xtile_c_buffer.sv" "$TB_DIR/tb_xtile_c_buffer_packed.sv"; do
    if [[ ! -r "$source_file" ]]; then
        printf 'Missing source: %s\nSet CVW_ROOT / XTILE_RTL_DIR to match your checkout.\n' "$source_file" >&2
        exit 1
    fi
done
if ! command -v "$VERILATOR_EXE" >/dev/null 2>&1; then
    printf 'Verilator not found. Source your tool environment or set VERILATOR_EXE.\n' >&2
    exit 1
fi
trace_args=()
if [[ "$TRACE" == 1 ]]; then
    trace_args=(--trace-fst --trace-max-array 64 -DXTILE_TRACE_FST)
elif [[ "$TRACE" != 0 ]]; then
    printf 'TRACE must be 0 or 1.\n' >&2; exit 1
fi
if [[ "$RUN_INTEGRATION" != 0 && "$RUN_INTEGRATION" != 1 ]]; then
    printf 'RUN_INTEGRATION must be 0 or 1.\n' >&2; exit 1
fi
for unit_config in 64_64 32_64 64_32; do
    unit_bus=${unit_config%_*}
    unit_acc=${unit_config#*_}
    unit_build="$TB_DIR/obj_c_buffer_packed_${unit_config}"
    mkdir -p -- "$unit_build"
    printf '\nC-buffer unit test: BUS=%s ACC=%s\n' "$unit_bus" "$unit_acc"
    "$VERILATOR_EXE" --binary --timing --assert -j "$JOBS" -Wno-TIMESCALEMOD \
        "${trace_args[@]}" "+incdir+$CVW_ROOT/config/shared" \
        --top-module tb_xtile_c_buffer_packed --Mdir "$unit_build" \
        -GBUS_WIDTH="$unit_bus" -GACC_WIDTH="$unit_acc" \
        "$CVW_ROOT/src/cvw.sv" "$XTILE_RTL_DIR/xtile_c_buffer.sv" \
        "$TB_DIR/tb_xtile_c_buffer_packed.sv"
    (
        cd -- "$unit_build"
        ./Vtb_xtile_c_buffer_packed | tee simulation.log
    )
done
if [[ "$RUN_INTEGRATION" == 1 ]]; then
    printf '\nRunning the 56-case XTILE + arbiter + RAM integration suite.\n'
    CVW_ROOT="$CVW_ROOT" XTILE_RTL_DIR="$XTILE_RTL_DIR" \
        VERILATOR_EXE="$VERILATOR_EXE" TRACE="$TRACE" JOBS="$JOBS" \
        bash "$TB_DIR/run_integration.sh"
fi
