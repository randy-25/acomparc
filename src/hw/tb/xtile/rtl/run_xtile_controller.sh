#!/usr/bin/env bash
set -euo pipefail

# Run this script alongside tb_xtile_controller.sv in project/src/hw/tb/xtile/rtl/.
TB_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
CVW_ROOT=${CVW_ROOT:-${WALLY:-/home/randy/Documents/ACompArc/cvw}}
XTILE_RTL_DIR=${XTILE_RTL_DIR:-"$TB_DIR/../../../xtile"}
CONTROLLER_FILE=${CONTROLLER_FILE:-"$XTILE_RTL_DIR/xtile_controller.sv"}
VERILATOR_EXE=${VERILATOR_EXE:-verilator}
BUILD_DIR=${BUILD_DIR:-"$TB_DIR/obj_xtile_controller"}
JOBS=${JOBS:-2}
TRACE=${TRACE:-1}

# These override controller parameters in this UNIT test. They do not change
# the separate physical array RTL. Use INPUT_WIDTH=9 ACC_WIDTH=32 for that profile.
INPUT_WIDTH=${INPUT_WIDTH:-32}
ACC_WIDTH=${ACC_WIDTH:-64}
BUS_WIDTH=${BUS_WIDTH:-64}
COUNT_WIDTH=${COUNT_WIDTH:-16}
BUFFER_ADDR_WIDTH=${BUFFER_ADDR_WIDTH:-16}
CHUNK_K=${CHUNK_K:-8}
INPUT_BUFFER_BYTES=${INPUT_BUFFER_BYTES:-256}
WEIGHT_BUFFER_BYTES=${WEIGHT_BUFFER_BYTES:-256}
OUTPUT_BUFFER_BYTES=${OUTPUT_BUFFER_BYTES:-512}

for source_file in "$CVW_ROOT/src/cvw.sv" \
                   "$CVW_ROOT/config/shared/BranchPredictorType.vh" \
                   "$CONTROLLER_FILE" "$TB_DIR/tb_xtile_controller.sv"; do
    if [[ ! -f "$source_file" ]]; then
        printf 'Missing file: %s\nSet CVW_ROOT or CONTROLLER_FILE to your actual path.\n' "$source_file" >&2
        exit 1
    fi
done
if ! command -v "$VERILATOR_EXE" >/dev/null 2>&1; then
    printf 'Verilator not found: %s\nSource your CV-Wally tool environment or set VERILATOR_EXE.\n' "$VERILATOR_EXE" >&2
    exit 1
fi

trace_args=()
if [[ "$TRACE" == 1 ]]; then
    trace_args+=(--trace-fst --trace-max-array 64)
elif [[ "$TRACE" != 0 ]]; then
    printf 'TRACE must be 0 or 1.\n' >&2
    exit 1
fi

mkdir -p -- "$BUILD_DIR"
BUILD_DIR=$(cd -- "$BUILD_DIR" && pwd)
printf 'Controller: %s\nProfile: PE=%s ACC=%s BUS=%s CHUNK_K=%s\n' \
    "$CONTROLLER_FILE" "$INPUT_WIDTH" "$ACC_WIDTH" "$BUS_WIDTH" "$CHUNK_K"

# UNSIGNED is harmless for the generated lane-0 comparisons (cycle >= 0).
# Other RTL warnings stay visible; simulation mismatches terminate with $fatal.
"$VERILATOR_EXE" --binary --timing -j "$JOBS" \
    -Wno-fatal -Wno-TIMESCALEMOD -Wno-UNSIGNED \
    "${trace_args[@]}" \
    --top-module tb_xtile_controller --Mdir "$BUILD_DIR" \
    "+incdir+$CVW_ROOT/config/shared" \
    -GINPUT_WIDTH="$INPUT_WIDTH" -GACC_WIDTH="$ACC_WIDTH" \
    -GBUS_WIDTH="$BUS_WIDTH" -GCOUNT_WIDTH="$COUNT_WIDTH" \
    -GBUFFER_ADDR_WIDTH="$BUFFER_ADDR_WIDTH" -GCHUNK_K="$CHUNK_K" \
    -GINPUT_BUFFER_BYTES="$INPUT_BUFFER_BYTES" \
    -GWEIGHT_BUFFER_BYTES="$WEIGHT_BUFFER_BYTES" \
    -GOUTPUT_BUFFER_BYTES="$OUTPUT_BUFFER_BYTES" \
    "$CVW_ROOT/src/cvw.sv" "$CONTROLLER_FILE" "$TB_DIR/tb_xtile_controller.sv"

# Keep the waveform beside the executable, separate from earlier test results.
(
    cd -- "$BUILD_DIR"
    ./Vtb_xtile_controller | tee simulation.log
)
printf '\nSimulation log: %s/simulation.log\n' "$BUILD_DIR"
if [[ "$TRACE" == 1 ]]; then
    printf 'Waveform: %s/tb_xtile_controller.fst\n' "$BUILD_DIR"
fi
