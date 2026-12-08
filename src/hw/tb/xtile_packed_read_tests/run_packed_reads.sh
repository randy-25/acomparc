#!/usr/bin/env bash
set -euo pipefail

TB_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
CVW_ROOT=${CVW_ROOT:-${WALLY:-/home/randy/Documents/ACompArc/cvw}}
XTILE_RTL_DIR=${XTILE_RTL_DIR:-"$CVW_ROOT/../model/project/src/hw/xtile"}
VERILATOR_EXE=${VERILATOR_EXE:-verilator}
INPUT_WIDTH=${INPUT_WIDTH:-32}
ACC_WIDTH=${ACC_WIDTH:-64}
CHUNK_K=${CHUNK_K:-8}
COUNT_WIDTH=${COUNT_WIDTH:-16}
BUFFER_ADDR_WIDTH=${BUFFER_ADDR_WIDTH:-16}
INPUT_BUFFER_BYTES=${INPUT_BUFFER_BYTES:-$((8 * CHUNK_K * 4))}
WEIGHT_BUFFER_BYTES=${WEIGHT_BUFFER_BYTES:-$((8 * CHUNK_K * 4))}
OUTPUT_BUFFER_BYTES=${OUTPUT_BUFFER_BYTES:-512}
RAM_LATENCY=${RAM_LATENCY:-2}
TRACE=${TRACE:-1}
JOBS=${JOBS:-2}
BUILD_DIR=${BUILD_DIR:-"$TB_DIR/obj_xtile_packed_reads_${INPUT_WIDTH}_${ACC_WIDTH}_lat${RAM_LATENCY}"}

sources=(
    "$CVW_ROOT/src/cvw.sv"
    "$CVW_ROOT/src/generic/flop/flopen.sv"
    "$CVW_ROOT/src/generic/flop/flopenr.sv"
    "$CVW_ROOT/src/generic/flop/flopr.sv"
    "$CVW_ROOT/src/generic/mux.sv"
    "$CVW_ROOT/src/generic/mem/ram1p1rwbe.sv"
    "$CVW_ROOT/src/uncore/ram_ahb.sv"
    "$XTILE_RTL_DIR/single_pe.sv"
    "$XTILE_RTL_DIR/xtile_array.sv"
    "$XTILE_RTL_DIR/xtile_cfg_reg.sv"
    "$XTILE_RTL_DIR/xtile_controller.sv"
    "$XTILE_RTL_DIR/xtile_dma.sv"
    "$XTILE_RTL_DIR/xtile_operand_buffer.sv"
    "$XTILE_RTL_DIR/xtile_a_buffer.sv"
    "$XTILE_RTL_DIR/xtile_bt_buffer.sv"
    "$XTILE_RTL_DIR/xtile_c_buffer.sv"
    "$XTILE_RTL_DIR/xtile_top.sv"
    "$XTILE_RTL_DIR/xtile_ahb_arbiter.sv"
    "$TB_DIR/tb_xtile_packed_reads.sv"
    "$TB_DIR/xtile_top_getenv.cpp"
)
for source_file in "${sources[@]}" "$CVW_ROOT/config/shared/BranchPredictorType.vh"; do
    if [[ ! -r "$source_file" ]]; then
        printf 'Missing source: %s\nSet CVW_ROOT / XTILE_RTL_DIR or adjust the sources array to match your filenames.\n' "$source_file" >&2
        exit 1
    fi
done
if ! command -v "$VERILATOR_EXE" >/dev/null 2>&1; then
    printf 'Verilator not found. Source your CV-Wally tool environment or set VERILATOR_EXE.\n' >&2
    exit 1
fi
trace_args=()
if [[ "$TRACE" == 1 ]]; then
    trace_args=(--trace-fst --trace-max-array 64 -DXTILE_TRACE_FST)
elif [[ "$TRACE" != 0 ]]; then
    printf 'TRACE must be 0 or 1.\n' >&2
    exit 1
fi
mkdir -p -- "$BUILD_DIR"
BUILD_DIR=$(cd -- "$BUILD_DIR" && pwd)
printf 'XTILE RTL: %s\nPE=%s ACC=%s CHUNK_K=%s RAM_LATENCY=%s\n' \
    "$XTILE_RTL_DIR" "$INPUT_WIDTH" "$ACC_WIDTH" "$CHUNK_K" "$RAM_LATENCY"

"$VERILATOR_EXE" --binary --timing --assert -j "$JOBS" \
    -Wno-TIMESCALEMOD \
    "${trace_args[@]}" \
    "+incdir+$CVW_ROOT/config/shared" \
    --top-module tb_xtile_packed_reads --Mdir "$BUILD_DIR" \
    -GINPUT_WIDTH="$INPUT_WIDTH" -GACC_WIDTH="$ACC_WIDTH" \
    -GCHUNK_K="$CHUNK_K" -GCOUNT_WIDTH="$COUNT_WIDTH" \
    -GBUFFER_ADDR_WIDTH="$BUFFER_ADDR_WIDTH" \
    -GINPUT_BUFFER_BYTES="$INPUT_BUFFER_BYTES" \
    -GWEIGHT_BUFFER_BYTES="$WEIGHT_BUFFER_BYTES" \
    -GOUTPUT_BUFFER_BYTES="$OUTPUT_BUFFER_BYTES" \
    -GRAM_LATENCY="$RAM_LATENCY" \
    "${sources[@]}"

(
    cd -- "$BUILD_DIR"
    ./Vtb_xtile_packed_reads | tee simulation.log
)
printf '\nLog: %s/simulation.log\n' "$BUILD_DIR"
if [[ "$TRACE" == 1 ]]; then
    printf 'Waveform: %s/tb_xtile_packed_reads.fst\n' "$BUILD_DIR"
fi
