#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
CVW_ROOT=${CVW_ROOT:-/home/randy/Documents/ACompArc/cvw}
WALLYCONF=${WALLYCONF:-rv64gc}
RISCV_GCC=${RISCV_GCC:-riscv64-unknown-elf-gcc}
RISCV_OBJDUMP=${RISCV_OBJDUMP:-riscv64-unknown-elf-objdump}
BUILD_DIR=${BUILD_DIR:-"$SCRIPT_DIR/build_a_reuse"}
PREVIOUS_XTILE_REPORT=${PREVIOUS_XTILE_REPORT:-"$SCRIPT_DIR/build_packed_io/xtile/result.json"}
MAX_CYCLES=${MAX_CYCLES:-20000000}
for tool in "$RISCV_GCC" "$RISCV_OBJDUMP" python3 wsim; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        printf 'Required tool missing: %s\nSource your Wally environment.\n' "$tool" >&2
        exit 1
    fi
done
if [[ ! "$MAX_CYCLES" =~ ^[0-9]+$ ]] || (( MAX_CYCLES < 1 || MAX_CYCLES > 1000000000 )); then
    printf 'MAX_CYCLES must be between 1 and 1000000000.\n' >&2; exit 1
fi
mkdir -p -- "$BUILD_DIR"
BUILD_DIR=$(cd -- "$BUILD_DIR" && pwd)
CVW_ROOT=$(cd -- "$CVW_ROOT" && pwd)
export WALLY="$CVW_ROOT"
python3 "$SCRIPT_DIR/install_testbench_support.py" "$CVW_ROOT/testbench/testbench.sv"
COMMON=(-march=rv64im_zicsr_zifencei -mabi=lp64 -mcmodel=medany -g)
"$RISCV_GCC" "${COMMON[@]}" -std=c11 -O2 -ffreestanding -fno-builtin \
    -fno-tree-loop-distribute-patterns -ffixed-s11 \
    -c "$SCRIPT_DIR/scalar_matmul.c" -o "$BUILD_DIR/scalar_matmul.o"
for mode in scalar xtile; do
    MODE_DIR="$BUILD_DIR/$mode"
    mkdir -p -- "$MODE_DIR"
    ELF="$MODE_DIR/test_xtile_run_qproj_${mode}.elf"
    TRACE="$MODE_DIR/compact.trace"
    DEFINES=()
    if [[ "$mode" == xtile ]]; then DEFINES=(-DBENCH_XTILE=1); fi
    "$RISCV_GCC" "${COMMON[@]}" "${DEFINES[@]}" -nostdlib -nostartfiles -static \
        -Wl,--build-id=none -Wl,--no-relax -T "$CVW_ROOT/examples/C/common/test.ld" \
        "$SCRIPT_DIR/bench_start.S" "$SCRIPT_DIR/bench_data.S" "$BUILD_DIR/scalar_matmul.o" -o "$ELF"
    "$RISCV_OBJDUMP" -d "$ELF" > "$MODE_DIR/benchmark.dis"
    "$RISCV_OBJDUMP" -t "$ELF" > "$MODE_DIR/benchmark.sym"
    # Remove only this run's disposable trace/report, so stale data cannot pass.
    rm -f -- "$TRACE" "$MODE_DIR/result.json"
    printf '\nRunning %s Q-projection-sized GEMM: %s\n' "$mode" "$ELF"
    printf -v TRACE_ARG '%q' "+XTILE_COMPACT_TRACE=$TRACE"
    set +e
    (
        cd -- "$MODE_DIR"
        wsim "$WALLYCONF" "$ELF" --sim verilator --params MAKE_VCD=0 \
            --define=-DXTILE_QPROJ_A_REUSE_V1 \
            --args "+XTILE_MAX_CYCLES=$MAX_CYCLES $TRACE_ARG"
    ) 2>&1 | tee "$MODE_DIR/wsim.log"
    SIM_STATUS=${PIPESTATUS[0]}
    set -e
    if [[ "$SIM_STATUS" -ne 0 ]]; then
        printf 'Simulation failed with status %s. Inspect %s/wsim.log\n' "$SIM_STATUS" "$MODE_DIR" >&2
        exit "$SIM_STATUS"
    fi
    if [[ ! -s "$TRACE" ]]; then
        printf 'Compact trace missing. Inspect %s/wsim.log for Verilator/make errors: wsim may return zero after a failed build. Also check testbench rebuild and plusargs.\n' "$MODE_DIR" >&2
        exit 1
    fi
    python3 "$SCRIPT_DIR/check_benchmark.py" "$TRACE" --mode "$mode" \
        --symbols "$MODE_DIR/benchmark.sym" --report "$MODE_DIR/result.json"
done
comparison_args=()
if [[ -f "$PREVIOUS_XTILE_REPORT" ]]; then
    comparison_args=(--previous-xtile "$PREVIOUS_XTILE_REPORT")
else
    printf '\nPrevious packed-I/O XTILE report not found; reporting the fresh scalar/packed comparison only.\n'
fi
python3 "$SCRIPT_DIR/compare_cycles.py" "$BUILD_DIR/scalar/result.json" \
    "$BUILD_DIR/xtile/result.json" "${comparison_args[@]}" --output "$BUILD_DIR/comparison.txt"
printf '\nSaved comparison: %s/comparison.txt\n' "$BUILD_DIR"
