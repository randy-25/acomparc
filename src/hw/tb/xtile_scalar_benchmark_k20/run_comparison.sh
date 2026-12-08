#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
CVW_ROOT=${CVW_ROOT:-/home/randy/Documents/ACompArc/cvw}
WALLYCONF=${WALLYCONF:-rv64gc}
RISCV_GCC=${RISCV_GCC:-riscv64-unknown-elf-gcc}
RISCV_OBJDUMP=${RISCV_OBJDUMP:-riscv64-unknown-elf-objdump}
BUILD_DIR=${BUILD_DIR:-"$SCRIPT_DIR/build"}
for tool in "$RISCV_GCC" "$RISCV_OBJDUMP" python3 wsim rg; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        printf 'Required tool missing: %s\nSource your Wally environment.\n' "$tool" >&2
        exit 1
    fi
done
if ! rg -q 'xtile_watchdog_prefix' "$CVW_ROOT/testbench/testbench.sv"; then
    printf 'Use the generic watchdog_block.txt already supplied with the 8x8 test.\n' >&2
    exit 1
fi
mkdir -p -- "$BUILD_DIR"
BUILD_DIR=$(cd -- "$BUILD_DIR" && pwd)
CVW_ROOT=$(cd -- "$CVW_ROOT" && pwd)
export WALLY="$CVW_ROOT"

COMMON=(-march=rv64im_zicsr_zifencei -mabi=lp64 -mcmodel=medany -g)
"$RISCV_GCC" "${COMMON[@]}" -std=c11 -O2 -ffreestanding -fno-builtin \
    -fno-tree-loop-distribute-patterns -ffixed-s11 \
    -c "$SCRIPT_DIR/scalar_matmul.c" -o "$BUILD_DIR/scalar_matmul.o"

for mode in scalar xtile; do
    MODE_DIR="$BUILD_DIR/$mode"
    mkdir -p -- "$MODE_DIR"
    ELF="$MODE_DIR/test_xtile_run_bench_k20_${mode}.elf"
    DEFINES=()
    if [[ "$mode" == xtile ]]; then
        DEFINES=(-DBENCH_XTILE=1)
    fi
    "$RISCV_GCC" "${COMMON[@]}" "${DEFINES[@]}" -nostdlib -nostartfiles -static \
        -Wl,--build-id=none -Wl,--no-relax \
        -T "$CVW_ROOT/examples/C/common/test.ld" \
        "$SCRIPT_DIR/bench_start.S" "$SCRIPT_DIR/bench_data.S" \
        "$BUILD_DIR/scalar_matmul.o" -o "$ELF"
    "$RISCV_OBJDUMP" -d "$ELF" > "$MODE_DIR/benchmark.dis"
    "$RISCV_OBJDUMP" -t "$ELF" > "$MODE_DIR/benchmark.sym"
    printf '\nRunning %s benchmark: %s\n' "$mode" "$ELF"
    RUN_STARTED=$(python3 -c 'import time; print(time.time())')
    set +e
    (
        cd -- "$MODE_DIR"
        wsim "$WALLYCONF" "$ELF" --sim verilator --vcd
    ) 2>&1 | tee "$MODE_DIR/wsim.log"
    SIM_STATUS=${PIPESTATUS[0]}
    set -e
    python3 "$SCRIPT_DIR/check_benchmark.py" --mode "$mode" \
        --symbols "$MODE_DIR/benchmark.sym" --fixture "$SCRIPT_DIR/matrix_fixture.json" \
        --report "$MODE_DIR/result.json" \
        --cvw-root "$CVW_ROOT" --build-dir "$MODE_DIR" --since "$RUN_STARTED"
    if [[ "$SIM_STATUS" -ne 0 ]]; then
        printf 'wsim returned %s; inspect %s/wsim.log\n' "$SIM_STATUS" "$MODE_DIR" >&2
        exit "$SIM_STATUS"
    fi
done

python3 "$SCRIPT_DIR/compare_cycles.py" \
    "$BUILD_DIR/scalar/result.json" "$BUILD_DIR/xtile/result.json" \
    --output "$BUILD_DIR/comparison.txt"
printf '\nSaved comparison: %s/comparison.txt\n' "$BUILD_DIR"
