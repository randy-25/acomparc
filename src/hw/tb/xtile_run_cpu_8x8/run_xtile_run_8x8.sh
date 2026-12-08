#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
CVW_ROOT=${CVW_ROOT:-/home/randy/Documents/ACompArc/cvw}
WALLYCONF=${WALLYCONF:-rv64gc}
RISCV_GCC=${RISCV_GCC:-riscv64-unknown-elf-gcc}
RISCV_OBJDUMP=${RISCV_OBJDUMP:-riscv64-unknown-elf-objdump}
BUILD_DIR=${BUILD_DIR:-"$SCRIPT_DIR/build"}

for tool in "$RISCV_GCC" "$RISCV_OBJDUMP" wsim python3 rg; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        printf 'Required tool not found: %s\nSource your Wally environment first.\n' "$tool" >&2
        exit 1
    fi
done
if [[ ! -r "$CVW_ROOT/examples/C/common/test.ld" ]]; then
    printf 'Linker script not found under %s\nSet CVW_ROOT.\n' "$CVW_ROOT" >&2
    exit 1
fi
if ! rg -q 'xtile_watchdog_prefix' "$CVW_ROOT/testbench/testbench.sv"; then
    printf 'First REPLACE the old watchdog with watchdog_block.txt inside module testbench.\nThe old watchdog recognizes only the 1x1 ELF; this version also recognizes 8x8.\n' >&2
    exit 1
fi
mkdir -p -- "$BUILD_DIR"
BUILD_DIR=$(cd -- "$BUILD_DIR" && pwd)
CVW_ROOT=$(cd -- "$CVW_ROOT" && pwd)
export WALLY="$CVW_ROOT"
ELF="$BUILD_DIR/test_xtile_run_8x8.elf"

"$RISCV_GCC" -march=rv64im_zicsr -mabi=lp64 -mcmodel=medany \
    -g -nostdlib -nostartfiles -static \
    -Wl,--build-id=none -Wl,--no-relax \
    -T "$CVW_ROOT/examples/C/common/test.ld" \
    "$SCRIPT_DIR/test_xtile_run_8x8.S" -o "$ELF"
"$RISCV_OBJDUMP" -d "$ELF" > "$BUILD_DIR/test_xtile_run_8x8.dis"
"$RISCV_OBJDUMP" -t "$ELF" > "$BUILD_DIR/test_xtile_run_8x8.sym"
printf 'ELF: %s\nTest: 8x8 K=8, signed INT8 inputs, zero points=0, 64 INT32 outputs\n' "$ELF"

RUN_STARTED=$(python3 -c 'import time; print(time.time())')
set +e
(
    cd -- "$BUILD_DIR"
    wsim "$WALLYCONF" "$ELF" --sim verilator --vcd
) 2>&1 | tee "$BUILD_DIR/wsim.log"
SIM_STATUS=${PIPESTATUS[0]}
set -e

CHECK_ARGS=(--symbols "$BUILD_DIR/test_xtile_run_8x8.sym" --fixture "$SCRIPT_DIR/matrix_fixture.json")
if [[ -n ${VCD_PATH:-} ]]; then
    CHECK_ARGS+=("$VCD_PATH")
else
    CHECK_ARGS+=(--cvw-root "$CVW_ROOT" --build-dir "$BUILD_DIR" --since "$RUN_STARTED")
fi
python3 "$SCRIPT_DIR/check_xtile_run_8x8_vcd.py" "${CHECK_ARGS[@]}"
if [[ "$SIM_STATUS" -ne 0 ]]; then
    printf 'wsim returned status %s; inspect %s/wsim.log\n' "$SIM_STATUS" "$BUILD_DIR" >&2
    exit "$SIM_STATUS"
fi
