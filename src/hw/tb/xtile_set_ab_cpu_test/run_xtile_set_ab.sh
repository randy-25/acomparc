#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
CVW_ROOT=${CVW_ROOT:-/home/randy/Documents/ACompArc/cvw}
WALLYCONF=${WALLYCONF:-rv64gc}
RISCV_GCC=${RISCV_GCC:-riscv64-unknown-elf-gcc}
RISCV_OBJDUMP=${RISCV_OBJDUMP:-riscv64-unknown-elf-objdump}
BUILD_DIR=${BUILD_DIR:-"$SCRIPT_DIR/build"}

for tool in "$RISCV_GCC" "$RISCV_OBJDUMP" wsim python3; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        printf 'Required tool not found: %s\nSource your Wally tool environment first.\n' "$tool" >&2
        exit 1
    fi
done
if [[ ! -r "$CVW_ROOT/examples/C/common/test.ld" ]]; then
    printf 'CV-Wally linker script not found under: %s\nSet CVW_ROOT.\n' "$CVW_ROOT" >&2
    exit 1
fi
mkdir -p -- "$BUILD_DIR"
BUILD_DIR=$(cd -- "$BUILD_DIR" && pwd)
CVW_ROOT=$(cd -- "$CVW_ROOT" && pwd)
export WALLY="$CVW_ROOT"
ELF="$BUILD_DIR/test_xtile_set_ab.elf"

"$RISCV_GCC" \
    -march=rv64im_zicsr -mabi=lp64 -mcmodel=medany \
    -g -nostdlib -nostartfiles -static \
    -Wl,--build-id=none -Wl,--no-relax \
    -T "$CVW_ROOT/examples/C/common/test.ld" \
    "$SCRIPT_DIR/test_xtile_set_ab.S" -o "$ELF"

"$RISCV_OBJDUMP" -d "$ELF" > "$BUILD_DIR/test_xtile_set_ab.dis"
printf 'ELF: %s\nDisassembly: %s/test_xtile_set_ab.dis\n' "$ELF" "$BUILD_DIR"

# Use a start timestamp to reject old VCD files from previous simulations.
RUN_STARTED=$(python3 -c 'import time; print(time.time())')
(
    cd -- "$BUILD_DIR"
    wsim "$WALLYCONF" "$ELF" --sim verilator --vcd
) 2>&1 | tee "$BUILD_DIR/wsim.log"

if [[ -n ${VCD_PATH:-} ]]; then
    python3 "$SCRIPT_DIR/check_xtile_set_ab_vcd.py" "$VCD_PATH"
else
    python3 "$SCRIPT_DIR/check_xtile_set_ab_vcd.py" \
        --cvw-root "$CVW_ROOT" --build-dir "$BUILD_DIR" --since "$RUN_STARTED"
fi
