#!/usr/bin/env bash
set -euo pipefail

TB_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export CVW_ROOT=${CVW_ROOT:-/home/randy/Documents/ACompArc/cvw}
export XTILE_RTL_DIR=${XTILE_RTL_DIR:-"$TB_DIR/../../../xtile"}
export XTILE_TB_FILE=${XTILE_TB_FILE:-"$TB_DIR/../rtl/tb_xtile_top.sv"}
export VIVADO_PROJECT_DIR=${VIVADO_PROJECT_DIR:-"$TB_DIR/obj_vivado_xtile_top"}
VIVADO_EXE=${VIVADO_EXE:-vivado}
export XTILE_LAUNCH_SIM=1
vivado_mode=gui

usage() {
    cat <<'HELP'
Usage: bash create_xtile_vivado.sh [--gui | --batch | --create-only]

  --gui          Create/reopen project, launch simulation and keep GUI (default).
  --batch        Create/reopen project and simulate without the GUI.
  --create-only  Create/reopen project in batch mode without simulation.

Paths: CVW_ROOT, XTILE_RTL_DIR, XTILE_TB_FILE, VIVADO_PROJECT_DIR, VIVADO_EXE.
Settings: SIM_TIME=all (or 5us), INPUT_WIDTH=32, ACC_WIDTH=64, CHUNK_K=8,
          RAM_LATENCY=2, VIVADO_PART=xc7z020clg400-1, LOG_ALL_SIGNALS=0.
Source your installed Vivado settings64.sh first if 'vivado' is not on PATH.
HELP
}
for option in "$@"; do
    case "$option" in
        --gui) vivado_mode=gui; XTILE_LAUNCH_SIM=1 ;;
        --batch) vivado_mode=batch; XTILE_LAUNCH_SIM=1 ;;
        --create-only) vivado_mode=batch; XTILE_LAUNCH_SIM=0 ;;
        --help|-h) usage; exit 0 ;;
        *) printf 'Unknown option: %s\n' "$option" >&2; usage >&2; exit 2 ;;
    esac
done
if ! command -v "$VIVADO_EXE" >/dev/null 2>&1; then
    printf 'Vivado was not found. Source your Vivado settings64.sh or set VIVADO_EXE.\n' >&2
    exit 1
fi
for support_file in create_xtile_vivado.tcl xtile_top_waves.tcl \
                    xtile_top_wave_groups.tcl xtile_top_grouped.wcfg; do
    if [[ ! -r "$TB_DIR/$support_file" ]]; then
        printf 'Missing support file: %s\n' "$TB_DIR/$support_file" >&2
        exit 1
    fi
done
mkdir -p -- "$VIVADO_PROJECT_DIR"
VIVADO_PROJECT_DIR=$(cd -- "$VIVADO_PROJECT_DIR" && pwd)
export VIVADO_PROJECT_DIR
printf 'CV-Wally: %s\nXTILE RTL: %s\nTestbench: %s\nProject: %s\n' \
    "$CVW_ROOT" "$XTILE_RTL_DIR" "$XTILE_TB_FILE" "$VIVADO_PROJECT_DIR"
cd -- "$VIVADO_PROJECT_DIR"
exec "$VIVADO_EXE" -mode "$vivado_mode" \
    -source "$TB_DIR/create_xtile_vivado.tcl" \
    -log "$VIVADO_PROJECT_DIR/vivado_setup.log" \
    -journal "$VIVADO_PROJECT_DIR/vivado_setup.jou"
