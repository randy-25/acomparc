#!/usr/bin/env bash
set -euo pipefail

step_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project="$(cd -- "$step_dir/../../.." && pwd)"
export CVW_ROOT="${CVW_ROOT:-$HOME/Documents/ACompArc/cvw}"
export SPIKE_XREQR="${SPIKE_XREQR:-$HOME/Documents/ACompArc/spike-xreqr-install/bin/spike}"

full_test="$project/tests/sw/full"
backends=(scalar xreqr)
for backend in "${backends[@]}"; do
    make -C "$full_test" -f Makefile.xreqr BACKEND="$backend" MODE=test REPORT=signature SPIKE="$SPIKE_XREQR" run
done
for backend in "${backends[@]}"; do
    make -C "$full_test" -f Makefile.xreqr BACKEND="$backend" MODE=test REPORT=signature rtl
done
for backend in "${backends[@]}"; do
    make -C "$full_test" -f Makefile.xreqr BACKEND="$backend" MODE=profile REPORT=signature SPIKE="$SPIKE_XREQR" run rtl
done
