#!/usr/bin/env bash
set -euo pipefail

experiment="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project="$(cd -- "$experiment/../.." && pwd)"
spike="${SPIKE_XREQR:-$HOME/Documents/ACompArc/spike-xreqr-install/bin/spike}"

make -C "$project/tests/sw/full" -f Makefile.xreqr \
    BACKEND=xtile-xreqr MODE=test REPORT=signature XTILE_DMA_CACHE_SYNC=0 \
    SPIKE="$spike" run
