#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
case "$1" in
    B0) proj=src/sw/backends/scalar/projection.c ;;
    B1) proj=experiments/design_space/projection4.c ;;
    X1|X2) proj=src/sw/projection.c ;;
    *) exit 2 ;;
esac
req=src/sw/backends/scalar/requantization.c
if [[ "$1" == X2 ]]; then req=src/sw/requantization.c; fi
sync=0
isa=rv64imc_zicsr_zifencei
if [[ "$2" == wally && "$1" == X* ]]; then sync=1; isa+=_zicbom; fi
out=build/design_space/$2/$1
mkdir -p "$out"
build_image() {
    local name=$1 profile=$2
    riscv64-unknown-elf-gcc -std=gnu11 -O2 -Wall -Wextra -march="$isa" -mabi=lp64 \
        -mcmodel=medany -fno-tree-loop-distribute-patterns -msmall-data-limit=0 \
        -ffreestanding -ffunction-sections -fdata-sections -DPROFILE_ONLY="$profile" \
        -DPROFILE_CASE_COUNT=2 -DXTILE_DMA_CACHE_SYNC="$sync" \
        -Isrc/sw -Iexperiments/block0/qproj tests/sw/full/start_signature.S \
        "experiments/design_space/$name.c" "$proj" "$req" -nostdlib -static \
        -T experiments/xrequant_reg/benchmark/link.ld -Wl,--no-relax,--gc-sections \
        -lgcc -o "$out/$name.elf"
}
build_image kernel 1
if [[ "$1" == X2 || "$1" == B1 ]]; then build_image random 0; fi
