#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Compare verified scalar and XTILE cycle reports")
    parser.add_argument("scalar", type=Path)
    parser.add_argument("xtile", type=Path)
    parser.add_argument("--previous-xtile", type=Path,
                        help="Previous verified native-input, packed-input-only, or packed-I/O XTILE report")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    scalar = json.loads(args.scalar.read_text())
    xtile = json.loads(args.xtile.read_text())
    if scalar["mode"] != "scalar" or xtile["mode"] != "xtile":
        raise SystemExit("Report modes are incorrect")
    if scalar["verified_outputs"] != 4096 or xtile["verified_outputs"] != 4096:
        raise SystemExit("Both kernels must verify all 4096 outputs")
    if scalar["matrix"] != xtile["matrix"]:
        raise SystemExit("Matrix specifications differ")
    if xtile["dma_reads"] != 8704 or xtile["dma_writes"] != 2048:
        raise SystemExit("Expected 8,704 retained-A input reads and 2,048 packed C stores")
    visible_speedup = scalar["total_cycles"] / xtile["total_cycles"]
    ram_speedup = scalar["ram_complete_total_cycles"] / xtile["ram_complete_total_cycles"]
    lines = [
        "32x128 K=128, signed INT8 inputs, INT32 outputs; GCC -O2 scalar baseline",
        "Optimization measured: retained A strips, packed 64-bit reads, and packed INT32 C stores.",
        "Mode       kernel/run cycles   total cycles   RAM-complete total",
        f"scalar     {scalar['kernel_cycles']:17d} {scalar['total_cycles']:14d} {scalar['ram_complete_total_cycles']:20d}",
        f"XTILE      {xtile['kernel_cycles']:17d} {xtile['total_cycles']:14d} {xtile['ram_complete_total_cycles']:20d}",
        f"CPU-visible completion speedup (scalar total / XTILE total): {visible_speedup:.3f}x",
        f"RAM-complete speedup (includes scalar Wally fence.i): {ram_speedup:.3f}x",
        "DMA: 512 A reads + 8,192 BT reads = 8,704 input reads; C writes: 2,048.",
        f"Scalar cache-drain cost: {scalar['cache_drain_cycles']} cycles",
        f"Empty timer pair: scalar={scalar['timer_pair_cycles']}, XTILE={xtile['timer_pair_cycles']} cycles (not subtracted)",
        "Pointer preparation and output verification are outside both timing regions.",
        "XTILE total includes four setup instructions; both kernel timings include CSR measurement overhead.",
        "The RAM-complete scalar endpoint includes Wally's D-cache flush and I-cache invalidation, not just C stores.",
    ]
    if args.previous_xtile:
        previous = json.loads(args.previous_xtile.read_text())
        if (previous.get('mode') != 'xtile' or previous.get('matrix') != xtile['matrix'] or
            previous.get('verified_outputs') != 4096 or (previous.get('dma_reads'), previous.get('dma_writes')) not in
                ((131072, 4096), (16384, 4096), (16384, 2048)) or previous.get('total_cycles', 0) <= 0):
            raise SystemExit("Previous XTILE report must be a verified earlier-stage run of the same benchmark")
        old_total = previous['total_cycles']
        previous_label = {(131072,4096):'native-input',(16384,4096):'packed-input-only',(16384,2048):'packed-I/O'}[(previous['dma_reads'],previous['dma_writes'])]
        lines.extend([
            f"Previous {previous_label} XTILE total: {old_total:,} cycles (saved earlier run).",
            f"A-reuse speedup over previous XTILE: {old_total / xtile['total_cycles']:.3f}x",
            f"XTILE total-cycle reduction: {100.0 * (old_total - xtile['total_cycles']) / old_total:.2f}%",
            "Previous-report comparison assumes the same RTL settings and software build environment.",
        ])
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if args.output:
        args.output.write_text(text)


if __name__ == "__main__":
    main()
