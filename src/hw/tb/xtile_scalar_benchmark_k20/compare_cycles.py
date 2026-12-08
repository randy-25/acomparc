#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Compare verified scalar and XTILE cycle reports")
    parser.add_argument("scalar", type=Path)
    parser.add_argument("xtile", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    scalar = json.loads(args.scalar.read_text())
    xtile = json.loads(args.xtile.read_text())
    if scalar["mode"] != "scalar" or xtile["mode"] != "xtile":
        raise SystemExit("Report modes are incorrect")
    if scalar["verified_outputs"] != 64 or xtile["verified_outputs"] != 64:
        raise SystemExit("Both kernels must verify all 64 outputs")
    if scalar["matrix"] != xtile["matrix"]:
        raise SystemExit("Matrix specifications differ")
    visible_speedup = scalar["total_cycles"] / xtile["total_cycles"]
    ram_speedup = scalar["ram_complete_total_cycles"] / xtile["ram_complete_total_cycles"]
    lines = [
        "8x8 K=20, signed INT8 inputs, INT32 outputs; GCC -O2 scalar baseline",
        "Mode       kernel/run cycles   total cycles   RAM-complete total",
        f"scalar     {scalar['kernel_cycles']:17d} {scalar['total_cycles']:14d} {scalar['ram_complete_total_cycles']:20d}",
        f"XTILE      {xtile['kernel_cycles']:17d} {xtile['total_cycles']:14d} {xtile['ram_complete_total_cycles']:20d}",
        f"CPU-visible completion speedup (scalar total / XTILE total): {visible_speedup:.3f}x",
        f"RAM-complete speedup (includes scalar Wally fence.i): {ram_speedup:.3f}x",
        f"Scalar cache-drain cost: {scalar['cache_drain_cycles']} cycles",
        f"Empty timer pair: scalar={scalar['timer_pair_cycles']}, XTILE={xtile['timer_pair_cycles']} cycles (not subtracted)",
        "Pointer preparation and output verification are outside both timing regions.",
        "XTILE total includes four setup instructions; both kernel timings include CSR measurement overhead.",
        "The RAM-complete scalar endpoint includes Wally's D-cache flush and I-cache invalidation, not just C stores.",
    ]
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if args.output:
        args.output.write_text(text)


if __name__ == "__main__":
    main()
