#!/usr/bin/env python3
"""Independent arbitrary-precision signed multiplication vectors."""
import argparse
from pathlib import Path
import random

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    rng = random.Random(0x58514D32)
    mask = (1 << 64) - 1
    edges = [0, 1, -1, 2, -2, (1 << 63)-1, -(1 << 63),
             (1 << 32)-1, 1 << 32, -(1 << 32), (1 << 31)-1, -(1 << 31),
             0x7FFFFFFF00000000, -0x7FFFFFFF00000000]
    pairs = [(a,b) for a in edges for b in edges]
    pairs += [(rng.randrange(-(1 << 63), 1 << 63),
               rng.randrange(-(1 << 63), 1 << 63)) for _ in range(10000)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(''.join(f'{a&mask:016x} {b&mask:016x} '
                                  f'{(a*b)&((1<<128)-1):032x}\n' for a,b in pairs))
    print(f'Generated {len(pairs)} independent exact-product vectors')

if __name__ == '__main__':
    main()
