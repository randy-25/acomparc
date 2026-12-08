#!/usr/bin/env python3
"""Generate deterministic, arbitrary-precision reference vectors; no dependencies."""
import argparse
import collections
import json
import random
from pathlib import Path

MIN64, MAX64 = -(1 << 63), (1 << 63) - 1
MIN32, MAX32 = -(1 << 31), (1 << 31) - 1


class Fault(Exception):
    pass


def checked(value, stage):
    if not MIN64 <= value <= MAX64:
        raise Fault(stage)
    return value


def signed(value, width):
    value &= (1 << width) - 1
    return value - (1 << width) if value & (1 << (width - 1)) else value


def round_positive_ties(value, shift):
    # Check the specified addition, but calculate the rounded answer using
    # quotient/remainder rather than reproducing the RTL add/shift expression.
    checked(value + (1 << (shift - 1)), "round_first")
    quotient, remainder = divmod(value, 1 << shift)
    return quotient + (2 * remainder >= (1 << shift))


def round_away_ties(value, shift):
    quotient, remainder = divmod(abs(value), 1 << shift)
    rounded = quotient + (2 * remainder >= (1 << shift))
    return -rounded if value < 0 else rounded


def reference(mode, shift, raw, multiplier, zin, zout):
    valid = (0 <= mode <= 4 and
             (0 <= shift <= 31 if mode == 4 else 1 <= shift <= 63) and
             (zin == 0 and zout == 0 if mode == 0 else
              zout == 0 if mode == 3 else zin == 0) and
             (mode != 4 or 1 <= multiplier <= MAX32))
    if not valid:
        return 0, 1, "prepare"
    try:
        width = 64 if mode in (0, 1) else 8 if mode == 3 else 32
        value = signed(raw, width)
        if mode == 3:
            value -= zin
        if mode != 0:
            value = checked(value * multiplier, "multiply")
        value = round_positive_ties(value, 31 if mode == 4 else shift)
        if mode == 4:
            value = checked(round_away_ties(value, shift), "round_second")
        if mode in (0, 3):
            if not MIN32 <= value <= MAX32:
                raise Fault("int32_range")
            return value & 0xffffffff, 0, "int32"
        value = checked(value + zout, "output_add")
        category = "sat_hi" if value > 127 else "sat_lo" if value < -128 else "int8"
        return min(127, max(-128, value)) & 0xff, 0, category
    except Fault as exc:
        return 0, 1, str(exc)


def self_check():
    # Independently compare the quotient/remainder implementation with the
    # contract expression for signed samples and every supported shift.
    rng = random.Random(0x52e9)
    for shift in range(1, 64):
        samples = [-1001, -7, -5, -3, -1, 0, 1, 3, 5, 7, 1001, MIN64]
        samples += [rng.randint(MIN64, MAX64) for _ in range(40)]
        for value in samples:
            if MIN64 <= value + (1 << (shift - 1)) <= MAX64:
                assert round_positive_ties(value, shift) == (value + (1 << (shift - 1))) >> shift
    for shift in range(32):
        mask = (1 << shift) - 1
        for value in range(-513, 514):
            contract = (value >> shift) + ((value & mask) > ((mask >> 1) + (value < 0)))
            assert round_away_ties(value, shift) == contract
    assert reference(2, 2, 100, 3, 0, -5)[:2] == (70, 0)
    assert reference(0, 1, -3, 0, 0, 0)[:2] == (0xffffffff, 0)
    assert reference(4, 1, 1, 1 << 30, 0, 0)[:2] == (1, 0)
    assert reference(4, 1, -2, 1 << 30, 0, 0)[:2] == (0xff, 0)
    assert reference(1, 63, MAX64, 1, 0, 0)[1:] == (1, "round_first")


def generate():
    rng = random.Random(0x58524551)
    cases = []

    def add(tag, mode, shift, x, mul=1, zin=0, zout=0, junk=False):
        width = 64 if mode in (0, 1) else 8 if mode == 3 else 32
        raw = x & ((1 << width) - 1)
        if junk and width != 64:
            raw |= rng.getrandbits(64 - width) << width
        expected, error, category = reference(mode, shift, raw, mul, zin, zout)
        cases.append((mode, shift, raw, mul, zin, zout, expected, error, tag, category))

    for mode in range(5):
        shifts = range(32) if mode == 4 else range(1, 64)
        for shift in shifts:
            for x in (-127, -3, -1, 0, 1, 3, 127):
                add(f"m{mode}_shift{shift}_x{x}", mode, shift, x,
                    (1 << 30) if mode == 4 else 3,
                    -17 if mode == 3 else 0, -5 if mode in (1, 2, 4) else 0, junk=True)

    edges64 = [MIN64, MIN64+1, -(1 << 62), -4294967297, -4294967296,
               MIN32, -129, -128, -3, -1, 0, 1, 3, 127, 128,
               MAX32, 4294967293, 4294967294, MAX64-1, MAX64]
    for mode in (0, 1):
        for x in edges64:
            for shift in (1, 31, 32, 63):
                add(f"m{mode}_edge_{x}_s{shift}", mode, shift, x)
    for mode in (1, 2, 3):
        for x in (-2, -1, 0, 1, 2):
            for mul in (MIN64, MIN64+1, -1, 0, 1, MAX64-1, MAX64):
                add(f"m{mode}_wide_x{x}_mul{mul}", mode, 1, x, mul, junk=True)
    for zin in (MIN32, MIN32+1, -129, -128, -1, 0, 127, 128, MAX32):
        for x in (-128, -1, 0, 127):
            for mul, shift in ((1, 1), (17, 31), (-1, 1), (MAX64, 63)):
                add(f"m3_center_x{x}_z{zin}_m{mul}", 3, shift, x, mul, zin, junk=True)
    for mode in (1, 2, 4):
        for zout in (MIN32, -129, -128, -5, 0, 5, 127, 128, MAX32):
            for x in (-1001, -257, -256, -255, -3, -2, -1, 0, 1, 2, 3, 253, 254, 255, 1001):
                add(f"m{mode}_saturation_x{x}_z{zout}", mode, 1, x,
                    (1 << 30) if mode == 4 else 1, zout=zout, junk=True)
    for shift in (0, 1, 2, 30, 31):
        for x in (MIN32, -7, -5, -3, -2, -1, 0, 1, 2, 3, 5, 7, MAX32):
            for mul in (1, (1 << 30)-1, 1 << 30, (1 << 30)+1, MAX32):
                add(f"m4_two_round_x{x}_m{mul}_s{shift}", 4, shift, x, mul, junk=True)
    # Explicitly distinguish two-round mode 4 from one combined shift.
    add("m4_two_round_not_combined", 4, 1, 1, 1 << 30)
    add("m4_negative_second_tie", 4, 1, -2, 1 << 30)
    add("m0_multiplier_ignored", 0, 1, -3, MIN64)
    add("m1_negative_product_overflow", 1, 63, MIN64, 2)
    add("m1_min_times_negative_one", 1, 63, MIN64, -1)
    add("m2_min_product_fits", 2, 63, MIN32, 1 << 32, junk=True)
    add("m2_negative_product_overflow", 2, 63, MIN32, (1 << 32)+1, junk=True)

    for mode in range(8):
        shifts = (0, 1, 31, 32, 63)
        for shift in shifts:
            add(f"parameter_mode{mode}_shift{shift}", mode, shift, 1,
                (1 << 30) if mode == 4 else 1)
    for mode in range(5):
        for zin, zout in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, -1)):
            add(f"parameter_zp_m{mode}_{zin}_{zout}", mode, 1, 1, 1, zin, zout)
    for mul in (MIN64, -1, 0, 1, MAX32, MAX32+1, MAX64):
        add(f"parameter_m4_mul{mul}", 4, 0, 1, mul)

    for mode in range(5):
        for index in range(350):
            shift = rng.randrange(32) if mode == 4 else rng.randrange(1, 64)
            width = 64 if mode in (0, 1) else 8 if mode == 3 else 32
            x = signed(rng.getrandbits(width), width)
            mul = rng.choice([0, -1, 1, 3, 641059315, rng.randint(MIN64, MAX64)])
            if mode == 4:
                mul = rng.randint(1, MAX32)
            zin = rng.randint(MIN32, MAX32) if mode == 3 else 0
            zout = rng.choice([-128, -17, 0, 13, 127, MIN32, MAX32]) if mode in (1, 2, 4) else 0
            add(f"random_m{mode}_{index}", mode, shift, x, mul, zin, zout, junk=True)
    return cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    self_check()
    cases = generate()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    counts = collections.Counter()
    per_mode = collections.Counter()
    for mode, shift, raw, mul, zin, zout, expected, error, tag, category in cases:
        lines.append(f"{mode:x} {shift:02x} {raw:016x} {mul & ((1<<64)-1):016x} "
                     f"{zin & 0xffffffff:08x} {zout & 0xffffffff:08x} {expected:08x} {error:x} {tag}\n")
        counts[category] += 1
        per_mode[str(mode)] += 1
    for required in ("prepare", "multiply", "round_first", "int32_range", "sat_hi", "sat_lo", "int32", "int8"):
        assert counts[required] > 0, required
    metadata = {"seed": "0x58524551", "vectors": len(cases), "by_mode": dict(per_mode),
                "by_outcome": dict(counts), "reference_self_checks": "PASS"}
    (args.output_dir / "vectors.hex").write_text("".join(lines))
    (args.output_dir / "vector_summary.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Reference self-checks PASS; generated {len(cases)} vectors")
    print("Outcomes: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))


if __name__ == "__main__":
    main()
