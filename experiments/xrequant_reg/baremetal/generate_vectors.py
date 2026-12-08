#!/usr/bin/env python3
"""Generate architectural records with Python integer arithmetic, not Spike/RTL."""
import argparse
import collections
import json
import random
from pathlib import Path
import arithmetic_reference as ref

MASK = (1 << 64) - 1
SENTINEL = 0x8877665544332211
OPS = ['cfg', 'zp', 'scalar', 'p2', 'reserved', 'bad_funct7',
       'bad_cfg_rd', 'bad_cfg_rs2', 'bad_zp_rd', 'scalar_x0', 'p2_x0',
       'scalar_r1', 'scalar_r2', 'p2_r1', 'p2_r2', 'scalar_all',
       'p2_all', 'scalar_same', 'p2_same']
PACKED = {3, 10, 13, 14, 16, 18}


def valid_cfg(cfg):
    mode, shift = cfg & 7, (cfg >> 3) & 63
    return cfg >> 9 == 0 and mode <= 4 and (shift <= 31 if mode == 4 else shift >= 1)


class Records:
    def __init__(self):
        self.cfg = None
        self.zp = None
        self.rows = []
        self.metadata = []

    def add(self, op, raw=0, multiplier=0, tag=''):
        raw, multiplier = raw & MASK, multiplier & MASK
        before = raw if op in (11, 13, 15, 16) else multiplier if op in (12, 14) else SENTINEL
        result, cause = before, 0
        if op == 0:
            if valid_cfg(raw):
                self.cfg = raw
            else:
                cause = 2
        elif op == 1:
            self.zp = ref.signed(raw, 32), ref.signed(multiplier, 32)
        elif op in (4, 5, 6, 7, 8):
            cause = 2
        else:
            mul = ref.signed(raw if op in (15, 16, 17, 18) else multiplier, 64)
            if self.cfg is None or self.zp is None:
                cause = 2
            else:
                mode, shift = self.cfg & 7, (self.cfg >> 3) & 63
                if op in PACKED and mode not in (2, 4):
                    cause = 2
                else:
                    values = []
                    for lane in range(2 if op in PACKED else 1):
                        value, error, category = ref.reference(mode, shift, raw >> (32*lane), mul, *self.zp)
                        if error:
                            cause = 2 if category == 'prepare' else 25
                            break
                        values.append(value)
                    if not cause and op not in (9, 10):
                        result = ((values[0] & 255) | ((values[1] & 255) << 8)) if op in PACKED else ref.signed(values[0], 32 if mode in (0, 3) else 8) & MASK
        self.rows.append((op, raw, multiplier, result, cause))
        self.metadata.append({'index': len(self.rows)-1, 'operation': OPS[op], 'tag': tag, 'cause': cause})

    def setup(self, mode, shift, zin=0, zout=0, tag='setup'):
        self.add(0, mode | (shift << 3), tag=tag+'_cfg')
        self.add(1, zin, zout, tag=tag+'_zp')


def generate(suite):
    r = Records()
    r.add(2, 20, 3, 'both_setup_flags_missing')
    if suite == 'cfg-first':
        r.add(0, 26, tag='cfg_without_zp')
        r.add(2, 20, 3, 'zp_flag_missing')
        r.add(3, 20, 3, 'packed_zp_flag_missing')
        r.add(1, 0, -5, 'supply_zp')
        r.add(2, 20, 3, 'both_flags_present')
        return r
    r.add(1, 0, -5, 'zp_without_cfg')
    r.add(2, 20, 3, 'cfg_flag_missing')
    r.add(3, 20, 3, 'packed_cfg_flag_missing')
    r.setup(2, 3, zout=-5)
    # All low-nine-bit configurations, plus every reserved upper bit. Every
    # rejected CFG is followed by an operation that checks retained settings.
    for cfg in range(512):
        r.add(0, cfg, tag=f'cfg_encoding_{cfg}')
        if not valid_cfg(cfg):
            r.add(2, 20, 3, f'cfg_rejection_retains_{cfg}')
    r.setup(2, 3, zout=-5)
    for bit in range(9, 64):
        r.add(0, 26 | (1 << bit), tag=f'cfg_reserved_bit_{bit}')
        r.add(2, 20, 3, f'cfg_reserved_retains_{bit}')

    # Original scalar reference vectors include every legal shift, arithmetic
    # boundaries, two-stage mode4 ties, ignored upper bits, and deterministic RNG.
    for mode, shift, raw, mul, zin, zout, expected, error, tag, category in ref.generate():
        if not valid_cfg(mode | (shift << 3)):
            continue  # Invalid CFG is tested above; it cannot replace old CFG.
        r.setup(mode, shift, zin, zout, tag)
        r.add(2, raw, mul, tag)
        if not error:
            width = 32 if mode in (0, 3) else 8
            assert r.rows[-1][3] == ref.signed(expected, width) & MASK
        else:
            assert r.rows[-1][4] == (2 if category == 'prepare' else 25)

    rng = random.Random(0x58525032)
    for mode in (2, 4):
        shifts = range(1, 64) if mode == 2 else range(32)
        for shift in shifts:
            r.setup(mode, shift, zout=-5)
            for lane0, lane1 in ((20, 40), (-3, -1), (ref.MIN32, ref.MAX32), (1, -2)):
                raw = ((lane1 & 0xffffffff) << 32) | (lane0 & 0xffffffff)
                r.add(3, raw, (1 << 30) if mode == 4 else 3, f'p2_m{mode}_shift{shift}')
        for index in range(500):
            shift = rng.randrange(1, 64) if mode == 2 else rng.randrange(32)
            mul = rng.randint(1, ref.MAX32) if mode == 4 else rng.choice([0, 3, -1, 1 << 62, rng.getrandbits(64)])
            r.setup(mode, shift, zout=rng.choice([0, -5, -128, 127, ref.MIN32, ref.MAX32]))
            r.add(3, rng.getrandbits(64), mul, f'p2_random_m{mode}_{index}')

    # Complete destination/source overlap combinations, x0 semantics, and
    # all-or-nothing packed results when either lane overflows.
    for mode in (2, 4):
        r.setup(mode, 3 if mode == 2 else 1, zout=-5)
        mul = 3 if mode == 2 else 1 << 30
        for op in (2, 3, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18):
            r.add(op, (40 << 32) | 20 if op in PACKED else 20, mul, 'register_overlap')
    r.setup(2, 1)
    for raw in ((2 << 32) | 1, (1 << 32) | 2):
        for op in (3, 10, 13, 14):
            r.add(op, raw, 1 << 62, 'p2_either_lane_overflow_atomic')
    r.add(9, 2, 1 << 62, 'scalar_x0_still_overflows')
    for mode in (0, 1, 3):
        r.setup(mode, 1)
        r.add(3, 20, 3, 'packed_illegal_mode')
    r.setup(2, 3, zout=-5)
    for op in (4, 5, 6, 7, 8):
        r.add(op, 26, 3, 'malformed_instruction')
        r.add(2, 20, 3, 'malformed_retains_setup')
    # SET_ZP reads signed low32 bits, ignoring upper32 on each source.
    r.add(1, 0xffffffff00000000, 0x12345678fffffffb, 'zp_ignored_upper_bits')
    r.add(2, 20, 3, 'zp_signed_low32')
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--suite', choices=['full', 'cfg-first'], default='full')
    args = p.parse_args()
    ref.self_check()
    r = generate(args.suite)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lines = ['.balign 8\n.globl test_records, test_records_end\ntest_records:\n']
    lines += ['    .dword ' + ', '.join(f'0x{x:016x}' for x in row) + '\n' for row in r.rows]
    lines.append('test_records_end:\n')
    (args.output_dir / 'vectors.inc').write_text(''.join(lines))
    (args.output_dir / 'records.json').write_text(json.dumps(r.rows) + '\n')
    (args.output_dir / 'cases.json').write_text(json.dumps(r.metadata, indent=2) + '\n')
    summary = {'suite': args.suite, 'records': len(r.rows), 'operations': dict(collections.Counter(OPS[row[0]] for row in r.rows)),
               'expected_traps': dict(collections.Counter(str(row[4]) for row in r.rows if row[4])),
               'reference_self_checks': 'PASS'}
    (args.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
