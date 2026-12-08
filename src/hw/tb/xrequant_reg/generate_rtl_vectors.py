#!/usr/bin/env python3
"""Deterministic arbitrary-precision oracle; no third-party dependencies."""
import argparse
import collections
import json
import random
from pathlib import Path
import arithmetic_reference as ref

MASK = (1 << 64) - 1


def insn(op, rd=0, r1=1, r2=0):
    return 0x5b | (op << 12) | (rd << 7) | (r1 << 15) | (r2 << 20)


class Program:
    def __init__(self):
        self.cfg = self.zp = None
        self.rows = []
        self.counts = collections.Counter()

    def action(self, action, word=0, a=0, b=0, stall=0, label="control"):
        # Action 1 resets; actions 4/5 reset an in-flight/stalled conversion.
        if action in (1, 4, 5): self.cfg = self.zp = None
        self.rows.append((action, word, a & MASK, b & MASK, 0x80001000 + 4 * len(self.rows), 0, 0, stall, label))
        self.counts[label] += 1

    def emit(self, word, a=0, b=0, stall=0, label="instruction", early=False):
        bus_a, bus_b = a & MASK, b & MASK
        a = a & MASK if (word >> 15) & 31 else 0
        b = b & MASK if (word >> 20) & 31 else 0
        cause, result = 0, 0
        if word & 0xfff07fff == 0x5b:
            mode, shift = a & 7, (a >> 3) & 63
            valid = not (a >> 9) and mode <= 4 and (shift <= 31 if mode == 4 else shift >= 1)
            if valid: self.cfg = (mode, shift)
            else: cause = 2
        elif word & 0xfe007fff == 0x105b:
            self.zp = ref.signed(a, 32), ref.signed(b, 32)
        elif word & 0xfe00707f in (0x205b, 0x305b):
            packed = word & 0x7000 == 0x3000
            if self.cfg is None or self.zp is None:
                cause = 2
            else:
                mode, shift = self.cfg
                zin, zout = self.zp
                if packed and mode not in (2, 4): cause = 2
                else:
                    v0, e0, c0 = ref.reference(mode, shift, a, ref.signed(b, 64), zin, zout)
                    if e0: cause = 2 if c0 == "prepare" else 25
                    elif packed:
                        v1, e1, c1 = ref.reference(mode, shift, a >> 32, ref.signed(b, 64), zin, zout)
                        if e1: cause = 2 if c1 == "prepare" else 25
                        else: result = v0 | (v1 << 8)
                    else:
                        result = ref.signed(v0, 32 if mode in (0, 3) else 8) & MASK
        else: cause = 2
        self.rows.append((6 if early else 0, word, bus_a, bus_b, 0x80001000 + 4 * len(self.rows), result, cause, stall, label))
        self.counts[label] += 1

    def setup(self, mode, shift, zin=0, zout=0, reset=True):
        if reset: self.action(1, label="reset")
        self.emit(insn(0), mode | (shift << 3), stall=2, label="cfg")
        self.emit(insn(1, r2=2), zin, zout, stall=1, label="set_zp")


def generate_top():
    p = Program()
    ref.self_check()
    for mode, shift, raw, mul, zin, zout, _, _, tag, _ in ref.generate():
        p.setup(mode, shift, zin, zout)
        p.emit(insn(2, 3, 1, 2), raw, mul, stall=len(tag) % 5, label="scalar_reference")
    # Complete CFG space. Rejected writes must preserve the last good setup.
    for mode in range(8):
        for shift in range(64):
            p.setup(2, 1)
            p.emit(insn(0), mode | (shift << 3), stall=3, label="cfg_all_encodings")
            active_mode = p.cfg[0]
            p.emit(insn(2, 3, 1, 2), 1, (1 << 30) if active_mode == 4 else 1,
                   label="after_cfg_validation")
    for bit in range(9, 64):
        p.setup(2, 1)
        p.emit(insn(0), 10 | (1 << bit), label="reserved_cfg_bit")
        p.emit(insn(2, 3, 1, 2), 3, 1, label="retained_after_bad_cfg")
    rng = random.Random(0x52544c31)
    for mode in (2, 4):
        for shift in (range(1, 64) if mode == 2 else range(32)):
            for _ in range(36):
                mul = rng.choice([1, -1, 3, 1 << 32, (1 << 63)-1, -(1 << 63)]) if mode == 2 else rng.randint(1, (1 << 31)-1)
                zout = rng.choice([-128, -5, 0, 127, -(1 << 31), (1 << 31)-1])
                p.setup(mode, shift, 0, zout)
                p.emit(insn(3, 3, 1, 2), rng.getrandbits(64), mul, rng.randrange(5), "packed_random")
    for raw, mul, label in ((1 | (2 << 32), 1 << 62, "lane1_fault"),
                            (2 | (1 << 32), 1 << 62, "lane0_fault")):
        p.setup(2, 1); p.emit(insn(3, 3, 1, 2), raw, mul, 4, label)
        p.emit(insn(3, 3, 1, 2), 20 | (40 << 32), 3, label="recovery_after_arithmetic_fault")
    p.setup(4, 1)
    p.emit(insn(3, 3, 1, 2), 1 | ((-2 & 0xffffffff) << 32), 1 << 30, 4, "two_round_distinguishing")
    for mode in (0, 1, 3):
        p.setup(mode, 1); p.emit(insn(3, 3, 1, 2), 1, 1, label="illegal_packed_mode")
    for packed in (False, True):
        for rd, r1, r2 in ((1, 1, 2), (2, 1, 2), (1, 1, 1), (3, 1, 1),
                           (0, 1, 2), (31, 30, 29), (3, 0, 2), (3, 1, 0)):
            p.setup(2, 1)
            a, b = (3, 3) if r1 == r2 else ((20 | (40 << 32)) if packed else 20, 3)
            p.emit(insn(3 if packed else 2, rd, r1, r2), a, b, 4, "register_fields_and_x0")
    p.setup(1, 1); p.emit(insn(2, 0, 1, 2), 2, 1 << 62, label="x0_still_faults")
    for state in ("none", "cfg", "zp"):
        p.action(1, label="reset")
        if state == "cfg": p.emit(insn(0), 10)
        if state == "zp": p.emit(insn(1, r1=0, r2=0))
        p.emit(insn(2, 3, 1, 2), 20, 3, label="missing_setup")
    p.action(1, label="reset")
    p.emit(insn(1, r2=2), 0xaaaaaaaa00000000, 0x55555555fffffffb, label="zp_before_cfg_upper_bits")
    p.emit(insn(0), 2 | (3 << 3))
    p.emit(insn(2, 3, 1, 2), 20, 3, label="zp_before_cfg_result")
    # Flush at request acceptance, each computation stage, and stalled response.
    for packed in (False, True):
        word = insn(3 if packed else 2, 3, 1, 2)
        for delay in range(8):
            p.setup(2, 1)
            p.action(2, word, 20 | (40 << 32), 3, delay, "flush_pending")
            p.emit(word, 20 | (40 << 32), 3, label="after_flush_config_retained")
        p.setup(2, 1)
        p.action(3, word, 20 | (40 << 32), 3, 3, "flush_response")
        p.emit(word, 20 | (40 << 32), 3, label="after_flush_response")
        for action in (4, 5):
            p.setup(2, 1)
            p.action(action, word, 20 | (40 << 32), 3, 3, "reset_pending_or_response")
            p.emit(word, 20 | (40 << 32), 3, label="reset_clears_setup")
    # Flushed setters MUST NOT modify retained architectural state.
    for op, a, b in ((0, 4 | (1 << 3), 0), (1, 0, 100)):
        p.setup(2, 1)
        p.action(3, insn(op, r2=2 if op else 0), a, b, 3, "flush_setter_response")
        p.emit(insn(2, 3, 1, 2), 20, 3, label="setter_flush_preserves_setup")
    # Every fixed encoding bit; funct3 changes are tested as actual operations.
    for op, mask in ((0, 0xfff07fff), (1, 0xfe007fff), (2, 0xfe00707f), (3, 0xfe00707f)):
        for bit in range(32):
            if mask & (1 << bit) and not 12 <= bit <= 14:
                p.setup(2, 1)
                p.emit(insn(op, 0 if op < 2 else 3, 1, 0 if op == 0 else 2) ^ (1 << bit),
                       10, 1, 2, "malformed_encoding")
                p.emit(insn(2, 3, 1, 2), 20, 3, label="after_bad_encoding")
    for op in range(4, 8):
        p.setup(2, 1); p.emit(insn(op, 3, 1, 2), 20, 3, label="reserved_instruction")
    # Ready may already be high before a response is produced.
    p.action(1, label="reset")
    p.emit(insn(0), 10, early=True, label="early_ready_cfg")
    p.emit(insn(1, r2=2), 0, 0, early=True, label="early_ready_zp")
    p.emit(insn(2, 3, 1, 2), 20, 3, early=True, label="early_ready_scalar")
    p.emit(insn(3, 3, 1, 2), 20 | (40 << 32), 3, early=True, label="early_ready_packed")
    p.emit(insn(2, 0, 1, 2), 2, 1 << 62, early=True, label="early_ready_fault")
    return p


def generate_blocks():
    rng = random.Random(0x424c4f43)
    rows = []
    edges = [-(1 << 63), -(1 << 63)+1, -(1 << 31), -129, -128, -3, -1,
             0, 1, 3, 127, 128, (1 << 31)-1, (1 << 63)-1]
    for index in range(5000):
        mode = index % 8
        shift = index % 64
        raw = rng.getrandbits(64)
        mul = rng.choice(edges)
        zin = rng.choice([-(1 << 31), (1 << 31)-1, -17, 0])
        zout = rng.choice([-(1 << 31), (1 << 31)-1, -5, 0])
        x = ref.signed(raw, 64 if mode <= 1 else 8 if mode == 3 else 32)
        prepared = x - zin if mode == 3 else x if mode <= 4 else 0
        product = prepared if mode == 0 else prepared * mul
        # Exercise first-round checks with independent 128-bit products too.
        probe = product if index % 2 else rng.choice(edges + [1 << 63, -(1 << 63)-1, 1 << 100])
        first, first_error = 0, 0
        try:
            if not shift: raise ref.Fault("shift")
            first = ref.round_positive_ties(ref.checked(probe, "product"), shift)
        except ref.Fault: first_error = 1
        value = rng.choice(edges)
        second = ref.round_away_ties(value, shift) if shift else value
        final, final_error = 0, 0
        if mode in (0, 3):
            if not ref.MIN32 <= value <= ref.MAX32: final_error = 1
            else: final = value
        else:
            total = value + zout
            if not ref.MIN64 <= total <= ref.MAX64: final_error = 1
            else: final = min(127, max(-128, total))
        rows.append((mode, raw, mul & MASK, zin & 0xffffffff, zout & 0xffffffff, shift,
                     probe & ((1 << 128)-1), value & MASK, prepared & MASK,
                     product & ((1 << 128)-1), first & MASK, first_error,
                     second & MASK, final & MASK, final_error))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    p = generate_top()
    (args.output_dir / "top_vectors.hex").write_text("".join(
        " ".join(f"{v:x}" for v in row[:-1]) + "\n" for row in p.rows))
    blocks = generate_blocks()
    (args.output_dir / "block_vectors.hex").write_text("".join(
        " ".join(f"{v:x}" for v in row) + "\n" for row in blocks))
    metadata = {"top_rows": len(p.rows), "top_groups": dict(p.counts),
                "block_rows": len(blocks), "reference_self_checks": "PASS",
                "seeds": ["0x52544c31", "0x424c4f43"]}
    (args.output_dir / "vector_summary.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__": main()
