#!/usr/bin/env python3
"""Differential arithmetic and architectural tests against an independent oracle."""
import collections
import json
import random
import subprocess
import sys
from pathlib import Path
import legacy_arithmetic_reference as oracle

MASK64 = (1 << 64) - 1


def encoding(op, rd=0, rs1=1, rs2=0):
    return 0x5b | (op << 12) | (rd << 7) | (rs1 << 15) | (rs2 << 20)


def cfg_ok(mode, shift):
    return mode <= 4 and (0 <= shift <= 31 if mode == 4 else 1 <= shift <= 63)


def main(binary, report):
    commands, expected, labels = [], [], []
    counts = collections.Counter()

    def emit(command, response="OK", label="setup"):
        commands.append(command); expected.append(response); labels.append(label)

    def write(reg, value):
        emit(f"WRITE {reg} {value & MASK64:x}")

    def step(word, cause=None, label="step"):
        emit(f"STEP {word:x}", f"TRAP {cause} {word:x}" if cause else "OK", label)

    def read(reg, value, label="read"):
        emit(f"READ {reg}", f"VALUE {value & MASK64:x}", label)

    def setup(mode, shift, zin=0, zout=0, reset=True):
        if reset: emit("RESET")
        write(1, mode | (shift << 3)); step(encoding(0))
        write(1, zin); write(2, zout); step(encoding(1, rs2=2))

    def conversion(raw, mul, result, cause=None, packed=False, rd=3, rs1=1, rs2=2, label="convert"):
        # Set sources first; callers use consistent values when rs1 == rs2.
        write(rs1, raw); write(rs2, mul)
        before = mul if rd == rs2 else raw if rd == rs1 else 0 if rd == 0 else 0xdeadbeef
        if rd not in (0, rs1, rs2): write(rd, before)
        word = encoding(3 if packed else 2, rd, rs1, rs2)
        step(word, cause, label)
        read(rd, 0 if rd == 0 else before if cause else result, label + ":commit")

    oracle.self_check()
    for mode, shift, raw, mul, zin, zout, answer, error, tag, category in oracle.generate():
        emit("RESET")
        write(1, mode | (shift << 3))
        step(encoding(0), None if cfg_ok(mode, shift) else 2, tag + ":cfg")
        write(1, zin); write(2, zout); step(encoding(1, rs2=2))
        cause = 2 if not cfg_ok(mode, shift) or category == "prepare" else 25 if error else None
        width = 32 if mode in (0, 3) else 8
        answer = oracle.signed(answer, width) if not error else 0
        conversion(raw, mul, answer, cause, label=tag)
        counts["legacy_scalar_vectors"] += 1

    # Every MODE/SHIFT encoding, including retained configuration on rejection.
    for mode in range(8):
        for shift in range(64):
            setup(2, 1)
            write(1, mode | (shift << 3))
            valid = cfg_ok(mode, shift)
            step(encoding(0), None if valid else 2, "cfg_exhaustive")
            am, ash = (mode, shift) if valid else (2, 1)
            mul = (1 << 30) if am == 4 else 1
            answer, error, category = oracle.reference(am, ash, 1, mul, 0, 0)
            assert not error, category
            conversion(1, mul, oracle.signed(answer, 32 if am in (0, 3) else 8))
            counts["cfg_mode_shift_encodings"] += 1
    for bit in range(9, 64):
        setup(2, 1); write(1, 10 | (1 << bit)); step(encoding(0), 2, "cfg_reserved")
        conversion(3, 1, 2)
        counts["cfg_reserved_bits"] += 1

    rng = random.Random(0x58525231)
    # P2: independent lane answers, mixed signs, all shifts, and full multipliers.
    for mode in (2, 4):
        shifts = range(1, 64) if mode == 2 else range(32)
        for shift in shifts:
            for index in range(40):
                lo = rng.getrandbits(32); hi = rng.getrandbits(32)
                mul = rng.choice([1, -1, 3, 1 << 32, (1 << 63) - 1, -(1 << 63)]) if mode == 2 else rng.randint(1, (1 << 31)-1)
                zout = rng.choice([-128, -5, 0, 127, -(1 << 31), (1 << 31)-1])
                a, ea, ca = oracle.reference(mode, shift, lo, mul, 0, zout)
                b, eb, cb = oracle.reference(mode, shift, hi, mul, 0, zout)
                setup(mode, shift, 0, zout)
                conversion(lo | (hi << 32), mul, a | (b << 8), 25 if ea or eb else None,
                           packed=True, label=f"p2_m{mode}_s{shift}_{index}_{ca}_{cb}")
                counts["packed_differential_vectors"] += 1

    # Lane-1 overflow cannot commit lane 0. Both-stage mode-4 distinguishing vector.
    setup(2, 1)
    conversion(1 | (2 << 32), 1 << 62, 0, 25, True, label="p2_second_lane_fault")
    setup(4, 1)
    conversion(1 | ((-2 & 0xffffffff) << 32), 1 << 30, 0xff01, packed=True,
               label="p2_two_round_not_combined")
    counts["packed_directed_vectors"] = 2
    for mode in (0, 1, 3):
        setup(mode, 1); conversion(1, 1, 0, 2, True, label="p2_unsupported_mode")
        counts["packed_illegal_modes"] += 1

    # Original sources must be read before rd is changed, for scalar and P2.
    for packed in (False, True):
        for rd, rs1, rs2 in ((1, 1, 2), (2, 1, 2), (1, 1, 1), (3, 1, 1),
                             (0, 1, 2), (31, 30, 29), (3, 0, 2), (3, 1, 0)):
            setup(2, 1)
            raw, mul = (3, 3) if rs1 == rs2 else ((20 | (40 << 32)) if packed else 20, 3)
            actual_raw, actual_mul = (0 if rs1 == 0 else raw), (0 if rs2 == 0 else mul)
            lo, err, _ = oracle.reference(2, 1, actual_raw, actual_mul, 0, 0)
            hi, err2, _ = oracle.reference(2, 1, actual_raw >> 32, actual_mul, 0, 0)
            assert not err and not err2
            result = lo | (hi << 8) if packed else oracle.signed(lo, 8)
            conversion(raw, mul, result, packed=packed, rd=rd, rs1=rs1, rs2=rs2,
                       label="register_alias_and_x0")
            counts["register_overlap_cases"] += 1
    setup(1, 1)
    conversion(2, 1 << 62, 0, 25, rd=0, label="x0_still_traps")
    counts["x0_trap_cases"] = 1

    for state in ("none", "cfg_only", "zp_only", "reset_after_setup"):
        emit("RESET")
        if state == "cfg_only":
            write(1, 10); step(encoding(0))
        elif state == "zp_only":
            step(encoding(1, rs1=0, rs2=0))
        elif state == "reset_after_setup":
            setup(2, 1); emit("RESET")
        conversion(20, 3, 0, 2, label="missing_setup_" + state)
        counts["setup_reset_cases"] += 1
    # ZP may precede CFG; low 32 bits only; setup reuse and updates are retained.
    emit("RESET")
    write(1, 0xaaaaaaaa00000000); write(2, 0x55555555fffffffb)
    step(encoding(1, rs2=2))
    write(1, 2 | (3 << 3)); step(encoding(0))
    conversion(20, 3, 3); conversion(-20 & MASK64, 3, -12)
    write(1, 4 | (1 << 3)); step(encoding(0))
    conversion(1, 1 << 30, -4)
    counts["retained_state_sequences"] = 1

    # Fixed-bit restrictions and reserved operations must reject malformed words.
    for op, fixed_mask in ((0, 0xfff07fff), (1, 0xfe007fff), (2, 0xfe00707f), (3, 0xfe00707f)):
        for bit in range(32):
            if not (fixed_mask & (1 << bit)) or 12 <= bit <= 14:
                continue # funct3 may select another legal instruction.
            setup(2, 1)
            write(1, 10); write(2, 1)
            word = encoding(op, rd=0 if op < 2 else 3, rs2=0 if op == 0 else 2) ^ (1 << bit)
            step(word, 2, "malformed_encoding")
            conversion(3, 1, 2) # Rejection must not corrupt retained configuration.
            counts["malformed_encoding_cases"] += 1
    for op in range(4, 8):
        setup(2, 1); step(encoding(op, rd=3, rs2=2), 2, "reserved_operation")
        counts["reserved_operations"] += 1

    completed = subprocess.run([binary], input="\n".join(commands) + "\n",
                               text=True, capture_output=True, check=True)
    actual = completed.stdout.splitlines()
    assert len(actual) == len(expected), (len(actual), len(expected), completed.stderr)
    for index, (got, want) in enumerate(zip(actual, expected)):
        if got != want:
            raise AssertionError(f"{labels[index]} at command {index}: {commands[index]}: {got!r} != {want!r}")
    data = {"status": "PASS", "seed": "0x58525231", "groups": dict(counts),
            "protocol_checks": len(commands), "rtl_simulation": "NOT RUN",
            "spike_integration": "NOT IMPLEMENTED", "cpu_rtl_integration": "NOT IMPLEMENTED"}
    Path(report).write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
