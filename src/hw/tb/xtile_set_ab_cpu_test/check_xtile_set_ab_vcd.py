#!/usr/bin/env python3
"""Check one real CPU set_ab execution from a streamed Verilator VCD.

The VCD contains values AFTER each timestamp settles. To inspect a clocked
write, use enable/operands from BEFORE the rising edge, and saved registers
from AFTER that edge. This avoids mistaking the next M-stage instruction for
the one that performed the write.
"""

import argparse
from pathlib import Path
import sys


SIGNALS = (
    "clk", "reset", "w_xtile_set_ab_we", "XTileSrc1M", "XTileSrc2M",
    "r_xtile_a_base", "r_xtile_bt_base", "r_xtile_ab_written",
)


class CheckError(Exception):
    pass


def integer(value, label):
    if value is None or any(c in value.lower() for c in "xz"):
        raise CheckError(f"{label} has an unknown/missing value: {value}")
    return int(value, 2)


def read_header(stream, selected_scope):
    scopes = []
    variables = {}
    timescale = "unspecified"
    header_tokens = []
    for line in stream:
        # Header commands may span lines; declarations can share a line too.
        header_tokens.extend(line.split())
        while "$end" in header_tokens:
            end = header_tokens.index("$end")
            command, header_tokens = header_tokens[:end], header_tokens[end + 1:]
            if not command:
                continue
            if command[0] == "$scope":
                scopes.append(command[2].lstrip("\\"))
            elif command[0] == "$upscope":
                scopes.pop()
            elif command[0] == "$var":
                name = command[4].lstrip("\\")
                variables[".".join(scopes + [name])] = command[3]
            elif command[0] == "$timescale":
                timescale = " ".join(command[1:])
            elif command[0] == "$enddefinitions":
                if header_tokens:
                    raise CheckError("Unexpected data sharing the enddefinitions line")
                candidates = set()
                if selected_scope:
                    candidates.add(selected_scope.rstrip("."))
                else:
                    for path in variables:
                        if path.endswith(".r_xtile_a_base"):
                            candidates.add(path.rsplit(".", 1)[0])
                matches = []
                for scope in sorted(candidates):
                    if all(f"{scope}.{name}" in variables for name in SIGNALS):
                        matches.append(scope)
                if len(matches) != 1:
                    available = sorted(p for p in variables if any(
                        name in p for name in ("xtile", "XTile")))
                    detail = "\n".join(available[:35]) or "(none)"
                    raise CheckError(
                        f"Expected one traced SoC scope; found {matches}.\n"
                        "Use --scope with the SoC scope if multiple are present.\n"
                        "Missing signals require a trace-enabled rebuild; "
                        "absence is not a passing test.\n"
                        f"Available XTILE signals:\n{detail}")
                scope = matches[0]
                return ({name: variables[f"{scope}.{name}"] for name in SIGNALS},
                        scope, timescale)
    raise CheckError("VCD has no complete header")


def check_vcd(path, selected_scope=None):
    with path.open("r", encoding="ascii", errors="strict") as stream:
        codes, scope, timescale = read_header(stream, selected_scope)
        watched = set(codes.values())
        values = {}
        updates = {}
        timestamp = 0
        writes = []
        rising_edges = 0

        def evaluate():
            nonlocal rising_edges
            before = {name: values.get(code) for name, code in codes.items()}
            values.update(updates)
            after = {name: values.get(code) for name, code in codes.items()}
            if (before["clk"] == "0" and after["clk"] == "1"
                    and before["reset"] == "0" and after["reset"] == "0"):
                rising_edges += 1
                enabled = integer(before["w_xtile_set_ab_we"], "set_ab enable")
                if enabled:
                    src1 = integer(before["XTileSrc1M"], "source 1 before edge")
                    src2 = integer(before["XTileSrc2M"], "source 2 before edge")
                    if (src1, src2) != (0x100, 0x200):
                        raise CheckError(
                            f"At VCD time {timestamp}: wrong operands "
                            f"A=0x{src1:x}, BT=0x{src2:x}; expected 0x100, 0x200")
                    actual = (
                        integer(after["r_xtile_a_base"], "saved A after edge"),
                        integer(after["r_xtile_bt_base"], "saved BT after edge"),
                        integer(after["r_xtile_ab_written"], "AB written after edge"),
                    )
                    if actual != (0x100, 0x200, 1):
                        raise CheckError(
                            f"At VCD time {timestamp}: saved values {actual}; "
                            "expected (256, 512, 1)")
                    writes.append(timestamp)
                    if len(writes) > 1:
                        raise CheckError(f"set_ab issued more than once: {writes}")
            updates.clear()

        for raw in stream:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("#"):
                evaluate()
                timestamp = int(line[1:])
            elif line[0] in "01xXzZ":
                code = line[1:]
                if code in watched:
                    updates[code] = line[0].lower()
            elif line[0] in "bB":
                value, code = line[1:].split()
                if code in watched:
                    updates[code] = value.lower()
            # Ignore dump directives, unrelated values, and real/string data.
        evaluate()
        if len(writes) != 1:
            raise CheckError(
                f"Observed {len(writes)} set_ab writes over {rising_edges} "
                "active rising edges; expected exactly one")
        final_values = tuple(integer(values.get(codes[name]), name) for name in (
            "r_xtile_a_base", "r_xtile_bt_base", "r_xtile_ab_written"))
        if final_values != (0x100, 0x200, 1):
            raise CheckError(f"Saved pointers did not remain valid: {final_values}")
        print(f"PASS: xtile.set_ab, writes=1, A=0x100, BT=0x200, ab_written=1")
        print(f"SoC scope: {scope}")
        print(f"Write time: {writes[0]} VCD ticks; timescale={timescale}")
        return writes


def find_vcd(cvw_root, build_dir, since):
    candidates = set()
    for root in (cvw_root / "sim", build_dir):
        if root.is_dir():
            for path in root.rglob("*.vcd"):
                if path.is_file() and path.stat().st_mtime >= since:
                    candidates.add(path.resolve())
    if not candidates:
        raise CheckError(
            "No VCD from this run found. Check the wsim log, or run this "
            "checker with the explicit VCD path.")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vcd", nargs="?", type=Path)
    parser.add_argument("--scope", help="Explicit VCD SoC scope, e.g. TOP.testbench.dut")
    parser.add_argument("--cvw-root", type=Path)
    parser.add_argument("--build-dir", type=Path)
    parser.add_argument("--since", type=float)
    args = parser.parse_args()
    try:
        path = args.vcd
        if path is None:
            if any(x is None for x in (args.cvw_root, args.build_dir, args.since)):
                parser.error("Pass a VCD path, or --cvw-root, --build-dir and --since")
            path = find_vcd(args.cvw_root, args.build_dir, args.since)
        if not path.is_file():
            raise CheckError(f"VCD not found: {path}")
        print(f"Checking waveform: {path}")
        check_vcd(path, args.scope)
    except (CheckError, OSError, ValueError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
