#!/usr/bin/env python3
"""Verify all CPU setup commands and connected storage from a real Wally VCD."""

import argparse
from collections import Counter
from pathlib import Path
import sys

from setup_expectations import expected_events
from vcd_stream import CheckError, find_vcd, integer, read_header, snapshots


ENABLES = {"cfg": "w_xtile_cfg_we", "ab": "w_xtile_set_ab_we",
           "c": "w_xtile_set_c_we", "zp": "w_xtile_set_zp_we"}
FLAGS = {"cfg": "XTileCfgM", "ab": "XTileSetABM",
         "c": "XTileSetCM", "zp": "XTileSetZPM"}
STORED = ("r_xtile_a_base", "r_xtile_bt_base", "r_xtile_c_base",
          "r_xtile_a_zp", "r_xtile_b_zp", "r_xtile_ab_written",
          "r_xtile_c_written", "r_xtile_zp_written")
D_FLAGS = tuple("core.ieu.c." + name for name in (
    "XTileCfgD", "XTileSetABD", "XTileSetCD", "XTileSetZPD"))
E_FLAGS = tuple("core.ieu.c." + name for name in (
    "XTileCfgE", "XTileSetABE", "XTileSetCE", "XTileSetZPE"))
REQUIRED = ("clk", "reset", "XTileSrc1M", "XTileSrc2M", "XTileSetupIssueM",
            "w_xtile_cfg_data", "XTileStartM", "core.InstrValidM", "core.StallM",
            "core.FlushM", "core.TrapM", "core.FlushD", "core.FlushE",
            "core.ieu.c.LoadStallD", *ENABLES.values(), *FLAGS.values(),
            *STORED, *D_FLAGS, *E_FLAGS)


def apply_event(state, operation, a, b):
    if operation == "ab":
        state.update(r_xtile_a_base=a, r_xtile_bt_base=b, r_xtile_ab_written=1)
    elif operation == "c":
        state.update(r_xtile_c_base=a, r_xtile_c_written=1)
    elif operation == "zp":
        state.update(r_xtile_a_zp=a & 0xffffffff, r_xtile_b_zp=b & 0xffffffff,
                     r_xtile_zp_written=1)
    # CFG consumer is intentionally not instantiated yet. Its command is checked
    # below; this checker does not invent a configuration-storage register.


def check_vcd(path, selected_scope=None, allow_uncovered_flush=False):
    expected = expected_events()
    state = {name: 0 for name in STORED}
    events = []
    counts = Counter()
    case_counts = Counter()
    coverage = Counter()
    previous_event_edge = None
    previous_operation = None
    with path.open("r", encoding="ascii", errors="strict") as stream:
        codes, scope, timescale = read_header(stream, REQUIRED, selected_scope)
        last = None
        active_edges = 0
        for timestamp, before, after in snapshots(stream, codes):
            last = after
            if not (before["clk"] == "0" and after["clk"] == "1"):
                continue
            if after["reset"] == "1":
                if events:
                    raise CheckError("Unexpected reset after setup execution began")
                state = {name: 0 for name in STORED}
                for name in STORED:
                    if integer(after[name], name) != 0:
                        raise CheckError(f"Reset failed to clear {name}")
                continue
            if before["reset"] != "0" or after["reset"] != "0":
                continue
            active_edges += 1

            def pre(name):
                return integer(before[name], f"{name} before time {timestamp}")

            if events and pre("core.TrapM"):
                raise CheckError(f"Unexpected CPU trap during the setup suite at {timestamp}")

            # Report coverage separately from correctness. Counting only passing
            # writes would hide the very instructions that should be flushed.
            d_setup = any(pre(name) for name in D_FLAGS)
            e_setup = any(pre(name) for name in E_FLAGS)
            coverage["decode_setup_flush"] += bool(pre("core.FlushD") and d_setup)
            coverage["execute_setup_flush"] += bool(pre("core.FlushE") and e_setup)
            coverage["load_use_stall"] += bool(pre("core.ieu.c.LoadStallD") and d_setup)
            m_setup = any(pre(name) for name in FLAGS.values())
            coverage["stalled_setup_m"] += bool(pre("core.StallM") and m_setup)

            asserted = [operation for operation, name in ENABLES.items() if pre(name)]
            if len(asserted) > 1:
                raise CheckError(f"Multiple setup write enables at time {timestamp}: {asserted}")
            if bool(pre("XTileSetupIssueM")) != bool(asserted):
                raise CheckError(f"Setup issue/write-enable mismatch at time {timestamp}")
            if pre("XTileStartM"):
                raise CheckError(f"Setup-only program unexpectedly launched XTILE at time {timestamp}")
            if asserted:
                operation = asserted[0]
                if (not pre("core.InstrValidM") or pre("core.StallM")
                        or pre("core.FlushM") or pre("core.TrapM")):
                    raise CheckError(f"Illegal setup issue during invalid/stall/flush/trap at {timestamp}")
                if not pre(FLAGS[operation]):
                    raise CheckError(f"Write enable disagrees with operation flag at {timestamp}")
                index = len(events)
                if index >= len(expected):
                    raise CheckError(f"Extra {operation} write at {timestamp}; possible wrong-path/repeated issue")
                event = expected[index]
                actual = (operation, pre("XTileSrc1M"), pre("XTileSrc2M"))
                wanted = (event["operation"], event["src1"], event["src2"])
                if actual != wanted:
                    raise CheckError(
                        f"Event {index + 1} ({event['case']}) at time {timestamp}:\n"
                        f"got {actual[0]} src1=0x{actual[1]:016x} src2=0x{actual[2]:016x}\n"
                        f"expected {wanted[0]} src1=0x{wanted[1]:016x} src2=0x{wanted[2]:016x}")
                if operation == "cfg" and pre("w_xtile_cfg_data") != event["src1"]:
                    raise CheckError(f"Incorrect 64-bit configuration data at {timestamp}")
                apply_event(state, *actual)
                if previous_event_edge == active_edges - 1:
                    coverage["consecutive_setup_edges"] += 1
                    if operation == "ab" and previous_operation == "ab":
                        coverage["consecutive_ab_edges"] += 1
                previous_event_edge, previous_operation = active_edges, operation
                events.append((timestamp, actual))
                counts[operation] += 1
                case_counts[event["case"]] += 1

            # Verify every clock edge, including edges without writes. This
            # catches accidental updates and corruption of unrelated registers.
            for name, value in state.items():
                observed = integer(after[name], f"{name} after time {timestamp}")
                if observed != value:
                    raise CheckError(f"At {timestamp}: {name}=0x{observed:x}, expected 0x{value:x}")

        if len(events) != len(expected):
            next_case = expected[len(events)]["case"] if len(events) < len(expected) else "extra event"
            raise CheckError(f"Only {len(events)}/{len(expected)} writes observed; next case: {next_case}")
        if last is None:
            raise CheckError("Empty trace")
        for name, value in state.items():
            if integer(last[name], name) != value:
                raise CheckError(f"Final value changed unexpectedly: {name}")
        if not coverage["consecutive_ab_edges"]:
            raise CheckError("Repeated back-to-back AB instructions were not accepted on consecutive clocks")
        if not coverage["load_use_stall"]:
            raise CheckError("Load-to-setup writes passed, but no load-use stall was observed")
        flushed = coverage["decode_setup_flush"] + coverage["execute_setup_flush"]
        if not flushed and not allow_uncovered_flush:
            raise CheckError(
                "Branch skips produced the correct writes, but no decoded setup was observed being flushed. "
                "Flush coverage is incomplete; inspect the branch trace. "
                "--allow-uncovered-flush permits a partial result and reports it explicitly.")

    for case, count in case_counts.items():
        print(f"PASS: {case}, writes={count}")
    print("PASS: taken branches skipped all four setup kinds (exact command sequence checked)")
    print("PASS: connected pointer/ZP storage, written flags, and holds on non-writing clocks")
    print("PASS: CFG write-enable and 64-bit payload (CFG storage hookup remains pending)")
    print("Coverage: " + ", ".join(f"{key}={value}" for key, value in sorted(coverage.items())))
    if not flushed:
        print("PARTIAL: no setup flush observed; flush coverage was explicitly waived")
    label = "PARTIAL" if not flushed else "PASS"
    print(f"{label}: xtile CPU setup suite, writes={len(events)} "
          f"cfg={counts['cfg']} ab={counts['ab']} c={counts['c']} zp={counts['zp']}")
    print(f"SoC scope: {scope}; timescale={timescale}")
    return {"events": events, "counts": counts, "coverage": coverage}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vcd", nargs="?", type=Path)
    parser.add_argument("--scope")
    parser.add_argument("--cvw-root", type=Path)
    parser.add_argument("--build-dir", type=Path)
    parser.add_argument("--since", type=float)
    parser.add_argument("--allow-uncovered-flush", action="store_true")
    args = parser.parse_args()
    try:
        path = args.vcd
        if path is None:
            if any(value is None for value in (args.cvw_root, args.build_dir, args.since)):
                parser.error("Pass a VCD path, or --cvw-root, --build-dir and --since")
            path = find_vcd(args.cvw_root, args.build_dir, args.since)
        if not path.is_file():
            raise CheckError(f"VCD not found: {path}")
        print(f"Checking waveform: {path}")
        check_vcd(path, args.scope, args.allow_uncovered_flush)
    except (CheckError, OSError, ValueError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
