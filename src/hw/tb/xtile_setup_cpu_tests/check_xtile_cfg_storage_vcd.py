#!/usr/bin/env python3
"""Additional check for the existing setup suite after u_xtile is connected.

Place beside setup_expectations.py and vcd_stream.py from xtile_setup_cpu_tests.
Run the setup suite again, then pass its newly generated VCD to this checker.
"""

import argparse
from pathlib import Path
import sys

try:
    from setup_expectations import expected_events
    from vcd_stream import CheckError, integer, read_header, snapshots
except ModuleNotFoundError as error:
    raise SystemExit(
        "Place this file inside xtile_setup_cpu_tests, beside "
        "setup_expectations.py and vcd_stream.py.") from error


FIELDS = {
    "u_xtile.w_cfg_a_type": (0, 1),
    "u_xtile.w_cfg_b_type": (1, 1),
    "u_xtile.w_cfg_tile_rows": (2, 3),
    "u_xtile.w_cfg_tile_columns": (5, 3),
    "u_xtile.w_cfg_m": (8, 10),
    "u_xtile.w_cfg_n": (18, 10),
    "u_xtile.w_cfg_k": (28, 10),
}
REQUIRED = (
    "clk", "reset", "w_xtile_cfg_we", "w_xtile_cfg_data",
    "u_xtile.u_cfg_reg.r_cfg_data", "u_xtile.w_cfg_written",
    "XTileStartM", "XTileBusy", "XTileDone", "XTileError",
    "dma_HTRANS", *FIELDS,
)


def check_vcd(path, selected_scope=None):
    expected = [event["src1"] for event in expected_events()
                if event["operation"] == "cfg"]
    saved, written, writes = 0, 0, []
    last = None

    def check_storage(values, timestamp):
        raw = integer(values["u_xtile.u_cfg_reg.r_cfg_data"], "stored CFG")
        if raw != saved:
            raise CheckError(f"At {timestamp}: stored CFG=0x{raw:016x}, expected 0x{saved:016x}")
        actual_written = integer(values["u_xtile.w_cfg_written"], "cfg_written")
        if actual_written != written:
            raise CheckError(f"At {timestamp}: cfg_written={actual_written}, expected {written}")
        for name, (shift, width) in FIELDS.items():
            wanted = (saved >> shift) & ((1 << width) - 1)
            actual = integer(values[name], name)
            if actual != wanted:
                raise CheckError(f"At {timestamp}: {name}={actual}, expected {wanted}")

    with path.open("r", encoding="ascii", errors="strict") as stream:
        codes, scope, timescale = read_header(stream, REQUIRED, selected_scope)
        for timestamp, before, after in snapshots(stream, codes):
            last = after
            if not (before["clk"] == "0" and after["clk"] == "1"):
                continue
            if after["reset"] == "1":
                if writes:
                    raise CheckError("Unexpected reset after configuration writes began")
                saved, written = 0, 0
                check_storage(after, timestamp)
                continue
            if before["reset"] != "0" or after["reset"] != "0":
                continue
            for name in ("XTileStartM", "XTileBusy", "XTileDone", "XTileError"):
                if integer(before[name], name):
                    raise CheckError(f"At {timestamp}: {name} unexpectedly asserted in setup-only test")
            if integer(before["dma_HTRANS"], "DMA HTRANS") != 0:
                raise CheckError(f"At {timestamp}: DMA should remain idle during setup-only test")
            if integer(before["w_xtile_cfg_we"], "CFG write enable"):
                index = len(writes)
                if index >= len(expected):
                    raise CheckError(f"Unexpected extra configuration write at {timestamp}")
                data = integer(before["w_xtile_cfg_data"], "CFG command payload")
                if data != expected[index]:
                    raise CheckError(f"Configuration write {index + 1}: got 0x{data:x}, expected 0x{expected[index]:x}")
                saved, written = data, 1
                writes.append((timestamp, data))
            check_storage(after, timestamp)

    if len(writes) != len(expected):
        raise CheckError(f"Observed {len(writes)}/{len(expected)} expected configuration writes")
    if last is None:
        raise CheckError("No VCD values")
    check_storage(last, "end of trace")
    print(f"PASS: CPU -> u_xtile.u_cfg_reg, writes={len(writes)}")
    print("PASS: stored CFG, decoded fields, cfg_written, reset, and hold behavior")
    print("PASS: XTILE engine and DMA remained idle during setup")
    print(f"Final CFG=0x{saved:016x}, M=1023, N=1023, K=512, tile=8x8")
    print(f"SoC scope: {scope}; timescale={timescale}")
    return writes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vcd", type=Path)
    parser.add_argument("--scope")
    args = parser.parse_args()
    try:
        check_vcd(args.vcd, args.scope)
    except (CheckError, OSError, ValueError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
