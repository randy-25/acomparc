#!/usr/bin/env python3
"""Check the CPU -> XTILE -> DMA -> RAM -> CPU 8x8, K=8 test."""

import argparse
import json
from pathlib import Path
import sys

from vcd_stream import CheckError, find_vcd, integer, read_header, snapshots


MASK64 = (1 << 64) - 1
CFG = (8 << 28) | (8 << 18) | (8 << 8) | (7 << 5) | (7 << 2)
REQUIRED = (
    "clk", "reset", "XTileStartM", "XTileBusy", "XTileDone", "XTileError",
    "XTileRunM", "r_xtile_a_base", "r_xtile_bt_base", "r_xtile_c_base",
    "r_xtile_ab_written", "r_xtile_c_written", "r_xtile_zp_written",
    "r_xtile_a_zp", "r_xtile_b_zp", "u_xtile.w_cfg_written",
    "u_xtile.u_cfg_reg.r_cfg_data",
    "core.InstrValidM", "core.PCM", "core.StallF", "core.StallD",
    "core.StallE", "core.StallM", "core.StallW", "core.FlushW", "core.TrapM",
    "core.ieu.dp.RegWriteW", "core.ieu.dp.RdW", "core.ieu.dp.ResultW",
    "u_xtile_ahb_arbiter.owner", "HADDR", "HTRANS", "HWRITE", "HSIZE",
    "HBURST", "HREADY", "HRESP", "HRDATA", "HWDATA", "HWSTRB",
    "u_xtile.w_dma_cmd_valid", "u_xtile.w_dma_cmd_ready",
    "u_xtile.w_dma_cmd_address", "u_xtile.w_dma_cmd_write",
    "u_xtile.w_dma_cmd_size", "u_xtile.w_dma_cmd_count",
    "u_xtile.w_dma_cmd_rows", "u_xtile.w_dma_cmd_buffer",
    "u_xtile.w_dma_cmd_row_stride",
)


def read_fixture(path):
    fixture = json.loads(path.read_text())
    if (fixture["m"], fixture["n"], fixture["k"]) != (8, 8, 8):
        raise CheckError("This test expects M=N=K=8")
    a, bt, c = fixture["a"], fixture["bt"], fixture["c"]
    if any(len(matrix) != 8 or any(len(row) != 8 for row in matrix)
           for matrix in (a, bt, c)):
        raise CheckError("Fixture matrices must all be 8x8")
    if any(not -128 <= value <= 127 for matrix in (a, bt) for row in matrix for value in row):
        raise CheckError("A/BT fixture values must fit signed INT8")
    calculated = [[sum(a[row][k] * bt[col][k] for k in range(8))
                   for col in range(8)] for row in range(8)]
    if calculated != c:
        raise CheckError("Fixture reference C disagrees with A x BT-transposed")
    return a, bt, [value & 0xffffffff for row in c for value in row]


def read_symbols(path):
    wanted = ("xtile_a", "xtile_bt", "xtile_c", "xtile_run_instruction")
    symbols = {}
    for line in path.read_text().splitlines():
        fields = line.split()
        if fields and fields[-1] in wanted:
            try:
                symbols[fields[-1]] = int(fields[0], 16)
            except ValueError:
                continue
    missing = [name for name in wanted if name not in symbols]
    if missing:
        raise CheckError(f"Missing ELF symbols in {path}: {missing}")
    if symbols["xtile_c"] % 64:
        raise CheckError("C must have its own aligned cache line in this test")
    return symbols


def check_vcd(path, symbols, fixture, selected_scope=None):
    a, bt, expected_c = fixture
    expected = []
    for label, matrix in (("xtile_a", a), ("xtile_bt", bt)):
        expected.extend((symbols[label] + index, 0, 0, value & 0xff)
                        for index, value in enumerate(value for row in matrix for value in row))
    expected.extend((symbols["xtile_c"] + 4 * index, 1, 2, value)
                    for index, value in enumerate(expected_c))
    expected_commands = [
        (symbols["xtile_a"], 0, 0, 8, 8, 0, 8),
        (symbols["xtile_bt"], 0, 0, 8, 8, 1, 8),
        (symbols["xtile_c"], 1, 2, 8, 8, 2, 32),
    ]
    commands = []
    cpu_c_indices = set()
    cpu_readback = []
    pending = None
    address_beats, completed = [], []
    starts, dones, markers = [], [], []
    owners = set()
    busy_edges, held_edges, cpu_c_reads = 0, 0, 0
    bus_waits = 0
    edge = 0
    try:
        with path.open("r", encoding="ascii", errors="strict") as stream:
            codes, scope, timescale = read_header(stream, REQUIRED, selected_scope)
            for timestamp, before, after in snapshots(stream, codes):
                if not (before["clk"] == "0" and after["clk"] == "1"):
                    continue
                if after["reset"] == "1":
                    if starts:
                        raise CheckError("Unexpected reset during XTILE execution")
                    pending = None
                    continue
                if before["reset"] != "0" or after["reset"] != "0":
                    continue
                edge += 1

                def pre(name):
                    return integer(before[name], f"{name} before time {timestamp}")

                if pre("core.TrapM"):
                    raise CheckError(f"Unexpected CPU trap at time {timestamp}")
                if pre("XTileError"):
                    raise CheckError(f"XTILE reported an error at time {timestamp}")
                if pre("XTileStartM"):
                    if starts:
                        raise CheckError("xtile.run launched more than once")
                    if pre("XTileBusy"):
                        raise CheckError("CPU launched while XTILE was already busy")
                    if not pre("XTileRunM") or not pre("core.InstrValidM"):
                        raise CheckError("Start without a valid run instruction in M")
                    if pre("core.PCM") != symbols["xtile_run_instruction"]:
                        raise CheckError("Start belongs to the wrong instruction PC")
                    for name in ("r_xtile_ab_written", "r_xtile_c_written",
                                 "r_xtile_zp_written", "u_xtile.w_cfg_written"):
                        if not pre(name):
                            raise CheckError(f"Missing setup at start: {name}")
                    for name, label in (("r_xtile_a_base", "xtile_a"),
                                        ("r_xtile_bt_base", "xtile_bt"),
                                        ("r_xtile_c_base", "xtile_c")):
                        if pre(name) != symbols[label]:
                            raise CheckError(f"Wrong {name} at start")
                    if pre("u_xtile.u_cfg_reg.r_cfg_data") != CFG:
                        raise CheckError("Incorrect 8x8 K=8 INT8 configuration")
                    if pre("r_xtile_a_zp") or pre("r_xtile_b_zp"):
                        raise CheckError("This smoke test requires explicit zero zero-points")
                    starts.append((edge, timestamp))

                if pre("u_xtile.w_dma_cmd_valid") and pre("u_xtile.w_dma_cmd_ready"):
                    if not starts or dones:
                        raise CheckError("DMA command issued outside the run")
                    fields = ("address", "write", "size", "count", "rows", "buffer", "row_stride")
                    command = tuple(pre("u_xtile.w_dma_cmd_" + name) for name in fields)
                    index = len(commands)
                    if index >= len(expected_commands) or command != expected_commands[index]:
                        raise CheckError(f"Incorrect/extra DMA command {index + 1}: {command}")
                    commands.append(command)

                # Check the outstanding run before consuming this edge's done.
                if starts and not dones:
                    for name in ("core.StallF", "core.StallD", "core.StallE", "core.StallM"):
                        if not pre(name):
                            raise CheckError(f"CPU released {name} before run completion at {timestamp}")
                    if not pre("XTileRunM") or not pre("core.InstrValidM"):
                        raise CheckError("The pending run instruction disappeared from M")
                    if pre("core.PCM") != symbols["xtile_run_instruction"]:
                        raise CheckError("M-stage PC changed while run was pending")
                    held_edges += 1
                busy_edges += bool(pre("XTileBusy"))

                ready = pre("HREADY")
                if not ready:
                    if pending is not None:
                        bus_waits += 1
                else:
                    # Complete the PREVIOUS address beat's data phase first.
                    if pending is not None:
                        address, write, size, owner = pending
                        if pre("HRESP"):
                            raise CheckError(f"AHB error for owner={owner}, address=0x{address:x}")
                        if pre("u_xtile_ahb_arbiter.owner") != owner:
                            raise CheckError("Arbiter changed owner before a data phase completed")
                        if owner == 1:
                            index = len(completed)
                            if index >= len(expected):
                                raise CheckError("Extra DMA data completion")
                            wanted_addr, wanted_write, wanted_size, wanted_data = expected[index]
                            if (address, write, size) != (wanted_addr, wanted_write, wanted_size):
                                raise CheckError(f"DMA transfer {index + 1} has wrong address/direction/size")
                            count = 1 << size
                            lane = address & 7
                            mask = (1 << (count * 8)) - 1
                            bus_data = pre("HWDATA") if write else pre("HRDATA")
                            data = (bus_data >> (lane * 8)) & mask
                            if data != wanted_data:
                                raise CheckError(f"DMA transfer {index + 1}: data=0x{data:x}, expected 0x{wanted_data:x}")
                            if write and pre("HWSTRB") != ((1 << count) - 1) << lane:
                                raise CheckError("Incorrect C-store byte strobes")
                            completed.append((edge, timestamp, address, write, data))
                        elif not write:
                            if not dones:
                                if symbols["xtile_c"] <= address < symbols["xtile_c"] + 256:
                                    raise CheckError("CPU read C before XTILE done")
                            else:
                                end = address + (1 << size)
                                for index, wanted in enumerate(expected_c):
                                    word_address = symbols["xtile_c"] + index * 4
                                    if address <= word_address and word_address + 4 <= end:
                                        observed = (pre("HRDATA") >> ((word_address & 7) * 8)) & 0xffffffff
                                        if observed != wanted:
                                            raise CheckError(f"CPU read wrong C[{index // 8}][{index % 8}]: 0x{observed:08x}, expected 0x{wanted:08x}")
                                        cpu_c_indices.add(index)
                                        cpu_c_reads += 1
                    pending = None

                    # Accept this edge's new address phase independently.
                    if pre("HTRANS") & 2:
                        owner = pre("u_xtile_ahb_arbiter.owner")
                        owners.add(owner)
                        address, write, size = pre("HADDR"), pre("HWRITE"), pre("HSIZE")
                        if owner == 1:
                            if not starts or dones:
                                raise CheckError("DMA issued outside the active run")
                            index = len(address_beats)
                            if index >= len(expected):
                                raise CheckError("Extra DMA address beat")
                            if (address, write, size) != expected[index][:3]:
                                raise CheckError(f"DMA address beat {index + 1}: got {(address, write, size)}, expected {expected[index][:3]}")
                            if pre("HTRANS") != 2 or pre("HBURST") != 0:
                                raise CheckError("Expected NONSEQ SINGLE DMA transfers")
                            address_beats.append((edge, address, write, size))
                        elif (symbols["xtile_c"] <= address < symbols["xtile_c"] + 256
                              and not dones):
                            raise CheckError("CPU touched C's cache line before run completion")
                        pending = (address, write, size, owner)

                if pre("XTileDone"):
                    if not starts or dones:
                        raise CheckError("Unexpected/repeated XTILE done pulse")
                    if len(completed) != len(expected):
                        raise CheckError("XTILE done arrived before all DMA transfers completed")
                    dones.append((edge, timestamp))

                writeback = (pre("core.ieu.dp.RegWriteW") and not pre("core.StallW")
                             and not pre("core.FlushW"))
                # After DONE, the program writes t0/x5 only with successive
                # loads of C. Check all 64 actual CPU results, not just cache fills.
                if writeback and dones and pre("core.ieu.dp.RdW") == 5:
                    index = len(cpu_readback)
                    if index >= 64:
                        raise CheckError("Extra CPU C-load result")
                    word = expected_c[index]
                    wanted = word if word < 0x80000000 else word | 0xffffffff00000000
                    observed = pre("core.ieu.dp.ResultW") & MASK64
                    if observed != wanted:
                        raise CheckError(f"CPU load C[{index // 8}][{index % 8}]: 0x{observed:016x}, expected 0x{wanted:016x}")
                    cpu_readback.append(observed)

                # s11=x27 is the program's explicit CPU result marker. Observe
                # valid writeback advancement, not an arbitrary register value.
                if (pre("core.ieu.dp.RegWriteW") and not pre("core.StallW")
                        and not pre("core.FlushW") and pre("core.ieu.dp.RdW") == 27):
                    value = pre("core.ieu.dp.ResultW") & MASK64
                    if value == 0 and not starts:
                        continue
                    if value != 1:
                        meaning = "C comparison failed" if value == MASK64 else "unexpected trap" if value == MASK64 - 1 else "unknown marker"
                        raise CheckError(f"CPU FAIL marker 0x{value:016x}: {meaning}")
                    if not dones or len(cpu_c_indices) != 64 or len(cpu_readback) != 64:
                        raise CheckError("CPU pass marker occurred before all 64 C elements were read back")
                    if pre("core.StallM"):
                        raise CheckError("CPU reported completion but M remains stalled")
                    markers.append((edge, timestamp))

        if len(starts) != 1 or len(dones) != 1 or len(markers) != 1:
            raise CheckError("Missing or repeated launch/done/CPU-pass event")
        if len(address_beats) != 192 or len(completed) != 192:
            raise CheckError("Expected 128 DMA reads and 64 DMA writes")
        if len(commands) != 3 or len(cpu_c_indices) != 64 or len(cpu_readback) != 64:
            raise CheckError("Missing DMA command or CPU matrix-readback coverage")
        if not busy_edges or not held_edges or not cpu_c_reads or owners != {0, 1}:
            raise CheckError("Missing busy/stall/readback/ownership coverage")
    except CheckError as error:
        raise CheckError(f"{error}\nProgress: starts={len(starts)}, done={len(dones)}, "
                         f"DMA addresses={len(address_beats)}, completions={len(completed)}, "
                         f"DMA commands={len(commands)}, CPU C elements={len(cpu_c_indices)}/64, "
                         f"CPU C loads={len(cpu_readback)}/64, "
                         f"CPU pass={len(markers)}") from error

    print("PASS: CPU launched xtile.run exactly once and held F/D/E/M while waiting")
    print("PASS: three 2D DMA commands; 128 INT8 reads and 64 INT32 writes")
    print("PASS: all 64 C elements match the signed matrix reference")
    print("PASS: done followed the final C store; CPU resumed and checked all 64 outputs")
    print("PASS: CPU and DMA both used the shared bus; CPU readback followed DMA")
    print(f"Run wait: {dones[0][0] - starts[0][0]} clock periods; busy_edges={busy_edges}, bus_wait_edges={bus_waits}")
    print(f"SoC scope: {scope}; timescale={timescale}")
    print("PASS: xtile.run CPU 8x8 K=8, C verified=64, starts=1, done=1, DMA reads=128 writes=64")
    return {"starts": starts, "dones": dones, "markers": markers,
            "completed": completed, "cpu_c_indices": cpu_c_indices,
            "cpu_readback": cpu_readback, "commands": commands}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vcd", nargs="?", type=Path)
    parser.add_argument("--symbols", required=True, type=Path)
    parser.add_argument("--fixture", type=Path, default=Path(__file__).with_name("matrix_fixture.json"))
    parser.add_argument("--scope")
    parser.add_argument("--cvw-root", type=Path)
    parser.add_argument("--build-dir", type=Path)
    parser.add_argument("--since", type=float)
    args = parser.parse_args()
    try:
        symbols = read_symbols(args.symbols)
        fixture = read_fixture(args.fixture)
        path = args.vcd
        if path is None:
            if any(value is None for value in (args.cvw_root, args.build_dir, args.since)):
                parser.error("Pass a VCD path, or --cvw-root, --build-dir and --since")
            path = find_vcd(args.cvw_root, args.build_dir, args.since)
        print(f"Checking waveform: {path}")
        check_vcd(path, symbols, fixture, args.scope)
    except (CheckError, OSError, ValueError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
