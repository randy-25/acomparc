#!/usr/bin/env python3
"""Verify paired scalar/XTILE runs and collect actual mcycle measurements."""

import argparse
import json
from pathlib import Path
import sys

from vcd_stream import CheckError, find_vcd, integer, read_header, snapshots

MASK64 = (1 << 64) - 1
CFG = (20 << 28) | (8 << 18) | (8 << 8) | 0xfc
REQUIRED = (
    "clk", "reset", "core.TrapM", "core.StallW", "core.FlushW", "core.StallM",
    "core.StallF", "core.StallD", "core.StallE", "core.InstrValidM", "core.PCM",
    "core.ieu.dp.RegWriteW", "core.ieu.dp.RdW", "core.ieu.dp.ResultW",
    "XTileStartM", "XTileBusy", "XTileDone", "XTileError", "XTileRunM",
    "r_xtile_a_base", "r_xtile_bt_base", "r_xtile_c_base",
    "r_xtile_ab_written", "r_xtile_c_written", "r_xtile_zp_written",
    "r_xtile_a_zp", "r_xtile_b_zp", "u_xtile.w_cfg_written",
    "u_xtile.u_cfg_reg.r_cfg_data", "u_xtile_ahb_arbiter.owner",
    "HADDR", "HTRANS", "HWRITE", "HSIZE", "HBURST", "HREADY", "HRESP",
    "HRDATA", "HWDATA", "HWSTRB",
    "u_xtile.w_dma_cmd_valid", "u_xtile.w_dma_cmd_ready",
    "u_xtile.w_dma_cmd_address", "u_xtile.w_dma_cmd_write",
    "u_xtile.w_dma_cmd_size", "u_xtile.w_dma_cmd_count",
    "u_xtile.w_dma_cmd_rows", "u_xtile.w_dma_cmd_buffer",
    "u_xtile.w_dma_cmd_row_stride",
    "u_xtile.w_xtile_arr_clear_acc", "u_xtile.w_c_buf_capture",
)


def fixture_data(path):
    data = json.loads(path.read_text())
    a, bt, c = data["a"], data["bt"], data["c"]
    if (data["m"], data["n"], data["k"]) != (8, 8, 20):
        raise CheckError("Expected an 8x8 K=20 fixture")
    if any(len(matrix) != 8 or any(len(row) != width for row in matrix)
           for matrix, width in ((a, 20), (bt, 20), (c, 8))):
        raise CheckError("Incorrect fixture shape")
    if any(not -128 <= value <= 127 for matrix in (a, bt) for row in matrix for value in row):
        raise CheckError("A/BT fixture values must fit signed INT8")
    if c != [[sum(a[r][k] * bt[col][k] for k in range(20)) for col in range(8)] for r in range(8)]:
        raise CheckError("Incorrect fixture reference")
    return a, bt, [value & 0xffffffff for row in c for value in row]


def symbols_from(path):
    names = ("xtile_a", "xtile_bt", "xtile_c", "bench_kernel_instruction")
    values = {}
    for line in path.read_text().splitlines():
        fields = line.split()
        if fields and fields[-1] in names:
            try:
                values[fields[-1]] = int(fields[0], 16)
            except ValueError:
                continue
    if any(name not in values for name in names):
        raise CheckError(f"Required ELF symbols missing in {path}")
    if values["xtile_c"] % 64:
        raise CheckError("C is not cache-line aligned")
    return values


def check(path, mode, symbols, data, selected_scope=None):
    a, bt, gold = data
    dma_expected, expected_commands = [], []
    for k_start, depth in ((0, 8), (8, 8), (16, 4)):
        for buffer, (label, matrix) in enumerate((("xtile_a", a), ("xtile_bt", bt))):
            expected_commands.append((symbols[label] + k_start, 0, 0, depth, 8, buffer, 20))
            dma_expected += [(symbols[label] + row * 20 + k, 0, 0, matrix[row][k] & 0xff)
                             for row in range(8) for k in range(k_start, k_start + depth)]
    expected_commands.append((symbols["xtile_c"], 1, 2, 8, 8, 2, 32))
    dma_expected += [(symbols["xtile_c"] + 4 * i, 1, 2, word) for i, word in enumerate(gold)]
    commands, clear_edges, capture_edges = [], [], []
    gold_bytes = bytes(byte for word in gold for byte in word.to_bytes(4, "little"))
    ram = bytearray((0x13579bdf).to_bytes(4, "little") * 64)
    ram_written = set()
    packet, packet_open, packet_closed = [], False, False
    packet_registers = (5, 6, 7, 28, 29)
    cpu_words, cpu_ram_words = [], set()
    starts, dones, pass_markers = [], [], []
    dma_addresses, dma_completed = [], []
    pending = None
    cycles = 0
    owners = set()
    try:
        with path.open("r", encoding="ascii", errors="strict") as stream:
            codes, scope, timescale = read_header(stream, REQUIRED, selected_scope)
            for timestamp, before, after in snapshots(stream, codes):
                if not (before["clk"] == "0" and after["clk"] == "1"):
                    continue
                if after["reset"] == "1":
                    if starts or packet or packet_open:
                        raise CheckError("Unexpected reset during benchmark")
                    pending = None
                    continue
                if before["reset"] != "0" or after["reset"] != "0":
                    continue
                cycles += 1

                def pre(name):
                    return integer(before[name], f"{name} at {timestamp}")

                if pre("core.TrapM"):
                    raise CheckError("Unexpected CPU trap (check mcycle/fence.i support and instruction decode)")
                if pre("XTileError"):
                    raise CheckError("XTILE error during benchmark")
                if pre("u_xtile.w_dma_cmd_valid") and pre("u_xtile.w_dma_cmd_ready"):
                    fields = ("address", "write", "size", "count", "rows", "buffer", "row_stride")
                    command = tuple(pre("u_xtile.w_dma_cmd_" + field) for field in fields)
                    if mode != "xtile" or not starts or dones:
                        raise CheckError("DMA command outside active XTILE execution")
                    if len(commands) >= len(expected_commands) or command != expected_commands[len(commands)]:
                        raise CheckError(f"Incorrect DMA command {len(commands) + 1}: {command}")
                    commands.append(command)
                if pre("u_xtile.w_xtile_arr_clear_acc"):
                    if mode != "xtile" or not starts or dones or commands:
                        raise CheckError("Accumulator clear outside the single initial tile clear")
                    clear_edges.append(cycles)
                if pre("u_xtile.w_c_buf_capture"):
                    if mode != "xtile" or not starts or dones or len(commands) != 6 or len(dma_completed) != 320:
                        raise CheckError("C capture before all three A/BT chunks have been loaded")
                    capture_edges.append(cycles)
                if mode == "scalar":
                    if pre("XTileStartM") or pre("XTileBusy") or pre("XTileDone"):
                        raise CheckError("Scalar baseline unexpectedly activated XTILE")
                elif pre("XTileStartM"):
                    if starts or pre("XTileBusy"):
                        raise CheckError("Repeated launch or launch while busy")
                    if not pre("XTileRunM") or not pre("core.InstrValidM"):
                        raise CheckError("Launch without a valid RUN")
                    if pre("core.PCM") != symbols["bench_kernel_instruction"]:
                        raise CheckError("Launch has wrong PC")
                    if pre("u_xtile.u_cfg_reg.r_cfg_data") != CFG:
                        raise CheckError("Incorrect CFG")
                    for name in ("r_xtile_ab_written", "r_xtile_c_written", "r_xtile_zp_written", "u_xtile.w_cfg_written"):
                        if not pre(name):
                            raise CheckError(f"Missing setup: {name}")
                    for name, label in (("r_xtile_a_base", "xtile_a"), ("r_xtile_bt_base", "xtile_bt"), ("r_xtile_c_base", "xtile_c")):
                        if pre(name) != symbols[label]:
                            raise CheckError(f"Wrong pointer {name}")
                    if pre("r_xtile_a_zp") or pre("r_xtile_b_zp"):
                        raise CheckError("Expected zero zero-points")
                    starts.append(cycles)

                if mode == "xtile" and starts and not dones:
                    if any(not pre("core.Stall" + stage) for stage in ("F", "D", "E", "M")):
                        raise CheckError("CPU released a stage before XTILE completed")
                    if not pre("XTileRunM") or pre("core.PCM") != symbols["bench_kernel_instruction"]:
                        raise CheckError("RUN disappeared from M while pending")

                if pre("HREADY"):
                    if pending:
                        address, write, size, owner = pending
                        if pre("HRESP"):
                            raise CheckError(f"AHB error at 0x{address:x}")
                        if pre("u_xtile_ahb_arbiter.owner") != owner:
                            raise CheckError("Arbiter changed owner during a pending data phase")
                        if owner == 1:
                            if mode != "xtile" or len(dma_completed) >= len(dma_expected):
                                raise CheckError("Unexpected DMA completion")
                            wanted = dma_expected[len(dma_completed)]
                            value = ((pre("HWDATA") if write else pre("HRDATA")) >> ((address & 7) * 8)) & ((1 << (8 * (1 << size))) - 1)
                            if (address, write, size, value) != wanted:
                                raise CheckError(f"Incorrect DMA completion {len(dma_completed) + 1}: "
                                                 f"got {(address, write, size, value)}, expected {wanted}")
                            if write and pre("HWSTRB") != ((1 << (1 << size)) - 1) << (address & 7):
                                raise CheckError("Incorrect DMA write strobes")
                            dma_completed.append(wanted)
                        if write:
                            # Track actual RAM-visible C bytes, including scalar
                            # cache writebacks with 64-bit HSIZE and strobes.
                            bus_base = address & ~7
                            strobe, value = pre("HWSTRB"), pre("HWDATA")
                            for lane in range(8):
                                offset = bus_base + lane - symbols["xtile_c"]
                                if strobe & (1 << lane) and 0 <= offset < 256:
                                    ram[offset] = (value >> (8 * lane)) & 0xff
                                    ram_written.add(offset)
                        elif packet_closed:
                            end = address + (1 << size)
                            for i, wanted in enumerate(gold):
                                word_address = symbols["xtile_c"] + i * 4
                                if address <= word_address and word_address + 4 <= end:
                                    value = (pre("HRDATA") >> ((word_address & 7) * 8)) & 0xffffffff
                                    if value != wanted:
                                        raise CheckError(f"Incorrect post-timing RAM read C[{i // 8}][{i % 8}]")
                                    cpu_ram_words.add(i)
                    pending = None
                    if pre("HTRANS") & 2:
                        owner = pre("u_xtile_ahb_arbiter.owner")
                        address, write, size = pre("HADDR"), pre("HWRITE"), pre("HSIZE")
                        owners.add(owner)
                        if owner == 1:
                            if mode != "xtile" or not starts or dones:
                                raise CheckError("DMA transfer outside active XTILE run")
                            index = len(dma_addresses)
                            if index >= len(dma_expected) or (address, write, size) != dma_expected[index][:3]:
                                raise CheckError("Incorrect DMA address sequence")
                            if pre("HTRANS") != 2 or pre("HBURST") != 0:
                                raise CheckError("Expected SINGLE/NONSEQ DMA")
                            dma_addresses.append((address, write, size))
                        elif mode == "xtile" and symbols["xtile_c"] <= address < symbols["xtile_c"] + 256 and not dones:
                            raise CheckError("CPU touched C before XTILE completed")
                        pending = (address, write, size, owner)

                if mode == "xtile" and pre("XTileDone"):
                    if not starts or dones or len(dma_completed) != len(dma_expected):
                        raise CheckError("Premature or repeated DONE")
                    dones.append(cycles)

                if (pre("core.ieu.dp.RegWriteW") and not pre("core.StallW") and not pre("core.FlushW")):
                    register = pre("core.ieu.dp.RdW")
                    value = pre("core.ieu.dp.ResultW") & MASK64
                    if register == 27:
                        if value == 0 and not packet and not packet_open:
                            continue
                        if value == 2 and not packet_open and not packet_closed:
                            if mode == "xtile" and len(dones) != 1:
                                raise CheckError("Timing packet before XTILE completion")
                            if ram != gold_bytes or len(ram_written) != 256:
                                raise CheckError("C was not fully written to RAM by the timing packet; inspect scalar fence.i writeback")
                            packet_open = True
                        elif value == 3 and packet_open and len(packet) == 5:
                            packet_open, packet_closed = False, True
                        elif value == 1 and packet_closed:
                            if len(cpu_words) != 64 or (mode == "xtile" and len(cpu_ram_words) != 64):
                                raise CheckError("CPU success marker without full result/readback coverage")
                            pass_markers.append(cycles)
                        else:
                            raise CheckError(f"CPU failure/unexpected marker 0x{value:016x}")
                    elif packet_open:
                        if len(packet) >= 5 or register != packet_registers[len(packet)]:
                            raise CheckError("Malformed timing packet")
                        packet.append(value)
                    elif packet_closed and register == 5:
                        index = len(cpu_words)
                        if index >= 64:
                            raise CheckError("Extra CPU C-load result")
                        word = gold[index]
                        wanted = word if word < 0x80000000 else word | 0xffffffff00000000
                        if value != wanted:
                            raise CheckError(f"CPU loaded wrong C[{index // 8}][{index % 8}]")
                        cpu_words.append(value)

        if not packet_closed or len(packet) != 5 or len(pass_markers) != 1:
            raise CheckError("Missing timing packet or CPU success")
        if mode == "xtile" and (len(starts) != 1 or len(dones) != 1 or len(dma_completed) != len(dma_expected) or owners != {0, 1}):
            raise CheckError("Incomplete XTILE transfer/ownership coverage")
        if mode == "xtile" and (commands != expected_commands or len(clear_edges) != 1 or len(capture_edges) != 1):
            raise CheckError("Expected seven DMA commands, one accumulator clear, and one final C capture")
        if mode == "scalar" and (dma_completed or owners != {0}):
            raise CheckError("Scalar baseline did not exclusively use the CPU bus port")
        total_start, kernel_start, end, ram_end, pair_cost = packet
        total = (end - total_start) & MASK64
        kernel = (end - kernel_start) & MASK64
        ram_total = (ram_end - total_start) & MASK64
        if not 0 < pair_cost <= kernel <= total <= ram_total < (1 << 63):
            raise CheckError("Invalid mcycle readings; check that counters advance and timestamps are preserved")
        if mode == "xtile" and (ram_end != end or kernel < dones[0] - starts[0]):
            raise CheckError("XTILE mcycle readings disagree with run completion")
    except CheckError as error:
        raise CheckError(f"{error}\nProgress: mode={mode}, packet={len(packet)}/5, "
                         f"CPU C loads={len(cpu_words)}/64, RAM C bytes={len(ram_written)}/256, "
                         f"DMA={len(dma_completed)}/{len(dma_expected)}, commands={len(commands)}/7, "
                         f"clears={len(clear_edges)}, captures={len(capture_edges)}, "
                         f"starts={len(starts)}, done={len(dones)}") from error

    result = {"mode": mode, "matrix": "8x8 K=20 INT8", "verified_outputs": len(cpu_words),
              "total_cycles": total, "kernel_cycles": kernel,
              "ram_complete_total_cycles": ram_total,
              "cache_drain_cycles": ram_total - total, "timer_pair_cycles": pair_cost,
              "raw_counter_values": packet,
              "launch_to_done_cycles": dones[0] - starts[0] if starts else None,
              "dma_reads": sum(not item[1] for item in dma_completed),
              "dma_writes": sum(item[1] for item in dma_completed),
              "dma_commands": len(commands), "accumulator_clears": len(clear_edges),
              "c_captures": len(capture_edges), "chunk_depths": [8, 8, 4] if starts else [],
              "ram_written_bytes": len(ram_written), "scope": scope, "timescale": timescale}
    print(f"PASS: {mode} benchmark, all 64 outputs and RAM writeback verified")
    print(f"MCYCLE: total={total}, kernel={kernel}, RAM-complete total={ram_total}, timer pair={pair_cost}")
    if starts:
        print(f"XTILE launch-to-DONE: {result['launch_to_done_cycles']} clock periods")
        print("PASS: K chunks 8/8/4, seven DMA commands, 320 reads, 64 writes, one clear, one C capture")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vcd", nargs="?", type=Path)
    parser.add_argument("--mode", required=True, choices=("scalar", "xtile"))
    parser.add_argument("--symbols", required=True, type=Path)
    parser.add_argument("--fixture", type=Path, default=Path(__file__).with_name("matrix_fixture.json"))
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--scope")
    parser.add_argument("--cvw-root", type=Path)
    parser.add_argument("--build-dir", type=Path)
    parser.add_argument("--since", type=float)
    args = parser.parse_args()
    try:
        symbols, data = symbols_from(args.symbols), fixture_data(args.fixture)
        path = args.vcd
        if path is None:
            if any(value is None for value in (args.cvw_root, args.build_dir, args.since)):
                parser.error("Pass VCD path, or --cvw-root, --build-dir, --since")
            path = find_vcd(args.cvw_root, args.build_dir, args.since)
        print(f"Checking waveform: {path}")
        result = check(path, args.mode, symbols, data, args.scope)
        args.report.write_text(json.dumps(result, indent=2) + "\n")
    except (CheckError, OSError, ValueError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
