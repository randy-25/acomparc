#!/usr/bin/env python3
"""Check model-sized INT8 GEMM with packed transfers and retained A strips; extract CPU mcycle."""
import argparse
import json
from pathlib import Path
import sys
from vcd_stream import CheckError, integer
from compact_trace import trace_edges

M, N, K, TILE = 32, 128, 128, 8
OUTPUTS, C_BYTES = M * N, M * N * 4
TILES = (M // TILE) * (N // TILE)
INPUT_TRANSFER_BYTES = 8
OUTPUT_TRANSFER_BYTES = 8
WRITES_PER_TILE = TILE * TILE * 4 // OUTPUT_TRANSFER_BYTES
MASK64 = (1 << 64) - 1
CFG = (K << 28) | (N << 18) | (M << 8) | 0xfc
REQUIRED = (
    "reset", "core.TrapM", "core.StallW", "core.FlushW", "core.StallM",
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
    fixture = json.loads(path.read_text())
    if (fixture['m'], fixture['n'], fixture['k']) != (M, N, K):
        raise CheckError('Expected M=32, N=128, K=128')
    a, bt, c = fixture['a'], fixture['bt'], fixture['c']
    for matrix, rows, columns in ((a, M, K), (bt, N, K), (c, M, N)):
        if len(matrix) != rows or any(len(row) != columns for row in matrix):
            raise CheckError('Incorrect fixture shape')
    if any(not -128 <= v <= 127 for matrix in (a, bt) for row in matrix for v in row):
        raise CheckError('Inputs must fit signed INT8')
    if c != [[sum(a[r][k]*bt[col][k] for k in range(K)) for col in range(N)] for r in range(M)]:
        raise CheckError('Fixture reference is incorrect')
    return a, bt, [v & 0xffffffff for row in c for v in row]


def symbols_from(path):
    wanted = ('xtile_a', 'xtile_bt', 'xtile_c', 'bench_kernel_instruction')
    result = {}
    for line in path.read_text().splitlines():
        fields = line.split()
        if fields and fields[-1] in wanted:
            try: result[fields[-1]] = int(fields[0], 16)
            except ValueError: pass
    if any(name not in result for name in wanted):
        raise CheckError('Missing ELF symbols')
    if any(result[name] % 64 for name in wanted[:3]):
        raise CheckError('Matrix bases must be cache-line aligned')
    ranges = sorted((result[name], result[name] + size) for name, size in
                    (('xtile_a', M*K), ('xtile_bt', N*K), ('xtile_c', C_BYTES)))
    if any(left[1] > right[0] for left, right in zip(ranges, ranges[1:])):
        raise CheckError('Matrix memory ranges overlap')
    return result


def expected_schedule(symbols, data):
    a, bt, gold = data
    commands, beats, tile_markers = [], [], []
    for tr in range(0, M, TILE):
        for tc in range(0, N, TILE):
            marker = dict(clear_commands=len(commands), clear_beats=len(beats))
            if tc == 0:
                # One full A strip per C-row group, in packed row-major order.
                commands.append((symbols['xtile_a']+tr*K, 0, 3, K//8, TILE, 0, K))
                for r in range(tr, tr+TILE):
                    for ks in range(0, K, 8):
                        payload = bytes(value & 255 for value in a[r][ks:ks+8])
                        beats.append((symbols['xtile_a']+r*K+ks, 0, 3, int.from_bytes(payload, 'little')))
            for ks in range(0, K, TILE):
                commands.append((symbols['xtile_bt']+tc*K+ks, 0, 3, 1, TILE, 1, K))
                for r in range(tc, tc+TILE):
                    payload = bytes(value & 255 for value in bt[r][ks:ks+TILE])
                    beats.append((symbols['xtile_bt']+r*K+ks, 0, 3, int.from_bytes(payload, 'little')))
            marker.update(capture_commands=len(commands), capture_beats=len(beats))
            tile_markers.append(marker)
            commands.append((symbols['xtile_c']+(tr*N+tc)*4, 1, 3, TILE//2, TILE, 2, N*4))
            beats.extend((symbols['xtile_c']+(r*N+c)*4, 1, 3, gold[r*N+c] | (gold[r*N+c+1] << 32))
                         for r in range(tr, tr+TILE) for c in range(tc, tc+TILE, 2))
    return commands, beats, tile_markers


def check(path, mode, symbols, data):
    _, _, gold = data
    wanted_commands, wanted_beats, tile_markers = expected_schedule(symbols, data)
    ram = bytearray((0x13579bdf).to_bytes(4, 'little') * OUTPUTS)
    gold_bytes = b''.join(v.to_bytes(4, 'little') for v in gold)
    written, cpu_ram_words, owners = set(), set(), set()
    commands = clears = captures = addressed = completed = cpu_words = 0
    starts, dones, markers, packet = [], [], [], []
    packet_open = packet_closed = False
    pending = None
    try:
        for cycle, before in trace_edges(path, REQUIRED):
            def pre(name): return integer(before[name], f'{name} at clock {cycle}')
            if pre('reset'): raise CheckError('Unexpected reset in execution trace')
            if pre('core.TrapM') or pre('XTileError'): raise CheckError('CPU trap or XTILE error')
            if mode == 'scalar':
                if any(pre(name) for name in ('XTileStartM','XTileBusy','XTileDone')):
                    raise CheckError('Scalar baseline activated XTILE')
            elif pre('XTileStartM'):
                if starts or pre('XTileBusy'): raise CheckError('Repeated launch or launch while busy')
                if not pre('XTileRunM') or not pre('core.InstrValidM') or pre('core.PCM') != symbols['bench_kernel_instruction']:
                    raise CheckError('Launch without the expected valid RUN')
                if pre('u_xtile.u_cfg_reg.r_cfg_data') != CFG: raise CheckError('Incorrect CFG')
                for name in ('r_xtile_ab_written','r_xtile_c_written','r_xtile_zp_written','u_xtile.w_cfg_written'):
                    if not pre(name): raise CheckError(f'Missing setup: {name}')
                for name, symbol in (('r_xtile_a_base','xtile_a'),('r_xtile_bt_base','xtile_bt'),('r_xtile_c_base','xtile_c')):
                    if pre(name) != symbols[symbol]: raise CheckError(f'Incorrect {name}')
                if pre('r_xtile_a_zp') or pre('r_xtile_b_zp'): raise CheckError('Expected zero zero-points')
                starts.append(cycle)
            if mode == 'xtile' and starts and not dones:
                if any(not pre('core.Stall'+stage) for stage in 'FDEM'):
                    raise CheckError('CPU stage released before DONE')
                if not pre('XTileRunM') or not pre('core.InstrValidM') or pre('core.PCM') != symbols['bench_kernel_instruction']:
                    raise CheckError('RUN disappeared while pending')
            if pre('u_xtile.w_dma_cmd_valid') and pre('u_xtile.w_dma_cmd_ready'):
                fields=('address','write','size','count','rows','buffer','row_stride')
                got=tuple(pre('u_xtile.w_dma_cmd_'+field) for field in fields)
                if mode != 'xtile' or not starts or dones or commands >= len(wanted_commands) or got != wanted_commands[commands]:
                    raise CheckError(f'Incorrect DMA command {commands+1}: {got}')
                commands += 1
            if pre('u_xtile.w_xtile_arr_clear_acc'):
                if (mode != 'xtile' or not starts or dones or clears >= TILES or
                    commands != tile_markers[clears]['clear_commands'] or
                    completed != tile_markers[clears]['clear_beats'] or captures != clears):
                    raise CheckError('Accumulator clear is not at the start of the next output tile')
                clears += 1
            if pre('u_xtile.w_c_buf_capture'):
                if (mode != 'xtile' or not starts or dones or captures >= TILES or clears != captures+1 or
                    commands != tile_markers[captures]['capture_commands'] or
                    completed != tile_markers[captures]['capture_beats']):
                    raise CheckError('C capture before completing all 16 K chunks of the tile')
                captures += 1
            if pre('HREADY'):
                if pending:
                    addr, write, size, owner = pending
                    if pre('HRESP'): raise CheckError(f'AHB error at 0x{addr:x}')
                    if pre('u_xtile_ahb_arbiter.owner') != owner: raise CheckError('Owner changed before data completion')
                    if owner == 1:
                        if mode != 'xtile' or completed >= len(wanted_beats): raise CheckError('Unexpected DMA completion')
                        value=(pre('HWDATA' if write else 'HRDATA') >> ((addr&7)*8)) & ((1 << (8*(1<<size)))-1)
                        if (addr, write, size, value) != wanted_beats[completed]:
                            raise CheckError(f'Incorrect DMA beat {completed+1}: got {(addr,write,size,value)}, expected {wanted_beats[completed]}')
                        if write and pre('HWSTRB') != ((1 << (1<<size))-1) << (addr&7):
                            raise CheckError('Incorrect DMA byte strobes')
                        completed += 1
                    if write:
                        bus_base=addr & ~7
                        for lane in range(8):
                            offset=bus_base+lane-symbols['xtile_c']
                            if 0 <= offset < C_BYTES and pre('HWSTRB') & (1<<lane):
                                ram[offset]=(pre('HWDATA') >> (8*lane)) & 255
                                written.add(offset)
                    elif packet_closed:
                        # Only the words covered by this bus beat, not all 4096.
                        first=max(0,(addr-symbols['xtile_c']+3)//4)
                        last=min(OUTPUTS,(addr+(1<<size)-symbols['xtile_c'])//4)
                        for i in range(first,last):
                            value=(pre('HRDATA') >> (((symbols['xtile_c']+4*i)&7)*8)) & 0xffffffff
                            if value != gold[i]: raise CheckError(f'RAM readback mismatch C[{i//N}][{i%N}]')
                            cpu_ram_words.add(i)
                pending=None
                if pre('HTRANS') & 2:
                    owner=pre('u_xtile_ahb_arbiter.owner')
                    addr,write,size=pre('HADDR'),pre('HWRITE'),pre('HSIZE')
                    owners.add(owner)
                    if owner == 1:
                        if mode != 'xtile' or not starts or dones or addressed >= len(wanted_beats) or (addr,write,size) != wanted_beats[addressed][:3]:
                            raise CheckError(f'Incorrect DMA address beat {addressed+1}')
                        if pre('HTRANS') != 2 or pre('HBURST') != 0: raise CheckError('Expected SINGLE/NONSEQ DMA')
                        addressed += 1
                    elif mode == 'xtile' and symbols['xtile_c'] <= addr < symbols['xtile_c']+C_BYTES and not dones:
                        raise CheckError('CPU accessed C before XTILE completion')
                    pending=(addr,write,size,owner)
            if mode == 'xtile' and pre('XTileDone'):
                if not starts or dones or completed != len(wanted_beats): raise CheckError('Premature or repeated DONE')
                dones.append(cycle)
            if pre('core.ieu.dp.RegWriteW') and not pre('core.StallW') and not pre('core.FlushW'):
                rd,value=pre('core.ieu.dp.RdW'),pre('core.ieu.dp.ResultW') & MASK64
                if rd == 27:
                    if value == 0 and not packet and not packet_open: continue
                    if value == 2 and not packet_open and not packet_closed:
                        if mode == 'xtile' and len(dones) != 1: raise CheckError('Timing packet before DONE')
                        if ram != gold_bytes or len(written) != C_BYTES: raise CheckError('C did not fully reach RAM before timing packet')
                        packet_open=True
                    elif value == 3 and packet_open and len(packet)==5: packet_open,packet_closed=False,True
                    elif value == 1 and packet_closed:
                        if cpu_words != OUTPUTS or (mode=='xtile' and len(cpu_ram_words) != OUTPUTS):
                            raise CheckError('Success without all 4096 CPU outputs/readbacks')
                        markers.append(cycle)
                    else: raise CheckError(f'CPU failure/unexpected marker 0x{value:x}')
                elif packet_open:
                    if len(packet)>=5 or rd != (5,6,7,28,29)[len(packet)]: raise CheckError('Malformed timing packet')
                    packet.append(value)
                elif packet_closed and rd==5:
                    if cpu_words >= OUTPUTS: raise CheckError('Extra CPU C output')
                    word=gold[cpu_words]
                    wanted=word if word<0x80000000 else word | 0xffffffff00000000
                    if value != wanted: raise CheckError(f'CPU result mismatch C[{cpu_words//N}][{cpu_words%N}]')
                    cpu_words += 1
        if not packet_closed or len(packet)!=5 or len(markers)!=1: raise CheckError('Missing timing packet or CPU success')
        if mode=='xtile' and (len(starts)!=1 or len(dones)!=1 or addressed!=len(wanted_beats) or completed!=len(wanted_beats) or owners!={0,1} or commands!=len(wanted_commands) or clears!=TILES or captures!=TILES):
            raise CheckError('Incomplete tile/chunk/transfer coverage')
        if mode=='scalar' and (completed or owners!={0}): raise CheckError('Unexpected scalar DMA ownership')
        total_start,kernel_start,end,ram_end,pair=packet
        total=(end-total_start)&MASK64
        kernel=(end-kernel_start)&MASK64
        ram_total=(ram_end-total_start)&MASK64
        if not 0<pair<=kernel<=total<=ram_total<(1<<63): raise CheckError('Invalid mcycle packet')
        if mode=='xtile' and (ram_end!=end or kernel<dones[0]-starts[0]): raise CheckError('Counter readings disagree with DONE')
    except CheckError as error:
        raise CheckError(f'{error}\nProgress: CPU outputs={cpu_words}/{OUTPUTS}, RAM bytes={len(written)}/{C_BYTES}, '
                         f'commands={commands}/{len(wanted_commands)}, DMA completions={completed}/{len(wanted_beats)}, clears={clears}, captures={captures}') from error
    result=dict(mode=mode,matrix='32x128 K=128 INT8',verified_outputs=cpu_words,total_cycles=total,
                kernel_cycles=kernel,ram_complete_total_cycles=ram_total,cache_drain_cycles=ram_total-total,
                timer_pair_cycles=pair,raw_counter_values=packet,launch_to_done_cycles=dones[0]-starts[0] if starts else None,
                dma_reads=(sum(not beat[1] for beat in wanted_beats) if starts else 0),dma_writes=(TILES*WRITES_PER_TILE if starts else 0),
                dma_commands=commands,accumulator_clears=clears,c_captures=captures,output_tiles=(TILES if starts else 0),
                k_chunks_per_tile=(K//TILE if starts else 0),ram_written_bytes=len(written),trace_format='compact-v1',
                input_transfer_bytes=(INPUT_TRANSFER_BYTES if starts else 0),
                c_transfer_bytes=(OUTPUT_TRANSFER_BYTES if starts else 0),optimization='packed-io-a-reuse',
                a_dma_commands=(M//TILE if starts else 0),a_dma_reads=(M*K//8 if starts else 0),
                bt_dma_commands=(TILES*(K//TILE) if starts else 0),
                bt_dma_reads=((M//TILE)*N*K//8 if starts else 0))
    print(f'PASS: {mode}, all 4096 CPU results and RAM writeback verified')
    print(f'MCYCLE: total={total}, kernel={kernel}, RAM-complete total={ram_total}, timer pair={pair}')
    if starts:
        print(f'XTILE launch-to-DONE: {result["launch_to_done_cycles"]} clocks')
        print(f'PASS: 64 tiles, 16 K chunks/tile; {len(wanted_commands)} commands, '
              f'{result["dma_reads"]} packed 64-bit reads, {TILES*WRITES_PER_TILE} packed C writes, 64 clears/captures')
        print(f'PASS: A commands={result["a_dma_commands"]}, A reads={result["a_dma_reads"]}; '
              f'BT commands={result["bt_dma_commands"]}, BT reads={result["bt_dma_reads"]}')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('trace',type=Path);p.add_argument('--mode',required=True,choices=('scalar','xtile'))
    p.add_argument('--symbols',required=True,type=Path);p.add_argument('--report',required=True,type=Path)
    p.add_argument('--fixture',type=Path,default=Path(__file__).with_name('matrix_fixture.json'))
    args=p.parse_args()
    try:
        result=check(args.trace,args.mode,symbols_from(args.symbols),fixture_data(args.fixture))
        args.report.write_text(json.dumps(result,indent=2)+'\n')
    except (OSError,CheckError,ValueError) as error:
        print(f'FAIL: {error}',file=sys.stderr);return 1
    return 0
if __name__=='__main__': sys.exit(main())
