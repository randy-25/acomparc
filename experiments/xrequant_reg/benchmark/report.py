"""Decode real Spike signatures or existing Wally compact writeback packets."""
import csv
import json
from pathlib import Path
import statistics

MAGIC=0x58525142454e4331
CANARY=0x51424e43454e4421
BEGIN=0x58514201
END=0x58514202
BACKENDS=['c','scalar','p2','empty']

def signature_words(path):
    words=[]
    for line in path.read_text().splitlines():
        if not line.strip(): continue
        if len(line.strip()) != 16: raise ValueError('Expected 8-byte signature lines')
        words.append(int(line.strip(),16))
    return words

def compact_words(path):
    words=[]; active=False; complete=False; previous=0
    with path.open() as stream:
        if stream.readline().strip()!='# XTILE_COMPACT_TRACE_V1':
            raise ValueError('Missing existing XTILE compact trace header')
        header=stream.readline().split()
        if header[:2]!=['#','fields']: raise ValueError('Missing compact trace schema')
        fields=header[2:]
        names=['core.ieu.dp.RegWriteW','core.StallW','core.FlushW',
               'core.ieu.dp.RdW','core.ieu.dp.ResultW','core.TrapM']
        for name in names:
            if name not in fields: raise ValueError('Trace field missing: '+name)
        index={name:fields.index(name) for name in names}
        for line in stream:
            if not line.strip() or line.startswith('#'): continue
            values=line.split()
            if len(values)!=len(fields): raise ValueError('Truncated compact trace row')
            clock=int(values[0],10)
            if clock<=previous: raise ValueError('Non-increasing compact trace clocks')
            previous=clock
            def value(name):
                text=values[index[name]]
                if 'x' in text.lower() or 'z' in text.lower():
                    raise ValueError('Unknown value in required trace field '+name)
                return int(text,16)
            if value('core.TrapM'): raise ValueError('Unexpected trap during benchmark')
            if not value('core.ieu.dp.RegWriteW') or value('core.StallW') or value('core.FlushW'):
                continue
            rd=value('core.ieu.dp.RdW'); data=value('core.ieu.dp.ResultW')
            if rd==27 and data==BEGIN:
                if active or complete: raise ValueError('Duplicate benchmark packet')
                active=True
            elif rd==27 and data==END:
                if not active: raise ValueError('Packet end without begin')
                active=False; complete=True
            elif active and rd==6:
                words.append(data)
    if active or not complete: raise ValueError('Missing or incomplete benchmark packet')
    return words

def decode(words,manifest,engine):
    expected=manifest['rows']
    if len(words)!=6+len(expected)*6+1: raise ValueError('Wrong benchmark payload length')
    if words[:6]!=[MAGIC,1,len(expected),6,1,manifest['samples']]:
        raise ValueError('Benchmark metadata or verified flag invalid')
    if words[-1]!=CANARY: raise ValueError('Benchmark signature canary corrupted')
    raw=[]; groups={}
    for i,meta in enumerate(expected):
        mode,n,backend,sample,cycles,instructions=words[6+i*6:12+i*6]
        if [mode,n,backend,sample]!=[meta[k] for k in ('mode','n','backend','sample')]:
            raise ValueError(f'Benchmark row {i} metadata mismatch')
        if cycles<=0 or instructions<=0: raise ValueError(f'Nonpositive counters in row {i}')
        row=dict(mode=mode,n=n,backend=BACKENDS[backend],sample=sample,instructions=instructions)
        row['cycles' if engine=='wally' else 'spike_model_cycle_delta']=cycles
        raw.append(row)
        groups.setdefault((mode,n,BACKENDS[backend]),[]).append((cycles,instructions))
    summaries=[]
    for (mode,n,backend),samples in groups.items():
        if len(samples)!=manifest['samples']: raise ValueError('Missing repeated sample')
        inst=[v[1] for v in samples]
        if len(set(inst))!=1: raise ValueError(f'Instruction counts vary for mode={mode},N={n},{backend}')
        row=dict(mode=mode,n=n,backend=backend,instructions=inst[0])
        if engine=='wally':
            cs=[v[0] for v in samples]
            row.update(cycles_min=min(cs),cycles_median=statistics.median(cs),cycles_max=max(cs),
                       cycles_per_element=statistics.median(cs)/n if n else None)
        summaries.append(row)
    return {'engine':engine,'correctness':'PASS','samples':manifest['samples'],
            'measurement':'includes kernel call/return, loads/stores, loop and custom configuration; raw timer overhead retained',
            'hardware_cycles':engine=='wally','groups':summaries,'raw':raw}

def write_report(result,directory):
    engine=result['engine']
    (directory/f'{engine}_results.json').write_text(json.dumps(result,indent=2)+'\n')
    keys=['mode','n','backend','instructions']
    if engine=='wally': keys+=['cycles_min','cycles_median','cycles_max','cycles_per_element']
    with (directory/f'{engine}_results.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader();writer.writerows(result['groups'])

def compare(spike,wally,directory):
    sg={(r['mode'],r['n'],r['backend']):r for r in spike['groups']}
    wg={(r['mode'],r['n'],r['backend']):r for r in wally['groups']}
    if set(sg)!=set(wg): raise ValueError('Engine result group mismatch')
    for key in sg:
        if sg[key]['instructions']!=wg[key]['instructions']:
            raise ValueError(f'Spike/Wally minstret deltas disagree for {key}: {sg[key]["instructions"]} vs {wg[key]["instructions"]}; inspect counter boundaries before interpreting results')
    rows=[]
    for mode,n,backend in sg:
        if backend not in ('scalar','p2'): continue
        c=sg[(mode,n,'c')]; w=wg[(mode,n,'c')]; x=sg[(mode,n,backend)]; y=wg[(mode,n,backend)]
        rows.append(dict(mode=mode,n=n,backend=backend,baseline_instructions=c['instructions'],
                         custom_instructions=x['instructions'],instruction_reduction=c['instructions']/x['instructions'] if n else None,
                         baseline_cycles=w['cycles_median'],custom_cycles=y['cycles_median'],
                         cycle_speedup=w['cycles_median']/y['cycles_median'] if n else None))
    (directory/'comparison.json').write_text(json.dumps(rows,indent=2)+'\n')
    with (directory/'comparison.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    empty=wg[(0,0,'empty')]
    overhead=f'Empty timer/call/return: {empty["instructions"]} instructions; Wally cycles min/median/max = {empty["cycles_min"]}/{empty["cycles_median"]}/{empty["cycles_max"]}.'
    lines=['# XREQUANT register benchmark\n',
           'All outputs and guards passed. Instruction deltas agree across engines.\n',
           'Raw timings include configuration, loads, stores, loop control and call/return. No empty-timer subtraction.\n',
           overhead+'\n',
           '| Mode | N | Backend | Instruction reduction | Wally cycle speedup |',
           '|---|---:|---|---:|---:|']
    for r in rows:
        ir=f'{r["instruction_reduction"]:.3f}x' if r['n'] else 'setup-only'
        cs=f'{r["cycle_speedup"]:.3f}x' if r['n'] else 'setup-only'
        lines.append(f'| {r["mode"]} | {r["n"]} | {r["backend"]} | {ir} | {cs} |')
    (directory/'comparison.md').write_text('\n'.join(lines)+'\n')
    print('PASS: bit-exact results, intact guards, and matching Spike/Wally instruction deltas')
    print(overhead)
    for mode in (2,4):
        print(f'\nMode {mode}, N=1024 (median of 3 samples; setup included):')
        for backend in ('c','scalar','p2'):
            r=wg[(mode,1024,backend)]
            print(f'  {backend:6s} instructions={r["instructions"]:8d} cycles={r["cycles_median"]:8.0f} cycles/element={r["cycles_per_element"]:.3f}')
    print(f'\nSaved {directory / "comparison.md"}')
