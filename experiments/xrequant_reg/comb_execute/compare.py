#!/usr/bin/env python3
"""Compare real Wally benchmark reports before/after the combinational E execution."""
import argparse
import json
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,default=Path.cwd())
    args=p.parse_args()
    base=args.project.resolve()/'experiments/xrequant_reg/benchmark'
    before=json.loads((base/'before_comb_execute/wally_results.json').read_text())
    after=json.loads((base/'build/wally_results.json').read_text())
    if before['elf_sha256']!=after['elf_sha256']:
        raise ValueError('ELF hashes differ: use the existing benchmark ELF for the RTL-only comparison')
    old={(r['mode'],r['n'],r['backend']):r for r in before['groups']}
    new={(r['mode'],r['n'],r['backend']):r for r in after['groups']}
    if old.keys()!=new.keys(): raise ValueError('Benchmark groups differ')
    rows=[]
    for key,a in old.items():
        b=new[key]
        if a['instructions']!=b['instructions']: raise ValueError('Instruction deltas changed: '+str(key))
        ac,bc=a['cycles_median'],b['cycles_median']
        rows.append(dict(mode=key[0],n=key[1],backend=key[2],before_cycles=ac,
                         after_cycles=bc,cycles_saved=ac-bc,cycle_reduction_percent=100*(ac-bc)/ac))
    dest=base/'build/comb_execute_comparison.json'
    dest.write_text(json.dumps(rows,indent=2)+'\n')
    print('PASS: same ELF and unchanged retired-instruction deltas')
    for row in rows:
        if row['n']==1024 and row['backend'] in ('scalar','p2'):
            print(f'Mode {row["mode"]}, {row["backend"]}: {row["before_cycles"]} -> {row["after_cycles"]} cycles; '
                  f'saved {row["cycles_saved"]} ({row["cycle_reduction_percent"]:.2f}%)')
    print('Saved '+str(dest))

if __name__=='__main__':
    try: main()
    except (OSError,ValueError,KeyError) as exc: raise SystemExit(f'FAIL: {exc}')
