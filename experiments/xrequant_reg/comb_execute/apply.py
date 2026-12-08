#!/usr/bin/env python3
"""Install combinational E execution, preserving current RTL and benchmark data."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parent
RTL=['xrequant_reg_comb.sv','xrequant_reg_top.sv','xrequant_reg_execute.sv']
TESTS=['tb_xrequant_reg_top.sv','tb_xrequant_reg_mode_latency.sv',
       'tb_xrequant_reg_execute_comb.sv','tb_xrequant_reg_execute_vectors.sv','run_comb_execute_test.sh']

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,default=Path.cwd())
    parser.add_argument('--cvw',type=Path,default=Path(os.environ.get('CVW_ROOT',os.environ.get('WALLY',str(Path.home()/'Documents/ACompArc/cvw')))))
    args=parser.parse_args()
    project=args.project.resolve()
    rtl=project/'src/hw/xrequant_reg'
    tests=project/'src/hw/tb/xrequant_reg'
    cvw_tb=args.cvw.resolve()/'testbench/testbench.sv'
    if not cvw_tb.is_file(): raise ValueError('Wally testbench not found; set --cvw or CVW_ROOT')
    old_top=(rtl/'xrequant_reg_top.sv').read_text()
    old_execute=(rtl/'xrequant_reg_execute.sv').read_text()
    already='// Wally integration: combinational arithmetic in E' in old_execute
    if not already and ('OWNER_E' not in old_execute or 'WAIT_LANES' not in old_top):
        raise ValueError('Unrecognized current endpoint/adapter; preserve local changes and review payload before replacing')
    plan=[(ROOT/'payload'/name,rtl/name) for name in RTL]
    plan += [(ROOT/'payload'/name,tests/name) for name in TESTS]
    for source,_ in plan:
        if not source.is_file(): raise ValueError('Payload missing: '+str(source))
    benchmark=project/'experiments/xrequant_reg/benchmark'
    before=benchmark/'before_comb_execute'
    if not already and not before.exists():
        before.mkdir(parents=True)
        count=0
        for pattern in ('*_results.json','*_results.csv','comparison.*','build_manifest.json','test_xreqr_bench.elf'):
            for source in (benchmark/'build').glob(pattern):
                if source.is_file(): shutil.copy2(source,before/source.name); count+=1
        (before/'.gitignore').write_text('*\n!.gitignore\n')
        print(f'Preserved {count} benchmark files in {before}')
    elif before.exists(): print('Kept existing pre-combinational benchmark baseline.')
    else: print('Already combinational: no new pre-change benchmark baseline captured.')
    backup=ROOT/'backups'
    manifest=[]
    for source,target in plan:
        target.parent.mkdir(parents=True,exist_ok=True)
        new=source.read_bytes()
        old=target.read_bytes() if target.exists() else None
        if old is not None and old!=new:
            saved=backup/(target.name+'.original')
            saved.parent.mkdir(parents=True,exist_ok=True)
            if not saved.exists(): shutil.copy2(target,saved)
        if old!=new: target.write_bytes(new)
        manifest.append({'target':str(target),'sha256':hashlib.sha256(new).hexdigest()})
    # Old lane FSM remains as unused reference. The new execute adapter uses
    # xrequant_reg_comb directly; no controller/datapath/trap port edits needed.
    (ROOT/'install_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    os.utime(rtl/'xrequant_reg_execute.sv',None)
    os.utime(cvw_tb,None) # Force Wally freshness; contents are untouched.
    print('Installed direct combinational E datapath and updated timing/forwarding tests.')
    print('Preserved old source in '+str(backup))
    print('Wally testbench timestamp touched to force a fresh simulator build.')
    print('Run: bash experiments/xrequant_reg/comb_execute/verify.sh')

if __name__=='__main__':
    try: main()
    except (OSError,ValueError) as exc: raise SystemExit('FAIL: '+str(exc))
