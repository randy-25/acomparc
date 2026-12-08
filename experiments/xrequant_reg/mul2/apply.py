#!/usr/bin/env python3
"""Install split two-cycle E multiplication, preserving current RTL and benchmark data."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parent
RTL=['xrequant_reg_front.sv','xrequant_reg_finish.sv','xrequant_reg_comb.sv',
     'xrequant_reg_mul_partials.sv','xrequant_reg_mul_merge.sv','xrequant_reg_execute.sv']
TESTS=['tb_xrequant_reg_mul_split.sv','tb_xrequant_reg_execute_mul2.sv',
       'tb_xrequant_reg_execute_mul2_vectors.sv','generate_mul2_vectors.py','run_mul2_test.sh']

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
    old_execute=(rtl/'xrequant_reg_execute.sv').read_text()
    already='// Wally integration: two-cycle multiplication in E' in old_execute
    if not already and '// Wally integration: combinational arithmetic in E' not in old_execute:
        raise ValueError('Expected the passing combinational E adapter; preserve local changes and review payload')
    # The existing interface already carries busy, but ensure the core actually
    # consumes it in both E-stall and false-BTB protection before enabling it.
    hazard_path=args.cvw.resolve()/'src/hazard/hazard.sv'
    hazard=re.sub(r'/\*.*?\*/|//[^\n]*','',hazard_path.read_text(),flags=re.S)
    for signal in ('StallECause','FlushECause'):
        assignment=re.search(r'assign\s+'+signal+r'\s*=([^;]*);',hazard)
        if not assignment or 'XReqBusyE' not in assignment.group(1):
            raise ValueError('Existing Wally '+signal+' must include XReqBusyE; see README before applying')
    plan=[(ROOT/'payload'/name,rtl/name) for name in RTL]
    plan += [(ROOT/'payload'/name,tests/name) for name in TESTS]
    for source,_ in plan:
        if not source.is_file(): raise ValueError('Payload missing: '+str(source))
    benchmark=project/'experiments/xrequant_reg/benchmark'
    before=benchmark/'before_mul2'
    if not already and not before.exists():
        for name in ('wally_results.json','spike_results.json','test_xreqr_bench.elf'):
            if not (benchmark/'build'/name).is_file():
                raise ValueError('Preserve the passing benchmark before installing: missing '+name)
        elf_hash=hashlib.sha256((benchmark/'build/test_xreqr_bench.elf').read_bytes()).hexdigest()
        for name in ('wally_results.json','spike_results.json'):
            report=json.loads((benchmark/'build'/name).read_text())
            if report.get('elf_sha256')!=elf_hash:
                raise ValueError('Benchmark ELF/report mismatch: '+name)
        before.mkdir(parents=True)
        count=0
        for pattern in ('*_results.json','*_results.csv','comparison.*','build_manifest.json','test_xreqr_bench.elf'):
            for source in (benchmark/'build').glob(pattern):
                if source.is_file(): shutil.copy2(source,before/source.name); count+=1
        (before/'.gitignore').write_text('*\n!.gitignore\n')
        print(f'Preserved {count} benchmark files in {before}')
    elif before.exists(): print('Kept existing pre-mul2 benchmark baseline.')
    else: print('Already mul2: no new pre-change benchmark baseline captured.')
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
    if backup.exists(): (backup/'.gitignore').write_text('*\n!.gitignore\n')
    # Legacy endpoint/lane remain references; CPU now uses partials + finish.
    # Existing controller/datapath/trap ports and instruction encodings are unchanged.
    (ROOT/'install_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    os.utime(rtl/'xrequant_reg_execute.sv',None)
    os.utime(cvw_tb,None) # Force Wally freshness; contents are untouched.
    print('Installed two-cycle E multiplication, shared front/finish, and latency/protocol tests.')
    print('Preserved old source in '+str(backup))
    print('Wally testbench timestamp touched to force a fresh simulator build.')
    print('Run: bash experiments/xrequant_reg/mul2/verify.sh')

if __name__=='__main__':
    try: main()
    except (OSError,ValueError) as exc: raise SystemExit('FAIL: '+str(exc))
