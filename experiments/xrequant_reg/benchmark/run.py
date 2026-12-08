#!/usr/bin/env python3
"""Build once; benchmark identical valid inputs on installed Spike and Wally."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from generate_fixture import generate
import report

ROOT=Path(__file__).resolve().parent
BUILD=ROOT/'build'
ELF=BUILD/'test_xreqr_bench.elf'

def helpers():
    source=ROOT.parent/'baremetal/run.py'
    if not source.is_file(): raise RuntimeError('Install the existing baremetal functional suite first')
    spec=importlib.util.spec_from_file_location('xreqr_common_runner',source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def digest(): return hashlib.sha256(ELF.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['build','spike','wally','compare'])
    p.add_argument('--timeout',type=int,default=1800)
    args=p.parse_args()
    if args.timeout<=0: p.error('--timeout must be positive')
    BUILD.mkdir(parents=True,exist_ok=True)
    common=helpers()
    if args.action=='build':
        for engine in ('spike','wally'):
            for ext in ('json','csv'): (BUILD/f'{engine}_results.{ext}').unlink(missing_ok=True)
        for ext in ('json','csv','md'): (BUILD/f'comparison.{ext}').unlink(missing_ok=True)
        generate(BUILD)
        gcc=common.tool(os.environ.get('RISCV_GCC','riscv64-unknown-elf-gcc'))
        objdump=common.tool(os.environ.get('RISCV_OBJDUMP','riscv64-unknown-elf-objdump'))
        base=['-march=rv64imc_zicsr_zifencei','-mabi=lp64','-mcmodel=medany','-msmall-data-limit=0','-g']
        flags=['-std=c11','-O2','-Wall','-Wextra','-Werror','-ffreestanding','-fno-builtin',
               '-fno-stack-protector','-fno-tree-loop-distribute-patterns',
               '-fno-tree-vectorize','-fno-tree-slp-vectorize','-ffixed-s11','-I',ROOT]
        commands=[]
        for name in ('software','custom','main','fixture'):
            source=BUILD/'fixture.c' if name=='fixture' else ROOT/(name+'.c')
            command=[gcc,*base,*flags,'-c',source,'-o',BUILD/(name+'.o')]
            commands.append(list(map(str,command)))
            common.execute(command,BUILD/(name+'_build.log'),args.timeout)
        command=[gcc,*base,'-nostdlib','-nostartfiles','-static','-Wl,--no-relax','-Wl,--build-id=none',
                 '-T',ROOT/'link.ld',ROOT/'start.S',*[BUILD/(name+'.o') for name in ('software','custom','main','fixture')],'-o',ELF]
        commands.append(list(map(str,command)))
        common.execute(command,BUILD/'link.log',args.timeout)
        dump=subprocess.run([objdump,'-D','-M','no-aliases',str(ELF)],capture_output=True,text=True,check=True).stdout
        Path(str(ELF)+'.objdump').write_text(dump)
        labels={name:int(address,16) for address,name in re.findall(r'^([0-9a-fA-F]+) <([^>]+)>:',dump,re.MULTILINE)}
        needed=['begin_signature','end_signature','selfcheck_record','sig_end_canary','tohost']
        if any(name not in labels for name in needed) or len({labels[k] for k in needed})!=len(needed):
            raise RuntimeError('Required result markers missing or aliased in full objdump')
        if labels['end_signature']-labels['begin_signature']!=889*8:
            raise RuntimeError('Unexpected result signature size')
        version=subprocess.run([gcc,'--version'],text=True,capture_output=True,check=True).stdout.splitlines()[0]
        (BUILD/'build_manifest.json').write_text(json.dumps({'compiler':version,'commands':commands,'elf_sha256':digest(),
              'markers':{k:hex(labels[k]) for k in needed}},indent=2)+'\n')
        print('PASS: build and marker checks; '+str(ELF))
        return
    if not ELF.is_file(): raise RuntimeError('Run build first')
    if args.action=='compare':
        results=[]
        for engine in ('spike','wally'):
            source=BUILD/f'{engine}_results.json'
            if not source.is_file(): raise RuntimeError('Run both spike and wally first')
            result=json.loads(source.read_text())
            if result.get('elf_sha256')!=digest(): raise RuntimeError('Results belong to a different ELF; rerun both engines')
            results.append(result)
        report.compare(*results,BUILD)
        return
    for ext in ('json','csv'): (BUILD/f'{args.action}_results.{ext}').unlink(missing_ok=True)
    for ext in ('json','csv','md'): (BUILD/f'comparison.{ext}').unlink(missing_ok=True)
    cwd=None
    if args.action=='spike':
        signature=BUILD/'spike.signature'
        signature.unlink(missing_ok=True)
        program=common.tool(os.environ.get('SPIKE_XREQR',str(Path.home()/'Documents/ACompArc/spike-xreqr-install/bin/spike')))
        command=[program,'--isa=rv64imc_zicsr_zifencei','+signature='+str(signature),'+signature-granularity=8',ELF]
        common.execute(command,BUILD/'spike.log',args.timeout)
        words=report.signature_words(signature)
    else:
        cvw=Path(os.environ.get('CVW_ROOT',os.environ.get('WALLY',str(Path.home()/'Documents/ACompArc/cvw'))))
        tb=cvw/'testbench/testbench.sv'
        if not tb.is_file() or 'XTILE_COMPACT_TRACE_V1' not in tb.read_text():
            raise RuntimeError('Existing XTILE compact trace support not found in testbench.sv; send that file so the monitor can be adapted')
        trace=BUILD/'wally_compact.trace'
        trace.unlink(missing_ok=True)
        command=[common.tool('wsim'),os.environ.get('WALLYCONF','rv64gc'),ELF,'--sim','verilator',
                 '--args',shlex.quote('+XTILE_COMPACT_TRACE='+str(trace))]
        cwd=cvw/'sim'
        output=common.execute(command,BUILD/'wally.log',args.timeout,cwd)
        if str(ELF)+' succeeded.  Brilliant!!!' not in output:
            print(output[-6000:]);raise RuntimeError('Wally did not verify the benchmark; see build/wally.log')
        words=report.compact_words(trace)
    result=report.decode(words,json.loads((BUILD/'manifest.json').read_text()),args.action)
    result['elf_sha256']=digest()
    report.write_report(result,BUILD)
    print(f'PASS: {args.action}, all outputs/guards and 147 timing records verified')
    if args.action=='spike': print('Spike cycle deltas are functional-model counters; only instruction counts will be compared.')
    print(f'Saved {BUILD / (args.action+"_results.csv")}')

if __name__=='__main__':
    try: main()
    except (OSError,RuntimeError,ValueError,subprocess.CalledProcessError) as exc:
        print(f'FAIL: {exc}',file=sys.stderr);sys.exit(1)
