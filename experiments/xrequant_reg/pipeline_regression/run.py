#!/usr/bin/env python3
"""Run the directed XTILE / register-XREQUANT integration regression."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / 'build'
ELF = BUILD / 'test_xreqr_pipeline.elf'


def helpers():
    path = ROOT.parent / 'baremetal' / 'run.py'
    if not path.is_file():
        raise RuntimeError(f'Existing functional-test runner not found: {path}')
    spec = importlib.util.spec_from_file_location('xreqr_baremetal_runner', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['build', 'spike', 'wally'])
    parser.add_argument('--timeout', type=int, default=900)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error('--timeout must be positive')
    common = helpers()
    BUILD.mkdir(parents=True, exist_ok=True)
    if args.action == 'build':
        gcc = common.tool(os.environ.get('RISCV_GCC', 'riscv64-unknown-elf-gcc'))
        objdump = common.tool(os.environ.get('RISCV_OBJDUMP', 'riscv64-unknown-elf-objdump'))
        common.execute([gcc, '-march=rv64imc_zicsr_zifencei', '-mabi=lp64', '-mcmodel=medany',
                        '-nostdlib', '-nostartfiles', '-static', '-Wl,--no-relax', '-Wl,--build-id=none',
                        '-T', ROOT / 'link.ld', ROOT / 'test_xreqr_pipeline.S', '-o', ELF],
                       BUILD / 'build.log', args.timeout)
        # Check the same full-disassembly label headings used by Wally before
        # asking the user to run RTL. A symbol-table-only check misses aliases.
        dump = subprocess.run([objdump, '-D', '-M', 'no-aliases', str(ELF)], check=True,
                              stdout=subprocess.PIPE, text=True).stdout
        Path(str(ELF) + '.objdump').write_text(dump)
        labels = {name: int(address, 16) for address, name in
                  re.findall(r'^([0-9a-fA-F]+) <([^>]+)>:', dump, flags=re.MULTILINE)}
        required = ['tohost', 'begin_signature', 'selfcheck_record', 'sig_end_canary']
        if any(name not in labels for name in required):
            raise RuntimeError('Required marker hidden in objdump: ' + str(required))
        if len({labels[name] for name in required}) != len(required):
            raise RuntimeError('Required marker addresses must be distinct')
        (BUILD / 'marker_addresses.json').write_text(json.dumps(
            {name: hex(labels[name]) for name in required}, indent=2) + '\n')
        print(f'PASS: build and result-marker checks\nBuilt {ELF}')
        return
    report = BUILD / f'{args.action}_results.json'
    report.unlink(missing_ok=True)
    if not ELF.is_file():
        raise RuntimeError('Run this runner with build first')
    if args.action == 'spike':
        program = common.tool(os.environ.get('SPIKE_XREQR', str(Path.home() / 'Documents/ACompArc/spike-xreqr-install/bin/spike')))
        command = [program, '--isa=rv64imc_zicsr_zifencei', ELF]
        cwd = None
    else:
        cvw = Path(os.environ.get('CVW_ROOT', os.environ.get('WALLY', str(Path.home() / 'Documents/ACompArc/cvw'))))
        if not (cvw / 'sim').is_dir():
            raise RuntimeError(f'CVW directory not found: {cvw}; set CVW_ROOT')
        command = [common.tool('wsim'), os.environ.get('WALLYCONF', 'rv64gc'), ELF, '--sim', 'verilator']
        cwd = cvw / 'sim'
    output = common.execute(command, BUILD / f'{args.action}.log', args.timeout, cwd)
    if args.action == 'wally' and str(ELF) + ' succeeded.  Brilliant!!!' not in output:
        print(output[-6000:])
        raise RuntimeError(f'Wally did not report test success. See {BUILD / "wally.log"}')
    report.write_text(json.dumps({'engine': args.action, 'status': 'PASS', 'cases': 15,
                                  'expected_ecall_traps': 4, 'elf': str(ELF)}, indent=2) + '\n')
    print(f'PASS: {args.action}, pipeline regression (15 cases)')


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, subprocess.CalledProcessError) as exc:
        print(f'FAIL: {exc}', file=sys.stderr)
        sys.exit(1)
