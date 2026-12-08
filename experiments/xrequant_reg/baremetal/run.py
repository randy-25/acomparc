#!/usr/bin/env python3
"""Build once; execute the identical bare-metal ELF on Spike and CV-Wally."""
import argparse
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / 'build'
SUITES = ['full', 'cfg-first']


def tool(name):
    found = shutil.which(name)
    if not found:
        raise RuntimeError(f'Tool not found: {name}. Source your Wally/toolchain environment first.')
    return found


def execute(command, log, timeout, cwd=None):
    print('Running: ' + ' '.join(map(str, command)), flush=True)
    process = subprocess.Popen(list(map(str, command)), cwd=cwd, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               start_new_session=True)
    try:
        output, _ = process.communicate(timeout=timeout)
    except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
        # Also terminate make/Verilator children if wsim has launched them.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        output, _ = process.communicate()
        log.write_text(output + '\nINTERRUPTED OR TIMED OUT\n')
        raise RuntimeError(f'Interrupted or timed out after {timeout}s. See {log}') from exc
    log.write_text(output)
    if process.returncode:
        print(output[-6000:])
        raise RuntimeError(f'Exit status {process.returncode}. See {log}')
    return output


def build(timeout):
    gcc = tool(os.environ.get('RISCV_GCC', 'riscv64-unknown-elf-gcc'))
    objdump = tool(os.environ.get('RISCV_OBJDUMP', 'riscv64-unknown-elf-objdump'))
    for suite in SUITES:
        out = BUILD / suite
        out.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, str(ROOT / 'generate_vectors.py'), '--suite', suite,
                        '--output-dir', str(out)], check=True)
        elf = out / 'test_xreqr.elf'
        execute([gcc, '-march=rv64imc_zicsr_zifencei', '-mabi=lp64', '-mcmodel=medany',
                 '-nostdlib', '-nostartfiles', '-static', '-Wl,--no-relax', '-Wl,--build-id=none',
                 '-T', ROOT / 'link.ld', '-Wa,-I,' + str(out), ROOT / 'test_xreqr.S', '-o', elf],
                out / 'build.log', timeout)
        dis = subprocess.run([objdump, '-d', '-M', 'no-aliases', str(elf)], check=True,
                             stdout=subprocess.PIPE, text=True).stdout
        (out / 'test_xreqr.dis').write_text(dis)
        print(f'Built {elf}', flush=True)


def run(engine, timeout):
    report = BUILD / f'{engine}_results.json'
    report.unlink(missing_ok=True)
    if engine == 'spike':
        program = tool(os.environ.get('SPIKE_XREQR', str(Path.home() / 'Documents/ACompArc/spike-xreqr-install/bin/spike')))
    else:
        program = tool('wsim')
    results = []
    for suite in SUITES:
        out = BUILD / suite
        elf = out / 'test_xreqr.elf'
        if not elf.is_file():
            raise RuntimeError(f'Missing {elf}; run: python3 run.py build')
        if engine == 'spike':
            command = [program, '--isa=rv64imc_zicsr_zifencei', elf]
            cwd = None
        else:
            cvw = Path(os.environ.get('CVW_ROOT', os.environ.get('WALLY', str(Path.home() / 'Documents/ACompArc/cvw'))))
            if not (cvw / 'sim').is_dir():
                raise RuntimeError(f'CVW directory not found: {cvw}; set CVW_ROOT.')
            command = [program, os.environ.get('WALLYCONF', 'rv64gc'), elf, '--sim', 'verilator']
            cwd = cvw / 'sim'
        output = execute(command, out / f'{engine}.log', timeout, cwd)
        # wsim can hide the simulator's nonzero status. Require its actual
        # self-check result instead of treating shell status zero as a pass.
        if engine == 'wally' and str(elf) + ' succeeded.  Brilliant!!!' not in output:
            print(output[-6000:])
            raise RuntimeError(f'Wally did not report test success. See {out / "wally.log"}')
        results.append({'suite': suite, 'status': 'PASS', 'elf': str(elf)})
        print(f'PASS: {engine}, {suite}', flush=True)
    report.write_text(json.dumps(results, indent=2) + '\n')
    print(f'PASS: {engine}, both test images')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['build', 'spike', 'wally'])
    p.add_argument('--timeout', type=int, default=900, help='seconds per command, including any Wally rebuild')
    args = p.parse_args()
    if args.timeout <= 0:
        p.error('--timeout must be positive')
    if args.action == 'build':
        build(args.timeout)
    else:
        run(args.action, args.timeout)


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, subprocess.CalledProcessError) as exc:
        print(f'FAIL: {exc}', file=sys.stderr)
        sys.exit(1)
