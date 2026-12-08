#!/usr/bin/env python3
"""Back up and update only the standalone XTILE test support in testbench.sv."""
import argparse
from pathlib import Path
import re
import sys

BEGIN='// BEGIN XTILE QPROJ SUPPORT V1'
END='// END XTILE QPROJ SUPPORT V1'
TOKEN=re.compile(r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|\b(?:begin|end|endmodule)\b')

def install(path, block):
    text=path.read_text()
    if text.count(BEGIN)==1 and text.count(END)==1:
        start=text.index(BEGIN);finish=text.index(END)+len(END)
        new=text[:start]+block.rstrip()+text[finish:]
    else:
        if BEGIN in text or END in text: raise ValueError('Partial support block; repair before reinstalling')
        matches=list(re.finditer(r'\binitial\s+begin\s*:\s*xtile_run_smoke_watchdog\b',text))
        if len(matches)!=1: raise ValueError('Expected exactly one existing xtile_run_smoke_watchdog block')
        match=matches[0];depth=1;finish=None
        for token in TOKEN.finditer(text,match.end()):
            word=token.group()
            if word=='begin':depth+=1
            elif word=='end':
                depth-=1
                if depth==0:finish=token.end();break
            elif word=='endmodule':break
        if finish is None:raise ValueError('Cannot locate watchdog end safely')
        new=text[:match.start()]+block.rstrip()+text[finish:]
    if text==new:
        print('Testbench support already installed.');return False
    backup=path.with_name(path.name+'.before_xtile_qproj.bak')
    if not backup.exists():
        with backup.open('x') as out:out.write(text)
    path.write_text(new)
    print(f'Updated XTILE watchdog/trace support: {path}')
    print(f'Original backup: {backup}')
    return True

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('testbench',type=Path)
    args=parser.parse_args()
    try:install(args.testbench,Path(__file__).with_name('testbench_support.sv.txt').read_text())
    except (OSError,ValueError) as error:
        print(f'Testbench support installation failed: {error}',file=sys.stderr);return 1
    return 0
if __name__=='__main__':sys.exit(main())
