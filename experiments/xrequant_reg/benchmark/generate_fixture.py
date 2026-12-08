#!/usr/bin/env python3
"""Create shared deterministic inputs and independently rounded golden bytes."""
import argparse
import json
from pathlib import Path
import random

PARAMS = [(2,37,641059315,0,-5),(4,7,1<<30,0,-5)]
SIZES = [0,1,2,3,16,64,257,1024]
SAMPLES = 3

def rounded_plus(v, s):
    assert -(1<<63) <= v+(1<<(s-1)) < (1<<63)
    q,r = divmod(v,1<<s)
    return q+(2*r >= (1<<s))

def reference(x, param):
    mode,s,m,zin,zout=param
    product=x*m
    assert -(1<<63)<=product<(1<<63)
    v=rounded_plus(product,31 if mode==4 else s)
    if mode==4:
        q,r=divmod(abs(v),1<<s)
        v=(-1 if v<0 else 1)*(q+(2*r >= (1<<s)))
    return max(-128,min(127,v+zout))

def generate(out):
    rng=random.Random(0x58514231)
    x=[17,-17,0,1,-1,2,-2,127,-128,255,-256,30000,-30000,
       (1<<31)-1,-(1<<31),16384,-16384,32767,-32768]
    x += [rng.randint(-30000,30000) for _ in range(1024-len(x))]
    expected=[[reference(v,p) for v in x] for p in PARAMS]
    lines=['#include "bench.h"\nconst int32_t bench_input[MAX_N] __attribute__((aligned(64))) = {\n']
    for start in range(0,len(x),12): lines.append('  '+','.join(str(v) for v in x[start:start+12])+',\n')
    lines.append('};\nconst int8_t bench_expected[2][MAX_N] __attribute__((aligned(64))) = {\n')
    for row in expected:
        lines.append(' {\n')
        for start in range(0,len(row),24): lines.append('  '+','.join(map(str,row[start:start+24]))+',\n')
        lines.append(' },\n')
    lines.append('};\nconst Params bench_params[2] = {\n')
    for p in PARAMS: lines.append(' {'+','.join(map(str,p))+'},\n')
    lines.append('};\n')
    out.mkdir(parents=True,exist_ok=True)
    (out/'fixture.c').write_text(''.join(lines))
    rows=[{'mode':0,'n':0,'backend':3,'sample':s} for s in range(SAMPLES)]
    rows += [{'mode':p[0],'n':n,'backend':b,'sample':s}
             for p in PARAMS for n in SIZES for b in range(3) for s in range(SAMPLES)]
    assert len(rows)==147
    manifest={'seed':'0x58514231','max_n':len(x),'samples':SAMPLES,'sizes':SIZES,
              'params':[dict(zip(['mode','shift','multiplier','zin','zout'],p)) for p in PARAMS],
              'rows':rows,'expected_saturation_counts':[
                  {'mode':p[0],'low':r.count(-128),'high':r.count(127)} for p,r in zip(PARAMS,expected)]}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (out/'oracle.json').write_text(json.dumps({'inputs':x,'expected':expected})+'\n')
    print('Generated 1024 INT32 inputs, two golden output arrays, 147 timing records')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path)
    generate(p.parse_args().output)
