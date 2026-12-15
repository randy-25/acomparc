"""Reproduce the four-way kernel, chain and CV-Wally counter tables."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "experiments/design_space"
FULL = ROOT / "tests/sw/full"
OUT = ROOT / "build/design_space"
sys.path.insert(0, str(FULL))
from read_signature import decode
from wally_xreqr_profile import install_monitor, read_words

VARIANTS = ("B0", "B1", "X1", "X2")
ISA = "rv64imc_zicsr_zifencei"
PREFIX = "riscv64-unknown-elf-"
MACS = 32*128*128
CHAIN_MACS = 8*(12*MACS + 2*16*32*32*8)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def run(*args, **kwargs):
    return sp.run(args, check=True, cwd=ROOT, **kwargs)


def tool(command, *args):
    return run(PREFIX+command, *args, stdout=sp.PIPE, text=True).stdout


def info(elf):
    size = int(re.search(r"(?m)^\.text\s+(\d+)", tool("size", "-A", elf))[1])
    # Temporary filenames can vary inside ELF symbol tables.
    with tempfile.TemporaryDirectory() as tmp:
        image = Path(tmp)/"image.bin"
        tool("objcopy","-O","binary",elf,image)
        return dict(text_bytes=size, image_sha256=hashlib.sha256(image.read_bytes()).hexdigest())


def mix(elf, hist, chain, retired):
    """Select call sites between CSR reads plus all dynamically reached C callees."""
    lines = tool("objdump", "-d", "-M", "no-aliases", elf)
    code = {int(a,16): int(b,16) for a,b in
            re.findall(r"(?m)^\s*([\da-f]+):\s+([\da-f]{4,8})\s+", lines)}
    symbols = re.findall(r"(?m)^([\da-f]+) ([\da-f]+) [Tt] (\S+)$", tool("nm","-S",elf))
    functions = {s:range(int(a,16),int(a,16)+int(n,16)) for a,n,s in symbols}
    main = functions.pop("main")
    reads = sorted(pc for pc,v in code.items() if pc in main and v & 0xfffff07f == 0xb0202073)
    check(len(reads) == (5 if chain else 3), "Unexpected minstret sequence")
    start, end = reads[-2 if chain else -3], reads[-1]
    counts = Counter()
    for line in hist.read_text().splitlines():
        m = re.fullmatch(r"([0-9a-fA-F]+)\s+(\d+)", line.strip())
        if not m:
            continue
        pc, n = int(m[1],16), int(m[2])
        if not (start <= pc < end or any(pc in f for f in functions.values())):
            continue
        v = code[pc]
        op, f3 = v & 127, (v >> 12) & 7
        if op == 0x73 and v >> 20 in (0xb00,0xb02):
            # Spike can count both the serialize retry and the actual CSR read.
            check(start <= pc < end and n in (1,2), "Unexpected CSR activity")
            n = 1
        counts["instructions"] += n
        if v & 3 == 1:
            counts["branches"] += n * ((v >> 13) in (6,7))
            counts["jumps"] += n * (v >> 13 == 5)
        if v & 3 == 2 and v >> 13 == 4 and v & 0x7c == 0:
            counts["jumps"] += n  # c.jr, c.jalr
        if v & 3 != 3:
            if v & 3 in (0,2):
                kind = v >> 13
                check(kind not in (1,5), "Compressed floating-point access")
                counts["loads"] += n * (kind in (2,3))
                counts["stores"] += n * (kind in (6,7))
        else:
            check(op not in (7,0x27,0x43,0x47,0x4b,0x4f,0x53,0x2b), "Unexpected opcode")
            counts["loads"] += n * (op == 3)
            counts["stores"] += n * (op == 0x23)
            counts["branches"] += n * (op == 0x63)
            counts["jumps"] += n * (op in (0x67,0x6f))
            counts["system"] += n * (op in (0x73,0x0f))
            if op in (0x33,0x3b) and v >> 25 == 1:
                counts["multiply" if f3 < 4 else "divide_rem"] += n
            check(op in (3,0x23,0x63,0x67,0x6f,0x73,0x0f,0x33,0x3b,11,0x5b,
                         0x13,0x1b,0x17,0x37), f"Unexpected instruction {v:x}")
            if op == 11:
                counts["tile_run" if f3 == 4 else "tile_setup"] += n
            if op == 0x5b:
                counts[("req_cfg","req_zp","req_scalar","req_p2")[f3]] += n
    check(counts["instructions"] == retired, f"{elf}: histogram {counts} vs {retired}")
    keys = "loads stores multiply divide_rem branches jumps system tile_setup tile_run req_cfg req_zp req_scalar req_p2".split()
    counts["integer_alu"] = retired - sum(counts[k] for k in keys)
    return {k:counts[k] for k in keys+["integer_alu"]}


def spike_row(b, chain, execute):
    scope = "chain" if chain else "spike"
    d = OUT/scope/b
    elf = d/("test_allblocks.elf" if chain else "kernel.elf")
    sig, hist = d/"signature", d/"hist"
    if execute:
        if chain:
            run("make","-B","-C",FULL,"-f",LAB/"chain.mk","VARIANT="+b,"riscv")
        else:
            run("bash",LAB/"build.sh",b,"spike")
        spike = os.environ.get("SPIKE_XREQR","spike")
        sig.unlink(missing_ok=True)
        with hist.open("w") as log:
            run(spike,"--isa="+ISA,"-g","+signature="+str(sig),"+signature-granularity=8",elf,stderr=log)
        if not chain and b in ("B1","X2"):
            run(spike,"--isa="+ISA,d/"random.elf")
    words = [int(x,16) for x in sig.read_text().split()]
    intervals = decode(words,1 if chain else 2)
    ins = sum(i for i,_ in intervals)
    c = mix(elf,hist,chain,ins)
    macs = CHAIN_MACS if chain else MACS
    custom = sum(n for k,n in c.items() if k.startswith(("tile_","req_")))
    check(c["tile_run"] == ((304 if chain else 1) if b.startswith("X") else 0), "XTile count")
    check(bool(c["req_p2"]) == (b=="X2"), "XRequant selection")
    row = dict(variant=b,macs=macs,instructions=ins,**c,custom=custom,
               custom_pct=round(100*custom/ins,6),mac_per_inst=round(macs/ins,8),
               loads_per_mac=round(c["loads"]/macs,9),stores_per_mac=round(c["stores"]/macs,9))
    if not chain:
        row.update(projection_inst=intervals[0][0],conversion_inst=intervals[1][0])
    return dict(**row,**info(elf))


def wally_row(b,execute):
    d = OUT/"wally"/b
    elf, log = d/"kernel.elf", d/"wally.log"
    if execute:
        run("bash",LAB/"build.sh",b,"wally")
        cvw = Path(os.environ["CVW_ROOT"]).resolve()
        install_monitor(cvw/"testbench/testbench.sv",d)
        env = dict(os.environ,XTILE_RTL_DIR=str(ROOT/"src/hw/xtile"),
                   XREQUANT_REG_RTL_DIR=str(ROOT/"src/hw/xrequant_reg"))
        def simulate(image, dest, args):
            cmd = 'cd "$1" && source ./setup.sh && cd sim && wsim rv64gc "$2" --sim verilator '+args
            with dest.open("w") as out:
                run("bash","-c",cmd,"design-space",cvw,image,stdout=out,stderr=sp.STDOUT,env=env)
            check(f"{image} succeeded." in dest.read_text(), f"Check {dest}")
        simulate(elf,log,"--args +XREQR_PROFILE_SIGNATURE")
        if b=="X2":
            simulate(d/"random.elf",d/"random.elf.log","")
    if b=="X2":
        check("random.elf succeeded." in (d/"random.elf.log").read_text(), "Random test failed")
    (pi,pc),(ri,rc) = decode(read_words(log,str(elf)+" succeeded.",8),2)
    return dict(variant=b,projection_inst=pi,projection_cycles=pc,conversion_inst=ri,
                conversion_cycles=rc,instructions=pi+ri,cycles=pc+rc,cpi=round((pc+rc)/(pi+ri),6),
                conversion_inst_per_output=round(ri/4096,6),conversion_cycles_per_output=round(rc/4096,6),
                **info(elf))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark",choices=["spike","chain","wally"])
    parser.add_argument("--summarize",action="store_true",help="Read existing local builds and logs")
    args = parser.parse_args()
    rows = []
    for b in VARIANTS:
        print(args.benchmark,b,flush=True)
        row = (wally_row(b,not args.summarize) if args.benchmark=="wally" else
               spike_row(b,args.benchmark=="chain",not args.summarize))
        rows.append(row)
    out = OUT/(args.benchmark+".csv")
    with out.open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(out.read_text())


if __name__ == "__main__":
    main()
