#!/usr/bin/env python3
"""Preserve baseline measurements, apply one state bypass, update timing tests."""
import argparse
import os
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parent
OLD='else state <= ROUND2;'
NEW="else state <= (mode_reg == 3'd4) ? ROUND2 : FINALIZE;"
TRACKER='''    // Reference schedule follows successfully committed vector CFG writes.
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) expected_mode <= 3'd0;
        else if (!flush && rsp_valid && rsp_ready && !rsp_exception &&
                 (word[14:12] == 3'd0)) expected_mode <= a[2:0];
    end

'''

def backup(path):
    target=ROOT/'backups'/str(path.name+'.original')
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists(): shutil.copy2(path,target)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,default=Path.cwd())
    p.add_argument('--cvw',type=Path,default=Path(os.environ.get('CVW_ROOT',os.environ.get('WALLY',str(Path.home()/'Documents/ACompArc/cvw')))))
    args=p.parse_args()
    project=args.project.resolve()
    lane=project/'src/hw/xrequant_reg/xrequant_reg_lane.sv'
    tb=project/'src/hw/tb/xrequant_reg/tb_xrequant_reg_top.sv'
    wally_tb=args.cvw.resolve()/'testbench/testbench.sv'
    # Validate all edit anchors before making changes.
    text=lane.read_text()
    already=NEW in text
    if not already and text.count(OLD)!=1:
        raise ValueError('Expected exactly one original ROUND1 -> ROUND2 transition; no files changed')
    top=tb.read_text()
    if 'logic [2:0] expected_mode;' in top and "((expected_mode == 3'd4) ? 80 : 70)" in top:
        new_top=top
    else:
        old_latency='(($time - accepted_at) != 80)'
        if top.count(old_latency)!=1 or top.count('    time accepted_at;')!=1 or top.count('    task automatic check_quiet;')!=1:
            raise ValueError('Unrecognized top-test timing check; no files changed')
        new_top=top.replace('    time accepted_at;','    time accepted_at;\n    logic [2:0] expected_mode;')
        new_top=new_top.replace('    task automatic check_quiet;',TRACKER+'    task automatic check_quiet;')
        new_top=new_top.replace(old_latency,"(($time - accepted_at) != ((expected_mode == 3'd4) ? 80 : 70))")
    if not wally_tb.is_file(): raise ValueError('Wally testbench not found; set --cvw or CVW_ROOT')
    before=project/'experiments/xrequant_reg/benchmark/before_round2_bypass'
    build=before.parent/'build'
    if not already and not before.exists():
        before.mkdir(parents=True)
        count=0
        for pattern in ('*_results.json','*_results.csv','comparison.*','build_manifest.json','test_xreqr_bench.elf'):
            for source in build.glob(pattern):
                if source.is_file(): shutil.copy2(source,before/source.name);count+=1
        print(f'Preserved {count} benchmark files in {before}')
    elif before.exists(): print(f'Kept existing baseline: {before}')
    else: print('RTL was already optimized; no pre-optimization baseline was captured.')
    if not already:
        backup(lane)
        lane.write_text(text.replace(OLD,NEW))
        print(f'Updated one RTL transition: {lane}')
    else: print('RTL bypass already installed.')
    if new_top!=top:
        backup(tb);tb.write_text(new_top)
    for name in ('tb_xrequant_reg_mode_latency.sv','run_mode_latency_test.sh'):
        target=tb.parent/name
        source=ROOT/'payload'/name
        if target.exists() and target.read_bytes()!=source.read_bytes(): backup(target)
        shutil.copy2(source,target)
    # Force freshness even if archive timestamps or external-source detection
    # would otherwise retain an old simulator. File contents do not change.
    os.utime(lane,None)
    os.utime(wally_tb,None)
    print('Updated timing tests; requested a fresh Wally build by touching its testbench timestamp.')
    print('Run: bash experiments/xrequant_reg/round2_bypass/verify.sh')

if __name__=='__main__':
    try: main()
    except (OSError,ValueError) as exc: raise SystemExit(f'FAIL: {exc}')
