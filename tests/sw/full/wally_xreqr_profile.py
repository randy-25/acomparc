#!/usr/bin/env python3
"""Report one cache-enabled XTILE + XREQUANT profile from its existing ELF."""

import argparse
from collections import deque
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp


BEGIN = "XREQR_PROFILE_BEGIN"
END = "XREQR_PROFILE_END"
WORD = "XREQR_PROFILE_WORD,"
ANCHOR = "// END XTILE QPROJ SUPPORT V1"
MONITOR = """// BEGIN XREQR PROFILE SIGNATURE MONITOR
bit xreqr_profile_enabled;
logic xreqr_profile_active = 1'b0;
initial xreqr_profile_enabled = $test$plusargs("XREQR_PROFILE_SIGNATURE");
always @(posedge clk) begin
    if (reset) xreqr_profile_active = 1'b0;
    else if (xreqr_profile_enabled && dut.core.ieu.dp.RegWriteW &&
             !dut.core.StallW && !dut.core.FlushW) begin
        if (dut.core.ieu.dp.RdW == 5'd27 &&
            dut.core.ieu.dp.ResultW == 64'h0000000058514201) begin
            xreqr_profile_active = 1'b1;
            $display("XREQR_PROFILE_BEGIN");
        end else if (dut.core.ieu.dp.RdW == 5'd27 &&
                     dut.core.ieu.dp.ResultW == 64'h0000000058514202) begin
            xreqr_profile_active = 1'b0;
            $display("XREQR_PROFILE_END");
        end else if (xreqr_profile_active && dut.core.ieu.dp.RdW == 5'd6) begin
            $display("XREQR_PROFILE_WORD,%016h", dut.core.ieu.dp.ResultW);
        end
    end
end
// END XREQR PROFILE SIGNATURE MONITOR
"""


def install_monitor(testbench, output):
    source = testbench.read_text()
    if MONITOR in source:
        return
    if "XREQR PROFILE SIGNATURE MONITOR" in source or source.count(ANCHOR) != 1:
        raise ValueError(f"Check the existing XTILE trace block in {testbench}")
    (output / "testbench.sv.original").write_text(source)
    testbench.write_text(source.replace(ANCHOR, f"{ANCHOR}\n\n{MONITOR}", 1))


def read_words(log_path, success_line, word_count=6):
    records = []
    passed = False
    with log_path.open() as log:
        for line in log:
            line = line.strip()
            passed |= line.startswith(success_line)
            if line in (BEGIN, END) or line.startswith(WORD):
                records.append(line)
    if not passed:
        raise ValueError("Wally did not report a passing self-check")
    if len(records) != word_count + 2 or records[0] != BEGIN or records[-1] != END:
        raise ValueError("Wally did not emit one complete one-input profile signature")
    if any(not line.startswith(WORD) for line in records[1:-1]):
        raise ValueError("Unexpected markers inside the Wally profile signature")
    return [int(line[len(WORD):], 16) for line in records[1:-1]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cvw", type=Path, default=Path.home() / "Documents/ACompArc/cvw")
    args = parser.parse_args()
    project = Path.cwd()
    cvw = args.cvw.expanduser().resolve()
    elf = project / (
        "build/tests/full_xreqr/xtile-xreqr/profile1/signature/"
        "dma-cache-sync/test_allblocks.elf"
    )
    testbench = cvw / "testbench/testbench.sv"
    test_dir = project / "tests/sw/full"
    log_path = None
    try:
        for path in (elf, testbench, cvw / "setup.sh", test_dir / "read_signature.py"):
            if not path.is_file():
                raise ValueError(f"Required file missing: {path}")

        sys.path.insert(0, str(test_dir))
        from read_signature import decode

        output = Path(mkdtemp(prefix="wally-counters-", dir=elf.parent))
        install_monitor(testbench, output)
        log_path = output / "wally.log"
        print(f"Wally log: {log_path}", file=sys.stderr, flush=True)
        command = 'cd "$1" && source ./setup.sh && cd sim && wsim rv64gc "$2" --sim verilator --args +XREQR_PROFILE_SIGNATURE'
        with log_path.open("w") as log:
            subprocess.run(
                ["bash", "-c", command, "xreqr-profile", str(cvw), str(elf)],
                stdout=log, stderr=subprocess.STDOUT, check=True,
            )
        (minstret, mcycle), = decode(read_words(log_path, f"{elf} succeeded."), 1)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        if log_path is not None and log_path.is_file():
            with log_path.open() as log:
                for line in deque(log, maxlen=24):
                    print(line, end="", file=sys.stderr)
        parser.exit(1, f"FAIL: {error}\n")

    print(f"minstret: {minstret:,}")
    print(f"mcycle:   {mcycle:,}")
    print("PASS")


if __name__ == "__main__":
    main()
