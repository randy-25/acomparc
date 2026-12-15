"""Run one checked RV64GC stage pass per backend and collect paired counter deltas."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED

from wally_xreqr_profile import install_monitor, read_words

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "build" / "cycle-parts"
BACKENDS = ("xtile-xreqr", "scalar")
REGIONS = ("ln1", "qkv", "attention", "out_residual", "ln2", "mlp_gelu",
           "mlp_out_boundary", "mlp_expand", "gelu", "block")
WORDS = 4 + 2 * 8 * len(REGIONS)


def decode_parts(words, backend):
    header = [0x5041525453563031, int(backend == "xtile-xreqr"), 1]
    if len(words) != WORDS or words[:3] != header or words[-1] != 0x584652454E442121:
        raise ValueError("Wrong backend, incomplete signature or failed block self-check")
    rows = []
    for b in range(8):
        start = 3 + b * 2 * len(REGIONS)
        pairs = [words[i:i+2] for i in range(start, start + 2 * len(REGIONS), 2)]
        for column in zip(*pairs):
            if min(column) <= 0 or max(column) >= 2**63:
                raise ValueError(f"Invalid counter in block {b}")
            if sum(column[:7]) > column[9] or column[7] + column[8] > column[5]:
                raise ValueError(f"Nested intervals inconsistent in block {b}")
        for name, (inst, cycles) in zip(REGIONS, pairs):
            rows.append((backend, 0, b, name, inst, cycles, f"{cycles/inst:.6f}"))
    return rows


def capture(*cmd):
    return subprocess.check_output(cmd, text=True).strip()


def run(backend, cvw):
    sync = int(backend == "xtile-xreqr")
    folder = OUT / backend
    folder.mkdir(parents=True, exist_ok=True)
    elf = folder / "test_allblocks.elf"
    log = folder / "wally.log"
    csv_path = folder / "counters.csv"
    manifest = folder / "run.json"
    archive = OUT / (backend + ".zip")
    if archive.exists():
        print(f"Already collected {archive}. Move it aside to repeat this backend.")
        return
    print(f"Building {backend}. Log directory: {folder}", flush=True)
    command = ["make", "-B", "-C", str(HERE), "-f", "Makefile.xreqr",
               "BACKEND=" + backend, "MODE=profile", "REPORT=signature",
               "PROFILE_CASES=1", "PART_PROFILE=1", f"XTILE_DMA_CACHE_SYNC={sync}",
               f"BUILD_DIR={folder}", "riscv"]
    with (folder / "build.log").open("w") as stream:
        subprocess.run(command, check=True, stdout=stream, stderr=subprocess.STDOUT)
    info = dict(backend=backend, case=0, cpu="rv64gc", dma_cache_sync=sync,
                project=capture("git", "-C", ROOT, "rev-parse", "HEAD"),
                cvw=capture("git", "-C", cvw, "rev-parse", "HEAD"),
                elf_sha256=hashlib.sha256(elf.read_bytes()).hexdigest(),
                build=command)
    install_monitor(cvw / "testbench/testbench.sv", folder)
    print(f"Running {backend}. Follow with: tail -F {log}", flush=True)
    shell = """cd "$1" && source ./setup.sh && cd sim &&
        verilator --version &&
        wsim rv64gc "$2" --sim verilator --args +XREQR_PROFILE_SIGNATURE"""
    env = dict(os.environ, XTILE_RTL_DIR=str(ROOT / "src/hw/xtile"),
               XREQUANT_REG_RTL_DIR=str(ROOT / "src/hw/xrequant_reg"))
    with log.open("w") as stream:
        subprocess.run(["bash", "-c", shell, "profile", str(cvw), str(elf)],
                       env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    rows = decode_parts(read_words(log, f"{elf} succeeded.", WORDS), backend)
    with csv_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["backend", "case", "block", "region", "minstret", "mcycle", "cpi"])
        writer.writerows(rows)
    manifest.write_text(json.dumps(info, indent=2) + "\n")
    with ZipFile(archive.with_suffix(".tmp"), "w", ZIP_DEFLATED) as package:
        for path in (csv_path, manifest, log, folder / "build.log"):
            package.write(path, backend + "/" + path.name)
    archive.with_suffix(".tmp").replace(archive)
    print(f"PASS {backend}: {len(rows)} checked intervals. Saved {archive}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cvw", type=Path, default=os.getenv("CVW_ROOT", "~/Documents/ACompArc/cvw"))
    parser.add_argument("--backend", choices=BACKENDS + ("both",), default="both")
    args = parser.parse_args()
    cvw = args.cvw.expanduser().resolve()
    try:
        for path in (cvw / "setup.sh", cvw / "testbench/testbench.sv",
                     ROOT / "build/parameter_export/c/block7_params.c",
                     ROOT / "build/fixtures/full/full_golden.c"):
            if not path.is_file():
                raise ValueError(f"Missing {path}")
        for backend in BACKENDS if args.backend == "both" else [args.backend]:
            run(backend, cvw)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"FAIL: {exc}. Check the backend logs under {OUT}")


if __name__ == "__main__":
    main()
