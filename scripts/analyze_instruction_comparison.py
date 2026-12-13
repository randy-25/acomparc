#!/usr/bin/env python3
"""Compare RV64 disassembly and optional raw-minstret logs for both backends."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re

STAGES = ("ln1", "qkv", "attention", "out_residual", "ln2", "mlp_gelu", "mlp_out_boundary")
# funct3 order and fixed-bit masks from spike_custom/xtile-xreqr.patch.
ENCODINGS = {
    0x0B: (
        ("xtile_cfg", 0xFFF07FFF),
        ("xtile_set_ab", 0xFE007FFF),
        ("xtile_set_c", 0xFFF07FFF),
        ("xtile_set_zp", 0xFE007FFF),
        ("xtile_run", 0xFFFFFFFF),
    ),
    0x2B: (
        ("xrequant_cfg", 0xFFF07FFF),
        ("xrequant_set_io", 0xFE007FFF),
        ("xrequant_set_mul", 0xFFF07FFF),
        ("xrequant_set_zp", 0xFE007FFF),
        ("xrequant_run", 0xFFFFFFFF),
    ),
    0x5B: (
        ("xreqr_cfg", 0xFFF07FFF),
        ("xreqr_set_zp", 0xFE007FFF),
        ("xreqr_scalar", 0xFE00707F),
        ("xreqr_p2", 0xFE00707F),
    ),
}
CYCLE_HEADER = "PROFILE_CYCLES_HEADER,backend,case,block,region,raw_mcycle"
PROFILE_HEADER = "PROFILE_HEADER,backend,case,block,region,raw_minstret"


def parse_disassembly(text):
    if "riscv" not in text[:4096].lower():
        raise ValueError("Expected RISC-V objdump output with its file-format header")
    functions = {}
    current = None
    for line in text.splitlines():
        symbol = re.match(r"^\s*[0-9a-fA-F]+ <([^>]+)>:\s*$", line)
        if symbol:
            current = symbol.group(1)
            functions.setdefault(
                current,
                {
                    "instructions": 0,
                    "bytes": 0,
                    "custom": Counter(),
                    "mnemonics": Counter(),
                    "lines": [line],
                },
            )
            continue
        if current is None:
            continue
        record = re.match(r"^\s*[0-9a-fA-F]+:\s+([0-9a-fA-F]{8}|[0-9a-fA-F]{4})\s+(.+)$", line)
        if not record:
            continue
        encoded, assembly = record.groups()
        word = int(encoded, 16)
        f = functions[current]
        f["instructions"] += 1
        f["bytes"] += len(encoded) // 2
        f["mnemonics"][assembly.split()[0]] += 1
        f["lines"].append(line)
        opcode = word & 0x7F
        if len(encoded) == 8 and opcode in ENCODINGS:
            funct3 = (word >> 12) & 7
            entries = ENCODINGS[opcode]
            if funct3 >= len(entries) or (word & entries[funct3][1]) != ((funct3 << 12) | opcode):
                raise ValueError(f"Unsupported custom encoding at {line.strip()}")
            f["custom"][entries[funct3][0]] += 1
    if not functions or not any(f["instructions"] for f in functions.values()):
        raise ValueError("No supported 16/32-bit RISC-V instruction records found")
    totals = Counter()
    for f in functions.values():
        totals.update(f["custom"])
    return {"functions": functions, "custom_totals": totals}


def validate_disassembly_pair(scalar, custom):
    if sum(scalar["custom_totals"].values()):
        raise ValueError("Scalar disassembly contains a custom opcode")
    sites = custom["custom_totals"]
    reg = any(k.startswith("xreqr_") for k in sites)
    legacy = any(k.startswith("xrequant_") for k in sites)
    if reg and legacy:
        raise ValueError("Mixed buffer and register XREQUANT instructions")
    if not sites["xtile_run"]:
        raise ValueError("Missing XTILE RUN")
    if reg and (sites["xreqr_scalar"] or sites["xreqr_p2"]):
        return "xtile-xreqr"
    if legacy and sites["xrequant_run"]:
        return "custom"
    raise ValueError("Missing XREQUANT conversion or legacy RUN")


def parse_profile(text, backend):
    completions = re.findall(rf"(?m)^PASS: backend={re.escape(backend)} mode=profile cases=(\d+);", text)
    if len(completions) != 1 or "FAIL" in text:
        raise ValueError(f"{backend}: profile log lacks a successful completion marker")
    declared_cases = int(completions[0])
    if not 1 <= declared_cases <= 8:
        raise ValueError(f"{backend}: invalid completed profile case count {declared_cases}")
    rows = {}
    for line in text.splitlines():
        # GCC can turn the literal header printf into puts. The supplied
        # bare-metal runtime's puts omits its newline, joining header + row.
        # Remove only the two known headers; preserve the complete record
        # and retain all backend, duplicate, completeness and sum checks.
        for header in (PROFILE_HEADER, CYCLE_HEADER):
            line = line.removeprefix(header).lstrip()
        if not line.startswith("PROFILE,"):
            continue
        parts = next(csv.reader([line]))
        if len(parts) != 6 or parts[1] != backend:
            raise ValueError("Unexpected profile row/backend")
        key = (int(parts[2]), int(parts[3]), parts[4])
        value = int(parts[5])
        if key in rows or value <= 0:
            raise ValueError("Duplicate or nonpositive profile interval")
        rows[key] = value
    cases = sorted({key[0] for key in rows})
    if cases != list(range(declared_cases)):
        raise ValueError(f"{backend}: expected cases 0..{declared_cases-1}, found {cases}")
    expected = set()
    for c in cases:
        expected.update([(c, -1, "chain"), (c, -1, "sum_block_raw")])
        for b in range(8):
            expected.update((c, b, name) for name in ("forward", "sum_stage_raw", *STAGES))
    missing = expected - set(rows)
    unexpected = set(rows) - expected
    if missing or unexpected:
        raise ValueError(
            f"{backend}: missing profile regions {sorted(missing)}; unexpected profile regions {sorted(unexpected)}"
        )
    for c in cases:
        for b in range(8):
            if rows.get((c, b, "sum_stage_raw")) != sum(rows.get((c, b, s), 0) for s in STAGES):
                raise ValueError("Stage aggregate differs from raw intervals")
        if rows.get((c, -1, "sum_block_raw")) != sum(rows.get((c, b, "forward"), 0) for b in range(8)):
            raise ValueError("Block aggregate differs from raw intervals")
    return rows


def comparison_rows(scalar, custom):
    if set(scalar) != set(custom):
        raise ValueError("Scalar/custom logs profile different cases or regions")
    return [
        {
            "case": c,
            "block": b,
            "region": region,
            "scalar_raw_minstret": scalar[(c, b, region)],
            "custom_raw_minstret": custom[(c, b, region)],
            "reduction_percent": 100
            * (scalar[(c, b, region)] - custom[(c, b, region)])
            / scalar[(c, b, region)],
            "scalar_custom_instruction_ratio": scalar[(c, b, region)] / custom[(c, b, region)],
        }
        for c, b, region in sorted(scalar)
    ]


def group(rows):
    totals = {}
    for row in rows:
        region = row["region"]
        if region in ("chain", "forward", *STAGES):
            key = int(row["block"]) if region == "forward" else region
            a, b = totals.get(key, (0, 0))
            totals[key] = a + int(row["scalar_raw_minstret"]), b + int(row["custom_raw_minstret"])
    return totals


def historical_rows(path, rows):
    with path.open(newline="") as stream:
        previous = list(csv.DictReader(stream))

    def baseline(records):
        return {
            (int(r["case"]), int(r["block"]), r["region"]): int(r["scalar_raw_minstret"])
            for r in records
        }

    if len(previous) != len(rows) or baseline(previous) != baseline(rows):
        raise ValueError("Historical comparison requires matching scalar intervals and case IDs")
    return group(previous)


def reduction(a, b):
    return f"{100*(a-b)/a:.4f}%"


def report_text(data, backend, rows, old):
    register = backend == "xtile-xreqr"
    name = "register-based XREQUANT" if register else "buffer-based XREQUANT"
    lines = [f"# Spike instruction comparison for scalar C and XTILE with {name}", ""]
    if rows:
        totals = group(rows)
        a, b = totals["chain"]
        count = len({r["case"] for r in rows})
        denominator = sum(totals[k][1] for k in STAGES)
        lines += [
            f"The eight-block chain retired **{a:,} instructions** with scalar C and **{b:,}** with `{backend}`. This saves **{a-b:,} instructions ({reduction(a,b)})**. Scalar C retired **{a/b:.3f}×** as many instructions as the accelerated implementation.",
            "",
            f'Both Spike console logs passed the chain, block and stage output checks. The tables cover blocks 0–7 for {count} matched input case{"s" if count != 1 else ""}. Counts use raw `minstret` deltas without counter overhead subtraction.',
            "",
            "## Retired instructions by stage",
            "",
            "| Region | Scalar C | Accelerated | Reduction | Scalar / accelerated | Share of accelerated stages |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for key in ("chain", *STAGES):
            x, y = totals[key]
            share = "—" if key == "chain" else f"{100*y/denominator:.4f}%"
            lines.append(f"| {key} | {x:,} | {y:,} | {reduction(x,y)} | {x/y:.3f}× | {share} |")
        first, second = sorted(STAGES, key=lambda k: totals[k][1], reverse=True)[:2]
        lines += [
            "",
            f"The largest remaining stage is **`{first}`** at **{100*totals[first][1]/denominator:.2f}%**, followed by **`{second}`** at **{100*totals[second][1]/denominator:.2f}%**. Together they account for **{100*(totals[first][1]+totals[second][1])/denominator:.2f}%** of the accelerated stage total. The `mlp_gelu` interval includes both the MLP expansion and GELU, so it cannot establish the cost of GELU alone.",
            "",
            "## Retired instructions by block",
            "",
            "| Block | Scalar forward | Accelerated forward | Reduction | Scalar / accelerated |",
            "|---|---:|---:|---:|---:|",
        ]
        for k in range(8):
            x, y = totals[k]
            lines.append(f"| {k} | {x:,} | {y:,} | {reduction(x,y)} | {x/y:.3f}× |")
        lines += [
            "",
            f"The profiler counts instructions for the chain, complete blocks and individual stages in separate passes. The accelerated block intervals sum to {sum(totals[k][1] for k in range(8)):,} instructions and the stage intervals sum to {denominator:,}. Stage shares use the latter denominator. Use the directly measured chain for the overall reduction. [All intervals](dynamic_regions.csv)",
        ]
        if old:
            lines += [
                "",
                "## Comparison with the buffer-based implementation",
                "",
                f'The [archived Spike benchmark](../history/instruction_comparison_benchmark/report.md) used buffer-based XREQUANT and scalar attention. All {len(rows)} scalar intervals agree across the two datasets. The chain count changed from **{old["chain"][1]:,}** to **{b:,}**, a **{reduction(old["chain"][1],b)}** reduction.',
                "",
                "| Region | Previous accelerated | Current accelerated | Instructions saved |",
                "|---|---:|---:|---:|",
            ]
            for key in ("chain", *STAGES):
                x, y = old[key][1], totals[key][1]
                lines.append(f"| {key} | {x:,} | {y:,} | {x-y:+,} |")
            attention = old["attention"][1] - totals["attention"][1]
            other = sum(totals[k][1] - old[k][1] for k in STAGES if k != "attention")
            lines += [
                "",
                f"Positive savings mean fewer instructions. Attention saved {attention:,} instructions as XTILE took over score and context matrix multiplication. Softmax still runs in C. The other six stages together added {other:,} instructions. Register-based requantization uses software loops for loads, conversions and stores where the original instructions handled whole buffers. Both changes are present in this comparison, so these numbers cannot isolate the cost of either change alone.",
            ]
    lines += [
        "",
        "## Static assembly checks",
        "",
        "Scalar C contains no XTILE or XREQUANT sites. The decoder uses the encoded instruction bits, including when objdump prints `.insn` or `.4byte`. Each site is one instruction address in the executable. A loop can execute that address many times.",
        "",
        "| Operation | Opcode | Static sites |",
        "|---|---|---:|",
    ]
    for opcode, entries in ENCODINGS.items():
        for op, _ in entries:
            n = data["custom_totals"].get(op, 0)
            if n:
                lines.append(f"| `{op}` | `0x{opcode:02X}` | {n} |")
    if register:
        sites = data["custom_totals"]
        xtile_count = sum(n for op, n in sites.items() if op.startswith("xtile_"))
        reg_count = sum(n for op, n in sites.items() if op.startswith("xreqr_"))
        lines += [
            "",
            f"The accelerated executable has **{xtile_count} XTILE sites** and **{reg_count} register-based XREQUANT sites**. The scalar and packed conversion sites count separately.",
        ]
        lines += [
            "",
            "The register backend uses opcode `0x5B` for configuration, zero points and scalar or packed conversions. The decoder found no legacy `0x2B` buffer instructions.",
        ]
    lines += [
        "",
        "[Static counts by function](static_functions.csv) · [Scalar kernels](scalar_kernels.dis) · [Accelerated kernels](custom_kernels.dis) · [Machine-readable results](comparison.json) · [Input hashes](input_provenance.json)",
    ]
    if old:
        lines += [
            "",
            "## Measurement scope and reproduction",
            "",
            "These are `REPORT=console` measurements from Spike. The [full inference guide](../../tests/sw/full/README.md) records separate signature builds and measured Wally cycles. Different build options, startup code and instrumentation can change the instruction count. Use Wally cycles to evaluate RTL performance.",
            "",
            "From the project root, place the original Spike logs and objdump files under `build/instruction_analysis_v2/{scalar,xtile-xreqr}/`. Regenerate the comparison in a separate directory with the following command.",
            "",
            "```bash",
            "python scripts/analyze_instruction_comparison.py --input-dir build/instruction_analysis_v2 --history-csv results/history/instruction_comparison_benchmark/dynamic_regions.csv --out-dir build/instruction_comparison",
            "```",
        ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", type=Path, help="Directory containing scalar/ and xtile-xreqr/ runs"
    )
    for key in ("scalar-dis", "custom-dis", "scalar-log", "custom-log"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument(
        "--history-csv", type=Path, help="Previous buffer implementation dynamic_regions.csv"
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    root, out = args.input_dir, args.out_dir
    if root:
        if any((args.scalar_dis, args.custom_dis, args.scalar_log, args.custom_log)):
            parser.error("Use --input-dir or individual files")
        args.scalar_dis, args.custom_dis = (
            root / k / "test_allblocks.dis" for k in ("scalar", "xtile-xreqr")
        )
        args.scalar_log, args.custom_log = (root / k / "profile.log" for k in ("scalar", "xtile-xreqr"))
    if not (args.scalar_dis and args.custom_dis) or bool(args.scalar_log) != bool(args.custom_log):
        parser.error("Supply both disassemblies and either both logs or neither")
    scalar = parse_disassembly(args.scalar_dis.read_text())
    custom = parse_disassembly(args.custom_dis.read_text())
    backend = validate_disassembly_pair(scalar, custom)
    if root and backend != "xtile-xreqr":
        parser.error("Expected register-based XREQUANT in xtile-xreqr/")
    files = {
        "scalar/test_allblocks.dis": args.scalar_dis,
        f"{backend}/test_allblocks.dis": args.custom_dis,
    }
    rows, old = [], None
    if args.scalar_log:
        files.update({"scalar/profile.log": args.scalar_log, f"{backend}/profile.log": args.custom_log})
        rows = comparison_rows(
            parse_profile(args.scalar_log.read_text(), "scalar"),
            parse_profile(args.custom_log.read_text(), backend),
        )
    if args.history_csv:
        if not rows or backend != "xtile-xreqr":
            parser.error("Historical comparison requires scalar and xtile-xreqr logs")
        old = historical_rows(args.history_csv, rows)
        files["history/dynamic_regions.csv"] = args.history_csv
    meta = {"backend": backend, "counter": "raw minstret", "cases": len({r["case"] for r in rows})}
    if root:
        for key in (
            "scalar/test_allblocks.elf",
            "xtile-xreqr/test_allblocks.elf",
            "compiler_version.txt",
            "project_commit.txt",
        ):
            path = root / key
            if path.is_file():
                files[key] = path
                if key.endswith(".txt"):
                    meta[key[:-4]] = path.read_text().splitlines()[0]
    meta["sha256"] = {k: hashlib.sha256(f.read_bytes()).hexdigest() for k, f in files.items()}
    outputs = (
        "report.md",
        "comparison.json",
        "input_provenance.json",
        "static_functions.csv",
        "dynamic_regions.csv",
        "scalar_kernels.dis",
        "custom_kernels.dis",
    )
    if args.history_csv and (out / "dynamic_regions.csv").resolve() == args.history_csv.resolve():
        parser.error("Keep the historical CSV separate from the output")
    if not args.overwrite and any((out / f).exists() for f in outputs):
        parser.error("Analysis output exists; choose a new directory or use --overwrite")
    if not rows and (out / "dynamic_regions.csv").exists():
        parser.error("Use a clean output folder for static-only analysis")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "static_functions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "backend",
                "function",
                "static_instructions",
                "instruction_bytes",
                "xtile_sites",
                "xrequant_sites",
            ]
        )
        for label, data, prefix in [("scalar", scalar, "scalar"), (backend, custom, "custom")]:
            snippets = []
            for name, f in data["functions"].items():
                xtile = sum(v for k, v in f["custom"].items() if k.startswith("xtile_"))
                writer.writerow(
                    [
                        label,
                        name,
                        f["instructions"],
                        f["bytes"],
                        xtile,
                        sum(f["custom"].values()) - xtile,
                    ]
                )
                if f["custom"] or name.startswith(
                    ("projection_accumulate_i8", "requantize_", "attention_", "gelu_")
                ):
                    snippets.append("\n".join(line.rstrip() for line in f["lines"]))
            (out / f"{prefix}_kernels.dis").write_text("\n\n".join(snippets) + "\n")
    if rows:
        with (out / "dynamic_regions.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    for data in (scalar, custom):
        for f in data["functions"].values():
            del f["lines"]
    result = {
        "static": {"scalar": scalar, "custom": custom},
        "custom_backend": backend,
        "dynamic": rows,
        "counter_overhead_correction": None,
        "cycle_speedup_claimed": False,
    }
    (out / "report.md").write_text(report_text(custom, backend, rows, old))
    for filename, obj in [("comparison.json", result), ("input_provenance.json", meta)]:
        (out / filename).write_text(json.dumps(obj, indent=2) + "\n")
    print(f"PASS: scalar and {backend}, {len(rows)} matched intervals. Wrote {out}/report.md")


if __name__ == "__main__":
    main()
