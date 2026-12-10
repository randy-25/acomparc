#!/usr/bin/env python3
import argparse
import json
import os
import stat
import sys
import tempfile
from pathlib import Path


def prepare_edits(project, edits):
    pending = {}
    for name, hunks in edits.items():
        path = project / name
        original = path.read_bytes().decode("utf-8")
        if path.is_symlink():
            raise ValueError(f"{name} is a symbolic link")
        text = original
        windows_eol = "\r\n" in original
        for before, after in hunks:
            if windows_eol:
                before = before.replace("\n", "\r\n")
                after = after.replace("\n", "\r\n")
            if text.count(after) == 1:
                continue
            if not before or text.count(before) != 1:
                raise ValueError(f"{name} differs at the expected edit. Review before applying.")
            text = text.replace(before, after, 1)
        if text != original:
            pending[path] = text.encode("utf-8")
    return pending


def write_edits(pending):
    staged = {}
    try:
        for path, content in pending.items():
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
                staged[path] = Path(file.name)
                file.write(content)
            staged[path].chmod(stat.S_IMODE(path.stat().st_mode))
        for path, temporary in staged.items():
            os.replace(temporary, path)
    finally:
        for temporary in staged.values():
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Install the XTILE attention C kernels.")
    parser.add_argument("--project", type=Path, required=True)
    args = parser.parse_args()
    try:
        edits = json.loads(Path(__file__).with_name("edits.json").read_text())
        pending = prepare_edits(args.project.resolve(), edits)
        write_edits(pending)
    except (OSError, ValueError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    for path in pending:
        print(f"Updated {path.relative_to(args.project.resolve())}")
    print("XTILE attention installed." if pending else "XTILE attention is already installed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
