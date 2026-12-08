#!/usr/bin/env python3
"""Install the register XREQUANT backend and full-inference test files."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile


STEP = Path(__file__).resolve().parent


def install(project):
    if not (project / "src/sw/model.c").is_file():
        raise ValueError(f"Full-inference sources not found in {project / 'src/sw'}")

    baseline = json.loads((STEP / "baseline.json").read_text())
    updates = []
    conflicts = []
    for name, expected in baseline.items():
        target = project / name
        replacement = (STEP / "payload" / name).read_bytes()
        current = target.read_bytes() if target.exists() else None
        if current == replacement:
            continue
        actual = sha256(current).hexdigest() if current is not None else None
        accepted = expected if isinstance(expected, list) else [expected]
        if actual not in accepted:
            conflicts.append(name)
        else:
            updates.append((name, target, current, replacement))

    if conflicts:
        raise ValueError("These files differ from the expected baseline:\n  " + "\n  ".join(conflicts))

    for name, target, current, replacement in updates:
        if current is not None:
            backup = STEP / "backups" / name
            backup.parent.mkdir(parents=True, exist_ok=True)
            if not backup.exists():
                backup.write_bytes(current)
        mode = target.stat().st_mode & 0o777 if current is not None else 0o644
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(replacement)
                stream.flush()
                temporary.chmod(mode)
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)
        print(f"Installed {name}")

    if not updates:
        print("Full-inference files are already installed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    args = parser.parse_args()
    try:
        install(args.project.resolve())
    except (OSError, ValueError) as error:
        parser.exit(1, f"FAIL: {error}\n")


if __name__ == "__main__":
    main()
