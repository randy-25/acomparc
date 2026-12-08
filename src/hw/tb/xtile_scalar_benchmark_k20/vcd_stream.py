"""Small streaming VCD reader; stores only requested signal values."""

from pathlib import Path


class CheckError(Exception):
    pass


def integer(value, label):
    if value is None or any(c in value.lower() for c in "xz"):
        raise CheckError(f"{label} has an unknown/missing value: {value}")
    return int(value, 2)


def read_header(stream, required, selected_scope=None):
    scopes, variables, tokens = [], {}, []
    timescale = "unspecified"
    for line in stream:
        tokens.extend(line.split())
        while "$end" in tokens:
            end = tokens.index("$end")
            command, tokens = tokens[:end], tokens[end + 1:]
            if not command:
                continue
            if command[0] == "$scope":
                scopes.append(command[2].lstrip("\\"))
            elif command[0] == "$upscope":
                scopes.pop()
            elif command[0] == "$var":
                variables[".".join(scopes + [command[4].lstrip("\\")])] = command[3]
            elif command[0] == "$timescale":
                timescale = " ".join(command[1:])
            elif command[0] == "$enddefinitions":
                if tokens:
                    raise CheckError("Unexpected values on enddefinitions line")
                candidates = ({selected_scope.rstrip(".")} if selected_scope else {
                    path.rsplit(".", 1)[0] for path in variables
                    if path.endswith(".r_xtile_a_base")})
                matches = [scope for scope in sorted(candidates)
                           if all(f"{scope}.{name}" in variables for name in required)]
                if len(matches) != 1:
                    details = []
                    for scope in sorted(candidates):
                        missing = [name for name in required if f"{scope}.{name}" not in variables]
                        details.append(f"{scope}: missing {', '.join(missing)}")
                    if not details:
                        details = [p for p in variables if "xtile" in p.lower()][:40]
                    raise CheckError("Cannot identify one complete SoC trace scope.\n"
                                     + "\n".join(details)
                                     + "\nUse --scope for ambiguity. Missing trace signals are not a pass.")
                scope = matches[0]
                return {name: variables[f"{scope}.{name}"] for name in required}, scope, timescale
    raise CheckError("No complete VCD header")


def snapshots(stream, codes):
    watched = set(codes.values())
    values, updates = {}, {}
    timestamp = 0

    def settle():
        before = {name: values.get(code) for name, code in codes.items()}
        values.update(updates)
        after = {name: values.get(code) for name, code in codes.items()}
        updates.clear()
        return timestamp, before, after

    for raw in stream:
        line = raw.strip()
        if not line:
            continue
        if line[0] == "#":
            yield settle()
            timestamp = int(line[1:])
        elif line[0] in "01xXzZ":
            if line[1:] in watched:
                updates[line[1:]] = line[0].lower()
        elif line[0] in "bB":
            value, code = line[1:].split()
            if code in watched:
                updates[code] = value.lower()
    yield settle()


def find_vcd(cvw_root, build_dir, since):
    candidates = set()
    for root in (cvw_root / "sim", build_dir):
        if root.is_dir():
            for path in root.rglob("*.vcd"):
                if path.is_file() and path.stat().st_mtime >= since:
                    candidates.add(path.resolve())
    if not candidates:
        raise CheckError("No new VCD found. Pass its actual path to the checker, or set VCD_PATH.")
    return max(candidates, key=lambda path: path.stat().st_mtime)
