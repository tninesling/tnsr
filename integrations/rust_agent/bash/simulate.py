"""Small in-memory model of the exercise language. No shell, host paths or eval."""
from itertools import groupby
import re
from shlex import quote


class Unsupported(ValueError):
    """The proposed line falls outside the supported command language."""


def _select(lines, keep):
    result = [line for line in lines if keep(line)]
    if not result:  # grep exits 1, so pipefail rejects this pipeline
        raise Unsupported
    return result


def _filter(stage, lines):
    if stage == "cat":
        return lines
    if stage in ("sort", "sort -u", "sort -r"):
        return sorted(set(lines) if stage == "sort -u" else lines, reverse=stage == "sort -r")
    if stage in ("sort -n", "sort -nr", "sort -rn"):
        if not all(s.isascii() and s.isdigit() for s in lines):
            raise Unsupported
        return sorted(lines, key=lambda x: (int(x), x), reverse=stage != "sort -n")
    if stage in ("uniq", "uniq -d"):
        return [s for s, g in groupby(lines) if stage == "uniq" or len(list(g)) > 1]
    if stage == "wc -l":
        return [str(len(lines))]
    cap = re.fullmatch(r"(head|tail) -n ([1-9][0-9]?)", stage)
    if cap:
        k = int(cap[2])
        return lines[:k] if cap[1] == "head" else lines[-k:]
    fields = {"cut -f1": ("\t", 0), "cut -f2": ("\t", 1), "cut -f3": ("\t", 2),
              "cut -d: -f1": (":", 0), """cut -d '"' -f2""": ('"', 1),
              "cut -d' ' -f1": (" ", 0)}
    if stage in fields:
        sep, col = fields[stage]
        return [s if sep not in s else (s.split(sep) + [""] * col)[col] for s in lines]
    if stage in (r"grep $'\tfail$'", r"grep $'\tok$'"):
        suffix = "\tfail" if "fail" in stage else "\tok"
        return _select(lines, lambda s: s.endswith(suffix))
    if stage == "grep ' = '":
        return _select(lines, lambda s: " = " in s)
    if stage == "grep '^version = '":
        return _select(lines, lambda s: s.startswith("version = "))
    if stage == r"sed -n 's/^pub mod \([a-z_]*\);$/\1/p'":
        return [m[1] for s in lines if (m := re.fullmatch(r"pub mod ([a-z_]*);", s))]
    if stage == r"sed -n '/^\[dependencies\]$/,/^$/p'":
        if "[dependencies]" not in lines:
            return []
        tail = lines[lines.index("[dependencies]"):]
        return tail[:tail.index("") + 1] if "" in tail else tail
    log = re.fullmatch(r"grep (?:(-n|-v|-m 1) )?'\^(INFO|WARN|ERROR|TRACE) '", stage)
    if log:
        hits = [(i, s) for i, s in enumerate(lines, 1)
                if s.startswith(log[2] + " ") != (log[1] == "-v")]
        if not hits:
            raise Unsupported
        result = [f"{i}:{s}" if log[1] == "-n" else s for i, s in hits]
        return result[:1] if log[1] == "-m 1" else result
    for literal in ("price $1", "-draft", "a*b", "src[3]", "literal?", "runner's note",
                    "one + two", "here & now", "tag.v1", "two  spaces"):
        arg = quote(literal)
        if stage == f"grep -F -- {arg}":
            return _select(lines, lambda s: literal in s)
        if stage == f"grep -Fv -- {arg}":
            return _select(lines, lambda s: literal not in s)
        if stage == f"grep -nFx -- {arg}":
            return _select([f"{i}:{s}" for i, s in enumerate(lines, 1)],
                           lambda s: s.partition(":")[2] == literal)
    raise Unsupported


def _source(stage, files):
    for path, text in files.items():
        for arg in {quote(path), "'" + path + "'", '"' + path + '"'}:
            if stage.endswith(" " + arg):
                op = stage[:-len(arg)-1]
                if path.startswith("-") and not op.endswith(" --"):
                    raise Unsupported
                if op.startswith(("cat ", "tail ", "head ")):
                    op = op.removesuffix(" --")
                if op == "wc -l":
                    return [f"{len(text.splitlines())} {path}"]
                return _filter(op, text.splitlines())
    find = re.fullmatch(r"find ([a-z0-9_./-]+) (.+)", stage)
    if find:
        root, options = find.groups()
        paths = [p for p in files if p.startswith(root + "/")]
        if not paths:
            raise Unsupported
        if options == r"-mindepth 1 -maxdepth 1 -type d -printf '%f\n'":
            relative = [p[len(root)+1:] for p in paths]
            return sorted({p.split("/")[0] for p in relative if "/" in p})
        if options == "-type f":
            return paths
        rust = [p for p in paths if p.endswith(".rs")]
        if options == "-type f -name '*.rs'":
            return rust
        if options == r"-type f -name '*.rs' -printf '%f\n'":
            return [p.rsplit("/", 1)[-1] for p in rust]
    glob = re.fullmatch(r"(.+) ([a-z0-9_./-]+)/\*\.(log|rs)", stage)
    if glob:
        op, directory, ext = glob.groups()
        names = sorted(p for p in files if p.rpartition("/")[0] == directory and p.endswith("." + ext))
        if op == "grep -lFx 'use crate::internal::init;'":
            return _select(names, lambda p: "use crate::internal::init;" in files[p].splitlines())
        if op == "grep -h '^pub fn '":
            return _select([s for p in names for s in files[p].splitlines()],
                           lambda s: s.startswith("pub fn "))
        match = re.fullmatch(r"grep -l '\^((?:INFO|WARN|ERROR|TRACE) |pub fn [a-z_]+\()'", op)
        if match:
            return _select(names, lambda p: any(s.startswith(match[1]) for s in files[p].splitlines()))
    raise Unsupported


def simulate(files, command):
    """Accept the small, literal grammar of synthetic tasks. Reject all other syntax."""
    if not 0 < len(command) <= 2048 or not command.isascii() or not command.isprintable():
        raise Unsupported
    cmd = command.strip(" ")
    cd = re.fullmatch(r"cd ([a-z0-9_./-]+) && (.+)", cmd)
    if cd:
        prefix = cd[1] + "/"
        files = {p[len(prefix):]: s for p, s in files.items() if p.startswith(prefix)}
        cmd = cd[2]
        if cmd == 'read -r dir < manifest && cat "$dir/active.txt"':
            directory = files.get("manifest", "").strip()
            if directory not in ("release", "staging", "build"):
                raise Unsupported
            cmd = f"cat {directory}/active.txt"
    stages = cmd.split(" | ")
    if len(stages) > 6:
        raise Unsupported
    # Unsorted find order depends on the filesystem. Only compare deterministic pipelines.
    if stages[0].startswith("find ") and not (len(stages) > 1 and
            stages[1] in ("sort", "sort -u", "sort -r", "wc -l")):
        raise Unsupported
    lines = _source(stages[0], files)
    for stage in stages[1:]:
        lines = _filter(stage, lines)
    return "".join(s + "\n" for s in lines)
