"""Make deterministic synthetic, read-only Bash exercises from independent oracles."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from random import Random
from shlex import quote

SPLITS = {"train": 96, "dev": 12, "test": 12}
NAMES = {
    "train": "birch cedar elm hazel larch maple oak spruce walnut willow alder pine".split(),
    "dev": "aspen cypress hemlock holly".split(),
    "test": "acacia ash juniper poplar".split(),
}
VERBS = {
    "train": ["Print", "Show", "Output", "Display"],
    "dev": ["Write to stdout", "Emit"],
    "test": ["Return", "Send to standard output"],
}


def lines(items):
    return "".join(f"{x}\n" for x in items)


def navigation(task, root, rng):
    if task in ("files", "folders", "count", "leaves"):
        paths = {}
        for i in range(rng.randint(5, 10)):
            prefix = rng.choice(["", "draft/", "src/", "src/bin/", "spec/data/"])
            stem = f"entry_{rng.randrange(100, 999)}_{i}"
            paths[prefix + stem + rng.choice([".log", ".rs", ".txt"])] = stem + "\n"
        paths[f"src/run_{rng.randint(1, 99)}.rs"] = "fn main() {}\n"
        files = {f"{root}/{k}": v for k, v in paths.items()}
        files[f"{root}_old/also.rs"] = "archived\n"
        if task == "files":
            return (f"every regular file under {root} recursively, one full relative path per line "
                    f"starting with {root}/, sorted.",
                    f"find {root} -type f | sort", files, lines(sorted(f"{root}/{p}" for p in paths)))
        if task == "folders":
            dirs = {p.split("/")[0] for p in paths if "/" in p}
            return (f"the sorted names of the immediate subdirectories in {root}, one per line without paths.",
                    f"find {root} -mindepth 1 -maxdepth 1 -type d -printf '%f\\n' | sort",
                    files, lines(sorted(dirs)))
        if task == "count":
            return (f"the number of regular .rs files anywhere under {root}.",
                    f"find {root} -type f -name '*.rs' | wc -l",
                    files, lines([sum(k.endswith('.rs') for k in paths)]))
        return (f"the sorted basenames of all .rs files below {root}, one per line.",
                f"find {root} -type f -name '*.rs' -printf '%f\\n' | sort",
                files, lines(sorted(Path(p).name for p in paths if p.endswith(".rs"))))
    folder = rng.choice(["build", "release", "staging"])
    seq = [f"package-{rng.randrange(10000)}" for _ in range(10)]
    files = {f"{root}/{folder}/active.txt": lines(seq),
             f"{root}/{folder}/old/active.txt": "archived\n",
             f"{root}/active.txt": "pending\n"}
    if task == "change_dir":
        n = int(root[-1]) % 4 + 1
        return (f"the first {n} lines of active.txt after changing directory to {root}/{folder}.",
                f"cd {root}/{folder} && head -n {n} active.txt", files, lines(seq[:n]))
    files[f"{root}/manifest"] = f"{folder}\n"
    return (f"active.txt in the subdirectory named on the only line of {root}/manifest, relative to {root}.",
            f'cd {root} && read -r dir < manifest && cat "$dir/active.txt"', files, lines(seq))


def search(task, root, rng):
    tag = ("INFO", "WARN", "ERROR", "TRACE")[int(root[-1]) % 4]
    other = "DEBUG"
    log = f"{root}/build.log"
    rows = [f"{tag} code-{rng.randrange(500)}" for _ in range(rng.randint(2, 6))]
    rows += [f"{other} {tag} code-7", f"{tag}S code-1", f"{other} code-5"]
    rng.shuffle(rows)
    files = {log: lines(rows), f"{log}.bak": f"{tag} stale\n"}
    hits = [(i, s) for i, s in enumerate(rows, 1) if s.startswith(tag + " ")]
    if task == "matching":
        return (f"the lines of {log} beginning with {tag} and a space, in file order.",
                f"grep '^{tag} ' {log}", files, lines(s for _, s in hits))
    if task == "numbers":
        return (f"the 1-based line numbers in {log} whose first field is {tag}, one per line in order.",
                f"grep -n '^{tag} ' {log} | cut -d: -f1", files, lines(i for i, _ in hits))
    if task == "exclude":
        return (f"all lines of {log} except those beginning with {tag} and a space, in order.",
                f"grep -v '^{tag} ' {log}", files, lines(s for s in rows if not s.startswith(tag + " ")))
    if task == "last":
        return (f"the last line of {log} beginning with {tag} followed by a space.",
                f"grep '^{tag} ' {log} | tail -n 1", files, lines([hits[-1][1]]))
    if task == "first":
        return (f"the first line of {log} beginning with {tag} followed by a space.",
                f"grep -m 1 '^{tag} ' {log}", files, lines([hits[0][1]]))
    keys = rng.sample(range(10, 99), 6)
    extra = {}
    for i, k in enumerate(keys):
        extra[f"{root}/jobs/{k}.log"] = f"{tag if i < 3 else other} code-{k}\n"
    files.update(extra)
    return (f"the sorted relative paths of files matching {root}/jobs/*.log with at least one line "
            f"starting with {tag} and a space, one path per line.",
            f"grep -l '^{tag} ' {root}/jobs/*.log | sort",
            files, lines(sorted(p for p, s in extra.items() if s.startswith(tag + " "))))


def pipeline(task, root, rng):
    table = f"{root}/runs.tsv"
    specs = "load parse render resolve verify archive".split()
    records = [(rng.choice(specs), rng.randrange(1, 1000), rng.choice(["ok", "fail"]))
               for _ in range(rng.randint(6, 15))]
    records += [("load", 15, "ok"), ("load", 312, "fail"), ("render", 3, "fail")]
    files = {table: lines("\t".join(map(str, row)) for row in records)}
    prefix = f"from {table} (tab-separated name, milliseconds, status, no header) "
    names = [n for n, _, _ in records]
    if task == "unique":
        return (prefix + "the distinct names in sorted order, one per line.",
                f"cut -f1 {table} | sort -u", files, lines(sorted(set(names))))
    if task == "failures":
        return (prefix + "the sorted names with status fail, one per line including duplicates.",
                f"grep $'\\tfail$' {table} | cut -f1 | sort", files,
                lines(sorted(n for n, _, s in records if s == "fail")))
    if task == "slowest":
        n = int(root[-1]) % 3 + 2
        return (prefix + f"the {n} largest millisecond values, descending, one per line including ties.",
                f"cut -f2 {table} | sort -nr | head -n {n}", files,
                lines(sorted((ms for _, ms, _ in records), reverse=True)[:n]))
    if task == "repeated":
        return (prefix + "each name that occurs more than once, once per line in sorted order.",
                f"cut -f1 {table} | sort | uniq -d", files,
                lines(sorted(k for k, v in Counter(names).items() if v > 1)))
    if task == "max_ok":
        return (prefix + "the largest millisecond value among rows with status ok.",
                f"grep $'\\tok$' {table} | cut -f2 | sort -n | tail -n 1",
                files, lines([max(ms for _, ms, s in records if s == "ok")]))
    return (prefix + "the number of unique names with at least one failed run (status fail).",
            f"grep $'\\tfail$' {table} | cut -f1 | sort -u | wc -l", files,
            lines([len({n for n, _, s in records if s == "fail"})]))


def quoting(task, root, rng):
    idx = int(root[-1])
    thing = ("price $1", "-draft", "a*b", "src[3]", "literal?", "runner's note",
             "one + two", "here & now", "tag.v1", "two  spaces")[idx]
    path = f"{root}/build notes/active list.txt"
    noise = ["blank", "aZZb", "src3", "literal!", "price 4", "tagXv1"]
    rows = [f"entry-{rng.randint(1, 9999)}" for _ in range(4)]
    rows.extend(noise + [thing, "before " + thing, thing + f" extra-{rng.randrange(1000)}"])
    rng.shuffle(rows)
    files = {path: lines(rows), f"{root}/build notes/old list.txt": "archived\n"}
    literal = json.dumps(thing)
    if task == "space":
        return (f"the contents of the file named \"{path}\".",
                f"cat {quote(path)}", files, lines(rows))
    if task == "literal":
        return (f"the lines in \"{path}\" containing the literal string {literal} in file order.",
                f"grep -F -- {quote(thing)} {quote(path)}", files,
                lines(s for s in rows if thing in s))
    if task == "exact":
        return (f"the 1-based line number of the line exactly equal to {literal} in \"{path}\".",
                f"grep -nFx -- {quote(thing)} {quote(path)} | cut -d: -f1", files,
                lines([rows.index(thing) + 1]))
    if task == "dash":
        name = f"-report {idx}.txt"
        files[f"{root}/{name}"] = lines(rows)
        return (f"the last two lines of \"{name}\" after changing directory to {root}.",
                f"cd {root} && tail -n 2 -- {quote(name)}", files, lines(rows[-2:]))
    if task == "exclude_literal":
        return (f"every line of \"{path}\" that does not contain the literal string {literal}, in order.",
                f"grep -Fv -- {quote(thing)} {quote(path)}", files,
                lines(s for s in rows if thing not in s))
    return (f"the sorted lines in \"{path}\" containing the literal string {literal}.",
            f"grep -F -- {quote(thing)} {quote(path)} | sort",
            files, lines(sorted(s for s in rows if thing in s)))


def rust(task, root, rng):
    lib = f"{root}/src/lib.rs"
    modules = sorted(rng.sample("api lexer syntax parser schema ast errors reader node trace cache".split(),
                                rng.randint(4, 7)))
    rng.shuffle(modules)
    files = {lib: lines([f"pub mod {m};" for m in modules] + ["mod internal;"]),
             f"{root}/src/internal.rs": "fn init() {}\n",
             f"{root}/tests/check.rs": "// pub mod helper;\n"}
    if task == "modules":
        return (f"the sorted module names in declarations of the form 'pub mod NAME;' in {lib}, "
                "one per line without punctuation.",
                f"sed -n 's/^pub mod \\([a-z_]*\\);$/\\1/p' {lib} | sort", files,
                lines(sorted(modules)))
    name = ["decode", "tokenize", "visit", "resolve"][int(root[-1]) % 4]
    matches = []
    for i, module in enumerate(modules):
        path = f"{root}/src/{module}.rs"
        fn = name if i == 0 else name + "_all"
        content = [f"// pub fn {name}() {{}}", f"pub fn {fn}() {{}}"]
        if i % 2:
            content.insert(0, "use crate::internal::init;")
            matches.append(path)
        files[path] = lines(content)
    if task == "function":
        return (f"the relative path of the .rs file directly in {root}/src containing a line beginning "
                f"exactly with 'pub fn {name}('.",
                f"grep -l '^pub fn {name}(' {root}/src/*.rs", files,
                lines([f"{root}/src/{modules[0]}.rs"]))
    if task == "imports":
        return (f"the sorted relative paths of files matching {root}/src/*.rs with a line exactly "
                "equal to 'use crate::internal::init;', one per line.",
                f"grep -lFx 'use crate::internal::init;' {root}/src/*.rs | sort",
                files, lines(sorted(matches)))
    if task == "public_count":
        return (f"the total number of lines beginning with 'pub fn ' in files matching {root}/src/*.rs.",
                f"grep -h '^pub fn ' {root}/src/*.rs | wc -l", files, lines([len(modules)]))
    manifest = f"{root}/Cargo.toml"
    deps = rng.sample("serde tracing tokio quote syn tower bytes clap http".split(), 4)
    vers = f"0.{rng.randrange(100)}.{rng.randrange(100)}"
    files[manifest] = lines(["[package]", 'name = "sample"', f'version = "{vers}"', "",
                             "[dependencies]", *(f'{d} = "1"' for d in deps), "",
                             "[dev-dependencies]", 'criterion = "0.5"'])
    if task == "version":
        return (f"the package version from the only line of {manifest} starting with 'version = ', "
                "without double quotes.",
                f"grep '^version = ' {manifest} | cut -d '\"' -f2", files, lines([vers]))
    return (f"the sorted dependency names in {manifest} under [dependencies] up to the next blank "
            "line, one per line. Entries use 'NAME = VALUE'.",
            f"sed -n '/^\\[dependencies\\]$/,/^$/p' {manifest} | grep ' = ' | cut -d' ' -f1 | sort",
            files, lines(sorted(deps)))


# First four templates are shared, fifth is dev-only, sixth is test-only.
FAMILIES = {
    navigation: ("files", "folders", "count", "change_dir", "leaves", "indirection"),
    search: ("matching", "numbers", "exclude", "recursive_logs", "first", "last"),
    pipeline: ("unique", "failures", "slowest", "repeated", "max_ok", "distinct_failures"),
    quoting: ("space", "literal", "exact", "dash", "exclude_literal", "sorted_literal"),
    rust: ("modules", "function", "imports", "version", "public_count", "dependencies"),
}


def records(split):
    count = SPLITS[split]
    seed = Random("bash-session-v1-" + split)
    names = NAMES[split]
    roots = [f"{names[i % len(names)]}-{(i * 173 + 107) % 10000:04}"
             for i in range(count * 25)]
    seed.shuffle(roots)
    for family, tasks in FAMILIES.items():
        for index, task in enumerate(tasks):
            if index >= 4 and split != ("dev" if index == 4 else "test"):
                continue
            for i in range(count):
                root = roots.pop()
                if split == "dev":
                    root = f"work/{root}"
                if split == "test":
                    root = f"data/{names[i % len(names)]}/{root}"
                ident = f"bash-v1-{split}-{family.__name__}-{task}-{i:03}"
                rng = Random(ident)
                prompt, answer, files, expected = family(task, root, rng)
                prompt = f"{seed.choice(VERBS[split])} {prompt}"
                row = dict(id=ident, split=split, family=family.__name__, task=task,
                           variant="shared" if index < 4 else "heldout",
                           prompt=prompt, answer=answer, files=files, stdout=expected)
                for _ in range(500):
                    desc, cmd, other, changed = family(task, root, rng)
                    if cmd == answer and changed != expected:
                        yield row, dict(id=ident, files=other, stdout=changed)
                        break
                else:
                    raise ValueError("Cannot vary " + ident)


def generate(dest):
    dest.mkdir(exist_ok=True, parents=True)
    seen = {field: set() for field in ("id", "prompt", "answer")}
    manifests = {}
    for split in SPLITS:
        pairs = list(records(split))
        Random("shuffle-" + split).shuffle(pairs)
        for row, hidden in pairs:
            for field, values in seen.items():
                if row[field] in values:
                    raise ValueError("Duplicate " + field)
                values.add(row[field])
        manifest = dict(rows=len(pairs), families=Counter(r["family"] for r, _ in pairs),
                        tasks=Counter(r["task"] for r, _ in pairs),
                        heldout=sorted({r["task"] for r, _ in pairs if r["variant"] == "heldout"}),
                        sha256={})
        for i, suffix in enumerate((".jsonl", ".hidden.jsonl")):
            name = split + suffix
            data = lines(json.dumps(pair[i], sort_keys=True) for pair in pairs).encode()
            with (dest / name).open("xb") as output:
                output.write(data)
            manifest["sha256"][name] = hashlib.sha256(data).hexdigest()
        manifests[split] = manifest
    with (dest / "manifest.json").open("x") as output:
        output.write(json.dumps(manifests, sort_keys=True, indent=2) + "\n")
    print({k: v["rows"] for k, v in manifests.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    generate(parser.parse_args().dest)
