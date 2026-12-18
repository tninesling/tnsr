"""Bounded, synchronous subprocesses. Only the evaluator chooses compiler flags."""

import math
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import subprocess
import tempfile

from ..contracts import require

OUTPUT_LIMIT = 1 << 20


def bounded(command, data, timeout, *, compiler=False):
    def limits():
        cpu = math.ceil(timeout) + 1
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
        resource.setrlimit(resource.RLIMIT_FSIZE, (OUTPUT_LIMIT, OUTPUT_LIMIT))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        if compiler:
            resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
            resource.setrlimit(resource.RLIMIT_NOFILE, (128, 128))

    with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as errors:
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=output, stderr=errors,
                              start_new_session=True, preexec_fn=limits) as process:
            try:
                process.communicate(data, timeout=timeout)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                raise TimeoutError from None
            output.seek(0)
            errors.seek(0)
            return process.returncode, output.read(), errors.read(4096)


def compiler_command(sandbox):
    root = Path(subprocess.check_output(
        ["rustc", "--print", "sysroot"], text=True, timeout=5).strip()).resolve()
    args = ["--edition=2021", "--crate-type=lib", "--crate-name=edit", "--emit=metadata",
            "-o", "-", "--error-format=short", "-Awarnings", "-"]
    if not sandbox:
        return [str(root / "bin/rustc"), *args]
    require(shutil.which("bwrap"), "bubblewrap is required for model output")
    # No checkout, home, host temp, network, devices or writable host mounts.
    command = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session",
               "--cap-drop", "ALL", "--clearenv", "--dev", "/dev",
               "--size", str(32 << 20), "--tmpfs", "/tmp", "--chdir", "/tmp",
               "--ro-bind", str(root), "/toolchain",
               "--setenv", "LD_LIBRARY_PATH", "/toolchain/lib"]
    for directory in ("/lib", "/lib64", "/usr/lib", "/usr/lib64"):
        if Path(directory).is_dir():
            command += ["--ro-bind", directory, directory]
    return [*command, "/toolchain/bin/rustc", "--sysroot=/toolchain", *args]


def valid_expression(edit):
    # One expression only. Exclude comments, attributes, macros and item delimiters.
    return (0 < len(edit.strip()) <= 512 and len(edit) <= 512
            and bool(re.fullmatch(r"[\w \n\t()+*/%&|^<>-]+", edit, re.ASCII))
            and not any(marker in edit for marker in ("//", "/*", "*/")))


class Checker:
    def __init__(self, sandbox, timeout):
        self.command = compiler_command(sandbox)
        self.timeout = timeout
        result, detail = self._compile("const _: () = assert!(true);")
        require(result == "ok", f"Rust runner unavailable ({result}) {detail}")

    def _compile(self, source):
        try:
            code, _, errors = bounded(self.command, source.encode(), self.timeout,
                                      compiler=True)
        except TimeoutError:
            return "timeout", ""
        if not code:
            return "ok", ""
        if code != 1 or b"error" not in errors:
            return "runner_error", errors.decode(errors="replace")[:240]
        return "error", errors.decode(errors="replace")[:512]

    def check(self, task, edit):
        result = dict(compiled=False, hidden_pass=False)
        if not valid_expression(edit):
            return dict(result, status="invalid_edit"), ""
        result["applied"] = True
        function = task["prefix"] + edit + task["suffix"]
        source = task["definitions"] + function
        for stage in ("compile", "public", "hidden"):
            cases = task.get(stage, [])
            tests = "".join(f"const _: () = assert!(solve({x}) == {y});\n" for x, y in cases)
            if stage == "hidden" and "alternate" in task:
                # Check that the edit uses the actual dependency, even when its value changes.
                definitions, cases = task["alternate"]
                tests += "mod alternate {\n" + definitions + function
                tests += "".join(f"const _: () = assert!(solve({x}) == {y});\n" for x, y in cases)
                tests += "}\n"
            outcome, diagnostic = self._compile(source + tests)
            if outcome != "ok":
                status = f"{stage}_{'failed' if outcome == 'error' else outcome}"
                # Never return a hidden diagnostic or request another attempt after public success.
                feedback = diagnostic if stage != "hidden" and outcome == "error" else ""
                return dict(result, status=status), feedback
            result["compiled"] = True
        return dict(result, hidden_pass=True, status="passed"), ""
