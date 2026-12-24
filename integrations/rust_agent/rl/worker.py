"""Persistent subprocesses owned for the duration of one reserved GPU turn."""
import json
import os
from selectors import DefaultSelector, EVENT_READ
import subprocess
from tempfile import TemporaryFile
from time import monotonic

from ..contracts import require


class _Process:
    """Start lazily. Reap the child on normal EOF and on failure."""

    def __init__(self):
        self.process = None
        self.errors = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        proc = self.process
        if proc is None:
            return
        try:
            if exc_type is not None and proc.poll() is None:
                proc.terminate()
            try:
                proc.communicate(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                if exc_type is None:
                    raise RuntimeError("GRPO worker did not stop on EOF")
            if exc_type is None and proc.returncode:
                raise RuntimeError(f"GRPO worker exited with status {proc.returncode}")
        finally:
            self.errors.close()
            self.process = None

    @property
    def pid(self):
        if self.process is None:
            return None
        require(self.process.poll() is None, "GRPO worker exited between requests")
        return self.process.pid

    def _start(self, command):
        if self.process is None:
            # Keep profiler diagnostics separate from JSON replies, with
            # no bounded stderr pipe that can block the CUDA subprocess.
            self.errors = TemporaryFile()
            try:
                self.process = subprocess.Popen([*command, "--worker"], stdin=subprocess.PIPE,
                                                stdout=subprocess.PIPE, stderr=self.errors)
            except BaseException:
                self.errors.close()
                raise

    def _request(self, request, timeout, log=None):
        proc = self.process
        self.errors.seek(0)
        self.errors.truncate()
        try:
            proc.stdin.write((json.dumps(request, allow_nan=False)+"\n").encode())
            proc.stdin.flush()
            deadline = monotonic() + timeout
            pending = bytearray()
            with DefaultSelector() as selector:
                selector.register(proc.stdout, EVENT_READ)
                while True:
                    remaining = deadline - monotonic()
                    if remaining <= 0 or not selector.select(remaining):
                        raise TimeoutError("GRPO worker timed out waiting for a reply")
                    chunk = os.read(proc.stdout.fileno(), 65536)
                    if not chunk:
                        self.errors.seek(0)
                        detail = self.errors.read().decode(errors="replace")[-4096:]
                        raise RuntimeError(f"GRPO worker stopped before checkpoint or scores\n{detail}")
                    pending.extend(chunk)
                    while b"\n" in pending:
                        line, _, pending = pending.partition(b"\n")
                        if log is not None:
                            log.write(line.decode(errors="replace")+"\n")
                        event = json.loads(line)
                        if log is None or (isinstance(event, dict) and "worker" in event):
                            require(not pending, "extra worker output")
                            return event
                    require(len(pending) < 64 << 20, "oversized GRPO worker message")
        finally:
            if log is not None:
                self.errors.seek(0)
                log.write(self.errors.read().decode(errors="replace"))


class ReferenceWorker(_Process):
    """Score only the original frozen checkpoint, in bounded batches."""

    def __init__(self, batch):
        super().__init__()
        self.batch = batch
        self.source = None

    def score(self, decoder, checkpoint, tokenizer, requests):
        source = decoder, checkpoint, tokenizer
        if self.source is None:
            self.source = source
        require(self.source == source, "reference scorer inputs changed")
        self._start([decoder, "score-actions", checkpoint, tokenizer,
                     "--cuda", "--batch-size", str(self.batch)])
        replies = []
        for i in range(0, len(requests), self.batch):
            batch = requests[i:i+self.batch]
            scores = self._request(batch, timeout=max(90, 20*len(batch)))
            require(isinstance(scores, list) and len(scores) == len(batch), "missing reference scores")
            replies.extend(scores)
        return replies


class OptimizerWorker(_Process):
    def __init__(self, reference=None):
        super().__init__()
        self.reference = reference
        self.last = None

    def update(self, command, log, step, timeout=1800):
        self._start(command)
        request = dict(checkpoint=command[2], groups=command[4], output=command[5])
        event = self._request(request, timeout, log)
        require(event["worker"] == "ok" and event.get("step") == step,
                "unexpected GRPO worker acknowledgement")
        self.last = event
