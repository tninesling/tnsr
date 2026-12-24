"""Benchmark a local llama-server on raw IDs, with one warmup and no KV reuse.

Requires native /completion SSE events with return_tokens and timings. Refuse
to retokenize decoded text or report cached prefill as a full-prompt run.
"""
import argparse
from contextlib import contextmanager
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import tempfile
from time import monotonic, sleep


HOST = "127.0.0.1"


def emit(**fields):
    print(json.dumps(fields, allow_nan=False), flush=True)


def read_log(log):
    # The child writes to this file. Use a separate reader to keep its offset.
    return Path(log.name).read_text(errors="replace")


def wait_ready(process, port):
    deadline = monotonic() + 300
    while monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"llama-server exited with status {process.returncode}")
        conn = http.client.HTTPConnection(HOST, port, timeout=2)
        try:
            conn.request("GET", "/health")
            response = conn.getresponse()
            if response.status == 200 and json.load(response).get("status") == "ok":
                return
        except (OSError, http.client.HTTPException):
            pass
        finally:
            conn.close()
        sleep(0.05)
    raise RuntimeError("llama-server timed out on startup")


def verify_offload(log, device):
    counts = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", log)
    if device == "cuda":
        if not (re.search(r"\bCUDA0\s+model buffer size", log) and counts
                and all(int(n) > 0 and n == total for n, total in counts)):
            raise RuntimeError("expected CUDA0 with all layers offloaded, check server logs")
    elif any(int(n) for n, _ in counts):
        raise RuntimeError("unexpected GPU offload in CPU run")
    return int(counts[-1][0]) if counts else 0


@contextmanager
def server(args):
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    cuda = args.device == "cuda"
    flags = ["--parallel", "1", "--ctx-size", str(args.context),
             "--device", "CUDA0" if cuda else "none",
             "--gpu-layers", "all" if cuda else "0", "--fit", "off",
             "--no-cache-prompt", "--cache-ram", "0", "--cache-reuse", "0",
             "--spec-type", "none", "--no-warmup", "--no-context-shift",
             "--offline", "--log-colors", "off", "-lv", "4"]
    if not cuda:
        flags.extend(["--no-kv-offload", "--no-op-offload"])
    cmd = [args.binary, "--model", args.model, "--host", HOST, "--port", str(port), *flags]
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_ARG_")}
    if not cuda:
        env["CUDA_VISIBLE_DEVICES"] = ""
    version = subprocess.check_output([args.binary, "--version"], env=env,
                                      stderr=subprocess.STDOUT, text=True, timeout=30)
    with tempfile.NamedTemporaryFile() as log:
        start = monotonic()
        process = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_ready(process, port)
            load_ms = (monotonic() - start) * 1000
            offloaded = verify_offload(read_log(log), args.device)
            yield port, dict(load_ms=load_ms, version=version.strip(), flags=flags,
                             offloaded_layers=offloaded)
        except Exception as error:
            raise RuntimeError(f"{error}\nllama-server log tail:\n{read_log(log)[-3000:]}") from error
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def token_ids(values):
    return isinstance(values, list) and all(type(v) is int and 0 <= v < 2**31 for v in values)


def sample(port, ids, settings):
    body = json.dumps(dict(prompt=ids, **settings))
    conn = http.client.HTTPConnection(HOST, port, timeout=1800)
    generated = []
    first = timings = None
    try:
        start = monotonic()
        conn.request("POST", "/completion", body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"/completion returned {response.status}: {response.read(1024)!r}")
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event["error"])
            tokens = event.get("tokens", [])
            if not token_ids(tokens):
                raise RuntimeError("invalid return_tokens in /completion stream")
            if tokens and first is None:
                first = monotonic()
            generated.extend(tokens)
            if event.get("stop"):
                timings = event.get("timings")
                break
        end = monotonic()
    finally:
        conn.close()
    if first is None or len(generated) != settings["n_predict"]:
        raise RuntimeError(f"expected {settings['n_predict']} streamed IDs, got {len(generated)}. "
                           "Require llama-server /completion with return_tokens and ignore_eos")
    if not timings or timings.get("prompt_n") != len(ids) or timings.get("cache_n", 0):
        raise RuntimeError(f"expected {len(ids)} uncached prompt tokens, got {timings}")
    if timings.get("predicted_n") != len(generated) or timings.get("draft_n", 0):
        raise RuntimeError(f"unexpected generation or speculation: {timings}")
    if not all(math.isfinite(timings[k]) and timings[k] >= 0 for k in ("prompt_ms", "predicted_ms")):
        raise RuntimeError(f"invalid server timings: {timings}")
    # llama-server counts the token sampled after prefill in predicted_n.
    # predicted_ms measures the remaining n_predict - 1 decode iterations.
    return dict(prompt_tokens=len(ids), generated=generated,
                prefill_ms=timings["prompt_ms"], decode_ms=timings["predicted_ms"],
                total_ms=1000 * (end - start), ttft_ms=1000 * (first - start))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("model", type=Path)
    parser.add_argument("trace", type=Path, help="JSON array of integer token IDs")
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--context", type=int, default=8256)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    trace = args.trace.read_bytes()
    ids = json.loads(trace)
    if not token_ids(ids) or not ids:
        parser.error("expected a nonempty array of nonnegative token IDs")
    if min(args.tokens, args.trials) < 1 or len(ids) + args.tokens > args.context:
        parser.error("need positive trials and tokens with prompt + tokens <= context")
    with args.model.open("rb") as model:
        model_sha256 = hashlib.file_digest(model, "sha256").hexdigest()
    settings = dict(n_predict=args.tokens, stream=True, return_tokens=True,
                    temperature=0, seed=0, ignore_eos=True, cache_prompt=False)
    with server(args) as (port, metadata):
        emit(engine="llama-server", model_sha256=model_sha256,
             trace_sha256=hashlib.sha256(trace).hexdigest(), context=args.context,
             device=args.device, trials=args.trials, tokens=args.tokens,
             warmup_tokens=min(512, len(ids)), settings=settings, **metadata)
        sample(port, ids[:512], settings)
        for trial in range(1, args.trials + 1):
            emit(trial=trial, **sample(port, ids, settings))


if __name__ == "__main__":
    main()
