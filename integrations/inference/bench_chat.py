"""Measure one local SmolLM2 server with independent, deterministic users."""
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import subprocess
import sys
from threading import Barrier
from time import monotonic

from openai import OpenAI, RateLimitError

binary, model = sys.argv[1:]
server = subprocess.Popen([binary, "--model", str(Path(model)), "--queue", "8",
                           "--listen", "127.0.0.1:0"], stderr=subprocess.PIPE, text=True)


def percentile(data, fraction):
    return sorted(data)[math.ceil(len(data) * fraction) - 1] if data else None


def run(batch, idx):
    with OpenAI(base_url=url, api_key="local", max_retries=0) as client:
        content = f"{idx}. Write a poem about the sea."
        batch.wait(timeout=30)
        start = monotonic()
        first = None
        try:
            stream = client.chat.completions.create(
                model="local", messages=[{"role": "user", "content": content}],
                temperature=0, max_tokens=8, stream=True,
                stream_options={"include_usage": True})
            for part in stream:
                if first is None and part.choices and part.choices[0].delta.content:
                    first = monotonic()
            assert first and part.usage
            return (start, first, monotonic(), part.usage.completion_tokens, part.usage.prompt_tokens)
        except RateLimitError:
            return (start, None, monotonic(), 0, 0)


try:
    line = server.stderr.readline()
    assert line.startswith("Listening at http://127.0.0.1:"), line
    url = line.split()[-1]
    for n in [1, 4, 8]:
        samples = []
        elapsed = 0
        with ThreadPoolExecutor(n) as pool:
            for trial in range(4):
                batch = Barrier(n)
                results = list(pool.map(lambda i: run(batch, i), range(trial*n, trial*n + n)))
                if trial:
                    samples.extend(results)
                    elapsed += max(row[2] for row in results) - min(row[0] for row in results)
        delays = [1000*(first-start) for start, first, *_ in samples if first]
        durations = [end-start for start, first, end, *_ in samples if first]
        print(json.dumps(dict(concurrency=n, samples=3*n, rejected=3*n-len(delays),
                              prompt_tokens=sorted({r[4] for r in samples}),
                              aggregate_tokens_s=sum(r[3] for r in samples)/elapsed,
                              per_request_tokens_s=percentile(
                                  [r[3]/(r[2]-r[0]) for r in samples if r[1]], .5),
                              ttft_ms=[percentile(delays, p) for p in [.5, .95]],
                              total_s=[percentile(durations, p) for p in [.5, .95]])), flush=True)
finally:
    server.terminate()
    server.wait(timeout=10)
