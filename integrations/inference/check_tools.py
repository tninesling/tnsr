"""Run a single real Qwen tool round trip with the official OpenAI SDK."""
import argparse
import json
import subprocess
from time import monotonic

from openai import OpenAI

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("binary")
parser.add_argument("model")
parser.add_argument("--cuda", action="store_true")
args = parser.parse_args()
start = monotonic()
server = subprocess.Popen(
    [args.binary, "--model", args.model, "--id", "coder", "--listen", "127.0.0.1:0"]
    + (["--cuda"] if args.cuda else []),
    stderr=subprocess.PIPE, text=True,
)
try:
    line = server.stderr.readline()
    assert line.startswith("Listening at http://127.0.0.1:"), line
    client = OpenAI(base_url=line.split()[-1], api_key="local", max_retries=0, timeout=1800)
    tools = [{"type": "function", "function": {
        "name": "weather", "parameters": {"type": "object",
            "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    messages = [{"role": "system", "content": "When calling a function, wrap the JSON in XML tags named tool_call. After receiving its result, answer the user briefly."},
                {"role": "user", "content":
                 "Use the weather tool for Paris. Reply with just the temperature."}]
    options = dict(model="coder", tools=tools, temperature=0, max_tokens=48)
    print("Ready", monotonic() - start, flush=True)
    reply = client.chat.completions.create(messages=messages, **options)
    choice = reply.choices[0]
    assert choice.finish_reason == "tool_calls", choice
    call, = choice.message.tool_calls
    assert call.function.name == "weather"
    assert json.loads(call.function.arguments) == {"city": "Paris"}
    print("Matched weather call", reply.usage, monotonic() - start, flush=True)
    # The client supplies a deterministic test value. No external service runs.
    messages.extend([choice.message, {"role": "tool", "tool_call_id": call.id,
                                     "content": "17 degrees Celsius"}])
    stream = list(client.chat.completions.create(
        messages=messages, stream=True, stream_options={"include_usage": True}, **options))
    text = "".join(c.delta.content or "" for part in stream for c in part.choices)
    assert stream[-2].choices[0].finish_reason == "stop" and "17" in text, text
    print("Streamed answer", repr(text), stream[-1].usage, monotonic() - start)
finally:
    server.terminate()
    server.wait(timeout=10)
