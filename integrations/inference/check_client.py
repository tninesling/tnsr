"""Run a local SmolLM2 smoke test with the official OpenAI client."""
import subprocess
import sys
from openai import OpenAI, BadRequestError

server = subprocess.Popen(
    [sys.argv[1], "--model", sys.argv[2], "--id", "smol", "--listen", "127.0.0.1:0"],
    stderr=subprocess.PIPE, text=True,
)
try:
    line = server.stderr.readline()
    assert line.startswith("Listening at http://127.0.0.1:"), line
    client = OpenAI(base_url=line.split()[-1], api_key="local", max_retries=0)
    assert [m.id for m in client.models.list().data] == ["smol"]
    options = dict(model="smol", messages=[dict(role="user", content="The capital of France is")],
                   max_tokens=8, temperature=0)
    reply = client.chat.completions.create(**options)
    assert reply.choices[0].message.content == "The capital of France is Paris."
    stream = list(client.chat.completions.create(
        **options, stream=True, stream_options={"include_usage": True}))
    text = "".join(c.delta.content or "" for chunk in stream for c in chunk.choices)
    assert text == reply.choices[0].message.content
    assert stream[-1].usage == reply.usage
    assert len({c.id for c in stream}) == 1
    assert stream[-2].choices[0].finish_reason == "stop"
    stopped = client.chat.completions.create(**options, stop="France is")
    assert stopped.choices[0].message.content == "The capital of "
    try:
        client.chat.completions.create(**options, tools=[{"type": "function"}])
    except BadRequestError:
        pass
    else:
        raise AssertionError("unqualified model accepted tools")
    print(text, reply.usage)
finally:
    server.terminate()
    server.wait(timeout=10)
