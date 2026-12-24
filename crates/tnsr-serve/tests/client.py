"""Smoke test against the loopback synthetic tool template in src/tests.rs."""
from concurrent.futures import ThreadPoolExecutor
import json
import sys
from openai import OpenAI, NotFoundError, RateLimitError

client = OpenAI(base_url=sys.argv[1], api_key="test", timeout=10.0, max_retries=0)
assert client.models.list().data[0].id == "test"
messages = [{"role": "user", "content": "weather?"}]
chat = client.chat.completions.create
try:
    chat(model="unknown", messages=messages)
    raise AssertionError("accepted unknown model")
except NotFoundError:
    pass
text = chat(model="test", messages=messages, temperature=0, stop="END")
stream = list(chat(model="test", messages=messages, temperature=0, stop="END",
                   stream=True, stream_options={"include_usage": True}))
assert text.choices[0].message.content == "Hi 🌊! "
assert "".join(e.choices[0].delta.content or "" for e in stream if e.choices) == text.choices[0].message.content
assert stream[-1].usage == text.usage
tools = [{"type": "function", "function": {"name": "weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
reply = chat(model="test", messages=messages, tools=tools, tool_choice="auto").choices[0]
assert reply.finish_reason == "tool_calls"
call = reply.message.tool_calls[0]
assert call.function.name == "weather" and json.loads(call.function.arguments) == {"city": "Paris"}
stream = list(chat(model="test", messages=messages, tools=tools, stream=True))
parts = [p for e in stream for p in e.choices[0].delta.tool_calls or []]
assert "".join(p.function.arguments or "" for p in parts) == call.function.arguments
assert stream[-1].choices[0].finish_reason == "tool_calls"
messages.extend([reply.message, {"role": "tool", "tool_call_id": call.id, "content": "sunny"}])
assert chat(model="test", messages=messages, tools=tools).choices[0].message.content == "Sunny"


def saturate(_):
    try:
        chat(model="test", messages=[{"role": "user", "content": "slow"}])
        return 200
    except RateLimitError:
        return 429


with ThreadPoolExecutor(max_workers=8) as workers:
    assert set(workers.map(saturate, range(8))) == {200, 429}
